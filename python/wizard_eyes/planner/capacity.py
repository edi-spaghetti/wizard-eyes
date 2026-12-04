"""How loaded a host is and how many more VMs it has room for (the planner
page's capacity bars, user 2026-12-04).

:func:`measure` runs where the VMs are (the host agent, each poll; the
planner itself when no agent reports): the PC's CPU load, its VMs' own CPU
(VirtualBox's VM processes) and each running VM's size (CPUs, memory, its
folder on disk). :func:`room` runs in the planner: from those, a new VM like
the running ones, and what the PC keeps for itself, how many more fit and
what runs out first. Windows only (an agent elsewhere reports no load)."""
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

EVERY = 15.0
"""Measured at most this often (the agent polls every 5 s)."""
SMOOTH = 0.35
"""Each measurement's weight in the shown CPU figures (bots' load comes in
bursts)."""
CONFIG_TTL = 600.0
DISK_TTL = 1800.0
VM_PROCESSES = ('virtualboxvm.exe', 'vboxheadless.exe')

CPU_CEILING = 85.0
"""The PC's CPU kept below this (%), so bots stay smooth (mouse paths,
reaction times)."""
HOST_MEMORY_GB = 3.0
"""Memory kept free for the PC itself (the planner, a browser, updates)."""
DISK_KEEP_GB = 20.0
VM_OVERHEAD_GB = 0.4
"""VirtualBox's own memory per VM, beside the guest's."""
DEFAULT_VM = {'memory_gb': 4.0, 'cpu_pct': 10.0, 'disk_gb': 25.0}
"""A new VM's cost when no VM runs to measure one by."""


# ------------------------------------------------------------- measuring
class _Win:
    """CPU times through the Windows API (ctypes: no psutil in the
    planner's venv)."""

    def __init__(self):
        import ctypes
        from ctypes import wintypes
        self.ct, self.wt = ctypes, wintypes
        self.k32 = ctypes.WinDLL('kernel32', use_last_error=True)

        class Entry(ctypes.Structure):
            _fields_ = [('dwSize', wintypes.DWORD),
                        ('cntUsage', wintypes.DWORD),
                        ('th32ProcessID', wintypes.DWORD),
                        ('th32DefaultHeapID', ctypes.c_size_t),
                        ('th32ModuleID', wintypes.DWORD),
                        ('cntThreads', wintypes.DWORD),
                        ('th32ParentProcessID', wintypes.DWORD),
                        ('pcPriClassBase', wintypes.LONG),
                        ('dwFlags', wintypes.DWORD),
                        ('szExeFile', wintypes.WCHAR * 260)]
        self.Entry = Entry
        k = self.k32
        k.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
        k.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
        k.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(Entry)]
        k.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(Entry)]
        k.OpenProcess.restype = wintypes.HANDLE
        k.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        k.CloseHandle.argtypes = [wintypes.HANDLE]
        ft = ctypes.POINTER(wintypes.FILETIME)
        k.GetProcessTimes.argtypes = [wintypes.HANDLE, ft, ft, ft, ft]
        k.GetSystemTimes.argtypes = [ft, ft, ft]

    @staticmethod
    def _n(f) -> int:
        return (f.dwHighDateTime << 32) | f.dwLowDateTime

    def system(self) -> Optional[tuple]:
        """(idle, busy + idle) in 100 ns ticks, summed over the CPUs."""
        ft = self.wt.FILETIME
        idle, kern, user = ft(), ft(), ft()
        b = self.ct.byref
        if not self.k32.GetSystemTimes(b(idle), b(kern), b(user)):
            return None
        return self._n(idle), self._n(kern) + self._n(user)   # (kernel has idle in it)

    def pids(self, names) -> Dict[int, int]:
        """pid -> its parent's pid, for the processes with these names."""
        snap = self.k32.CreateToolhelp32Snapshot(2, 0)     # TH32CS_SNAPPROCESS
        if not snap or snap == self.wt.HANDLE(-1).value:
            return {}
        out = {}
        try:
            e = self.Entry()
            e.dwSize = self.ct.sizeof(e)
            ok = self.k32.Process32FirstW(snap, self.ct.byref(e))
            while ok:
                if e.szExeFile.lower() in names:
                    out[e.th32ProcessID] = e.th32ParentProcessID
                ok = self.k32.Process32NextW(snap, self.ct.byref(e))
        finally:
            self.k32.CloseHandle(snap)
        return out

    def cpu(self, pid: int) -> Optional[int]:
        """The process's CPU time so far (100 ns ticks)."""
        h = self.k32.OpenProcess(0x1000, False, pid)   # QUERY_LIMITED_INFORMATION
        if not h:
            return None
        try:
            ft = self.wt.FILETIME
            c, e, k, u = ft(), ft(), ft(), ft()
            b = self.ct.byref
            if not self.k32.GetProcessTimes(h, b(c), b(e), b(k), b(u)):
                return None
            return self._n(k) + self._n(u)
        finally:
            self.k32.CloseHandle(h)


def _folder_gb(folder: Path) -> float:
    total = 0
    for root, _, files in os.walk(folder):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return round(total / 2 ** 30, 1)


_LOG_PID = re.compile(r'^[\d:.]+ Process ID: (\d+)\s*$', re.M)


def _log_pid(folder: Optional[str]) -> Optional[int]:
    """The VM's own process (its VBox.log says, near the top; VirtualBox's
    processes hide their command lines, so nothing else names the VM)."""
    if not folder:
        return None
    try:
        with open(Path(folder) / 'Logs' / 'VBox.log', 'rb') as f:
            head = f.read(16384).decode('utf-8', 'replace')
    except OSError:
        return None
    m = _LOG_PID.search(head)
    return int(m.group(1)) if m else None


def _owners(parents: Dict[int, int], leaves: Dict[int, str]) -> Dict[int, str]:
    """Each VM process's VM: the logged process, the ones it started and
    the stubs that started it (VirtualBox's hardening: 3 a VM)."""
    out = {}
    for pid in parents:
        p, seen = pid, 0
        while p in parents and seen < 8:
            if p in leaves:
                out[pid] = leaves[p]
                break
            p, seen = parents[p], seen + 1
    for leaf, vm in leaves.items():
        p, seen = parents.get(leaf), 0
        while p in parents and seen < 8:
            out.setdefault(p, vm)
            p, seen = parents[p], seen + 1
    return out


class Meter:
    """Keeps the last measurement (CPU load is a difference over time)."""

    def __init__(self, vbox=None):
        self.vbox = vbox
        self.lock = threading.Lock()
        self.win = None
        self.at = 0.0
        self.sys = None                 # (idle, total) last time
        self.procs: Dict[int, int] = {}     # pid -> CPU ticks last time
        self.wall = 0.0
        self.cpu_pct: Optional[float] = None
        self.vm_cpu_pct: Optional[float] = None
        self.each_cpu: Dict[str, float] = {}    # vm -> its CPU %, smoothed
        self.configs: Dict[str, tuple] = {}     # vm -> (at, config)
        self.disks: Dict[str, tuple] = {}       # vm -> (at, GB)
        self.last: Optional[dict] = None

    def _vbox(self):
        if self.vbox is None:
            from .watch import VirtualBox
            self.vbox = VirtualBox()
        return self.vbox

    def _config(self, vm: str, now: float) -> dict:
        at, c = self.configs.get(vm, (0.0, None))
        if c is None or now - at > CONFIG_TTL:
            c = {}
            try:
                for line in self._vbox()._run(
                        'showvminfo', vm, '--machinereadable').splitlines():
                    k, _, v = line.partition('=')
                    v = v.strip('"')
                    if k == 'cpus':
                        c['cpus'] = int(v)
                    elif k == 'memory':
                        c['memory_mb'] = int(v)
                    elif k == 'CfgFile':
                        c['folder'] = str(Path(v.replace('\\\\', '\\')).parent)
            except (OSError, RuntimeError, ValueError,
                    subprocess.SubprocessError):
                pass
            self.configs[vm] = (now, c)
        return c

    def _disk(self, vm: str, folder: Optional[str], now: float):
        at, gb = self.disks.get(vm, (0.0, None))
        if folder and (gb is None or now - at > DISK_TTL):
            gb = _folder_gb(Path(folder))
            self.disks[vm] = (now, gb)
        return gb

    def _cpu(self, leaves: Dict[int, str]):
        """leaves: each running VM's own process (its log's) -> the VM."""
        if self.win is None:
            self.win = _Win()
        s = self.win.system()
        parents = self.win.pids(VM_PROCESSES)
        procs = {}
        for pid in parents:
            t = self.win.cpu(pid)
            if t is not None:
                procs[pid] = t
        if s and self.sys:
            d_total = s[1] - self.sys[1]
            d_idle = s[0] - self.sys[0]
            if d_total > 0:
                load = 100.0 * (1 - d_idle / d_total)
                # (VM processes' time over all CPUs' time: % of the PC)
                used = {p: max(0, t - self.procs.get(p, t))
                        for p, t in procs.items()}
                vm = 100.0 * sum(used.values()) / d_total
                self.cpu_pct = _smooth(self.cpu_pct, load)
                self.vm_cpu_pct = _smooth(self.vm_cpu_pct, vm)
                owner = _owners(parents, leaves)
                each = {name: 0.0 for name in leaves.values()}
                for p, ticks in used.items():
                    if owner.get(p) in each:
                        each[owner[p]] += 100.0 * ticks / d_total
                self.each_cpu = {n: _smooth(self.each_cpu.get(n), v)
                                 for n, v in each.items()}
        self.sys, self.procs = s, procs

    def measure(self) -> Optional[dict]:
        """``{'cpu_pct', 'vm_cpu_pct', 'vms': [{name, cpus, memory_mb,
        disk_gb}]}``, or None (not Windows, no VirtualBox)."""
        if sys.platform != 'win32':
            return None
        with self.lock:
            now = time.time()
            if self.last is not None and now - self.at < EVERY:
                return self.last
            self.at = now
            vms, drive, leaves = [], None, {}
            try:
                running = self._vbox().running()
            except (OSError, RuntimeError, subprocess.SubprocessError):
                running = None
            for vm in running or []:
                c = self._config(vm, now)
                drive = drive or c.get('folder')
                pid = _log_pid(c.get('folder'))
                if pid:
                    leaves[pid] = vm
                vms.append({'name': vm, 'cpus': c.get('cpus'),
                            'memory_mb': c.get('memory_mb'),
                            'disk_gb': self._disk(vm, c.get('folder'), now)})
            try:
                self._cpu(leaves)
            except (OSError, AttributeError):
                pass
            for v in vms:
                if v['name'] in self.each_cpu:
                    v['cpu_pct'] = round(self.each_cpu[v['name']], 1)
            out = {'vms': vms, 'at': round(now)}
            try:
                # (the drive the VMs live on: a new one goes there too)
                u = shutil.disk_usage(Path(drive or Path.home()).anchor)
                out['disk_gb'] = round(u.total / 2 ** 30, 1)
                out['disk_free_gb'] = round(u.free / 2 ** 30, 1)
            except OSError:
                pass
            if self.cpu_pct is not None:
                out['cpu_pct'] = round(self.cpu_pct, 1)
                out['vm_cpu_pct'] = round(self.vm_cpu_pct, 1)
            if running is None:
                out['vms'] = None
            self.last = out
            return out


def _smooth(old: Optional[float], new: float) -> float:
    return new if old is None else old + SMOOTH * (new - old)


_meter: Optional[Meter] = None


def measure() -> Optional[dict]:
    global _meter
    if _meter is None:
        _meter = Meter()
    try:
        return _meter.measure()
    except Exception:       # (never takes host info down)
        return None


# ------------------------------------------------------------- the room
def _avg(xs) -> Optional[float]:
    xs = [x for x in xs if x]
    return sum(xs) / len(xs) if xs else None


def room(info: Optional[dict]) -> Optional[dict]:
    """How many more VMs like the running ones fit on a host, from its
    info (:func:`wizard_eyes.planner.watch.host_info` + ``load``).

    ``{'more', 'limit' (what runs out first: cpu / memory / disk), 'by':
    {cpu, memory, disk} (how many each allows), 'per_vm': {cpu_pct,
    memory_gb, disk_gb}, 'measured' (per_vm from running VMs, not the
    defaults), 'running', 'cpu_pct', 'vm_cpu_pct', 'memory_gb',
    'memory_free_gb', 'vm_memory_gb', 'disk_free_gb', 'vm_disk_gb',
    'cpus', 'vm_cpus'}``; None if the host reports no load."""
    info = info or {}
    load = info.get('load')
    if not load or load.get('vms') is None:
        return None
    vms = load['vms']
    n = len(vms)
    mem = _avg(v.get('memory_mb') for v in vms)
    disk = _avg(v.get('disk_gb') for v in vms)
    vm_cpu = load.get('vm_cpu_pct')
    per = dict(DEFAULT_VM)
    if mem:
        per['memory_gb'] = mem / 1024 + VM_OVERHEAD_GB
    if disk:
        per['disk_gb'] = disk
    if n and vm_cpu:
        per['cpu_pct'] = max(1.0, vm_cpu / n)
    by = {}
    disk_free = load.get('disk_free_gb', info.get('disk_free_gb'))
    cpu = load.get('cpu_pct')
    if cpu is not None:
        by['cpu'] = math.floor((CPU_CEILING - cpu) / per['cpu_pct'])
    if info.get('memory_free_gb') is not None:
        by['memory'] = math.floor((info['memory_free_gb'] - HOST_MEMORY_GB)
                                  / per['memory_gb'])
    if disk_free is not None:
        by['disk'] = math.floor((disk_free - DISK_KEEP_GB) / per['disk_gb'])
    by = {k: max(0, v) for k, v in by.items()}
    limit = min(by, key=lambda k: by[k]) if by else None
    return {
        'more': by[limit] if limit else None, 'limit': limit, 'by': by,
        'per_vm': {k: round(v, 1) for k, v in per.items()},
        'measured': {'cpu': bool(n and vm_cpu), 'memory': bool(mem),
                     'disk': bool(disk)},
        'running': n, 'cpu_pct': cpu, 'vm_cpu_pct': vm_cpu,
        'cpu_ceiling': CPU_CEILING,
        'memory_gb': info.get('memory_gb'),
        'memory_free_gb': info.get('memory_free_gb'),
        'vm_memory_gb': round(sum((v.get('memory_mb') or 0)
                                  for v in vms) / 1024, 1),
        'host_memory_gb': HOST_MEMORY_GB,
        'disk_free_gb': disk_free, 'disk_gb': load.get('disk_gb'),
        'disk_keep_gb': DISK_KEEP_GB,
        'vm_disk_gb': round(sum((v.get('disk_gb') or 0) for v in vms), 1),
        'cpus': info.get('cpus'),
        'vm_cpus': sum((v.get('cpus') or 0) for v in vms),
        # each running VM's share (its CPU: None until measured)
        'vms': [{'name': v.get('name'), 'cpus': v.get('cpus'),
                 'cpu_pct': v.get('cpu_pct'),
                 'memory_gb': round((v.get('memory_mb') or 0) / 1024, 1),
                 'disk_gb': v.get('disk_gb')} for v in vms],
    }
