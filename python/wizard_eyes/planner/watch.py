"""What the planner watches (it only looks; nothing here acts on a VM or a
bot):

* VirtualBox on this PC: each farm VM's state, whether it's a template,
  its computer name and Windows user (the files setup keeps in
  ``%LOCALAPPDATA%\\wizard-eyes``)
* the remote hosts this PC drives over SSH (``hosts.json``, botfarm\\
  hosts.ps1): their VMs' states (Lima) and the host's memory / disk
* the bots: heard from or silent, which VM a role's heartbeat comes from
  (its placement) and so which VM holds its account (the account lock)
* Jagex's game status page: OFFLINE opens a blackout, ONLINE ends it
"""
import json
import logging
import os
import platform
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

from .. import game_status
from .code import label as code_label
from .store import HAND, LockConflict, PlannerStore

logger = logging.getLogger('wizard_eyes.planner.watch')

SILENT_AFTER = 120.0
"""A bot not heard from for this long is silent (the heartbeat is 30 s)."""
GONE_STATES = ('stopping', 'failed', 'banned')
"""A silent bot whose last state was one of these has let go of its
account."""
TEMPLATE_KEY = 'wizard-eyes/template'


def settings_dir() -> Path:
    return Path(os.environ.get('LOCALAPPDATA', '')) / 'wizard-eyes'


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text('utf-8-sig'))
    except (OSError, ValueError):
        return {}


class VirtualBox:
    """Read-only VBoxManage calls."""

    def __init__(self, exe: Optional[str] = None, timeout: float = 30):
        self.exe = exe or self.find()
        self.timeout = timeout

    @staticmethod
    def find() -> Optional[str]:
        for d in (os.environ.get('VBOX_MSI_INSTALL_PATH'),
                  r'C:\Program Files\Oracle\VirtualBox'):
            if d and (Path(d) / 'VBoxManage.exe').is_file():
                return str(Path(d) / 'VBoxManage.exe')
        return shutil.which('VBoxManage')

    def _run(self, *args: str) -> str:
        if not self.exe:
            raise FileNotFoundError('VBoxManage not found')
        r = subprocess.run(
            [self.exe, *args], capture_output=True, text=True,
            timeout=self.timeout,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        if r.returncode:
            raise RuntimeError(f'VBoxManage {args[0]}: {r.stderr.strip()}')
        return r.stdout

    @staticmethod
    def _names(text: str) -> List[str]:
        return [line.rsplit(' {', 1)[0].strip('"')
                for line in text.splitlines() if line.startswith('"')]

    def vms(self) -> List[str]:
        return self._names(self._run('list', 'vms'))

    def running(self) -> List[str]:
        return self._names(self._run('list', 'runningvms'))

    def extradata(self, vm: str, key: str) -> Optional[str]:
        out = self._run('getextradata', vm, key).strip()
        return out.split('Value: ', 1)[1] if out.startswith('Value: ') \
            else None

    def version(self) -> str:
        return self._run('--version').strip()


class RemoteHosts:
    """The remote hosts this PC drives over SSH (user, 2026-12-11; the
    register ``hosts.json`` is botfarm\\hosts.ps1's, the PowerShell side
    is lib\\BotFarm.psm1 "remote hosts"). One SSH call per host and look:
    its Lima VMs and its room. ``run`` is for tests."""

    MARK = 'WIZARD-EYES-HOST'

    def __init__(self, settings: Path, timeout: float = 25,
                 run: Callable = subprocess.run):
        self.settings = settings
        self.timeout = timeout
        self.run = run

    def hosts(self) -> dict:
        h = _read_json(self.settings / 'hosts.json')
        return h if isinstance(h, dict) else {}

    def command(self, h: dict) -> List[str]:
        key = str(h.get('key') or '')
        if key and not os.path.isabs(key):
            key = str(Path.home() / '.ssh' / key)
        lima = h.get('limactl') or '~/wizard-eyes-host/lima/bin/limactl'
        # (read by the host's own shell, zsh on a Mac: plain words only)
        remote = (f'{lima} list --json; echo {self.MARK}; '
                  'sysctl -n hw.memsize hw.ncpu; memory_pressure | tail -1; '
                  'df -k /System/Volumes/Data | tail -1; sw_vers -productVersion')
        return ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
                '-i', key, str(h['ssh']), remote]

    @classmethod
    def parse(cls, out: str) -> tuple:
        """(the host's info, {vm: Lima status}) from the command's output."""
        vms_part, _, rest = out.partition(cls.MARK)
        vms = {}
        for line in vms_part.splitlines():
            line = line.strip()
            if line.startswith('{'):
                try:
                    o = json.loads(line)
                except ValueError:
                    continue
                vms[str(o.get('name'))] = str(o.get('status') or '')
        info = {'hypervisor': 'lima'}
        lines = [x.strip() for x in rest.splitlines() if x.strip()]
        nums = [x for x in lines if x.isdigit()]
        if len(nums) >= 2:
            info['memory_gb'] = round(int(nums[0]) / 2 ** 30, 1)
            info['cpus'] = int(nums[1])
        for x in lines:
            if 'free percentage' in x and info.get('memory_gb'):
                pct = x.rsplit(':', 1)[-1].strip().rstrip('%')
                if pct.isdigit():
                    info['memory_free_gb'] = round(
                        info['memory_gb'] * int(pct) / 100, 1)
            elif x.startswith('/dev/'):
                f = x.split()
                if len(f) > 3 and f[3].isdigit():
                    info['disk_free_gb'] = round(int(f[3]) / 2 ** 20, 1)
            elif x[:1].isdigit() and '.' in x and not x.isdigit():
                info['os'] = f'macOS {x}'
        return info, vms

    def look(self, h: dict) -> tuple:
        r = self.run(self.command(h), capture_output=True, text=True,
                     errors='replace', stdin=subprocess.DEVNULL,
                     timeout=self.timeout,
                     creationflags=getattr(subprocess, 'CREATE_NO_WINDOW',
                                           0))
        if self.MARK not in (r.stdout or ''):
            raise RuntimeError((r.stderr or r.stdout or '').strip()[:300]
                               or f'ssh exit {r.returncode}')
        return self.parse(r.stdout)


def host_info(virtualbox: Optional[str] = None) -> dict:
    """This PC: OS, CPUs, memory and disk free, VirtualBox version."""
    info = {'os': platform.platform(), 'cpus': os.cpu_count()}
    try:
        import ctypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [('length', ctypes.c_ulong),
                        ('load', ctypes.c_ulong),
                        ('total', ctypes.c_ulonglong),
                        ('free', ctypes.c_ulonglong),
                        ('page_total', ctypes.c_ulonglong),
                        ('page_free', ctypes.c_ulonglong),
                        ('virtual_total', ctypes.c_ulonglong),
                        ('virtual_free', ctypes.c_ulonglong),
                        ('virtual_extended', ctypes.c_ulonglong)]
        m = MemoryStatus()
        m.length = ctypes.sizeof(m)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            info['memory_gb'] = round(m.total / 2 ** 30, 1)
            info['memory_free_gb'] = round(m.free / 2 ** 30, 1)
    except (AttributeError, OSError):
        pass
    try:
        usage = shutil.disk_usage(Path.home().anchor or '/')
        info['disk_free_gb'] = round(usage.free / 2 ** 30, 1)
    except OSError:
        pass
    if virtualbox:
        info['virtualbox'] = virtualbox
        from .capacity import measure
        load = measure()        # (its CPU load, its running VMs' sizes)
        if load:
            info['load'] = load
    return info


class Watcher:
    """One thread: VMs every ``interval`` s, bots every ``interval`` s,
    the game status page every ``status_interval`` s."""

    def __init__(self, store: PlannerStore, vbox: Optional[VirtualBox] = None,
                 interval: float = 30.0, status_interval: float = 120.0,
                 fetch_status: Optional[Callable[[], Optional[str]]] =
                 game_status.fetch,
                 settings: Optional[Path] = None,
                 host: Optional[str] = None,
                 remote: Optional[RemoteHosts] = None):
        self.store = store
        self.vbox = vbox
        self.interval = interval
        self.status_interval = status_interval
        self.fetch_status = fetch_status
        self.settings = Path(settings) if settings else settings_dir()
        self.host = host or socket.gethostname().lower()
        self.templates: Dict[str, bool] = {}
        self.silent: Dict[str, bool] = {}
        self.away: Dict[str, str] = {}
        """roles heard from outside their bot's home VM (alarmed once)"""
        self.stopped = threading.Event()
        self.thread: Optional[threading.Thread] = None
        self.last_status = 0.0
        self.errors: Dict[str, str] = {}
        self.vbox_version: Optional[str] = None
        self.remote = remote or RemoteHosts(self.settings)

    # ------------------------------------------------------- the host
    def poll_host(self):
        mine = next((h for h in self.store.hosts()
                     if h['name'] == self.host), None)
        if mine and mine['kind'] == 'agent' and \
                self.store.clock() - (mine['seen'] or 0) < 60:
            return      # (its agent reports it, every few seconds)
        if self.vbox and self.vbox.exe and not self.vbox_version:
            try:
                self.vbox_version = self.vbox.version()
            except (OSError, RuntimeError, subprocess.SubprocessError):
                pass
        self.store.save_host(self.host, 'local',
                             host_info(self.vbox_version))

    # --------------------------------------------------------- the VMs
    def farm_vms(self) -> set:
        return ({r['vm'] for r in self.store.roles() if r['vm']}
                | {h['vm'] for h in self.store.homes()})

    def poll_vms(self, refresh_templates: bool = False):
        if not self.vbox or not self.vbox.exe:
            return
        names = _read_json(self.settings / 'machine-names.json')
        users = _read_json(self.settings / 'vm-users.json')
        known = self.farm_vms() | {v['name'] for v in self.store.vms()}
        all_vms = self.vbox.vms()
        running = set(self.vbox.running())
        for vm in all_vms:
            if vm not in known and not vm.startswith('wizard-eyes-'):
                continue
            if refresh_templates or vm not in self.templates:
                try:
                    self.templates[vm] = bool(
                        self.vbox.extradata(vm, TEMPLATE_KEY))
                except (OSError, RuntimeError, subprocess.SubprocessError):
                    self.templates.setdefault(vm, False)
            user = users.get(vm)
            state = 'running' if vm in running else 'off'
            old = self.store.save_vm(
                vm, host=self.host, state=state,
                computer_name=names.get(vm),
                windows_user=(user.get('user') if isinstance(user, dict)
                              else user) or 'bot',
                template=self.templates[vm])
            if old is not None:
                self.store.event('vm', vm, f'{old} -> {state}')
        for v in self.store.vms():
            if v['host'] and v['host'] != self.host:
                continue        # (another host's: poll_remote)
            if v['name'] not in all_vms and v['state'] != 'missing':
                self.store.save_vm(v['name'], state='missing')
                self.store.event('vm', v['name'], 'not in VirtualBox')

    def poll_remote(self):
        """The remote hosts this PC drives: each saved as a host of kind
        'ssh' (``driver``: this PC, whose agent runs their VMs' jobs), and
        the VMs the register gives it. An unreachable host's VMs are
        'unknown', never 'missing'."""
        names = _read_json(self.settings / 'machine-names.json')
        users = _read_json(self.settings / 'vm-users.json')
        for name, h in self.remote.hosts().items():
            mine = list((h.get('vms') or {}))
            try:
                info, lima = self.remote.look(h)
                info.pop('error', None)
            except Exception as e:      # (unreachable: say so, keep going)
                info, lima = {'error': str(e)[:300]}, None
            info['driver'] = self.host
            info['ssh'] = h.get('ssh')
            self.store.save_host(name, 'ssh', info)
            for vm in mine:
                st = 'unknown' if lima is None else \
                    'running' if lima.get(vm) == 'Running' else \
                    'off' if vm in lima else 'missing'
                user = users.get(vm)
                old = self.store.save_vm(
                    vm, host=name, state=st,
                    computer_name=names.get(vm),
                    windows_user=(user.get('user') if isinstance(user, dict)
                                  else user) or None,
                    template=False)
                if old is not None:
                    self.store.event('vm', vm, f'{old} -> {st}')
            # (taken off the register: deleted there, by script or the page)
            if lima is not None:
                for v in self.store.vms():
                    if v['host'] == name and v['name'] not in mine and \
                            v['name'] not in lima and v['state'] != 'missing':
                        old = self.store.save_vm(v['name'], host=name,
                                                 state='missing')
                        if old is not None:
                            self.store.event('vm', v['name'],
                                             f'{old} -> missing')

    # -------------------------------------------------------- the bots
    def vm_of(self, computer_name: Optional[str]) -> Optional[str]:
        """The VirtualBox VM a computer name belongs to."""
        if not computer_name:
            return None
        cn = computer_name.lower()
        for v in self.store.vms():
            if (v['computer_name'] or '').lower() == cn:
                return v['name']
        for vm, name in _read_json(
                self.settings / 'machine-names.json').items():
            if str(name).lower() == cn:
                return vm
        return None

    def poll_bots(self):
        now = self.store.clock()
        bots = self.store.bots()
        vm_states = {v['name']: v['state'] for v in self.store.vms()}
        for role in self.store.roles():
            name = role['name']
            entry = bots.get(name)
            if not entry:
                continue
            seen = max(float(entry.get('alive') or 0),
                       float(entry.get('updated') or 0))
            silent = now - seen > SILENT_AFTER
            if self.silent.get(name) is not None and \
                    self.silent[name] != silent:
                self.store.event('bot', name, 'silent' if silent
                                 else 'heard from again')
            self.silent[name] = silent
            vm = self.vm_of((entry.get('heartbeat') or {}).get('vm'))
            if vm and not silent:
                self.store.place(name, vm, observed=True)
                # a VM nobody deployed through this planner: what its bot
                # runs is what it has (else its next start would deploy
                # the same code again)
                code = (entry.get('heartbeat') or {}).get('code')
                v = self.store.vm(vm) or {}
                if isinstance(code, dict) and code and all(
                        isinstance(c, dict) and c.get('commit')
                        for c in code.values()) and \
                        not (v.get('info') or {}).get('code'):
                    self.store.set_vm_code(vm, code)
                    self.store.event('code', vm, 'seen running: '
                                     + code_label(code))
                home = role['vm']
                if home and vm != home and self.away.get(name) != vm:
                    # (one bot per VM: never expected)
                    self.store.event('alarm', name,
                                     f'heard from {vm}, but its bot lives '
                                     f'in {home}')
                self.away[name] = vm if home and vm != home else ''
            account = role['account']
            # (a diagnostic bot plays no account: no lock, and it may run
            # beside a person who holds it)
            if not account or (role.get('definition') or {}).get(
                    'diagnostic'):
                continue
            state = (entry.get('state') or {}).get('state')
            if not silent and vm:
                try:
                    self.store.lock_account(account, vm, name, observed=True)
                except LockConflict as e:
                    # never expected: the same account in two places
                    self.store.event('alarm', account, str(e))
                    logger.error(str(e))
            elif silent:
                lock = next((lk for lk in self.store.locks()
                             if lk['account'] == account), None)
                # (a person playing by hand holds it until Done: a bot that
                # stopped earlier there must not let it go)
                if lock and lock['role'] != HAND and (
                        state in GONE_STATES
                        or vm_states.get(lock['vm']) == 'off'):
                    self.store.release_account(
                        account, f'{name} {state or "silent"}, '
                                 f"VM {vm_states.get(lock['vm'])}")

    # ----------------------------------------------- game status page
    def poll_game_status(self):
        if not self.fetch_status:
            return
        status = self.fetch_status()
        open_ = self.store.open_blackouts('status_page')
        if status == game_status.OFFLINE and not open_:
            self.store.add_blackout(self.store.clock(), None,
                                    'game status page: offline',
                                    source='status_page')
        elif status == game_status.ONLINE:
            for b in open_:
                self.store.end_blackout(b['id'])

    # --------------------------------------------------------- thread
    def _safe(self, what: str, fn, *args):
        try:
            fn(*args)
            if self.errors.pop(what, None):
                logger.info(f'{what}: working again')
        except Exception as e:      # never stop watching over one poll
            if what not in self.errors:
                logger.warning(f'{what} failed: {e!r}')
            self.errors[what] = repr(e)

    def tick(self, now: Optional[float] = None, refresh: bool = False):
        now = time.time() if now is None else now
        self._safe('host', self.poll_host)
        self._safe('vms', self.poll_vms, refresh)
        self._safe('remote hosts', self.poll_remote)
        self._safe('bots', self.poll_bots)
        if now - self.last_status >= self.status_interval:
            self.last_status = now
            self._safe('game status', self.poll_game_status)

    def run(self):
        n = 0
        while not self.stopped.is_set():
            self.tick(refresh=n % 20 == 0)
            n += 1
            self.stopped.wait(self.interval)

    def start(self) -> 'Watcher':
        self.thread = threading.Thread(target=self.run, daemon=True,
                                       name='planner-watch')
        self.thread.start()
        return self

    def stop(self):
        self.stopped.set()
