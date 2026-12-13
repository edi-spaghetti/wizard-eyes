"""A VM's screen, live, for the planner's page and app (the Herbitrage app's
live view, user 2026-12-03: "include that in the Planner app").

``VBoxManage controlvm VM screenshotpng`` reads the VM's screen without
touching it (no input: the bot carries on), window or not. The picture is made
smaller and sent as a JPEG (Pillow); viewers asking within ``FRESH_SECONDS``
of each other share one picture, and one VBoxManage per VM runs at a time.
VMs on this PC only (remote hosts: later, through their agent).
"""
import io
import os
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

VBOXMANAGE = r'C:\Program Files\Oracle\VirtualBox\VBoxManage.exe'
# (short: the page asks up to MAX_FPS a second, user 2026-12-04; a grab + JPEG
# takes ~0.18 s on motherbear, so one VM's screen can't come faster than ~5/s)
FRESH_SECONDS = 0.15
MAX_FPS = 5
WIDTH = 960
QUALITY = 65
FULL_WIDTH = 4096       # (not made smaller)
FULL_QUALITY = 85
TIMEOUT = 10
CREATE_NO_WINDOW = 0x08000000


class NoPicture(Exception):
    """The VM is off, or VirtualBox gave no picture."""


def vbox_png(vm: str) -> bytes:
    fd, name = tempfile.mkstemp(prefix='planner-screen-', suffix='.png')
    os.close(fd)
    path = Path(name)
    try:
        done = subprocess.run(
            [VBOXMANAGE, 'controlvm', vm, 'screenshotpng', str(path)],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE, timeout=TIMEOUT,
            creationflags=CREATE_NO_WINDOW if os.name == 'nt' else 0)
        if done.returncode != 0:
            why = done.stderr.decode('utf-8', 'replace')
            raise NoPicture('the VM is off' if 'not currently running' in why
                            else 'no picture from VirtualBox')
        return path.read_bytes()
    except (OSError, subprocess.SubprocessError) as e:
        raise NoPicture(f'no picture ({type(e).__name__})')
    finally:
        path.unlink(missing_ok=True)


def to_jpeg(png: bytes, width: int = WIDTH, quality: int = QUALITY) -> bytes:
    from PIL import Image
    try:
        img = Image.open(io.BytesIO(png)).convert('RGB')
    except Exception:
        raise NoPicture('unreadable picture')
    if img.width > width:
        img = img.resize((width, round(img.height * width / img.width)),
                         Image.LANCZOS)
    out = io.BytesIO()
    img.save(out, 'JPEG', quality=quality)
    return out.getvalue()


class Screens:

    def __init__(self, grab: Callable[[str], bytes] = vbox_png,
                 clock: Callable[[], float] = time.monotonic):
        self.grab = grab
        self.clock = clock
        self.locks: Dict[str, threading.Lock] = {}
        self.guard = threading.Lock()
        self.last: Dict[str, Tuple[float, bytes]] = {}

    def picture(self, vm: str, width: Optional[int] = None,
                full: bool = False) -> bytes:
        """``full``: the VM's own size, sharper (zoomed in on the page: a
        debug overlay's thin boxes and small text stay readable)."""
        with self.guard:
            lock = self.locks.setdefault(vm, threading.Lock())
        key = f'{vm}#full' if full else vm
        with lock:
            got = self.last.get(key)
            if got and self.clock() - got[0] < FRESH_SECONDS:
                return got[1]
            jpeg = (to_jpeg(self.grab(vm), FULL_WIDTH, FULL_QUALITY) if full
                    else to_jpeg(self.grab(vm), width or WIDTH))
            self.last[key] = (self.clock(), jpeg)
            return jpeg


# --------------------------------------------------------------------------
# VMs on remote hosts (user, 2026-12-12: the Mac's VMs on the page too)
# --------------------------------------------------------------------------

GRABBER = Path(__file__).resolve().parents[3] / 'botfarm' / 'vm' / 'linux' / \
    'screen-grab.py'
"""Runs in the VM with the engine's venv (Xvfb :0 read with mss): a JPEG for
each line asked (see the file)."""
VM_PYTHON = '$HOME/wizard-eyes/wizard-eyes/venv/bin/python'
IDLE_CLOSE = 60     # s without a picture asked: its SSH session closed


class RemoteScreens:
    """A remote host's Lima VMs' screens, read in the VM (no input: the bot
    carries on), over one SSH session per VM kept open while the page asks
    (closed after ``IDLE_CLOSE`` s). ``host_of(vm)``: the host's register
    entry ({ssh, key, limactl}, hosts.json) or None. ``popen`` for tests."""

    def __init__(self, host_of: Callable[[str], Optional[dict]],
                 clock: Callable[[], float] = time.monotonic,
                 popen: Callable = subprocess.Popen):
        self.host_of = host_of
        self.clock = clock
        self.popen = popen
        self.guard = threading.Lock()
        self.locks: Dict[str, threading.Lock] = {}
        self.procs: Dict[str, subprocess.Popen] = {}
        self.used: Dict[str, float] = {}
        self.last: Dict[str, Tuple[float, bytes]] = {}
        self._reaper = None

    def command(self, vm: str, h: dict) -> list:
        import base64
        import re
        if not re.match(r'^[\w.-]+$', vm):
            raise NoPicture(f'bad VM name {vm!r}')
        key = str(h.get('key') or '')
        if key and not os.path.isabs(key):
            key = str(Path.home() / '.ssh' / key)
        lima = h.get('limactl') or '~/wizard-eyes-host/lima/bin/limactl'
        # (through the host's zsh, then limactl's re-joined shell: only plain
        # words and base64 on the way; $HOME is the VM's)
        code = base64.b64encode(GRABBER.read_bytes()).decode()
        remote = (f"{lima} shell {vm} bash -c 'exec {VM_PYTHON} -u -c "
                  f"\"$(echo {code} | base64 -d)\"'")
        return ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
                '-o', 'ServerAliveInterval=15', '-i', key, str(h['ssh']),
                remote]

    def _proc(self, vm: str) -> subprocess.Popen:
        p = self.procs.get(vm)
        if p and p.poll() is None:
            return p
        h = self.host_of(vm)
        if not h:
            raise NoPicture(f'{vm}: its host is not in the register')
        p = self.popen(self.command(vm, h), stdin=subprocess.PIPE,
                       stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                       creationflags=CREATE_NO_WINDOW if os.name == 'nt' else 0)
        self.procs[vm] = p
        self._start_reaper()
        return p

    def _ask(self, p: subprocess.Popen, width: int, quality: int) -> bytes:
        """One picture, or NoPicture (the session killed after ``TIMEOUT`` s
        without an answer: the next ask starts a new one)."""
        timer = threading.Timer(TIMEOUT, p.kill)
        timer.start()
        try:
            p.stdin.write(f'{width} {quality}\n'.encode())
            p.stdin.flush()
            head = p.stdout.readline()
            if not head:
                raise NoPicture('the VM gave no picture (is it running?)')
            n = int(head)
            data = p.stdout.read(n) if n else b''
        except (OSError, ValueError):
            raise NoPicture('no picture from the VM')
        finally:
            timer.cancel()
        if n == 0 or len(data) != n:
            raise NoPicture('no picture from the VM')
        return data

    def picture(self, vm: str, width: Optional[int] = None,
                full: bool = False) -> bytes:
        with self.guard:
            lock = self.locks.setdefault(vm, threading.Lock())
        key = f'{vm}#full' if full else vm
        with lock:
            self.used[vm] = self.clock()
            got = self.last.get(key)
            if got and self.clock() - got[0] < FRESH_SECONDS:
                return got[1]
            p = self._proc(vm)
            try:
                jpeg = self._ask(p, 0 if full else (width or WIDTH),
                                 FULL_QUALITY if full else QUALITY)
            except NoPicture:
                self._close(vm)
                raise
            self.last[key] = (self.clock(), jpeg)
            return jpeg

    def _close(self, vm: str):
        p = self.procs.pop(vm, None)
        if p and p.poll() is None:
            try:
                p.stdin.close()
            except OSError:
                pass
            try:
                p.wait(3)
            except subprocess.TimeoutExpired:
                p.kill()

    def _start_reaper(self):
        if self._reaper and self._reaper.is_alive():
            return

        def reap():
            while self.procs:
                time.sleep(5)
                for vm in list(self.procs):
                    lock = self.locks.get(vm)
                    if lock and lock.acquire(blocking=False):
                        try:
                            if self.clock() - self.used.get(vm, 0) > IDLE_CLOSE:
                                self._close(vm)
                        finally:
                            lock.release()
        self._reaper = threading.Thread(target=reap, daemon=True,
                                        name='remote-screens')
        self._reaper.start()

    def close(self):
        for vm in list(self.procs):
            self._close(vm)
