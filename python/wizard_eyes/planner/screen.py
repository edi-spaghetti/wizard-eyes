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
