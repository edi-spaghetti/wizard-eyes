"""The Linux desktop: X11 (the Linux bot VMs run Xfce on X11, not Wayland).
See :mod:`wizard_eyes.desktop`.

Windows are the window manager's client windows (EWMH _NET_CLIENT_LIST);
their rectangle is the client area (the game window without the window
manager's frame). Grabs read the screen (mss, MIT-SHM): X keeps no copy of
a covered window, so as with the Windows desktop fallback, anything over
the window is seen; the bots keep the client on top and maximised.

Each thread gets its own X connection (Xlib's aren't thread safe).
"""
import logging
import os
import threading
import time
from typing import List, Optional, Tuple

import numpy
from Xlib import X, XK, display as xdisplay, error as xerror, protocol
from Xlib.ext import xtest

logger = logging.getLogger('wizard_eyes.desktop')

WindowError = (xerror.XError, xerror.BadWindow, xerror.BadDrawable)

_local = threading.local()


def _display() -> 'xdisplay.Display':
    d = getattr(_local, 'display', None)
    if d is None:
        d = _local.display = xdisplay.Display()
    return d


def _root():
    return _display().screen().root


def _atom(name: str) -> int:
    return _display().intern_atom(name)


def _window(handle: int):
    return _display().create_resource_object('window', handle)


def _prop(win, name: str, kind=X.AnyPropertyType):
    p = win.get_full_property(_atom(name), kind)
    return None if p is None else p.value


def _message(handle: int, name: str, data: List[int]):
    """An EWMH client message to the window manager about a window."""
    data = (list(data) + [0] * 5)[:5]
    event = protocol.event.ClientMessage(
        window=_window(handle), client_type=_atom(name), data=(32, data))
    _root().send_event(
        event, event_mask=X.SubstructureRedirectMask | X.SubstructureNotifyMask)
    _display().flush()


# ------------------------------------------------------------------ windows

def top_level_windows() -> List[int]:
    """The window manager's client windows, oldest first."""
    v = _prop(_root(), '_NET_CLIENT_LIST')
    return [int(h) for h in v] if v is not None else []


def window_title(handle: int) -> str:
    win = _window(handle)
    v = _prop(win, '_NET_WM_NAME', _atom('UTF8_STRING'))
    if v:
        return v.decode('utf-8', 'replace') if isinstance(v, bytes) else str(v)
    name = win.get_wm_name()
    if isinstance(name, bytes):
        name = name.decode('latin-1')
    return name or ''


def _proc_name(pid: int) -> str:
    try:
        with open(f'/proc/{pid}/cmdline', 'rb') as f:
            args = f.read().split(b'\0')
    except OSError:
        return ''
    return os.path.basename(args[0].decode('utf-8', 'replace')).lower()


def _runelite_pid() -> Optional[int]:
    """The (one) RuneLite process seen from here, by its command line."""
    found = []
    for name in os.listdir('/proc'):
        if not name.isdigit():
            continue
        try:
            with open(f'/proc/{name}/cmdline', 'rb') as f:
                cmd = f.read().lower()
        except OSError:
            continue
        if b'java' in cmd and b'runelite' in cmd:
            found.append(int(name))
    return min(found) if len(found) == 1 else None


def window_pid(handle: int) -> int:
    """The process owning a window (_NET_WM_PID). A client started in a
    sandbox (Bolt is a flatpak) gives its pid in the sandbox's namespace: a
    RuneLite window then gets the RuneLite process seen from here."""
    v = _prop(_window(handle), '_NET_WM_PID')
    pid = int(v[0]) if v is not None and len(v) else 0
    if pid and 'runelite' in window_class(handle).lower():
        try:
            with open(f'/proc/{pid}/cmdline', 'rb') as f:
                if b'runelite' in f.read().lower():
                    return pid
        except OSError:
            pass
        return _runelite_pid() or pid
    return pid


def window_class(handle: int) -> str:
    """The window's WM_CLASS ('instance class'), e.g. Java's main class."""
    try:
        c = _window(handle).get_wm_class()
    except WindowError:
        return ''
    return ' '.join(c) if c else ''


def process_exe(pid: int) -> str:
    """The process's name, lower case. A Java client is named after what
    it runs: 'runelite.exe' for RuneLite (as on Windows), else the
    program's own name ('java', 'bolt', ...)."""
    if not pid:
        return ''
    try:
        with open(f'/proc/{pid}/cmdline', 'rb') as f:
            cmd = f.read().lower()
    except OSError:
        return ''
    if b'runelite' in cmd and (b'java' in cmd or b'.jar' in cmd):
        return 'runelite.exe'
    return _proc_name(pid)


def is_window(handle: int) -> bool:
    try:
        _window(handle).get_geometry()
        return True
    except WindowError:
        return False


def _state(handle: int) -> List[int]:
    v = _prop(_window(handle), '_NET_WM_STATE')
    return [int(a) for a in v] if v is not None else []


def is_minimised(handle: int) -> bool:
    return _atom('_NET_WM_STATE_HIDDEN') in _state(handle)


def window_rect(handle: int) -> Tuple[int, int, int, int]:
    win = _window(handle)
    g = win.get_geometry()
    pos = win.translate_coords(_root(), 0, 0)
    # (translate_coords gives the root's origin in the window: negate)
    x, y = -pos.x, -pos.y
    return x, y, x + g.width, y + g.height


def foreground_window() -> int:
    v = _prop(_root(), '_NET_ACTIVE_WINDOW')
    return int(v[0]) if v is not None and len(v) else 0


def focus_window(handle: int, timeout: float = 2.0) -> bool:
    """Restore (if minimised) and activate a window (source 2: a pager,
    which window managers don't refuse).

    :returns: True if the window ended up active.
    """
    end = time.time() + timeout
    while True:
        _message(handle, '_NET_ACTIVE_WINDOW', [2, X.CurrentTime, 0])
        stop = min(end, time.time() + 0.5)
        while time.time() < stop:
            if foreground_window() == handle:
                return True
            time.sleep(0.05)
        if time.time() >= end:
            return foreground_window() == handle


def _maximised(handle: int) -> bool:
    s = _state(handle)
    return (_atom('_NET_WM_STATE_MAXIMIZED_VERT') in s
            and _atom('_NET_WM_STATE_MAXIMIZED_HORZ') in s)


def maximise_window(handle: int, timeout: float = 3.0) -> bool:
    """Maximise a window; nothing is sent if it already is."""
    if _maximised(handle):
        return True
    _message(handle, '_NET_WM_STATE', [
        1, _atom('_NET_WM_STATE_MAXIMIZED_VERT'),
        _atom('_NET_WM_STATE_MAXIMIZED_HORZ'), 1])
    end = time.time() + timeout
    while time.time() < end:
        time.sleep(0.2)
        if _maximised(handle):
            time.sleep(1.0)  # let the game redraw at its new size
            return True
    return False


def move_window(handle: int, x: int, y: int, width: int, height: int):
    # gravity static + x, y, width, height given
    flags = 10 | (0xF << 8)
    _message(handle, '_NET_MOVERESIZE_WINDOW', [flags, x, y, width, height])


def close_window(handle: int):
    """Ask a window to close (as its X button)."""
    _message(handle, '_NET_CLOSE_WINDOW', [X.CurrentTime, 2])


# ------------------------------------------------------------------ screen

def _mss():
    m = getattr(_local, 'mss', None)
    if m is None:
        import mss
        m = _local.mss = mss.mss()
    return m


def grab_screen(x1: int, y1: int, x2: int, y2: int) -> numpy.ndarray:
    """An area of the screen (inclusive). What lies off the screen is black
    (X refuses to read past its edge; Windows' BitBlt gives black there)."""
    width, height = x2 - x1 + 1, y2 - y1 + 1
    screen = _mss().monitors[0]
    sx1, sy1 = max(x1, screen['left']), max(y1, screen['top'])
    sx2 = min(x2, screen['left'] + screen['width'] - 1)
    sy2 = min(y2, screen['top'] + screen['height'] - 1)
    if (sx1, sy1, sx2, sy2) == (x1, y1, x2, y2):
        img = numpy.array(_mss().grab({'left': x1, 'top': y1,
                                       'width': width, 'height': height}),
                          dtype=numpy.uint8)   # BGRA
    else:
        img = numpy.zeros((max(height, 0), max(width, 0), 4), numpy.uint8)
        if sx2 >= sx1 and sy2 >= sy1:
            part = _mss().grab({'left': sx1, 'top': sy1,
                                'width': sx2 - sx1 + 1,
                                'height': sy2 - sy1 + 1})
            img[sy1 - y1:sy2 - y1 + 1, sx1 - x1:sx2 - x1 + 1] = \
                numpy.array(part, dtype=numpy.uint8)
    img[..., 3] = 255
    return img


def grab(handle: int, x1: int, y1: int, x2: int, y2: int) -> numpy.ndarray:
    """An area of a window (coordinates relative to the window, inclusive),
    read off the screen: see the module's note."""
    wx, wy, _, _ = window_rect(handle)
    return grab_screen(wx + x1, wy + y1, wx + x2, wy + y2)


# ------------------------------------------------------------------ misc

CAPS_LOCK_LED = 1
NUM_LOCK_LED = 2


def lock_keys_on() -> bool:
    """Num lock or caps lock on (the bots' on/off switch)."""
    mask = _display().get_keyboard_control().led_mask
    return bool(mask & (CAPS_LOCK_LED | NUM_LOCK_LED))


def scale_factor() -> float:
    """No desktop scaling in the VMs: Xfce at 96 dpi."""
    return 1.0


def set_dpi_aware():
    """X has no per-process scaling: nothing to do."""


def press_numpad(digit: str):
    """Press a number pad digit (the bank PIN keys)."""
    import random
    d = _display()
    code = d.keysym_to_keycode(XK.string_to_keysym(f'KP_{int(digit)}'))
    xtest.fake_input(d, X.KeyPress, code)
    d.sync()
    time.sleep(random.uniform(0.05, 0.1))
    xtest.fake_input(d, X.KeyRelease, code)
    d.sync()
