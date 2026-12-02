"""The Windows desktop (pywin32). See :mod:`wizard_eyes.desktop`."""
import ctypes
import logging
import random
import time
from ctypes import wintypes
from os.path import basename
from typing import List, Tuple

import numpy
import pywintypes
import win32con
import win32gui
import win32process
import win32ui

logger = logging.getLogger('wizard_eyes.desktop')

WindowError = (win32gui.error, pywintypes.error)

PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
_user32 = ctypes.WinDLL('user32', use_last_error=True)


# ------------------------------------------------------------------ windows

def top_level_windows() -> List[int]:
    """Visible top-level windows (no parent)."""
    found = []

    def visit(handle, _):
        if win32gui.IsWindowVisible(handle) and not win32gui.GetParent(handle):
            found.append(handle)
        return True

    win32gui.EnumWindows(visit, None)
    return found


def window_title(handle: int) -> str:
    return win32gui.GetWindowText(handle)


def window_pid(handle: int) -> int:
    return win32process.GetWindowThreadProcessId(handle)[1]


def process_exe(pid: int) -> str:
    """The process's executable name, lower case ('runelite.exe'), or ''."""
    h = _kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not h:
        return ''
    try:
        size = wintypes.DWORD(1024)
        buf = ctypes.create_unicode_buffer(size.value)
        if _kernel32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(size)):
            return basename(buf.value).lower()
        return ''
    finally:
        _kernel32.CloseHandle(h)


def is_window(handle: int) -> bool:
    return bool(win32gui.IsWindow(handle))


def is_minimised(handle: int) -> bool:
    return bool(win32gui.IsIconic(handle))


def window_rect(handle: int) -> Tuple[int, int, int, int]:
    return win32gui.GetWindowRect(handle)


def foreground_window() -> int:
    return win32gui.GetForegroundWindow()


def _tap_alt():
    # Windows only lets a process take the foreground if it sent the last
    # input; a synthetic alt tap satisfies that without side effects.
    _user32.keybd_event(win32con.VK_MENU, 0, 0, 0)
    _user32.keybd_event(win32con.VK_MENU, 0, win32con.KEYEVENTF_KEYUP, 0)


def _focus_with_alt(handle: int):
    _tap_alt()
    win32gui.SetForegroundWindow(handle)


def _focus_with_attach(handle: int):
    """Fallback: borrow the current foreground thread's input focus."""
    fg = win32gui.GetForegroundWindow()
    fg_thread, _ = win32process.GetWindowThreadProcessId(fg)
    our_thread = _kernel32.GetCurrentThreadId()
    attached = False
    if fg_thread and fg_thread != our_thread:
        attached = bool(_user32.AttachThreadInput(our_thread, fg_thread, True))
    try:
        win32gui.BringWindowToTop(handle)
        win32gui.SetForegroundWindow(handle)
    finally:
        if attached:
            _user32.AttachThreadInput(our_thread, fg_thread, False)


def focus_window(handle: int, timeout: float = 2.0) -> bool:
    """Restore (if minimised) and bring a window to the foreground.

    :returns: True if the window ended up in the foreground.
    """
    if win32gui.IsIconic(handle):
        win32gui.ShowWindow(handle, win32con.SW_RESTORE)

    attempts = (_focus_with_alt, _focus_with_attach)
    for attempt in attempts:
        try:
            attempt(handle)
        except Exception as e:  # pywin32 raises on refused foreground
            logger.debug(f'{attempt.__name__} failed: {e}')
        end = time.time() + timeout / len(attempts)
        while time.time() < end:
            if win32gui.GetForegroundWindow() == handle:
                return True
            time.sleep(0.05)
    return win32gui.GetForegroundWindow() == handle


def maximise_window(handle: int, timeout: float = 3.0) -> bool:
    """Maximise a window; nothing is sent if it already is."""
    def maximised():
        return (win32gui.GetWindowPlacement(handle)[1]
                == win32con.SW_SHOWMAXIMIZED)
    if maximised():
        return True
    win32gui.ShowWindow(handle, win32con.SW_MAXIMIZE)
    end = time.time() + timeout
    while time.time() < end:
        time.sleep(0.2)
        if maximised():
            time.sleep(1.0)  # let the game redraw at its new size
            return True
    return False


def move_window(handle: int, x: int, y: int, width: int, height: int):
    win32gui.MoveWindow(handle, x, y, width, height, True)


def close_window(handle: int):
    """Ask a window to close (as its X button)."""
    win32gui.PostMessage(handle, win32con.WM_CLOSE, 0, 0)


# ------------------------------------------------------------------ screen

def _grab(hwin, x1, y1, x2, y2):
    """Grab an area of a window; coordinates relative to the window,
    inclusive."""
    width = x2 - x1 + 1
    height = y2 - y1 + 1

    # Captures can fail (e.g. while the secure desktop is up) and callers
    # retry, so every handle must be freed on failure too.
    hwindc = srcdc = memdc = bmp = None
    try:
        hwindc = win32gui.GetWindowDC(hwin)
        srcdc = win32ui.CreateDCFromHandle(hwindc)
        memdc = srcdc.CreateCompatibleDC()

        bmp = win32ui.CreateBitmap()
        bmp.CreateCompatibleBitmap(srcdc, width, height)
        memdc.SelectObject(bmp)
        memdc.BitBlt(
            (0, 0), (width, height), srcdc, (x1, y1), win32con.SRCCOPY)
        img = numpy.frombuffer(bmp.GetBitmapBits(True), dtype='uint8').copy()
        img.shape = (height, width, 4)
        # a window's own pixels come with alpha 0 (the desktop's have
        # 255); checks on BGRA colours expect them opaque
        img[..., 3] = 255
    finally:
        def free(func, *args):
            try:
                func(*args)
            except Exception:
                pass  # keep going: the rest must be freed too
        # the bitmap can only be deleted once its DC is gone
        if srcdc is not None:
            free(srcdc.DeleteDC)
        if memdc is not None:
            free(memdc.DeleteDC)
        if hwindc:
            free(win32gui.ReleaseDC, hwin, hwindc)
        if bmp is not None:
            free(lambda: win32gui.DeleteObject(bmp.GetHandle()))
    return img


def grab(handle: int, x1: int, y1: int, x2: int, y2: int) -> numpy.ndarray:
    """An area of a window's own contents (coordinates relative to the
    window, inclusive), so anything drawn over it isn't in the image. Black
    for windows drawn by the GPU."""
    return _grab(handle, x1, y1, x2, y2)


def grab_screen(x1: int, y1: int, x2: int, y2: int) -> numpy.ndarray:
    """An area of the screen (inclusive)."""
    return _grab(win32gui.GetDesktopWindow(), x1, y1, x2, y2)


# ------------------------------------------------------------------ misc

def lock_keys_on() -> bool:
    """Num lock or caps lock on (the bots' on/off switch)."""
    return bool(_user32.GetKeyState(win32con.VK_NUMLOCK)
                or _user32.GetKeyState(win32con.VK_CAPITAL))


def scale_factor() -> float:
    """The main display's scaling (1.0 = 100%)."""
    return ctypes.windll.shcore.GetScaleFactorForDevice(0) / 100


def set_dpi_aware():
    """Real pixels for this process on scaled displays (once per process)."""
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # per monitor
    except OSError:
        pass  # already set
    _user32.SetProcessDPIAware()


def press_numpad(digit: str):
    """Press a number pad digit (the bank PIN keys)."""
    vk = win32con.VK_NUMPAD0 + int(digit)
    _user32.keybd_event(vk, 0, 0, 0)
    time.sleep(random.uniform(0.05, 0.1))
    _user32.keybd_event(vk, 0, win32con.KEYEVENTF_KEYUP, 0)
