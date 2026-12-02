"""The desktop the game client is on: its windows, its screen and the lock
keys, on Windows (pywin32) or on Linux (X11: python-xlib, mss).

The rest of the engine uses these instead of win32gui & co, so a bot runs the
same on a Windows VM and on a Linux one. Window handles are ints on both
(HWND / X window id). Rectangles are (x1, y1, x2, y2) in screen pixels, x2
and y2 one past the last pixel (as Windows' GetWindowRect). Images are BGRA
numpy arrays, alpha 255.

Keys: :mod:`wizard_eyes.desktop.keyboard` (the ``keyboard`` package's calls).
The mouse stays with pyautogui, which works on both.
"""
import sys

WINDOWS = sys.platform == 'win32'
LINUX = sys.platform.startswith('linux')

if WINDOWS:
    from ._win import (  # noqa: F401
        WindowError, top_level_windows, window_title, window_pid,
        process_exe, is_window, is_minimised, window_rect,
        foreground_window, focus_window, maximise_window, move_window,
        close_window, grab, grab_screen, lock_keys_on, scale_factor,
        set_dpi_aware, press_numpad,
    )
elif LINUX:
    from ._x11 import (  # noqa: F401
        WindowError, top_level_windows, window_title, window_pid,
        process_exe, is_window, is_minimised, window_rect,
        foreground_window, focus_window, maximise_window, move_window,
        close_window, grab, grab_screen, lock_keys_on, scale_factor,
        set_dpi_aware, press_numpad,
    )
else:
    raise ImportError(f'wizard_eyes.desktop: no desktop for {sys.platform}')
