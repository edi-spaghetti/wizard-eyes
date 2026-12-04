"""Debug mode: what the bot sees and thinks (``--show <sections>``) drawn
straight over the game client, in a transparent overlay.

Draw calls (bounding boxes, states, the mouse...: :attr:`Client.draw_img`)
draw on a transparent canvas the size of the client's image; each frame the
canvas goes to the overlay, a click-through, always-on-top window over the
client that shows only what was drawn. The bot never sees it: it grabs the
client's own window (:func:`wizard_eyes.desktop.grab`), not the screen, so
the overlay changes nothing it reads or does. Watch it in the VM's window
(Play by hand) or the planner's Screen.

Windows: a layered, click-through, topmost window (per-pixel alpha). Linux
(X11, user 2026-12-04): an override-redirect window shaped (XShape) to the
drawn pixels, with an empty input shape so clicks go through; it works with
or without a compositor. Linux bots read their window by itself too
(Composite, :mod:`wizard_eyes.desktop._x11`), so they don't see it either.

Like :mod:`wizard_eyes.log_overlay` the overlay is its own process, fed
through a pipe from a thread: drawing never waits on it, frames it can't keep
up with are dropped, and it goes when the bot does.

    overlay = DebugOverlay(client_window_handle)
    overlay.show(canvas)        # BGRA, alpha 0 where nothing was drawn
"""
import os
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Optional, Tuple

import numpy

CREATE_NO_WINDOW = 0x08000000
HEADER = struct.Struct('<qiiiiI')
"""Per frame: client window handle, crop x, y, canvas width, height, PNG
length (0: nothing drawn), then the PNG of the crop."""
FOLLOW_MS = 250
"""How often the overlay follows the client window (moved, minimised)."""


def finish(canvas: numpy.ndarray) -> numpy.ndarray:
    """A canvas ready to show: opaque wherever anything was drawn, clear
    elsewhere (draw calls give 3-value colours, which leave alpha 0 on a
    BGRA image). Black can't be drawn: it is the clear colour."""
    drawn = canvas.any(axis=2)
    canvas[..., 3] = numpy.where(drawn, 255, 0).astype(numpy.uint8)
    canvas[~drawn] = 0
    return canvas


def crop(canvas: numpy.ndarray) -> Optional[Tuple[int, int, numpy.ndarray]]:
    """The part of a finished canvas with anything on it: (x, y, image), or
    None for an empty canvas."""
    alpha = canvas[..., 3]
    rows = numpy.flatnonzero(alpha.any(axis=1))
    if not rows.size:
        return None
    cols = numpy.flatnonzero(alpha.any(axis=0))
    y1, y2, x1, x2 = rows[0], rows[-1], cols[0], cols[-1]
    return int(x1), int(y1), canvas[y1:y2 + 1, x1:x2 + 1]


def encode(handle: int, canvas: numpy.ndarray) -> bytes:
    """One frame for the overlay (``canvas`` finished)."""
    import cv2
    h, w = canvas.shape[:2]
    part = crop(canvas)
    if part is None:
        return HEADER.pack(handle, 0, 0, w, h, 0)
    x, y, img = part
    ok, png = cv2.imencode('.png', img, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    data = png.tobytes() if ok else b''
    return HEADER.pack(handle, x if data else 0, y if data else 0, w, h,
                       len(data)) + data


def decode(header: bytes, data: bytes) -> Tuple[int, numpy.ndarray]:
    """The overlay's side of :func:`encode`: (handle, full canvas)."""
    import cv2
    handle, x, y, w, h, _ = HEADER.unpack(header)
    canvas = numpy.zeros((h, w, 4), numpy.uint8)
    if data:
        img = cv2.imdecode(numpy.frombuffer(data, numpy.uint8),
                           cv2.IMREAD_UNCHANGED)
        if img is not None and img.ndim == 3 and img.shape[2] == 4:
            ih, iw = img.shape[:2]
            ih, iw = min(ih, h - y), min(iw, w - x)
            canvas[y:y + ih, x:x + iw] = img[:ih, :iw]
    return handle, canvas


class DebugOverlay:
    """The bot's side. Nothing here ever raises or waits once it is up."""

    def __init__(self, handle: int):
        self.handle = handle
        self._frame: Optional[numpy.ndarray] = None
        self._lock = threading.Lock()
        self._ready = threading.Event()
        self.alive = True
        package = str(Path(__file__).resolve().parents[1])
        path = os.environ.get('PYTHONPATH')
        env = dict(os.environ, PYTHONPATH=(
            package + (os.pathsep + path if path else '')))
        self.process = subprocess.Popen(
            [sys.executable, '-m', 'wizard_eyes.debug_overlay'],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, env=env,
            creationflags=CREATE_NO_WINDOW if sys.platform == 'win32' else 0)
        threading.Thread(target=self._feed, daemon=True,
                         name='debug-overlay').start()

    def show(self, canvas: numpy.ndarray, handle: Optional[int] = None):
        """Show a canvas (BGRA, as drawn on: finished here). The latest
        frame wins: one the overlay hasn't taken yet is replaced."""
        if not self.alive or canvas is None:
            return
        if handle:
            self.handle = handle
        with self._lock:
            self._frame = canvas
        self._ready.set()

    def _feed(self):
        try:
            while True:
                self._ready.wait()
                with self._lock:
                    canvas, self._frame = self._frame, None
                    self._ready.clear()
                if canvas is None:
                    continue
                frame = encode(self.handle, finish(canvas))
                self.process.stdin.write(frame)
                self.process.stdin.flush()
        except (OSError, ValueError):
            self.alive = False      # the overlay is gone: carry on without

    def close(self):
        self.alive = False
        try:
            self.process.stdin.close()
        except OSError:
            pass


# ------------------------------------------------------------ the overlay

def read_frames(stream, on_frame):
    """Frames from the bot until it goes: ``on_frame(handle, canvas)``."""
    while True:
        header = stream.read(HEADER.size)
        if len(header) < HEADER.size:
            return
        size = HEADER.unpack(header)[-1]
        data = stream.read(size) if size else b''
        if len(data) < size:
            return
        on_frame(*decode(header, data))


def runs(mask: numpy.ndarray) -> list:
    """The drawn pixels of a mask as rectangles (x, y, width, 1): a run per
    row, for an X shape."""
    h, w = mask.shape
    padded = numpy.zeros((h, w + 2), numpy.int8)
    padded[:, 1:-1] = mask
    edges = numpy.diff(padded, axis=1)
    ys, starts = numpy.nonzero(edges == 1)
    _, ends = numpy.nonzero(edges == -1)
    # (nonzero walks row by row: starts and ends pair up in order)
    return [(int(x), int(y), int(e - x), 1)
            for x, y, e in zip(starts, ys, ends)]


def run_x11():
    from Xlib import X, display, error
    from Xlib.ext import shape

    d = display.Display()
    if not d.has_extension('SHAPE'):
        return
    screen = d.screen()
    win = screen.root.create_window(
        0, 0, 1, 1, 0, screen.root_depth, X.InputOutput, X.CopyFromParent,
        override_redirect=True, background_pixel=screen.black_pixel,
        event_mask=X.ExposureMask)
    win.set_wm_name('wizard-eyes debug overlay')
    # (clicks and the mouse go through to the game)
    win.shape_rectangles(shape.SO.Set, shape.SK.Input, X.YXBanded, 0, 0, [])
    win.shape_rectangles(shape.SO.Set, shape.SK.Bounding, X.YXBanded, 0, 0,
                         [])
    gc = win.create_gc()
    lock = threading.Lock()
    latest = {'frame': None, 'closed': False}
    state = {'canvas': None, 'handle': 0, 'geo': None, 'mapped': False}
    # (a request may be at most this big: images and shapes go in parts)
    limit = max(16384, d.display.info.max_request_length * 4 - 1024)

    def on_frame(handle, canvas):
        with lock:
            latest['frame'] = (handle, canvas)

    def feed():
        try:
            read_frames(sys.stdin.buffer, on_frame)
        finally:
            latest['closed'] = True

    def paint():
        canvas = state['canvas']
        if canvas is None:
            return
        alpha = canvas[..., 3] > 0
        part = crop(canvas)
        if part is not None:
            x, y, img = part
            h, w = img.shape[:2]
            rows = max(1, limit // (w * 4))
            for r in range(0, h, rows):
                band = numpy.ascontiguousarray(img[r:r + rows])
                win.put_image(gc, x, y + r, w, band.shape[0], X.ZPixmap,
                              screen.root_depth, 0, band.tobytes())
        rects = runs(alpha)
        per = max(1, limit // 8 - 4)
        win.shape_rectangles(shape.SO.Set, shape.SK.Bounding, X.YXBanded,
                             0, 0, rects[:per])
        for i in range(per, len(rects), per):
            win.shape_rectangles(shape.SO.Union, shape.SK.Bounding,
                                 X.YXBanded, 0, 0, rects[i:i + per])

    def follow():
        handle = state['handle']
        try:
            target = d.create_resource_object('window', handle)
            attrs = target.get_attributes()
            if attrs.map_state != X.IsViewable:
                raise LookupError('not viewable')
            g = target.get_geometry()
            pos = target.translate_coords(screen.root, 0, 0)
            canvas = state['canvas']
            h, w = canvas.shape[:2] if canvas is not None else (
                g.height, g.width)
            geo = (-pos.x, -pos.y, w, h)
        except (error.XError, LookupError, AttributeError):
            if state['mapped']:
                win.unmap()
                state['mapped'] = False
            return
        if geo != state['geo']:
            win.configure(x=geo[0], y=geo[1], width=geo[2], height=geo[3])
            state['geo'] = geo
        if not state['mapped']:
            win.map()
            state['mapped'] = True
            paint()
        # (above the client, which the bot keeps bringing forward)
        win.configure(stack_mode=X.Above)

    next_follow = 0.0
    threading.Thread(target=feed, daemon=True).start()
    while not latest['closed']:
        with lock:
            frame, latest['frame'] = latest['frame'], None
        if frame is not None:
            state['handle'], state['canvas'] = frame
            if state['mapped']:
                follow()
                paint()
        now = time.time()
        if now >= next_follow and state['handle']:
            follow()
            next_follow = now + FOLLOW_MS / 1000
        while d.pending_events():
            if d.next_event().type == X.Expose and state['mapped']:
                paint()
        d.flush()
        time.sleep(0.03)
    win.destroy()
    d.flush()


def run():
    if sys.platform != 'win32':
        return run_x11()
    return run_windows()


def run_windows():
    import ctypes
    from ctypes import wintypes

    import win32api
    import win32con
    import win32gui

    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except (AttributeError, OSError):
        pass
    user32, gdi32 = ctypes.windll.user32, ctypes.windll.gdi32
    WM_FRAME = win32con.WM_APP + 1

    class BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [('biSize', wintypes.DWORD), ('biWidth', wintypes.LONG),
                    ('biHeight', wintypes.LONG), ('biPlanes', wintypes.WORD),
                    ('biBitCount', wintypes.WORD),
                    ('biCompression', wintypes.DWORD),
                    ('biSizeImage', wintypes.DWORD),
                    ('biXPelsPerMeter', wintypes.LONG),
                    ('biYPelsPerMeter', wintypes.LONG),
                    ('biClrUsed', wintypes.DWORD),
                    ('biClrImportant', wintypes.DWORD)]

    class BLENDFUNCTION(ctypes.Structure):
        _fields_ = [('BlendOp', ctypes.c_byte), ('BlendFlags', ctypes.c_byte),
                    ('SourceConstantAlpha', ctypes.c_ubyte),
                    ('AlphaFormat', ctypes.c_byte)]

    gdi32.CreateDIBSection.restype = wintypes.HBITMAP
    gdi32.CreateDIBSection.argtypes = [
        wintypes.HDC, ctypes.c_void_p, wintypes.UINT,
        ctypes.POINTER(ctypes.c_void_p), wintypes.HANDLE, wintypes.DWORD]
    gdi32.CreateCompatibleDC.restype = wintypes.HDC
    gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
    gdi32.SelectObject.restype = wintypes.HGDIOBJ
    gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
    gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
    gdi32.DeleteDC.argtypes = [wintypes.HDC]
    user32.GetDC.restype = wintypes.HDC
    user32.GetDC.argtypes = [wintypes.HWND]
    user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
    user32.UpdateLayeredWindow.argtypes = [
        wintypes.HWND, wintypes.HDC, ctypes.POINTER(wintypes.POINT),
        ctypes.POINTER(wintypes.SIZE), wintypes.HDC,
        ctypes.POINTER(wintypes.POINT), wintypes.COLORREF,
        ctypes.POINTER(BLENDFUNCTION), wintypes.DWORD]

    latest = {'frame': None}
    lock = threading.Lock()
    state = {'dc': None, 'bmp': None, 'old': None, 'size': None,
             'handle': 0, 'at': None, 'shown': False}

    def paint(hwnd, canvas):
        h, w = canvas.shape[:2]
        screen = user32.GetDC(None)
        if state['size'] != (w, h):
            if state['dc']:
                gdi32.SelectObject(state['dc'], state['old'])
                gdi32.DeleteObject(state['bmp'])
                gdi32.DeleteDC(state['dc'])
            info = BITMAPINFOHEADER(ctypes.sizeof(BITMAPINFOHEADER), w, -h,
                                    1, 32, 0, 0, 0, 0, 0, 0)
            bits = ctypes.c_void_p()
            state['dc'] = gdi32.CreateCompatibleDC(screen)
            state['bmp'] = gdi32.CreateDIBSection(
                screen, ctypes.byref(info), 0, ctypes.byref(bits), None, 0)
            state['old'] = gdi32.SelectObject(state['dc'], state['bmp'])
            state['bits'], state['size'] = bits, (w, h)
        # (alpha is 0 or 255: the canvas is already premultiplied)
        ctypes.memmove(state['bits'], numpy.ascontiguousarray(canvas).ctypes
                       .data, w * h * 4)
        user32.ReleaseDC(None, screen)
        place(hwnd, force=True)

    def place(hwnd, force=False):
        target = state['handle']
        if not state['dc'] or not target:
            return
        if not win32gui.IsWindow(target) or win32gui.IsIconic(target):
            if state['shown']:
                win32gui.ShowWindow(hwnd, win32con.SW_HIDE)
                state['shown'] = False
            return
        x1, y1, _, _ = win32gui.GetWindowRect(target)
        if force or state['at'] != (x1, y1) or not state['shown']:
            w, h = state['size']
            blend = BLENDFUNCTION(0, 0, 255, 1)     # AC_SRC_OVER, AC_SRC_ALPHA
            user32.UpdateLayeredWindow(
                hwnd, None, ctypes.byref(wintypes.POINT(x1, y1)),
                ctypes.byref(wintypes.SIZE(w, h)), state['dc'],
                ctypes.byref(wintypes.POINT(0, 0)), 0, ctypes.byref(blend),
                2)                                  # ULW_ALPHA
            state['at'] = (x1, y1)
        if not state['shown']:
            win32gui.ShowWindow(hwnd, win32con.SW_SHOWNOACTIVATE)
            state['shown'] = True
        # (above the client, which the bot keeps bringing forward)
        win32gui.SetWindowPos(hwnd, win32con.HWND_TOPMOST, 0, 0, 0, 0,
                              win32con.SWP_NOMOVE | win32con.SWP_NOSIZE
                              | win32con.SWP_NOACTIVATE)

    def proc(hwnd, msg, wparam, lparam):
        if msg == WM_FRAME:
            with lock:
                frame, latest['frame'] = latest['frame'], None
            if frame is not None:
                state['handle'], canvas = frame
                paint(hwnd, canvas)
            return 0
        if msg == win32con.WM_TIMER:
            try:
                place(hwnd)
            except win32gui.error:
                pass        # the client is just going away
            return 0
        if msg == win32con.WM_DESTROY:
            win32gui.PostQuitMessage(0)
            return 0
        return win32gui.DefWindowProc(hwnd, msg, wparam, lparam)

    wc = win32gui.WNDCLASS()
    wc.lpfnWndProc = proc
    wc.lpszClassName = 'WizardEyesDebugOverlay'
    wc.hInstance = win32api.GetModuleHandle(None)
    win32gui.RegisterClass(wc)
    hwnd = win32gui.CreateWindowEx(
        win32con.WS_EX_LAYERED | win32con.WS_EX_TRANSPARENT
        | win32con.WS_EX_TOPMOST | win32con.WS_EX_TOOLWINDOW
        | 0x08000000,                               # WS_EX_NOACTIVATE
        wc.lpszClassName, 'debug overlay', win32con.WS_POPUP,
        0, 0, 1, 1, 0, 0, wc.hInstance, None)

    def feed():
        stream = sys.stdin.buffer
        try:
            while True:
                header = stream.read(HEADER.size)
                if len(header) < HEADER.size:
                    break
                size = HEADER.unpack(header)[-1]
                data = stream.read(size) if size else b''
                if len(data) < size:
                    break
                frame = decode(header, data)
                with lock:
                    latest['frame'] = frame
                win32gui.PostMessage(hwnd, WM_FRAME, 0, 0)
        finally:
            win32gui.PostMessage(hwnd, win32con.WM_CLOSE, 0, 0)

    threading.Thread(target=feed, daemon=True).start()
    user32.SetTimer(hwnd, 1, FOLLOW_MS, None)
    win32gui.PumpMessages()


if __name__ == '__main__':
    run()
