"""Keys, with the ``keyboard`` package's calls: ``press``, ``release``,
``press_and_release``, ``write``, ``is_pressed``, ``add_hotkey``,
``unhook_all``. ``from wizard_eyes.desktop import keyboard``.

Windows: the ``keyboard`` package itself. Linux: X11's XTEST to send keys
and the X server's key map to read them (the ``keyboard`` package needs root
there). Hotkeys are polled (50 ms), on their own X connection.

Key names as the ``keyboard`` package's: 'shift', 'enter', 'esc', 'up',
'f5', 'a', '1', combinations 'ctrl+shift+q'.
"""
import sys

if sys.platform == 'win32':
    from keyboard import (  # noqa: F401
        press, release, press_and_release, write, is_pressed, add_hotkey,
        unhook_all,
    )
else:
    import threading
    import time
    from typing import Callable, Dict, List, Tuple

    from Xlib import X, XK, display as _xdisplay
    from Xlib.ext import xtest

    NAMES = {
        'shift': 'Shift_L', 'left shift': 'Shift_L', 'right shift': 'Shift_R',
        'ctrl': 'Control_L', 'control': 'Control_L',
        'left ctrl': 'Control_L', 'right ctrl': 'Control_R',
        'alt': 'Alt_L', 'left alt': 'Alt_L', 'alt gr': 'ISO_Level3_Shift',
        'windows': 'Super_L', 'win': 'Super_L', 'super': 'Super_L',
        'enter': 'Return', 'return': 'Return', 'esc': 'Escape',
        'escape': 'Escape', 'space': 'space', 'spacebar': 'space',
        'tab': 'Tab', 'backspace': 'BackSpace', 'delete': 'Delete',
        'del': 'Delete', 'insert': 'Insert', 'home': 'Home', 'end': 'End',
        'page up': 'Prior', 'pageup': 'Prior', 'page down': 'Next',
        'pagedown': 'Next', 'up': 'Up', 'down': 'Down', 'left': 'Left',
        'right': 'Right', 'caps lock': 'Caps_Lock', 'num lock': 'Num_Lock',
        'scroll lock': 'Scroll_Lock', 'print screen': 'Print',
        'menu': 'Menu', 'pause': 'Pause',
    }
    PUNCTUATION = {
        ' ': 'space', '!': 'exclam', '"': 'quotedbl', '#': 'numbersign',
        '$': 'dollar', '%': 'percent', '&': 'ampersand', "'": 'apostrophe',
        '(': 'parenleft', ')': 'parenright', '*': 'asterisk', '+': 'plus',
        ',': 'comma', '-': 'minus', '.': 'period', '/': 'slash',
        ':': 'colon', ';': 'semicolon', '<': 'less', '=': 'equal',
        '>': 'greater', '?': 'question', '@': 'at', '[': 'bracketleft',
        '\\': 'backslash', ']': 'bracketright', '^': 'asciicircum',
        '_': 'underscore', '`': 'grave', '{': 'braceleft', '|': 'bar',
        '}': 'braceright', '~': 'asciitilde', '£': 'sterling',
        '\n': 'Return', '\t': 'Tab',
    }

    _local = threading.local()

    def _display():
        d = getattr(_local, 'display', None)
        if d is None:
            d = _local.display = _xdisplay.Display()
        return d

    def _keysym(name: str) -> int:
        if len(name) == 1:
            sym = XK.string_to_keysym(PUNCTUATION.get(name, name))
        else:
            low = name.lower().strip()
            if low in NAMES:
                sym = XK.string_to_keysym(NAMES[low])
            elif low[0] == 'f' and low[1:].isdigit():
                sym = XK.string_to_keysym(f'F{int(low[1:])}')
            else:
                sym = XK.string_to_keysym(name)
        if not sym:
            raise ValueError(f'unknown key {name!r}')
        return sym

    def _code(name: str) -> Tuple[int, bool]:
        """(keycode, whether shift is needed for it) of a key or a
        character ('A' and '!' need shift on most layouts)."""
        d = _display()
        sym = _keysym(name)
        code = d.keysym_to_keycode(sym)
        if not code and len(name) == 1 and name.isalpha():
            code = d.keysym_to_keycode(XK.string_to_keysym(name.lower()))
        if not code:
            raise ValueError(f'key {name!r} is not on this keyboard layout')
        shift = (len(name) == 1 and d.keycode_to_keysym(code, 0) != sym
                 and d.keycode_to_keysym(code, 1) == sym)
        return code, shift

    def _parts(hotkey) -> List[str]:
        if isinstance(hotkey, int):
            raise ValueError('scan codes are Windows only')
        hotkey = str(hotkey)
        if hotkey == '+':
            return ['+']
        return [p.strip() for p in hotkey.split('+') if p.strip()] or [hotkey]

    def _send(code: int, down: bool):
        d = _display()
        xtest.fake_input(d, X.KeyPress if down else X.KeyRelease, code)
        d.sync()

    def press(hotkey):
        for part in _parts(hotkey):
            code, shift = _code(part)
            if shift:
                _send(_code('shift')[0], True)
            _send(code, True)

    def release(hotkey):
        for part in reversed(_parts(hotkey)):
            code, shift = _code(part)
            _send(code, False)
            if shift:
                _send(_code('shift')[0], False)

    def press_and_release(hotkey, do_press=True, do_release=True):
        if do_press:
            press(hotkey)
        if do_release:
            release(hotkey)

    send = press_and_release

    def write(text: str, delay: float = 0, **_):
        for ch in text:
            code, shift = _code(ch)
            if shift:
                _send(_code('shift')[0], True)
            _send(code, True)
            _send(code, False)
            if shift:
                _send(_code('shift')[0], False)
            if delay:
                time.sleep(delay)

    def _down(keymap: bytes, code: int) -> bool:
        return bool(keymap[code // 8] & (1 << (code % 8)))

    def is_pressed(hotkey) -> bool:
        keymap = bytes(_display().query_keymap())
        return all(_down(keymap, _code(p)[0]) for p in _parts(hotkey))

    _hotkeys: Dict[int, Tuple[List[int], Callable, tuple]] = {}
    _lock = threading.Lock()
    _poller = None

    def _poll():
        d = _xdisplay.Display()   # (its own connection: another thread)
        held = set()
        while True:
            time.sleep(0.05)
            with _lock:
                hooks = dict(_hotkeys)
            if not hooks:
                held.clear()
                continue
            keymap = bytes(d.query_keymap())
            for hid, (codes, callback, args) in hooks.items():
                down = all(_down(keymap, c) for c in codes)
                if down and hid not in held:
                    held.add(hid)
                    try:
                        callback(*args)
                    except Exception:  # as the keyboard package: keep going
                        import logging
                        logging.getLogger('wizard_eyes.desktop').exception(
                            'hotkey callback failed')
                elif not down:
                    held.discard(hid)

    def add_hotkey(hotkey, callback: Callable, args=(), **_) -> int:
        global _poller
        codes = [_code(p)[0] for p in _parts(hotkey)]
        with _lock:
            hid = max(_hotkeys, default=0) + 1
            _hotkeys[hid] = (codes, callback, tuple(args))
        if _poller is None:
            _poller = threading.Thread(target=_poll, name='hotkeys',
                                       daemon=True)
            _poller.start()
        return hid

    def remove_hotkey(hid: int):
        with _lock:
            _hotkeys.pop(hid, None)

    def unhook_all():
        with _lock:
            _hotkeys.clear()
