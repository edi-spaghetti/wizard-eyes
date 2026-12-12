"""A VirtualBox VM's screen, mouse and keyboard, driven from the HOST through
VirtualBox's COM API: nothing runs in the VM and nothing typed is kept
there. Used where a person would otherwise click or type into a VM, e.g. the
Jagex Launcher sign-in (:mod:`wizard_eyes.botfarm.launcher_signin`), so a
password goes straight from the host's Credential Manager into the guest's
keyboard.

Text is turned into scancodes for the GUEST's keyboard layout (VBoxManage's
own keyboardputstring assumes a US layout: an ``@`` typed into a UK guest
comes out as ``"``).

Windows host only (pywin32's COM client, VirtualBox installed).
"""
import os
import random
import subprocess
import tempfile
import time
from typing import Dict, List, Optional, Tuple


LOCK_SHARED = 1

# set 1 make codes; break code = make | 0x80; E0-prefixed keys as (0xE0, code)
KEYS: Dict[str, Tuple[int, ...]] = {
    'esc': (0x01,), 'backspace': (0x0E,), 'tab': (0x0F,), 'enter': (0x1C,),
    'ctrl': (0x1D,), 'shift': (0x2A,), 'alt': (0x38,), 'space': (0x39,),
    'up': (0xE0, 0x48), 'down': (0xE0, 0x50), 'left': (0xE0, 0x4B), 'right': (0xE0, 0x4D),
    'home': (0xE0, 0x47), 'end': (0xE0, 0x4F), 'delete': (0xE0, 0x53),
}

_LETTERS = 'qwertyuiop', 'asdfghjkl', 'zxcvbnm'
_LETTER_CODES = {**{c: 0x10 + i for i, c in enumerate(_LETTERS[0])},
                 **{c: 0x1E + i for i, c in enumerate(_LETTERS[1])},
                 **{c: 0x2C + i for i, c in enumerate(_LETTERS[2])}}
_DIGITS = {d: 0x02 + i for i, d in enumerate('1234567890')}

# (scancode, shift) per character, per layout (Windows layout ids, e.g. 0809 = en-GB)
_COMMON = {' ': (0x39, False), '-': (0x0C, False), '=': (0x0D, False), '[': (0x1A, False),
           ']': (0x1B, False), ';': (0x27, False), ',': (0x33, False), '.': (0x34, False),
           '/': (0x35, False), '_': (0x0C, True), '+': (0x0D, True), '{': (0x1A, True),
           '}': (0x1B, True), ':': (0x27, True), '<': (0x33, True), '>': (0x34, True),
           '?': (0x35, True), '!': (0x02, True), '$': (0x05, True), '%': (0x06, True),
           '^': (0x07, True), '&': (0x08, True), '*': (0x09, True), '(': (0x0A, True),
           ')': (0x0B, True)}
LAYOUTS: Dict[str, Dict[str, Tuple[int, bool]]] = {
    '0409': {**_COMMON, '@': (0x03, True), '#': (0x04, True), "'": (0x28, False),
             '"': (0x28, True), '`': (0x29, False), '~': (0x29, True), '\\': (0x2B, False),
             '|': (0x2B, True)},
    '0809': {**_COMMON, '@': (0x28, True), '"': (0x03, True), '#': (0x2B, False),
             '~': (0x2B, True), "'": (0x28, False), '`': (0x29, False), '\\': (0x56, False),
             '|': (0x56, True), '£': (0x04, True)},
}


def scancodes(text: str, layout: str = '0809') -> List[List[int]]:
    """Each character as the scancode groups that type it on *layout*."""
    table = LAYOUTS.get(layout)
    if table is None:
        raise ValueError(f'no scancode table for keyboard layout {layout}')
    out = []
    for ch in text:
        if ch.lower() in _LETTER_CODES:
            code, shift = _LETTER_CODES[ch.lower()], ch.isupper()
        elif ch in _DIGITS:
            code, shift = _DIGITS[ch], False
        elif ch in table:
            code, shift = table[ch]
        else:
            raise ValueError('a character this keyboard layout table cannot type '
                             f'(code point {ord(ch)})')
        if shift:
            out.append([0x2A, code, code | 0x80, 0xAA])
        else:
            out.append([code, code | 0x80])
    return out


class VmInput:
    """``with VmInput('wizard-eyes-vm5') as vm: vm.click(x, y); vm.type(text)``.

    Coordinates are pixels of the guest screen (what :meth:`screen` returns).
    """

    def __init__(self, vm: str, layout: str = '0809', vboxmanage: Optional[str] = None):
        self.vm = vm
        self.layout = layout
        self.vboxmanage = vboxmanage or os.path.join(
            os.environ.get('VBOX_MSI_INSTALL_PATH') or r'C:\Program Files\Oracle\VirtualBox',
            'VBoxManage.exe')
        self.session = None

    def __enter__(self):
        import win32com.client
        vbox = win32com.client.Dispatch('VirtualBox.VirtualBox')
        self.session = win32com.client.Dispatch('VirtualBox.Session')
        vbox.FindMachine(self.vm).LockMachine(self.session, LOCK_SHARED)
        return self

    def __exit__(self, *exc):
        if self.session is not None:
            try:
                self.session.UnlockMachine()
            finally:
                self.session = None

    @property
    def console(self):
        if self.session is None:
            raise RuntimeError('use VmInput as a context manager')
        return self.session.Console

    # ------------------------------------------------------------ screen
    def screen(self) -> 'numpy.ndarray':
        """The guest screen, BGR."""
        import cv2      # (here: the planner types with scancodes() and has no cv2)
        fd, path = tempfile.mkstemp(suffix='.png', prefix='vminput-')
        os.close(fd)
        try:
            subprocess.run([self.vboxmanage, 'controlvm', self.vm, 'screenshotpng', path],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            img = cv2.imread(path)
            if img is None:
                raise OSError(f'no screenshot of {self.vm}')
            return img
        finally:
            try:
                os.remove(path)
            except OSError:
                pass

    # ------------------------------------------------------------- mouse
    def move(self, x: int, y: int):
        self.console.Mouse.PutMouseEventAbsolute(int(x) + 1, int(y) + 1, 0, 0, 0)

    def click(self, x: int, y: int, jitter: int = 3):
        x += random.randint(-jitter, jitter)
        y += random.randint(-jitter, jitter)
        m = self.console.Mouse
        m.PutMouseEventAbsolute(int(x) + 1, int(y) + 1, 0, 0, 0)
        time.sleep(random.uniform(0.15, 0.35))
        m.PutMouseEventAbsolute(int(x) + 1, int(y) + 1, 0, 0, 1)
        time.sleep(random.uniform(0.06, 0.14))
        m.PutMouseEventAbsolute(int(x) + 1, int(y) + 1, 0, 0, 0)

    # ---------------------------------------------------------- keyboard
    def _put(self, codes: List[int]):
        self.console.Keyboard.PutScancodes(codes)

    def key(self, name: str):
        make = KEYS[name]
        if make[0] == 0xE0:
            self._put([0xE0, make[1], 0xE0, make[1] | 0x80])
        else:
            self._put([make[0], make[0] | 0x80])
        time.sleep(random.uniform(0.08, 0.2))

    def combo(self, modifier: str, key: str):
        """e.g. ``combo('ctrl', 'a')``."""
        mod = KEYS[modifier][0]
        code = _LETTER_CODES.get(key) or KEYS[key][-1]
        self._put([mod, code, code | 0x80, mod | 0x80])
        time.sleep(0.15)

    def type(self, text: str, interval: Tuple[float, float] = (0.05, 0.16)):
        """Type *text* into whatever has the guest's focus. Never logged."""
        for group in scancodes(text, self.layout):
            self._put(group)
            time.sleep(random.uniform(*interval))
