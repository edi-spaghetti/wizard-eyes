"""The VM strip: one row over RuneLite's title bar, drawn IN the VM, saying
what the VM's bot is doing (user, 2026-12-15: a PySide overlay in the VM, as
the F2P route panel is, instead of the strip the farm PC drew round the VM's
window; on the phone it comes with the picture).

Left to right: the headline (its colour the bot's mood), the VM's VPN, the
bot's latest line (the rest of the width) and the bot's own buttons (Pause /
Resume and its plugin's). Unlock mouse and Paste stay on the farm PC: they act
there (botfarm vm_lock).

Two ways to use it:

    python -m wizard_eyes.vm_strip --vm wizard-eyes-vm12 [--planner URL]
        the farm's (a user unit in the VM): asks the planner every 2 s
        (GET <planner>/api/vms/<vm>/overlay?strip=vm, which also tells the
        planner this VM draws its own strip); a button sends the running
        bot its command (POST .../control).

    strip = Strip(on_click)
    strip.set_state(mood='working', headline='...', line='...', controls=[...])
        a program's own strip without a planner (the F2P route app run by
        hand): it says what to show and answers its buttons itself.

The strip never takes the focus, and a failure only takes the strip away:
nothing here may stop a bot.
"""
import argparse
import json
import os
import sys
import threading
import time
import urllib.parse
import urllib.request
from typing import Callable, List, Optional, Tuple

from .log_overlay import tidy

HEIGHT = 24
LEFT = 215
"""From RuneLite's window's left edge: clear of its title ("RuneLite -
<name>"; user, 2026-12-25: moved left for room on the phone-size screen)."""
RIGHT = 320
"""Kept clear at the right: RuneLite's own title bar buttons, and the farm
PC's Unlock mouse / Paste over the VM's window there."""
MIN_WIDTH = 240
ASK_EVERY = 2.0
"""Seconds between the planner's answers asked for."""
DOWN_AFTER = 3
"""Unanswered asks in a row before the strip says the planner is down."""

MOODS = {'working': '#1e508c', 'resting': '#5f378c', 'paused': '#785f14',
         'problem': '#962323', 'stopped': '#464646', 'idle': '#464646',
         'hand': '#a06400', 'unknown': '#464646'}
"""The headline's colour (the farm PC's strip had the same)."""
VPN_COLOURS = {'ok': '#196932', 'warn': '#965500', 'bad': '#be1919',
               'unknown': '#3c3c3c'}

VPN_SHORT = {'ok': 'VPN', 'warn': 'VPN !', 'bad': 'VPN \u2717', 'unknown': 'VPN ?'}

Control = dict
"""``{command, label, busy}``: a button (the planner's ``controls``)."""


def _qt():
    from PySide6 import QtCore, QtGui, QtWidgets
    return QtCore, QtGui, QtWidgets


def app():
    """The process's QApplication (made once)."""
    _c, _g, QtWidgets = _qt()
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def flags():
    """An overlay's window flags: on top, no frame, never the focus, and
    left alone by the window manager (X11)."""
    QtCore, _g, _w = _qt()
    F = QtCore.Qt
    return (F.Tool | F.FramelessWindowHint | F.WindowStaysOnTopHint
            | F.WindowDoesNotAcceptFocus | F.X11BypassWindowManagerHint)


class Strip:
    """The row itself. ``on_click(command)`` for its buttons; ``height``
    and ``window_flags`` for a strip elsewhere (the farm PC's over a VM's
    window, botfarm vm_lock); ``tail``: a layout at its right end for
    buttons of the caller's own."""

    def __init__(self, on_click: Optional[Callable[[str], None]] = None,
                 height: int = HEIGHT, window_flags=None):
        QtCore, QtGui, QtWidgets = _qt()
        app()
        self.on_click = on_click
        self.height = height
        self.window = QtWidgets.QWidget()
        self.window.setWindowFlags(window_flags if window_flags is not None else flags())
        self.window.setAttribute(QtCore.Qt.WA_ShowWithoutActivating)
        self.window.setObjectName('strip')
        self.window.setAttribute(QtCore.Qt.WA_StyledBackground)
        self.window.setStyleSheet(
            '#strip{background:#202020;}'
            'QLabel{color:white;font-size:12px;}'
            'QLabel#head{font-weight:bold;padding:0 8px;}'
            'QLabel#vpn{font-size:11px;font-weight:bold;padding:0 6px;border-radius:3px;}'
            'QLabel#line{color:#b9f0b9;background:#141414;font-family:"DejaVu Sans Mono",Consolas,monospace;'
            'padding:0 6px;}'
            'QPushButton{color:white;background:#3a3a3a;border:1px solid #5a5a5a;border-radius:3px;'
            'font-size:11px;padding:0 8px;}'
            'QPushButton:hover{background:#4a4a4a;}QPushButton:disabled{color:#999;}')
        row = QtWidgets.QHBoxLayout(self.window)
        # (the width it's given, not its contents' minimum: place() decides)
        row.setSizeConstraint(QtWidgets.QLayout.SetNoConstraint)
        row.setContentsMargins(0, 2, 2, 2)
        row.setSpacing(4)
        self.head = QtWidgets.QLabel()
        self.head.setObjectName('head')
        self.vpn = QtWidgets.QLabel()
        self.vpn.setObjectName('vpn')
        self.line = QtWidgets.QLabel()
        self.line.setObjectName('line')
        self.line.setMinimumWidth(40)
        self.line.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        for w in (self.head, self.vpn, self.line):
            w.setTextFormat(QtCore.Qt.PlainText)
        row.addWidget(self.head)
        row.addWidget(self.vpn)
        row.addWidget(self.line, 1)
        self.buttons_row = QtWidgets.QHBoxLayout()
        self.buttons_row.setSpacing(4)
        row.addLayout(self.buttons_row)
        self.tail = QtWidgets.QHBoxLayout()
        self.tail.setSpacing(4)
        row.addLayout(self.tail)
        self.slimmed = False
        self.buttons: List = []
        self.controls_key = None
        self.full_line = ''
        self.placed: Optional[Tuple[int, int, int]] = None
        self.window.resize(720, height)

    # ------------------------------------------------------------ contents

    def set_state(self, mood: str = 'unknown', headline: str = '',
                  line: Optional[str] = None, vpn: Optional[dict] = None,
                  controls: Optional[List[Control]] = None):
        """What the row says. ``vpn``: ``{text, level}`` (none: not shown)."""
        colour = MOODS.get(mood) or MOODS['unknown']
        self.head.setStyleSheet(f'background:{colour};')
        self.head.setText(headline or '')
        if vpn and vpn.get('text'):
            # (short: the colour says how it is, the whole text on hover;
            # user, 2026-12-25: it took too much room)
            self.vpn.setText(VPN_SHORT.get(vpn.get('level')) or VPN_SHORT['unknown'])
            self.vpn.setToolTip(str(vpn['text']))
            self.vpn.setStyleSheet('background:%s;' % (
                VPN_COLOURS.get(vpn.get('level')) or VPN_COLOURS['unknown']))
            self.vpn.show()
        else:
            self.vpn.hide()
        self.full_line = (tidy(line) if line else None) or ''
        self._elide()
        self._buttons(controls or [])
        self.slim(self.slimmed)

    def slim(self, on: bool = True):
        """Only the tail (the farm PC's Unlock / Paste while the VM draws
        the rest itself)."""
        self.slimmed = on
        self.head.setVisible(not on)
        if on:
            self.vpn.hide()
            self.line.hide()
        for b in self.buttons:
            b.setVisible(not on)

    def _elide(self):
        QtCore, QtGui, _w = _qt()
        width = max(10, self.line.width() - 12)
        text = QtGui.QFontMetrics(self.line.font()).elidedText(
            self.full_line, QtCore.Qt.ElideRight, width)
        self.line.setText(text)
        self.line.setToolTip(self.full_line if text != self.full_line else '')
        self.line.setVisible(bool(self.full_line) and not self.slimmed)

    def _buttons(self, controls: List[Control]):
        key = json.dumps([[c.get('command'), c.get('label'), bool(c.get('busy'))]
                          for c in controls])
        if key == self.controls_key:
            return
        self.controls_key = key
        _c, _g, QtWidgets = _qt()
        for b in self.buttons:
            self.buttons_row.removeWidget(b)
            b.deleteLater()
        self.buttons = []
        for c in controls:
            command, label = str(c.get('command') or ''), str(c.get('label') or c.get('command') or '')
            b = QtWidgets.QPushButton(label + ('...' if c.get('busy') else ''))
            b.setFocusPolicy(_c.Qt.NoFocus)
            b.setEnabled(not c.get('busy'))
            b.setFixedHeight(self.height - 4)
            b.setVisible(not self.slimmed)
            b.setProperty('command', command)
            b.clicked.connect(lambda _=False, cmd=command: self._click(cmd))
            self.buttons_row.addWidget(b)
            self.buttons.append(b)

    def _click(self, command: str):
        self.controls_key = None    # (the next state draws them again, as they are then)
        for b in self.buttons:
            if b.property('command') == command:
                b.setEnabled(False)
                b.setText(b.text().rstrip('.') + '...')
        if self.on_click is not None:
            try:
                self.on_click(command)
            except Exception:
                pass

    # ------------------------------------------------------------ place

    def place(self, where: Optional[Tuple[int, int, int]]):
        """At ``(x, y, width)``; None hides it."""
        if where is None:
            if self.window.isVisible():
                self.window.hide()
            self.placed = None
            return
        if where != self.placed:
            self.placed = where
            x, y, w = where
            self.window.setGeometry(x, y, w, self.height)
        if not self.window.isVisible():
            self.window.show()
        self.window.raise_()
        self._elide()

    def close(self):
        try:
            self.window.close()
        except Exception:
            pass


# ---------------------------------------------------------------- where

def runelite_window() -> Optional[int]:
    """The VM's RuneLite window (the game client's, not the launcher's)."""
    from . import desktop
    found = None
    for h in desktop.top_level_windows():
        try:
            title = desktop.window_title(h) or ''
        except Exception:
            continue
        if title.startswith('RuneLite'):
            found = h
            if ' - ' in title:      # (logged in: "RuneLite - <name>")
                return h
    return found


def where_to(rect: Optional[Tuple[int, int, int, int]], screen_width: int,
             minimised: bool = False) -> Optional[Tuple[int, int, int]]:
    """``(x, y, width)`` for the strip: on RuneLite's title bar (``rect``:
    its window, x1 y1 x2 y2), else at the top of the screen; None while
    RuneLite is minimised."""
    if minimised:
        return None
    if rect is None:
        x1, y1, x2 = 0, 0, screen_width
    else:
        x1, y1, x2, _y2 = rect
        x1, x2 = max(0, x1), min(screen_width, x2)
    width = max(MIN_WIDTH, x2 - x1 - LEFT - RIGHT)
    return x1 + LEFT, max(0, y1) + 1, width


def follow() -> Optional[Tuple[int, int, int]]:
    from . import desktop
    screen = app().primaryScreen().geometry()
    h = runelite_window()
    if h is None:
        return where_to(None, screen.width())
    try:
        return where_to(desktop.window_rect(h), screen.width(), desktop.is_minimised(h))
    except Exception:
        return where_to(None, screen.width())


# ---------------------------------------------------------------- planner

class PlannerFeed:
    """The planner's answer for the VM, asked in the background every
    :data:`ASK_EVERY` s (never holding the strip up); its buttons' commands
    sent the same way."""

    def __init__(self, planner: str, vm: str, opener=None):
        self.base = planner.rstrip('/') + '/api/vms/' + urllib.parse.quote(vm, safe='')
        self.vm = vm
        self.opener = opener or urllib.request.urlopen
        self.latest: Optional[dict] = None
        self.misses = 0
        self.asking = False
        self.asked = 0.0
        self.note: Optional[Tuple[str, float]] = None

    def ask(self):
        """Start an ask if one is due (none running)."""
        if self.asking or time.time() - self.asked < ASK_EVERY:
            return
        self.asking, self.asked = True, time.time()
        threading.Thread(target=self._ask, daemon=True).start()

    def _ask(self):
        try:
            with self.opener(self.base + '/overlay?strip=vm', timeout=5) as r:
                self.latest = json.loads(r.read().decode('utf-8'))
            self.misses = 0
        except Exception:
            self.misses += 1
        finally:
            self.asking = False

    def send(self, command: str):
        def go():
            try:
                req = urllib.request.Request(
                    self.base + '/control', method='POST',
                    data=json.dumps({'command': command, 'by': 'vm strip (in the VM)'}).encode(),
                    headers={'Content-Type': 'application/json'})
                with self.opener(req, timeout=5) as r:
                    r.read()
            except Exception as e:
                self.note = (f'{command}: the planner said no ({e})', time.time() + 6)
            self.asked = 0.0        # (ask again now: the button shows "...")
        threading.Thread(target=go, daemon=True).start()

    def state(self) -> dict:
        """What the strip shows now (``set_state``'s arguments)."""
        short = self.vm.replace('wizard-eyes-', '')
        o = self.latest
        if o is None or self.misses >= DOWN_AFTER:
            return {'mood': 'unknown', 'headline': f'{short}: ' + (
                'asking the planner...' if o is None and self.misses < DOWN_AFTER
                else "the planner doesn't answer"), 'line': None,
                'vpn': None, 'controls': []}
        line = o.get('line')
        if self.note and time.time() < self.note[1]:
            line = self.note[0]
        # (just "vm12|<account>", user 2026-12-25: the mood is the colour)
        who = o.get('account') or o.get('headline') or ''
        return {'mood': o.get('mood') or 'unknown',
                'headline': f"{short}|{who}" if who else short,
                'line': line, 'vpn': o.get('vpn'),
                'controls': [c for c in (o.get('controls') or []) if isinstance(c, dict)]}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--vm', required=True)
    p.add_argument('--planner', default=os.environ.get('WIZARD_EYES_COORDINATOR'),
                   help='the planner (default: $WIZARD_EYES_COORDINATOR)')
    a = p.parse_args(argv)
    if not a.planner:
        p.error('no planner: --planner or $WIZARD_EYES_COORDINATOR')
    QtCore, _g, _w = _qt()
    q = app()
    feed = PlannerFeed(a.planner, a.vm)
    strip = Strip(feed.send)

    def tick():
        try:
            feed.ask()
            strip.set_state(**feed.state())
            strip.place(follow())
        except Exception as e:      # (never down for good: try again next tick)
            print(f'vm strip: {e!r}', file=sys.stderr, flush=True)

    timer = QtCore.QTimer()
    timer.timeout.connect(tick)
    timer.start(500)
    tick()
    return q.exec()


if __name__ == '__main__':
    sys.exit(main())
