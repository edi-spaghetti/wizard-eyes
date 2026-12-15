"""Minigame teleports: the spellbook's "Minigame Teleport" (second icon, next
to the home teleport, on every spellbook) opens a scrolling menu of them.

    tele = MinigameTeleport(app, method)
    ...  # every frame:
    tele.update()
    result = tele.step()   # None: working on it, True: landed, False: failed

``method`` comes from ``config/teleports.json`` (``minigame``: its emblem's
template, ``data/minigames/<minigame>.npy``). The menu marks the ones the
account can't use with red text: those aren't clicked.

All minigame teleports share a 20 minute cooldown, remembered per account
across restarts (``data/teleports/<account>.local.json``).

Some (TzHaar Fight Pit) first say which world the minigame is on, with
"Click here to continue" in the chat box; that's continued (space, when
seen: ``continue.npy``).

Soft requirement for the account: the game's "Switch to world N?" question
that follows must already be answered "No, don't ask again" (done by hand,
once per account; LootGoblin50 on 2026-11-26). Otherwise the question waits
unanswered, nothing lands, and the cast fails after ``LAND_SECONDS``.

The menu's layout is known (``config/minigames.json``: every minigame's place
in the list, the row pitch, the scroll bar): the list isn't scrolled through
looking for the emblem. The scroll bar's thumb is read to know how far down
the list is, then dragged straight to where the minigame's row sits in the
middle of the view (user, 2026-12-15).

Expectations: the menu opens after the spell is clicked; the emblem is where
the layout and the thumb say (after at most ``MAX_DRAGS`` drags); the position
jumps within ``LAND_SECONDS`` (of the click, or of the last continue), to near
the method's landing point. Anything else fails (never retried).
"""
import json
import random
import time
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy
import pyautogui

from .bank_pin import account_from_title
from .file_path_utils import ensure_local, get_root
from .teleports import Method

THRESHOLD = 0.9
TAB_SECONDS = 3.0
MAX_TAB_CLICKS = 2
MAGIC_TAB = 3
"""Tabs to the right of the inventory tab."""
MENU_SECONDS = 4.0
SCROLL_SECONDS = 0.7
"""For the menu to settle (opening / a drag)."""
MAX_DRAGS = 2
THUMB_GREY = 50
"""The scroll bar's thumb is lighter than this, its track darker."""
SLACK = 6
"""Pixels either way the emblem may be from where the layout says."""
DRAG_JITTER = 14
"""List pixels either way a drag ends from the exact spot (about 4 pixels of
thumb), so it isn't the same every time; never so far the row is cut off."""
LAND_SECONDS = 25.0
"""The cast takes 11-15s."""
SETTLE_SECONDS = 1.5
JUMP_TILES = 20
MAX_CONTINUES = 2
CONTINUE_SECONDS = 2.0
"""Between presses, for the dialogue to go."""

# relative to the menu title's top left
LIST = (-208, 25, 268, 317)
"""The scrolling part of the menu (x1, y1, x2, y2)."""
LAYOUT_PATH = Path('config') / 'minigames.json'
TILE = (-7, -4, 218, 68)
"""A minigame's tile, relative to its emblem's top left."""
LOCKED_PIXELS = 15

_templates = {}


class MenuLayout:
    """Where each minigame is in the menu (``config/minigames.json``).
    Positions are relative to the title's top left, the list at the top."""

    def __init__(self, data: dict):
        self.order = list(data['order'])
        self.columns = int(data['columns'])
        self.pitch = int(data['row_pitch'])
        self.emblem_x = list(data['emblem_x'])
        self.emblem_y = int(data['emblem_y'])
        self.view_top = int(data['view_top'])
        self.view_height = int(data['view_height'])
        self.pad = int(data['content_pad'])
        self.bar_x = int(data['scrollbar_x'])
        self.track_top = int(data['track_top'])
        self.track_height = int(data['track_height'])

    @classmethod
    def load(cls, path=None) -> 'MenuLayout':
        path = Path(path) if path else Path(get_root()) / LAYOUT_PATH
        return cls(json.loads(path.read_text(encoding='utf8')))

    def place(self, name: str) -> Tuple[int, int]:
        """(row, column) of a minigame."""
        i = self.order.index(name)
        return i // self.columns, i % self.columns

    @property
    def rows(self) -> int:
        return -(-len(self.order) // self.columns)

    @property
    def max_scroll(self) -> int:
        return max(0, self.rows * self.pitch + self.pad - self.view_height)

    def emblem_at(self, name: str, scroll: int) -> Tuple[int, int]:
        """The emblem's top left (relative to the title) at ``scroll``."""
        row, col = self.place(name)
        return (self.emblem_x[col],
                self.emblem_y + row * self.pitch - scroll)

    def target(self, name: str) -> int:
        """The scroll that puts the minigame's row in the middle of the
        view."""
        row, _ = self.place(name)
        middle = self.pad + row * self.pitch + (self.pitch - 10) // 2
        return min(self.max_scroll, max(0, middle - self.view_height // 2))

    def showing(self, name: str, tile: int = 72) -> Tuple[int, int]:
        """The scrolls (lowest, highest) with the minigame's whole row in the
        view."""
        row, _ = self.place(name)
        top = self.pad + row * self.pitch
        lo = max(0, top + tile - self.view_height)
        return lo, min(self.max_scroll, top)

    def thumb(self, img, tx: int, ty: int) -> Optional[Tuple[int, int]]:
        """(top, height) of the scroll bar's thumb in a grey image, or None
        (no thumb: the whole list shows)."""
        x, y1 = tx + self.bar_x, ty + self.track_top
        y2 = y1 + self.track_height
        if img is None or x + 2 > img.shape[1] or y2 > img.shape[0] or \
                x < 2 or y1 < 0:
            return None
        light = numpy.median(img[y1:y2, x - 2:x + 3], axis=1) > THUMB_GREY
        best, run = None, None
        for i, on in enumerate(light):
            if on and run is None:
                run = i
            if run is not None and (not on or i == len(light) - 1):
                end = i + 1 if on else i
                if best is None or end - run > best[1]:
                    best = (run, end - run)
                run = None
        if best is None or best[1] < 10:
            return None
        return y1 + best[0], best[1]

    def scroll_of(self, top: int, height: int, ty: int) -> int:
        """How far down the list is, from the thumb's top."""
        travel = self.track_height - height
        if travel <= 0:
            return 0
        return round((top - ty - self.track_top) * self.max_scroll / travel)

    def thumb_move(self, height: int, by: int) -> int:
        """Pixels to drag the thumb to scroll ``by`` more."""
        if not self.max_scroll:
            return 0
        return round(by * (self.track_height - height) / self.max_scroll)


def load_template(name: str) -> numpy.ndarray:
    if name not in _templates:
        path = Path(get_root()) / 'data' / 'minigames' / f'{name}.npy'
        ensure_local(str(path))
        _templates[name] = numpy.load(str(path))
    return _templates[name]


def locate(img, name: str) -> Optional[Tuple[int, int]]:
    """Top left of a template in an image, or None."""
    tpl = load_template(name)
    if img is None or img.shape[0] < tpl.shape[0] or \
            img.shape[1] < tpl.shape[1]:
        return None
    scores = cv2.matchTemplate(img, tpl, cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, y) = cv2.minMaxLoc(scores)
    return (x, y) if score >= THRESHOLD else None


def is_locked(tile_bgra: numpy.ndarray) -> bool:
    """A tile whose requirements aren't met has them in red."""
    b, g, r = (tile_bgra[:, :, i].astype(int) for i in range(3))
    return int(((r > 180) & (g < 60) & (b < 60)).sum()) >= LOCKED_PIXELS


class Cooldowns:
    """When shared cooldowns end, per account."""

    def __init__(self, account: Optional[str], path=None):
        self.path = Path(path) if path else (
            Path(get_root()) / 'data' / 'teleports'
            / f'{account or "unknown"}.local.json')

    def _read(self) -> dict:
        try:
            return json.loads(self.path.read_text(encoding='utf8'))
        except (OSError, ValueError):
            return {}

    def left(self, name: str) -> float:
        return max(0.0, self._read().get(name, 0.0) - time.time())

    def start(self, name: str, seconds: float):
        data = self._read()
        data[name] = time.time() + seconds
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data), encoding='utf8')


class MinigameTeleport:

    def __init__(self, app, method: Method,
                 cooldowns: Optional[Cooldowns] = None,
                 layout: Optional[MenuLayout] = None):
        if not method.minigame:
            raise ValueError(f'{method.key}: not a minigame teleport')
        self.layout = layout or MenuLayout.load()
        if method.minigame not in self.layout.order:
            raise ValueError(f'{method.key}: {method.minigame} is not in '
                             f'{LAYOUT_PATH}')
        self.app = app
        self.client = app.client
        self.method = method
        self.cooldowns = cooldowns or Cooldowns(account_from_title(
            getattr(self.client, 'title', '')))
        self.state = 'tab'
        self.since = time.time()
        self.drags = 0
        self.tab_clicks = 0
        self.start: Optional[tuple] = None
        self.left_at = 0.0
        self.continues = 0
        self.continued_at = 0.0
        self.failed: Optional[str] = None

    @property
    def log(self):
        return self.client.logger

    def _position(self):
        x, y, z = self.client.gauges.minimap.gps.get_coordinates()
        return None if x == -1 else (int(x), int(y), int(z))

    def _fail(self, message: str) -> bool:
        self.failed = f'{self.method.key}: {message}'
        self.log.warning(f'Teleport {self.failed}')
        return False

    def _go(self, state: str):
        self.state, self.since = state, time.time()

    def _click(self, x1, y1, x2, y2):
        """Click a box given in client image coordinates."""
        ox, oy = self.client.get_bbox()[:2]
        self.client.screen.click_aoi(ox + x1, oy + y1, ox + x2, oy + y2,
                                     pause_before_click=True)

    def update(self):
        self.client.tabs.update()

    def step(self) -> Optional[bool]:
        if self.failed is not None:
            return False
        return getattr(self, f'_{self.state}')(time.time())

    def _tab(self, now):
        left = self.cooldowns.left('minigame')
        if left:
            return self._fail(f'on cooldown for {left:.0f}s')
        self._go('spell')
        return None

    def _find_spell(self) -> Optional[Tuple[int, int]]:
        img = self.client.img
        if img is None:
            return None
        h, w = img.shape[:2]
        ox, oy = w // 2, h // 3  # the side panel is bottom right
        at = locate(img[oy:, ox:], 'spell')
        return None if at is None else (at[0] + ox, at[1] + oy)

    def _spell(self, now):
        """Click the spell; open the magic tab first if it isn't showing.
        The magic tab is found from the inventory tab, in the same row (its
        own icon looks different on each spellbook)."""
        at = self._find_spell()
        if at is not None:
            x, y = at
            self._click(x + 4, y + 4, x + 17, y + 17)
            self._go('menu')
            return None
        if now - self.since < (TAB_SECONDS if self.tab_clicks else 0):
            return None
        inv = self.client.tabs.inventory
        if not inv.located:
            if now - self.since > TAB_SECONDS:
                return self._fail('the inventory tab was not found')
            return None
        if self.tab_clicks >= MAX_TAB_CLICKS:
            return self._fail('no Minigame Teleport spell showing (not on '
                              'the magic tab, or on cooldown)')
        self.tab_clicks += 1
        x1, y1, x2, y2 = inv.get_bbox()
        dx = MAGIC_TAB * (x2 - x1 + 1)
        self.client.screen.click_aoi(x1 + dx + 6, y1 + 6, x2 + dx - 6, y2 - 6,
                                     pause_before_click=True)
        self._go('spell')
        return None

    def _menu(self, now):
        img = self.client.img
        title = locate(img, 'title')
        if title is None:
            if now - self.since > MENU_SECONDS:
                return self._fail('the menu did not open')
            return None
        if now - self.since < SCROLL_SECONDS:
            return None  # let it settle (opening / scrolling)
        tx, ty = title
        x1, y1, x2, y2 = (tx + LIST[0], ty + LIST[1],
                          tx + LIST[2], ty + LIST[3])
        listing = img[y1:y2, x1:x2]
        lay, name = self.layout, self.method.minigame
        thumb = lay.thumb(img, tx, ty)
        scroll = 0 if thumb is None else lay.scroll_of(*thumb, ty)
        dx, dy = lay.emblem_at(name, scroll)
        tpl = load_template(name)
        th, tw = tpl.shape[:2]
        # where the layout says, give or take a few pixels, inside the view
        wx1, wy1 = max(x1, tx + dx - SLACK), max(y1, ty + dy - SLACK)
        wx2 = min(x2, tx + dx + tw + SLACK)
        wy2 = min(y2, ty + dy + th + SLACK)
        at = locate(img[wy1:wy2, wx1:wx2], name) \
            if wy2 - wy1 >= th and wx2 - wx1 >= tw else None
        if at is not None:
            ex, ey = at[0] + wx1, at[1] + wy1
            tile = self.client.original_img[
                max(y1, ey + TILE[1]):min(y2, ey + TILE[3]),
                ex + TILE[0]:ex + TILE[2]]
            if is_locked(tile):
                self.client.screen.press_key('esc')
                return self._fail('not unlocked on this account')
            self.start = self._position()
            self._click(ex + 6, ey + 6, ex + TILE[2] - 12,
                        min(ey + 56, y2 - 2))
            self.log.info(f'Teleport {self.method.key}: casting from '
                          f'{self.start}')
            self._go('leaving')
            return None
        target = lay.target(name)
        if thumb is None or self.drags >= MAX_DRAGS:
            self._save_debug(listing)
            self.client.screen.press_key('esc')
            return self._fail(
                f'not where the layout says (scroll {scroll}, wanted '
                f'{target}, {self.drags} drags' + (
                    ', no scroll bar)' if thumb is None else ')'))
        top, height = thumb
        lo, hi = lay.showing(name)
        aim = min(hi, max(lo, target + random.randint(-DRAG_JITTER,
                                                      DRAG_JITTER)))
        move = lay.thumb_move(height, aim - scroll)
        x = tx + lay.bar_x
        y = top + height // 2
        self.log.info(f'Teleport {self.method.key}: dragging the scroll bar '
                      f'{move:+d} px (scroll {scroll} -> {target})')
        self._drag(x, y, y + move)
        self.drags += 1
        self.since = now
        return None

    def _drag(self, x: int, y1: int, y2: int):
        """Drag (client image coordinates) from (x, y1) to (x, y2)."""
        ox, oy = self.client.get_bbox()[:2]
        screen = self.client.screen
        screen.mouse_to(ox + x + random.randint(-1, 1),
                        oy + y1 + random.randint(-3, 3))
        time.sleep(random.uniform(0.08, 0.15))
        pyautogui.mouseDown()
        time.sleep(random.uniform(0.08, 0.15))
        pyautogui.moveTo(ox + x + random.randint(-2, 2), oy + y2,
                         duration=random.uniform(0.2, 0.35))
        time.sleep(random.uniform(0.05, 0.1))
        pyautogui.mouseUp()

    def _save_debug(self, listing):
        """What the menu showed when the minigame wasn't found (the client's
        own image), for a look afterwards: ``data/debug/``."""
        try:
            d = Path(get_root()) / 'data' / 'debug'
            d.mkdir(parents=True, exist_ok=True)
            stem = (f'minigame_{self.method.minigame}_'
                    f'{time.strftime("%Y%m%d-%H%M%S")}')
            cv2.imwrite(str(d / f'{stem}_list.png'), listing)
            cv2.imwrite(str(d / f'{stem}_client.png'),
                        self.client.original_img)
            self.log.info(f'Teleport {self.method.key}: saved {d / stem}_*.png')
        except Exception as e:     # (never in the way of the teleport)
            self.log.warning(f'Teleport {self.method.key}: no debug image: {e}')

    def _continue_showing(self) -> bool:
        """"Click here to continue" in the chat box (bottom left)."""
        img = self.client.img
        if img is None:
            return False
        h, w = img.shape[:2]
        return locate(img[h // 2:, :w // 2], 'continue') is not None

    def _leaving(self, now):
        pos, start = self._position(), self.start
        if pos is not None and start is not None and not self.left_at and (
                pos[2] != start[2] or max(abs(pos[0] - start[0]),
                                          abs(pos[1] - start[1]))
                > JUMP_TILES):
            self.left_at = now
            self.cooldowns.start('minigame', self.method.cooldown)
        if self.left_at:
            if now - self.left_at < SETTLE_SECONDS:
                return None
            if pos is None or self.method.landing_point(pos) is None:
                return self._fail(f'landed at {pos}, not near '
                                  f'{self.method.lands.get("tiles")}')
            self.log.info(f'Teleport {self.method.key}: landed at {pos}')
            return True
        if (self.continues < MAX_CONTINUES
                and now - self.continued_at > CONTINUE_SECONDS
                and self._continue_showing()):
            self.client.screen.press_key('space')
            self.continues += 1
            self.continued_at = self.since = now
            self.log.info(f'Teleport {self.method.key}: continued the '
                          f'dialogue ({self.continues})')
            return None
        if now - self.since > LAND_SECONDS:
            why = (' (is "Switch to world?" set to "don\'t ask again"?)'
                   if self.continues else '')
            return self._fail(f'no teleport within {LAND_SECONDS:.0f}s '
                              f'(at {pos}){why}')
        self.app.msg.append(f'casting {self.method.key}')
        return None
