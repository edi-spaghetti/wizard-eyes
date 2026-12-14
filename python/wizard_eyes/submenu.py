"""Right-click submenus: a menu line ending in ">" opens a second menu beside
it while the mouse is over it, e.g. jewellery's "Rub >" in the inventory
lists the teleport destinations (seen 2026-12-14). Picking one there
teleports at once, without the chat dialogue that clicking "Rub" opens.

    use = SubmenuOption(app, icon, 'Rub', ['Ring of dueling(3)', ...],
                        'Castle Wars')
    ...  # every frame:
    result = use.step()   # None: working on it, True: clicked, False: failed

Steps and their expectations: right-click the target, the menu shows a line
reading the option and one of the names (white option, orange name); hover
it, a submenu (the menus' background colour, outside the menu) opens beside
it within ``SUBMENU_SECONDS``; one of its white lines reads ``choice``. The
mouse goes sideways into the submenu first (going straight down-left would
pass over the next line of the menu and close the submenu), then onto the
line, and clicks. Anything else: mouse off the menu, tried once more, then
failed. Needs ``client.ocr``.
"""
import random
import re
import time
from typing import List, Optional, Tuple

import cv2
import numpy

from .screen_text import colour_mask, menu_line, pick, read
from .teleports import name_matches

BG_BGR = (71, 84, 93)
"""Background colour of all menus (``RightClickMenu.BG_COLOUR``)."""
MENU_SECONDS = 2.5
SETTLE = (0.35, 0.6)
"""Pause after the menu opens / after hovering the option line."""
SUBMENU_SECONDS = 2.0
MAX_TRIES = 2
SEARCH = (320, 40, 160)
"""Where a submenu is looked for: this far left / right of the menu, above
the option line, below it (pixels)."""
LINE_PITCH = 15
"""Pixels from one menu line to the next."""
MIN_AREA = 1500
"""Fewest background pixels a submenu has (4 lines of ~110 x 15)."""

Box = Tuple[int, int, int, int]


def find_submenu(img: numpy.ndarray, menu: Box) -> Optional[Box]:
    """The biggest patch of menu background outside ``menu`` (x1, y1, x2,
    y2 in ``img`` coordinates): the submenu's text area, or None."""
    bgr = img[..., :3]
    mask = cv2.inRange(bgr, BG_BGR, BG_BGR)
    x1, _, x2, _ = menu
    mask[:, max(0, x1 - 1):x2 + 2] = 0
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    best = None
    for k in range(1, n):
        x, y, w, h, area = stats[k]
        if area >= MIN_AREA and (best is None or area > best[4]):
            best = (x, y, w, h, area)
    if best is None:
        return None
    x, y, w, h, _ = best
    return int(x), int(y), int(x + w - 1), int(y + h - 1)


def option_mask(img: numpy.ndarray) -> numpy.ndarray:
    """An option's text: white, or yellow while the mouse is over it."""
    return colour_mask(img, 'white') | colour_mask(img, 'yellow')


def option_text(ocr, img: numpy.ndarray) -> str:
    """A menu line's option, without a submenu's trailing ">" (which OCR
    can read as a digit or letter: "Rub 5", vm10 2026-12-14)."""
    return re.sub(r'(\s*[>»]|\s+\S)\s*$', '', read(ocr, option_mask(img)))


def submenu_lines(img: numpy.ndarray, box: Box) -> List[Box]:
    """Boxes of the text lines in a submenu (top to bottom). Menu lines
    are LINE_PITCH apart; letters with tails touch the next line's caps
    ("Barbarian Outpost" over "Corporeal Beast"), so the box is cut at
    that pitch rather than at blank rows. Lines with no text are left
    out."""
    x1, y1, x2, y2 = box
    n = max(1, round((y2 - y1 + 1) / LINE_PITCH))
    pitch = (y2 - y1 + 1) / n
    rows = []
    for k in range(n):
        a, b = y1 + round(k * pitch), y1 + round((k + 1) * pitch) - 1
        if option_mask(img[a:b + 1, x1:x2 + 1]).any():
            rows.append((x1, a, x2, b))
    return rows


class SubmenuOption:

    def __init__(self, app, target, option: str, names: List[str],
                 choice: str):
        self.app = app
        self.client = app.client
        self.target = target
        self.option = option
        self.names = names
        self.choice = choice
        self.state = 'open'
        self.since = time.time()
        self.wait_until = 0.0
        self.tries = 0
        self.menu: Optional[Box] = None
        self.line: Optional[Box] = None
        self.failed: Optional[str] = None

    @property
    def log(self):
        return self.client.logger

    def _go(self, state: str, now: float):
        self.state, self.since = state, now
        self.wait_until = now + random.uniform(*SETTLE)

    def _fail(self, message: str) -> Optional[bool]:
        """Mouse off the menus; once more from the start, then give up."""
        box = self.menu
        if box is not None:
            x1, y1, x2, y2 = box
            cx1, cy1, cx2, cy2 = self.client.get_bbox()
            x = x2 + 40 if x2 + 40 < cx2 else x1 - 40
            self.client.screen.mouse_to(x, max(cy1 + 5, y1 - 40))
        if self.tries < MAX_TRIES:
            self.log.warning(f'Submenu {self.option!r} > {self.choice!r}: '
                             f'{message}; trying again')
            self.menu = None
            self.state, self.since = 'open', time.time()
            return None
        self.failed = message
        self.log.warning(f'Submenu {self.option!r} > {self.choice!r}: '
                         f'{message}')
        return False

    def step(self) -> Optional[bool]:
        if self.failed is not None:
            return False
        if self.client.ocr is None:
            self.failed = 'needs OCR'
            return False
        now = time.time()
        if now < self.wait_until:
            return None
        return getattr(self, f'_{self.state}')(now)

    def _open(self, now) -> Optional[bool]:
        if self.app._right_click(self.target):
            self.tries += 1
            self._go('menu', now)
        return None

    def _menu(self, now) -> Optional[bool]:
        self.target.update_context_menu()
        menu = self.target.context_menu
        if menu is not None and menu.located and menu.items:
            # (known from now on: a failure moves the mouse off it)
            self.menu = tuple(menu.get_bbox())
            imgs = [self.client.get_img_at(i.get_bbox(),
                                           mode=self.client.BGRA)
                    for i in menu.items]
            texts = [option_text(self.client.ocr, i) for i in imgs]
            k = menu_line(texts, self.option)
            if k is not None:
                name = read(self.client.ocr, colour_mask(imgs[k], 'orange'))
                if name_matches(name, self.names):
                    self.line = tuple(menu.items[k].get_bbox())
                    self.client.screen.mouse_to_object(menu.items[k])
                    self._go('submenu', now)
                    return None
            if now - self.since > MENU_SECONDS:
                return self._fail(f'no {self.option!r} line in the menu '
                                  f'({texts})')
            return None
        if now - self.since > MENU_SECONDS:
            return self._fail('no menu opened')
        return None

    def _submenu(self, now) -> Optional[bool]:
        mx1, my1, mx2, my2 = self.menu
        lx1, ly1, lx2, ly2 = self.line
        sx, top, bottom = SEARCH
        cx1, cy1, cx2, cy2 = self.client.get_bbox()
        area = (max(cx1, mx1 - sx), max(cy1, ly1 - top),
                min(cx2, mx2 + sx), min(cy2, ly2 + bottom))
        img = self.client.get_img_at(area, mode=self.client.BGRA)
        box = None
        if img is not None and img.size:
            ax, ay = area[0], area[1]
            box = find_submenu(img, (mx1 - ax, my1 - ay, mx2 - ax, my2 - ay))
        if box is None:
            if now - self.since > SUBMENU_SECONDS:
                return self._fail(f'no submenu beside {self.option!r}')
            return None
        rows = submenu_lines(img, box)
        texts = [option_text(self.client.ocr, img[y1:y2 + 1, x1:x2 + 1])
                 for x1, y1, x2, y2 in rows]
        k = menu_line(texts, self.choice)
        if k is None:
            k = pick(texts, self.choice)
        if k is None:
            return self._fail(f'no {self.choice!r} in the submenu ({texts})')
        x1, y1, x2, y2 = rows[k]
        x1, x2 = x1 + area[0], x2 + area[0]
        y1, y2 = y1 + area[1], y2 + area[1]
        # sideways first, along the option's line, into the submenu
        side_x = x2 - 10 if x2 < mx1 else x1 + 10
        self.client.screen.mouse_to(side_x, (ly1 + ly2) // 2)
        time.sleep(random.uniform(.1, .25))
        self.client.screen.click_aoi(x1 + 6, y1 + 1, x2 - 6, y2 - 1,
                                     pause_before_click=True)
        self.log.info(f'Submenu {self.option!r} > {texts[k]!r} at '
                      f'{(x1, y1, x2, y2)} (submenu {texts}, menu '
                      f'{self.menu}, option line {self.line})')
        self.state = 'done'
        return True

    def _done(self, now) -> Optional[bool]:
        return True
