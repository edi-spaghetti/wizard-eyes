"""A shop's window: found by the "Value check:" label in its bottom bar (the
same in every shop), its slots' stock read with the bank's digit font.

Geometry measured on vm10 (1:1 client, Jatix's Herblore Shop, 2026-12-21):
the first row of slots only (no shop with a second row seen yet). Stock is
the yellow number in a slot's top left, like a bank slot's quantity.

:class:`ShopBuy` clicks one slot (left click; the naughty profile's Menu
Entry Swapper makes that "Buy 50") once the mouse-over text names the item,
and expects the stock to drop."""
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy

from .file_path_utils import ensure_local, get_root
from .game_objects.bank.quantity import TEXT_BOX, read_quantity
from .teleports import name_matches

Box = Tuple[int, int, int, int]

DATA = 'shop'
ANCHOR = 'value_check'
"""``data/shop/value_check.npy``: the "Value check:" label (BGR), its top
left is the origin every box below is relative to."""
THRESHOLD = 0.9
"""Score where it's open (1.0 measured; 0.21-0.23 on other screens)."""

FIRST_SLOT = (32, -226)
"""Top left of the first slot (where its stock text starts)."""
PITCH = 47
COLUMNS = 9
"""Slots in the first row (room for 9; Jatix's has 7)."""
ICON = (4, 6, 30, 30)
"""The item's picture in a slot, from the slot's top left (inclusive)."""
CLOSE = (431, -260, 451, -240)
"""The close X."""

BUY_SECONDS = 3.0
"""A buy shows in the stock within this long (a tick or two)."""
HOVER_SECONDS = 1.5
TEXT_LAG = 0.25
"""The mouse-over text is read this long after the mouse got there."""
MAX_TRIES = 2

_cache: Dict[str, Optional[numpy.ndarray]] = {}


def template(name: str) -> Optional[numpy.ndarray]:
    if name not in _cache:
        path = Path(get_root()) / 'data' / DATA / f'{name}.npy'
        ensure_local(str(path))
        _cache[name] = numpy.load(str(path)) if path.exists() else None
    return _cache[name]


def find_anchor(bgr: numpy.ndarray, anchor: numpy.ndarray
                ) -> Optional[Tuple[int, int]]:
    """Top left of the anchor in ``bgr`` (BGR), or None."""
    if bgr.shape[0] < anchor.shape[0] or bgr.shape[1] < anchor.shape[1]:
        return None
    m = cv2.matchTemplate(bgr, anchor, cv2.TM_CCOEFF_NORMED)
    # flat patches give +-inf (2026-12-22: snow passed as the chat tab)
    m = numpy.nan_to_num(m, nan=0, posinf=0, neginf=0)
    _, score, _, (x, y) = cv2.minMaxLoc(m)
    return (x, y) if score >= THRESHOLD else None


class Shop:
    """Call :meth:`update` once a frame while it matters (nothing is read
    otherwise). Boxes are client image coordinates, inclusive."""

    def __init__(self, client):
        self.client = client
        self.origin: Optional[Tuple[int, int]] = None
        """Top left of the anchor while open, else None."""

    @property
    def open(self) -> bool:
        return self.origin is not None

    def _bgr(self) -> Optional[numpy.ndarray]:
        self.client.img     # this frame's images
        img = self.client.original_img
        return None if img is None else img[:, :, :3]

    def update(self) -> bool:
        """Whether a shop is open. Where it was last is checked first (the
        window doesn't move while open); else the middle of the screen."""
        img = self._bgr()
        anchor = template(ANCHOR)
        if img is None or anchor is None:
            self.origin = None
            return False
        ah, aw = anchor.shape[:2]
        if self.origin is not None:
            x, y = self.origin
            pad = 4
            y1, x1 = max(0, y - pad), max(0, x - pad)
            found = find_anchor(img[y1:y + ah + pad, x1:x + aw + pad],
                                anchor)
            if found is not None:
                self.origin = (x1 + found[0], y1 + found[1])
                return True
        h, w = img.shape[:2]
        y0, x0 = h // 8, w // 8
        found = find_anchor(img[y0:h * 7 // 8, x0:w * 7 // 8], anchor)
        self.origin = None if found is None else (x0 + found[0],
                                                  y0 + found[1])
        return self.open

    def local_box(self, rel: Box) -> Box:
        ox, oy = self.origin
        x1, y1, x2, y2 = rel
        return ox + x1, oy + y1, ox + x2, oy + y2

    def slot_origin(self, i: int) -> Tuple[int, int]:
        if not 0 <= i < COLUMNS:
            raise ValueError(f'shop slot {i}: only the first row is known')
        return FIRST_SLOT[0] + PITCH * i, FIRST_SLOT[1]

    def icon_box(self, i: int) -> Box:
        sx, sy = self.slot_origin(i)
        x1, y1, x2, y2 = ICON
        return self.local_box((sx + x1, sy + y1, sx + x2, sy + y2))

    def close_box(self) -> Box:
        return self.local_box(CLOSE)

    def stock(self, i: int) -> Optional[int]:
        """The slot's stock; None if not open or not readable (no number:
        sold out shows "0" in the game, so None is never "none left")."""
        img = self._bgr()
        if img is None or not self.open:
            return None
        sx, sy = self.slot_origin(i)
        x1, y1, x2, y2 = self.local_box((sx + TEXT_BOX[0], sy + TEXT_BOX[1],
                                         sx + TEXT_BOX[2], sy + TEXT_BOX[3]))
        return read_quantity(img[y1:y2 + 1, x1:x2 + 1])

    def global_box(self, box: Box) -> Box:
        return self.client.globalise(*box)

    def hover(self, box: Box, click: bool = False):
        x1, y1, x2, y2 = self.global_box(box)
        self.client.screen.click_aoi(x1, y1, x2, y2, click=click,
                                     pause_before_click=click)

    def close(self):
        x1, y1, x2, y2 = self.global_box(self.close_box())
        self.client.screen.click_aoi(x1 + 3, y1 + 3, x2 - 3, y2 - 3,
                                     pause_before_click=True)


def buy_text(text: str, names: List[str]) -> bool:
    """Mouse-over text of a buy (left click) of one of ``names``. The item's
    name can come back unread ('Buy50 3moreoptions |  |  |  | ', the mixer on
    vm10 2026-12-28): a buy with no name read at all counts too; the slot
    is where the located window says, and the stock has to drop."""
    text = text or ''
    parts = text.split('|')
    if 'buy' not in parts[0].lower():
        return False
    return name_matches(text, names) or not ''.join(parts[1:]).strip()


class ShopBuy:
    """Buy from one slot with a left click. Call :meth:`step` every frame
    (after :meth:`Shop.update`): None while working, True once the stock
    dropped, False on failure (``failed`` says why).

    Expectations: the mouse-over text says "Buy ... <name>" before the
    click; the stock drops within :data:`BUY_SECONDS`. Tried twice."""

    def __init__(self, app, shop: Shop, slot: int, names: List[str]):
        self.app = app
        self.client = app.client
        self.shop = shop
        self.slot = slot
        self.names = names
        self.before: Optional[int] = None
        self.after: Optional[int] = None
        self.hovered_at = 0.0
        self.clicked_at = 0.0
        self.tries = 0
        self.failed: Optional[str] = None

    @property
    def log(self):
        return self.client.logger

    def _fail(self, why: str) -> bool:
        self.failed = why
        self.log.warning(f'Shop buy: {why}')
        return False

    def step(self) -> Optional[bool]:
        if not self.shop.open:
            return self._fail('the shop is not open')
        stock = self.shop.stock(self.slot)
        now = time.time()
        if self.clicked_at:
            if stock is not None and stock < self.before:
                self.after = stock
                self.log.info(f'Shop buy: {self.names[0]} stock '
                              f'{self.before} -> {stock}')
                return True
            if now - self.clicked_at < BUY_SECONDS:
                return None
            self.clicked_at = 0.0
            if self.tries >= MAX_TRIES:
                return self._fail(f'stock of {self.names[0]} stayed at '
                                  f'{stock} after {self.tries} clicks '
                                  '(inventory full? no coins?)')
        if stock is None:
            return None     # covered by the mouse for a moment
        if stock == 0:
            return self._fail(f'{self.names[0]} sold out')
        box = self.shop.icon_box(self.slot)
        inside = self.app.client.screen.mouse_xy
        gx1, gy1, gx2, gy2 = self.shop.global_box(box)
        over = gx1 <= inside[0] <= gx2 and gy1 <= inside[1] <= gy2
        if not over:
            self.shop.hover(box)
            self.hovered_at = now
            return None
        if now - self.hovered_at < TEXT_LAG:
            return None     # the text may still be the last spot's
        text = self.client.mouse_options.state or ''
        if not buy_text(text, self.names):
            if now - self.hovered_at > HOVER_SECONDS:
                return self._fail(f'mouse text {text!r} over slot '
                                  f'{self.slot}, not buying '
                                  f'{self.names[0]}')
            return None
        self.before = stock
        self.tries += 1
        self.shop.hover(box, click=True)
        self.clicked_at = time.time()
        return None
