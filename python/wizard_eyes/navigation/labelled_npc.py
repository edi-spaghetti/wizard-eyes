"""An NPC found on screen by its RuneLite NPC id label (the NPC Indicators
plugin's "show id", on in our naughty profile): white digits drawn on the
NPC's body. For NPCs that wander, where a map position isn't enough.

Each id needs a label template ``data/npc_labels/<id>.npy`` (a white mask,
cut from a live capture). Matched against the client image's white pixels:
1.0 where the label is, at most 0.64 elsewhere (vm10 captures 2026-12-21,
other NPCs' labels, chat and mouse text on screen)."""
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy

from ..file_path_utils import ensure_local, get_root
from ..game_entities.entity import GameEntity
from ..interactions import UseOption

Box = Tuple[int, int, int, int]

DATA = 'npc_labels'
THRESHOLD = 0.85
WHITE = 225
"""All of B, G and R above this: label text."""
SEARCH_SECONDS = 0.3
"""Searched at most this often (the whole screen is ~20-40 ms)."""
LOCAL = 160
"""Seen recently: searched this far around the last find first."""
KEEP_SECONDS = 1.0
"""Not seen (the mouse covering the label): the last box for this long."""
BODY = (-12, -10, 6, 12)
"""The box clicked, from the label's top left / bottom right: the label is
drawn on the middle of the body."""

_cache: Dict[str, Optional[numpy.ndarray]] = {}


def label_template(npc_id: int) -> Optional[numpy.ndarray]:
    key = str(npc_id)
    if key not in _cache:
        path = Path(get_root()) / 'data' / DATA / f'{key}.npy'
        ensure_local(str(path))
        _cache[key] = (numpy.load(str(path)).astype(numpy.uint8) * 255
                       if path.exists() else None)
    return _cache[key]


def white_mask(bgr: numpy.ndarray) -> numpy.ndarray:
    return (bgr[:, :, :3].min(axis=2) > WHITE).astype(numpy.uint8) * 255


def find_label(bgr: numpy.ndarray, label: numpy.ndarray
               ) -> Optional[Tuple[int, int]]:
    """Top left of the label in ``bgr``, or None."""
    if bgr.shape[0] < label.shape[0] or bgr.shape[1] < label.shape[1]:
        return None
    m = cv2.matchTemplate(white_mask(bgr), label, cv2.TM_CCOEFF_NORMED)
    m = numpy.nan_to_num(m, nan=0, posinf=0, neginf=0)
    _, score, _, (x, y) = cv2.minMaxLoc(m)
    return (x, y) if score >= THRESHOLD else None


class LabelledNPC(GameEntity):
    """Its box follows the label on screen; :attr:`seen` says whether the
    label was found (recently)."""

    def __init__(self, app, npc_id: int, tile=(0, 0, 0)):
        super().__init__('npc', (0, 0), app.client, app.client)
        self.npc_id = npc_id
        self.set_global_coordinates(*tile)
        self.label = label_template(npc_id)
        self._box: Optional[Box] = None
        """Client image coordinates."""
        self._seen_at = 0.0
        self._searched_at = 0.0
        self._frame = None

    @property
    def seen(self) -> bool:
        return self._box is not None and \
            time.time() - self._seen_at < KEEP_SECONDS

    def search(self):
        """Look for the label in this frame (throttled)."""
        img = self.client.original_img
        now = time.time()
        if img is None or self.label is None or img is self._frame or \
                now - self._searched_at < SEARCH_SECONDS:
            return
        self._frame, self._searched_at = img, now
        lh, lw = self.label.shape[:2]
        found = None
        if self.seen:
            x1, y1, _, _ = self._box
            x1 -= BODY[0]
            y1 -= BODY[1]
            ox, oy = max(0, x1 - LOCAL), max(0, y1 - LOCAL)
            hit = find_label(img[oy:y1 + lh + LOCAL, ox:x1 + lw + LOCAL],
                             self.label)
            if hit is not None:
                found = (ox + hit[0], oy + hit[1])
        if found is None:
            found = find_label(img, self.label)
        if found is not None:
            x, y = found
            self._box = (x + BODY[0], y + BODY[1],
                         x + lw + BODY[2], y + lh + BODY[3])
            self._seen_at = now

    def get_bbox(self):
        self.search()
        if self.seen:
            return tuple(self.client.globalise(*self._box))
        return super().get_bbox()


TRADE_SECONDS = 8.0
"""A Trade click walks over first: the shop opens within this long."""
FIND_SECONDS = 6.0
MAX_TRIES = 3


class OpenShop:
    """Find a (wandering) shopkeeper by id label and open their shop.
    Call :meth:`step` every frame: None while working, True once
    ``shop.update()`` says open, False on failure (``failed``).

    Expectations: the label is on screen within :data:`FIND_SECONDS`; after
    a Trade click (left click or the menu, see :class:`UseOption`) the shop
    opens within :data:`TRADE_SECONDS`. Tried :data:`MAX_TRIES` times (the
    NPC can walk off from under the mouse)."""

    def __init__(self, app, shop, npc_id: int, names: List[str],
                 option: str = 'Trade'):
        self.app = app
        self.client = app.client
        self.shop = shop
        self.npc = LabelledNPC(app, npc_id)
        self.names = names
        self.option = option
        self.use: Optional[UseOption] = None
        self.started = time.time()
        self.clicked_at = 0.0
        self.tries = 0
        self.failed: Optional[str] = None

    @property
    def log(self):
        return self.client.logger

    def _fail(self, why: str) -> bool:
        self.failed = why
        self.log.warning(f'Open shop: {why}')
        return False

    def step(self) -> Optional[bool]:
        if self.shop.update():
            return True
        now = time.time()
        if self.npc.label is None:
            return self._fail(f'no label template for NPC {self.npc.npc_id}')
        if self.clicked_at:
            if now - self.clicked_at < TRADE_SECONDS:
                return None
            self.clicked_at, self.use = 0.0, None
            if self.tries >= MAX_TRIES:
                return self._fail(f'{self.names[0]}\'s shop did not open '
                                  f'after {self.tries} clicks')
            self.started = now
        # a right-click menu open on the NPC covers its label
        in_menu = self.use is not None and (
            self.use.menu_at or self.npc.context_menu is not None)
        if not in_menu:
            self.npc.search()
            if not self.npc.seen:
                if now - self.started > FIND_SECONDS:
                    return self._fail(f'{self.names[0]} (id '
                                      f'{self.npc.npc_id}) not on screen')
                return None
            self.started = now
        if self.use is None:
            self.tries += 1
            self.use = UseOption(self.app, self.npc, self.option, self.names)
        result = self.use.step()
        if result is False:
            self.use = None
            if self.tries >= MAX_TRIES:
                return self._fail(f'no {self.option!r} on {self.names[0]}')
            return None
        if result:
            self.clicked_at = time.time()
        return None
