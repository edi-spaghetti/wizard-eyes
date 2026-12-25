"""RuneLite's XP Tracker box on the game screen: the skill last trained, its
icon and its experience ("2,189"), shown a while after each gain, then
faded out (the XP Tracker plugin's on-screen box; the "good" profile hand
play uses, user 2026-12-18).

Found by its border's two rows of one exact colour (top and bottom; the
sides blur when stretched), the number read with the font's glyphs (the
grid info's, :mod:`wizard_eyes.glyphs`), the skill told by its icon (the
wiki's skill icons, ``data/gauges/xp_icons/<skill>.npy``, BGRA) drawn
``scale`` times its size. On vm12's frames: Magic 2,189, Prayer 10,313,
Firemaking 20,520; icon match 0.92-0.94, the next skill 0.43 at most.
"""
import os
import re
import time
from typing import Dict, Optional, Tuple

import cv2
import numpy

from .file_path_utils import ensure_local, get_root
from .grid_text import white_text

Box = Tuple[int, int, int, int]

BORDER_BGR = (60, 73, 81)
"""The box's top and bottom rows: one exact colour (sides blur)."""
BORDER_SLACK = 3
WIDTH_1X = (100, 160)
"""The box's width in the game's own pixels (126 on vm12)."""
HEIGHT_1X = (28, 44)
"""Its height (35.5)."""
HEIGHT_AT_1X = 35.5
"""Its height in the game's own pixels: the box found says how big the game
is drawn (user, 2026-12-25: 1.3 times, not the profile's 2.0, on the
phone-size screen: RuneLite stretches less when the window is small)."""
ICON_MATCH = 0.75
"""The least icon score (0.92-0.94 right, 0.43 at most wrong)."""
GLYPH_DISTANCE = 8.0
"""Digits read by the grid font's glyphs farther than this are dropped
(4.5 for most, 6.8 for a 9 next to the progress bar's shade)."""
NUMBER = re.compile(r'^\d{1,3}(,\d{3})*$')
SEARCH = (0.0, 0.0, 1.0, 0.6)
"""Where the box can be (shares of the picture): RuneLite's top overlays."""
SEARCH_EVERY = 2.0
"""Seconds between searches while it was never found."""
SKILLS = ('attack', 'strength', 'defence', 'ranged', 'prayer', 'magic',
          'runecraft', 'hitpoints', 'crafting', 'mining', 'smithing',
          'fishing', 'cooking', 'firemaking', 'woodcutting', 'agility',
          'herblore', 'thieving', 'fletching', 'slayer', 'farming',
          'construction', 'hunter', 'sailing')


def icon_path(skill: str) -> str:
    return os.path.join(get_root(), 'data', 'gauges', 'xp_icons', f'{skill}.npy')


def _runs(row: numpy.ndarray, least: int):
    out, start = [], None
    for x, v in enumerate(list(row) + [False]):
        if v and start is None:
            start = x
        elif not v and start is not None:
            if x - start >= least:
                out.append((start, x - 1))
            start = None
    return out


def border_rows(bgr: numpy.ndarray) -> numpy.ndarray:
    d = numpy.abs(bgr[..., :3].astype(numpy.int16) - numpy.array(BORDER_BGR, numpy.int16))
    return d.max(axis=2) <= BORDER_SLACK


def find_box(bgr: numpy.ndarray, scale: float = 1.0,
             smallest: Optional[float] = None) -> Optional[Box]:
    """The box (x1, y1, x2, y2: its top and bottom border rows) in the
    picture, or None. ``smallest``: the game may be drawn smaller than
    ``scale`` times, down to this."""
    low = scale if smallest is None else min(scale, smallest)
    near = border_rows(bgr)
    least = int(WIDTH_1X[0] * low)
    ys = numpy.where(near.sum(axis=1) >= least)[0]
    rows = {int(y): _runs(near[y], least) for y in ys}
    lo, hi = HEIGHT_1X[0] * low, HEIGHT_1X[1] * scale
    for y1 in rows:
        for y2 in rows:
            if not lo <= y2 - y1 <= hi:
                continue
            for a1, b1 in rows[y1]:
                for a2, b2 in rows[y2]:
                    if abs(a1 - a2) <= 3 and abs(b1 - b2) <= 3 and \
                            b1 - a1 <= WIDTH_1X[1] * scale:
                        return a1, y1, b1, y2
    return None


def showing(bgr: numpy.ndarray, box: Box) -> bool:
    """The box is there now, unfaded (both border rows exact)."""
    x1, y1, x2, y2 = box
    if y2 >= bgr.shape[0] or x2 >= bgr.shape[1]:
        return False
    span = x2 - x1 + 1
    for y in (y1, y2):
        if border_rows(bgr[y:y + 1, x1:x2 + 1]).sum() < 0.9 * span:
            return False
    return True


class XpBox:

    def __init__(self, scale: float = 1.0, glyphs=None,
                 icons: Optional[Dict[str, numpy.ndarray]] = None):
        """``glyphs``: a :class:`wizard_eyes.glyphs.GlyphReader` of the
        overlay font at this size (the grid info's); ``icons``: BGRA skill
        icons by skill (default: ``data/gauges/xp_icons``)."""
        self.profile_scale = scale
        self.scale = scale
        """How big the game is drawn: the profile's until the box is found,
        then from the box's height."""
        self.glyphs = glyphs
        self.box: Optional[Box] = None
        self.searched = 0.0
        self.originals = icons if icons is not None else self._load_icons()
        self.icons: dict = {}
        self.icons_scale = None
        self.shape = None
        """The picture's size the box was found in (another: looked for again)."""
        self._icons_for(scale)
        self._skill_seen: Tuple[bytes, Optional[str]] = (b'', None)

    def _icons_for(self, scale: float):
        """:attr:`icons`: the skill icons drawn ``scale`` times their size."""
        key = round(scale, 2)
        if key == self.icons_scale:
            return
        self.icons_scale = key
        self.icons = {}
        for skill, a in self.originals.items():
            t = cv2.resize(a, None, fx=key, fy=key,
                           interpolation=cv2.INTER_NEAREST if key == int(key) else cv2.INTER_LINEAR)
            m = (t[..., 3] > 128).astype(numpy.uint8) * 255
            self.icons[skill] = (t[..., :3].copy(), cv2.merge([m, m, m]))

    @staticmethod
    def _load_icons() -> Dict[str, numpy.ndarray]:
        out = {}
        for s in SKILLS:
            p = icon_path(s)
            try:
                ensure_local(p)
                out[s] = numpy.load(p)
            except (OSError, ValueError):
                continue
        return out

    def read(self, bgr: numpy.ndarray) -> Optional[Tuple[str, int]]:
        """(skill, experience) when the box shows now, else None."""
        if self.box is not None and bgr.shape[:2] != self.shape:
            self.box = None         # (the window changed size)
        if self.box is None:
            now = time.monotonic()
            if now - self.searched < SEARCH_EVERY:
                return None
            self.searched = now
            h, w = bgr.shape[:2]
            sx1, sy1, sx2, sy2 = (int(SEARCH[0] * w), int(SEARCH[1] * h),
                                  int(SEARCH[2] * w), int(SEARCH[3] * h))
            found = find_box(bgr[sy1:sy2, sx1:sx2], self.profile_scale, smallest=1.0)
            if found is None:
                return None
            x1, y1, x2, y2 = found
            self.box = (x1 + sx1, y1 + sy1, x2 + sx1, y2 + sy1)
            self.shape = bgr.shape[:2]
            self.scale = (y2 - y1) / HEIGHT_AT_1X
            self._icons_for(self.scale)
        if not showing(bgr, self.box):
            return None
        xp = self.number(bgr)
        if xp is None:
            return None
        skill = self.skill(bgr)
        return (skill, xp) if skill else None

    def number(self, bgr: numpy.ndarray) -> Optional[int]:
        if self.glyphs is None:
            return None
        x1, y1, x2, y2 = self.box
        h = y2 - y1
        crop = bgr[y1 + 2:y1 + int(h * 0.62), x1 + int((x2 - x1) * 0.45):x2 - 2]
        text, worst = self.glyphs.read(white_text(crop, 120), allowed='0123456789,')
        if worst > GLYPH_DISTANCE or not NUMBER.match(text):
            return None
        return int(text.replace(',', ''))

    def skill(self, bgr: numpy.ndarray) -> Optional[str]:
        x1, y1, x2, y2 = self.box
        crop = numpy.ascontiguousarray(bgr[y1:y2 + 1, x1:x1 + int(44 * self.scale), :3])
        key = crop.tobytes()
        if key == self._skill_seen[0]:
            return self._skill_seen[1]
        best, name = 0.0, None
        for s, (t, m) in self.icons.items():
            if t.shape[0] > crop.shape[0] or t.shape[1] > crop.shape[1]:
                continue
            r = cv2.matchTemplate(crop, t, cv2.TM_CCOEFF_NORMED, mask=m)
            r[~numpy.isfinite(r)] = 0
            v = float(r.max())
            if v > best:
                best, name = v, s
        name = name if best >= ICON_MATCH else None
        self._skill_seen = (key, name)
        return name
