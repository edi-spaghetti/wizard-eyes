"""Read the World Location plugin's grid info ("Tile x, y, z") with OCR.

The template reader (``game_objects/gauges/grid_info.py``) needs the overlay
drawn 1:1 in RuneLite's default font, as in the "naughty" profile. This one
works at any size, e.g. with the Stretched Mode plugin on (the "good"
profile): it finds the line starting "Tile" anywhere on the client once
(RuneLite overlays can be dragged almost anywhere), then reads just that line
every time; if the line is lost it looks again near where it was first (the
box shifts a little as the overlays above it change), then everywhere.
"""
import re
import time
from typing import Optional, Tuple

import cv2
import numpy

from .route_log import plausible

Tile = Tuple[int, int, int]
BBox = Tuple[int, int, int, int]

TILE = re.compile(r'(\d{3,5})\s*[,.]\s*(\d{3,5})\s*[,.]\s*(\d)\b')
SEARCH = (0.0, 0.0, 1.0, 1.0)
"""Where the grid info box can be, as shares of the client (x1, y1, x2, y2):
anywhere (user, 2026-12-21: the overlay can be moved almost anywhere; vm10
has its own bottom right)."""
NEAR = 4
NEAR_MIN = 120
"""Once found: the local area looked in first is the line grown by this many
line heights each way (the box moves a little, not across the screen)."""
NEAR_SEARCH_EVERY = 0.5
"""Seconds between looks in the local area while the line is lost."""
TEXT_HEIGHT = 30
"""Line height the crop is scaled to before reading (tesseract likes
capitals about 20-30 px tall)."""
TILE_LINE = re.compile(r'\s*T[il1]?[il1e]')
"""The line read starts with "Tile" (OCR sometimes drops a letter)."""
VARIANTS = ((120, 40), (120, 30), (120, 50), (120, 45), (135, 40), (120, 60),
            (100, 40), (100, 60), (110, 30), (100, 50))
"""(lowest white level, line height) tried in turn until three readings
agree (tuned on a Stretched Mode screenshot from vm9; the last four for the
small 1:1 font made bigger, where a '4' often goes: vm12 at 1056x660)."""


def white_text(img: numpy.ndarray, lowest: int = 150,
               spread: int = 60) -> numpy.ndarray:
    """Binary mask (255 = text) of the overlay's white writing."""
    bgr = img[..., :3].astype(numpy.int16)
    low = bgr.min(axis=2)
    high = bgr.max(axis=2)
    mask = (low >= lowest) & (high - low <= spread)
    return mask.astype(numpy.uint8) * 255


def for_ocr(mask: numpy.ndarray, line_height: int,
            height: int = TEXT_HEIGHT) -> numpy.ndarray:
    """Black text on white, scaled to ``height``, with a border."""
    scale = height / max(1, line_height)
    if abs(scale - 1) > 0.1:
        mask = cv2.resize(mask, None, fx=scale, fy=scale,
                          interpolation=cv2.INTER_LINEAR)
    img = 255 - mask
    return cv2.copyMakeBorder(img, 10, 10, 10, 10, cv2.BORDER_CONSTANT,
                              value=255)


GLYPH_DISTANCE = 5.0
"""A glyph read whose worst character is farther than this from every
reference falls back to tesseract (left-one-out tests: right reads <= 2.7,
wrong ones >= 8)."""
UPSCALES = (1, 2)
"""Sizes the search area is read at for the word "Tile", one per search in
turn (user, 2026-12-27: any screen size). At 1:1 (a small screen, the game
not stretched, e.g. 1056x660) the box's capitals are about 9 px, too small
for tesseract: twice the size finds them. Taking turns keeps each search
as quick as before (a 2x search is about 4 times the work)."""
SMALL_LOWEST = 120
"""White level of the writing once a small line is made bigger."""
SMALL_LINE = 24
"""A line found shorter than this (client pixels) is made bigger before it
is read (to about :data:`TEXT_HEIGHT` and more), smoothly."""
LEARN_EACH = 4
"""Learnt glyphs kept of each character."""
WORD_SEARCH_EVERY = 3.0
"""Seconds between searches of the whole area for the word "Tile" while it
isn't found (0.25 s each on vm12, 2026-12-16)."""


def grown(box: BBox, by: int) -> BBox:
    x1, y1, x2, y2 = box
    return x1 - by, y1 - by, x2 + by, y2 + by


def parse(text: str) -> Optional[Tile]:
    m = TILE.search(text.replace(' ', ' '))
    if not m:
        return None
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


class GridText:
    """``read(client_img)`` -> the player's tile, or None."""

    def __init__(self, ocr, search=SEARCH, glyphs: Optional[str] = None):
        self.ocr = ocr
        self.search = search
        self.glyphs = None
        if glyphs:
            from .glyphs import GlyphReader
            self.glyphs = GlyphReader(glyphs)
        self.line: Optional[BBox] = None
        """The "Tile ..." line in client image coordinates, once found."""
        self.near: Optional[BBox] = None
        """The local area around where the line was first found."""
        self.word_search_at = 0.0
        self.near_search_at = 0.0
        self.learnt = None
        """(line height, features, labels): glyphs taught by tesseract's
        agreed readings at this line's size (any screen size: user,
        2026-12-27). Read with first; quick, and tesseract only when they
        don't fit (a digit not seen yet, the size changed)."""
        self.upscale = UPSCALES[0]
        """The size the line was last found at (looked at first again)."""
        self._turn = 0

    def _ocr(self, img: numpy.ndarray, psm: int, whitelist: str = ''):
        from PIL import Image
        from tesserocr import PSM  # noqa: F401 (checked import)
        self.ocr.SetPageSegMode(psm)
        self.ocr.SetVariable('tessedit_char_whitelist', whitelist)
        self.ocr.SetImage(Image.fromarray(img))

    def locate(self, img: numpy.ndarray,
               area: Optional[BBox] = None, upscale: int = 1) -> bool:
        """Find the "Tile ..." line in ``area`` (client pixels; default the
        whole search area); sets :attr:`line`, and :attr:`near` the first
        time."""
        from tesserocr import PSM, RIL, iterate_level
        h, w = img.shape[:2]
        if area is None:
            x1, y1 = int(self.search[0] * w), int(self.search[1] * h)
            x2, y2 = int(self.search[2] * w), int(self.search[3] * h)
        else:
            x1, y1 = max(0, area[0]), max(0, area[1])
            x2, y2 = min(w, area[2]), min(h, area[3])
        if x2 - x1 < 8 or y2 - y1 < 8:
            return False
        part = img[y1:y2, x1:x2]
        # (the big lines as they are; small ones made bigger, upscale: the
        # picture smoothly, then its white, a little greyer: the 1:1 font's
        # thin strokes are part grey)
        if upscale != 1:
            part = cv2.resize(part[..., :3], None, fx=upscale, fy=upscale,
                              interpolation=cv2.INTER_CUBIC)
        mask = white_text(part, 150 if upscale == 1 else SMALL_LOWEST)
        prepared = cv2.copyMakeBorder(255 - mask, 10, 10, 10, 10,
                                      cv2.BORDER_CONSTANT, value=255)
        self._ocr(prepared, PSM.SPARSE_TEXT)
        self.ocr.Recognize()
        words = []
        for word in iterate_level(self.ocr.GetIterator(), RIL.WORD):
            box = word.BoundingBox(RIL.WORD)
            if box:
                # (back to client pixels, still with the 10 px border)
                box = tuple(10 + (v - 10) // upscale for v in box)
                words.append(((word.GetUTF8Text(RIL.WORD) or '').strip(),
                              box))
        for text, (bx1, by1, bx2, by2) in words:
            if text.lower().rstrip(':') not in ('tile', 'tlle', 'tiie'):
                continue
            # the rest of the line: words level with "Tile", each close to
            # the one before (not the game's own writing further right,
            # e.g. the hovered tile's label)
            height = by2 - by1
            right = bx2
            for _, (wx1, wy1, wx2, wy2) in sorted(
                    (w for w in words if w[1][0] > bx2), key=lambda w: w[1][0]):
                level = min(by2, wy2) - max(by1, wy1) > height // 2
                if level and wx1 - right < 3 * height:
                    right = wx2
            pad = max(2, height // 4)
            # room for the numbers to grow by a digit or two
            self.line = (x1 + bx1 - 10 - pad, y1 + by1 - 10 - pad,
                         min(x2, x1 + right - 10 + 2 * height),
                         y1 + by2 - 10 + pad)
            if self.near is None:
                # (at least the height of an opponent box: it pushes the
                # panel down when one shows, ~70 px at 1:1)
                self.near = grown(self.line, max(NEAR_MIN,
                                                 NEAR * (2 * pad + height)))
            self.upscale = upscale
            return True
        return False

    def _locate_sizes(self, img: numpy.ndarray,
                      area: Optional[BBox] = None) -> bool:
        """:meth:`locate` near where it was: at the size it was found at,
        then the others (a small area: quick)."""
        for up in (self.upscale,) + tuple(u for u in UPSCALES
                                          if u != self.upscale):
            if self.locate(img, area, up):
                return True
        return False

    def read(self, img: numpy.ndarray) -> Optional[Tile]:
        """The tile in the grid info panel's first line, found by its
        writing: the word "Tile" and the numbers after it (user, 2026-12-16).
        The white writing stands out on any ground; the panel's edge doesn't
        (the Grand Exchange's floor is its colour, so is the panel's inside).
        The line is read where it was found until that fails (the panel moves
        when the ones above it change size), then looked for again, now and
        then while it isn't there. A tile is only taken when it reads as one
        (the pattern, a plausible place), so nothing else confirms it. Only
        the first line: the lines below can wrap."""
        if self.line is not None:
            tile = self._read_line(img)
            if tile is not None:
                return tile
            self.line = None
            # (moved: look near it now, then everywhere if not there)
            self.near_search_at = self.word_search_at = 0.0
        now = time.monotonic()
        found = False
        if self.near is not None and \
                now - self.near_search_at >= NEAR_SEARCH_EVERY:
            self.near_search_at = now
            found = self._locate_sizes(img, self.near)
        if not found:
            if now - self.word_search_at < WORD_SEARCH_EVERY:
                return None
            self.word_search_at = now
            # (one size per search over everything, in turn)
            up = UPSCALES[self._turn % len(UPSCALES)]
            self._turn += 1
            found = self.locate(img, upscale=up)
        if not found:
            return None
        tile = self._read_line(img)
        if tile is None:
            self.line = None
        return tile

    def _read_line(self, img: numpy.ndarray) -> Optional[Tile]:
        lx1, ly1, lx2, ly2 = self.line
        h, w = img.shape[:2]
        crop = img[max(0, ly1):min(h, ly2), max(0, lx1):min(w, lx2)]
        if not crop.size:
            return None
        line_height = ly2 - ly1
        if line_height < SMALL_LINE:
            f = -(-2 * TEXT_HEIGHT // max(1, line_height))
            crop = cv2.resize(crop[..., :3], None, fx=f, fy=f,
                              interpolation=cv2.INTER_CUBIC)
            line_height *= f
        return self._vote(crop, line_height)

    def _vote(self, crop: numpy.ndarray, line_height: int) -> Optional[Tile]:
        """The tile on a line: by the font's own glyphs when there are
        references for this client, else tesseract read a few ways, taking a
        tile three readings agree on.

        Tesseract mixes up 3 / 5 / 6 / 8 in the stretched font, often the
        same way frame after frame (1615 / 1815 / 1615 ...), which looks like
        the player teleporting back and forth."""
        mask = white_text(crop, 120)
        if self.learnt is not None and self.learnt[0] == line_height:
            tile = self._learnt_read(mask)
            if tile is not None:
                return tile
        if self.glyphs is not None:
            text, worst = self.glyphs.read(mask)
            if worst <= GLYPH_DISTANCE:
                return self._tile(text)
        from tesserocr import PSM
        seen = []
        for lowest, height in VARIANTS:
            self._ocr(for_ocr(white_text(crop, lowest), line_height,
                              height), PSM.SINGLE_LINE, 'Tile0123456789, ')
            tile = self._tile(self.ocr.GetUTF8Text() or '')
            if tile is not None and seen.count(tile) >= 2:
                self._learn(mask, line_height, tile)
                return tile
            seen.append(tile)
        # (no three agree: the 1:1 font's open-topped 4 is often dropped,
        # vm15 2026-12-27. A reading with one glyph per character, whose
        # glyphs agree with each other, is right: the same character looks
        # the same, different ones don't)
        for tile in sorted({t for t in seen if t is not None},
                           key=lambda t: -seen.count(t)):
            if self._consistent(mask, line_height, tile):
                self._learn(mask, line_height, tile)
                return tile
        return None

    def _consistent(self, mask: numpy.ndarray, line_height: int,
                    tile: Tile) -> bool:
        from .glyphs import label_line
        pairs = label_line(mask, 'Tile%d,%d,%d' % tile)
        if not pairs:
            return False
        labels = [c for c, _ in pairs]
        feats = numpy.stack([f for _, f in pairs])
        if self.learnt is not None and \
                self.learnt[0] == line_height:
            labels += self.learnt[2]
            feats = numpy.vstack([feats, self.learnt[1]])
        for i in range(len(labels)):
            d = numpy.linalg.norm(feats - feats[i], axis=1)
            for j in range(i + 1, len(labels)):
                if (labels[i] == labels[j]) != (d[j] <= GLYPH_DISTANCE):
                    return False
        return True

    def _learnt_read(self, mask: numpy.ndarray) -> Optional[Tile]:
        from .glyphs import components, features
        _, feats, labels = self.learnt
        rows = numpy.where(mask.any(axis=1))[0]
        if not len(rows):
            return None
        top, bottom = rows[0], rows[-1] + 1
        line = mask[top:bottom]
        text = []
        for box in components(line):
            d = numpy.linalg.norm(feats - features(line, box, bottom - top),
                                  axis=1)
            i = int(d.argmin())
            if d[i] > GLYPH_DISTANCE:
                return None
            text.append(labels[i])
        return self._tile(''.join(text).replace('Tile', 'Tile '))

    def _learn(self, mask: numpy.ndarray, line_height: int, tile: Tile):
        """The glyphs of a line tesseract agreed on, kept for this size
        (a few of each character; a new size starts again)."""
        from .glyphs import label_line
        pairs = label_line(mask, 'Tile%d,%d,%d' % tile)
        if not pairs:
            return
        if self.learnt is None or self.learnt[0] != line_height:
            self.learnt = (line_height, numpy.zeros((0, len(pairs[0][1])),
                                                    numpy.float32), [])
        _, feats, labels = self.learnt
        new = [(c, f) for c, f in pairs if labels.count(c) < LEARN_EACH]
        if new:
            feats = numpy.vstack([feats] + [f[None] for _, f in new])
            labels = labels + [c for c, _ in new]
            self.learnt = (line_height, feats, labels)

    @staticmethod
    def _tile(text: str) -> Optional[Tile]:
        # the remembered place may now hold another line of the box
        # ("Chunk 400, 434, 5, 0"): only the Tile line counts
        tile = parse(text) if TILE_LINE.match(text) else None
        return tile if tile is not None and plausible(tile) else None
