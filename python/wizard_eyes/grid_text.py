"""Read the World Location plugin's grid info ("Tile x, y, z") with OCR.

The template reader (``game_objects/gauges/grid_info.py``) needs the overlay
drawn 1:1 in RuneLite's default font, as in the "naughty" profile. This one
works at any size, e.g. with the Stretched Mode plugin on (the "good"
profile): it finds the line starting "Tile" in the top-left part of the
client once, then reads just that line with tesseract every time.
"""
import re
from typing import Optional, Tuple

import cv2
import numpy

from .route_log import plausible

Tile = Tuple[int, int, int]
BBox = Tuple[int, int, int, int]

TILE = re.compile(r'(\d{3,5})\s*[,.]\s*(\d{3,5})\s*[,.]\s*(\d)\b')
SEARCH = (0.0, 0.0, 0.45, 0.8)
"""Where the grid info box can be, as shares of the client (x1, y1, x2, y2):
RuneLite draws it top left, under any other top-left overlays."""
TEXT_HEIGHT = 30
"""Line height the crop is scaled to before reading (tesseract likes
capitals about 20-30 px tall)."""
TILE_LINE = re.compile(r'\s*T[il1]?[il1e]')
"""The line read starts with "Tile" (OCR sometimes drops a letter)."""
VARIANTS = ((120, 40), (120, 30), (120, 50), (120, 45), (135, 40), (120, 60))
"""(lowest white level, line height) tried in turn until two readings
agree (tuned on a Stretched Mode screenshot from vm9)."""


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
BORDER_BGR = (51, 63, 73)
"""RuneLite's overlay panels have an opaque edge in this colour (as drawn
in vm9's stretched client); the inside is see-through."""
BORDER_TOLERANCE = 10
MIN_BOX_HEIGHT = 30
EDGE = 5
"""Pixels to step inside the outer edge (2 px, stretched and smoothed)."""


def border_mask(img: numpy.ndarray) -> numpy.ndarray:
    diff = numpy.abs(img[..., :3].astype(numpy.int16)
                     - numpy.array(BORDER_BGR, dtype=numpy.int16))
    return (diff <= BORDER_TOLERANCE).all(axis=2)


def runs(flags: numpy.ndarray, min_length: int):
    """(start, end) of each run of True at least ``min_length`` long."""
    out, start = [], None
    for i, f in enumerate(list(flags) + [False]):
        if f and start is None:
            start = i
        elif not f and start is not None:
            if i - start >= min_length:
                out.append((start, i))
            start = None
    return out


def find_boxes(img: numpy.ndarray, area: BBox):
    """The overlay panels stacked in ``area`` (client coordinates), as
    (x1, y1, x2, y2) of their opaque edges, top to bottom.

    RuneLite stacks them in one column, so their left edges line up: the
    column with the most edge pixels is that edge; each long vertical run of
    it is one panel, and the panel's top edge row gives its width."""
    x1, y1, x2, y2 = area
    mask = border_mask(img[y1:y2, x1:x2])
    if not mask.any():
        return []
    # (the left edge is near the left of the area)
    cols = mask[:, :min(mask.shape[1], 60)].sum(axis=0)
    left = int(cols.argmax())
    if cols[left] < MIN_BOX_HEIGHT:
        return []
    boxes = []
    for top, bottom in runs(mask[:, left], MIN_BOX_HEIGHT):
        row = mask[top + 1, left:]
        width = runs(row, 20)
        if not width or width[0][0] > 3:
            continue
        right = left + width[0][1]
        boxes.append((x1 + left, y1 + top, x1 + right, y1 + bottom))
    return boxes


def first_line(img: numpy.ndarray, box: BBox, lowest: int = 120):
    """(crop, line height) of the first line of writing inside a panel."""
    x1, y1, x2, y2 = box
    inner = img[y1 + EDGE:y2 - EDGE, x1 + EDGE:x2 - EDGE]
    if inner.size == 0:
        return None, 0
    rows = white_text(inner, lowest).any(axis=1)
    bands = runs(rows, 6)
    if not bands:
        return None, 0
    top, bottom = bands[0]
    pad = max(3, (bottom - top) // 3)
    return inner[max(0, top - pad):bottom + pad], bottom - top + 2 * pad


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
        """The "Tile ..." line in client image coordinates, once found
        (the fallback without panel edges)."""
        self.box_top: Optional[int] = None
        """Top of the panel the tile was last read from."""

    def _ocr(self, img: numpy.ndarray, psm: int, whitelist: str = ''):
        from PIL import Image
        from tesserocr import PSM  # noqa: F401 (checked import)
        self.ocr.SetPageSegMode(psm)
        self.ocr.SetVariable('tessedit_char_whitelist', whitelist)
        self.ocr.SetImage(Image.fromarray(img))

    def locate(self, img: numpy.ndarray) -> bool:
        from tesserocr import PSM, RIL, iterate_level
        h, w = img.shape[:2]
        x1, y1 = int(self.search[0] * w), int(self.search[1] * h)
        x2, y2 = int(self.search[2] * w), int(self.search[3] * h)
        mask = white_text(img[y1:y2, x1:x2])
        # (no scaling: the box's lines may be any size; tesseract copes
        # with the big ones and tiny ones aren't this reader's job)
        prepared = cv2.copyMakeBorder(255 - mask, 10, 10, 10, 10,
                                      cv2.BORDER_CONSTANT, value=255)
        self._ocr(prepared, PSM.SPARSE_TEXT)
        self.ocr.Recognize()
        words = []
        for word in iterate_level(self.ocr.GetIterator(), RIL.WORD):
            box = word.BoundingBox(RIL.WORD)
            if box:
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
            return True
        return False

    def read(self, img: numpy.ndarray) -> Optional[Tile]:
        """Find the panels by their opaque edges (every frame: the grid
        info panel moves when the ones above it change size) and read the
        first line of the one that says "Tile". Only the first line: the
        lines below can wrap (in some regions the Region numbers are
        listed one under the other). Without panel edges, falls back to
        searching for the word "Tile"."""
        h, w = img.shape[:2]
        area = (int(self.search[0] * w), int(self.search[1] * h),
                int(self.search[2] * w), int(self.search[3] * h))
        boxes = find_boxes(img, area)
        if boxes:
            # the panel it was in last time first
            if self.box_top is not None:
                boxes.sort(key=lambda b: abs(b[1] - self.box_top))
            for box in boxes:
                crop, height = first_line(img, box)
                if crop is None:
                    continue
                tile = self._vote(crop, height)
                if tile is not None:
                    self.box_top = box[1]
                    self.line = None
                    return tile
            return None
        return self._read_by_word(img)

    def _read_by_word(self, img: numpy.ndarray) -> Optional[Tile]:
        """Read the remembered line; if that fails, find the line again
        and read it once more."""
        for _ in range(2):
            if self.line is None and not self.locate(img):
                return None
            tile = self._read_line(img)
            if tile is not None:
                return tile
            self.line = None
        return None

    def _read_line(self, img: numpy.ndarray) -> Optional[Tile]:
        lx1, ly1, lx2, ly2 = self.line
        h, w = img.shape[:2]
        crop = img[max(0, ly1):min(h, ly2), max(0, lx1):min(w, lx2)]
        return self._vote(crop, ly2 - ly1) if crop.size else None

    def _vote(self, crop: numpy.ndarray, line_height: int) -> Optional[Tile]:
        """The tile on a line: by the font's own glyphs when there are
        references for this client, else tesseract read a few ways, taking a
        tile three readings agree on.

        Tesseract mixes up 3 / 5 / 6 / 8 in the stretched font, often the
        same way frame after frame (1615 / 1815 / 1615 ...), which looks like
        the player teleporting back and forth."""
        if self.glyphs is not None:
            text, worst = self.glyphs.read(white_text(crop, 120))
            if worst <= GLYPH_DISTANCE:
                return self._tile(text)
        from tesserocr import PSM
        seen = []
        for lowest, height in VARIANTS:
            self._ocr(for_ocr(white_text(crop, lowest), line_height,
                              height), PSM.SINGLE_LINE, 'Tile0123456789, ')
            tile = self._tile(self.ocr.GetUTF8Text() or '')
            if tile is not None and seen.count(tile) >= 2:
                return tile
            seen.append(tile)
        return None

    @staticmethod
    def _tile(text: str) -> Optional[Tile]:
        # the remembered place may now hold another line of the box
        # ("Chunk 400, 434, 5, 0"): only the Tile line counts
        tile = parse(text) if TILE_LINE.match(text) else None
        return tile if tile is not None and plausible(tile) else None
