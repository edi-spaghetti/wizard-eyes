"""Read the World Location plugin's grid info ("Tile x, y, z") with OCR.

The template reader (``game_objects/gauges/grid_info.py``) needs the overlay
drawn 1:1 in RuneLite's default font, as in the "naughty" profile. This one
works at any size, e.g. with the Stretched Mode plugin on (the "good"
profile): it finds the line starting "Tile" in the top-left part of the
client once, then reads just that line with tesseract every time.
"""
import re
import time
from typing import List, Optional, Tuple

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
BORDER_TOLERANCE = 14
"""Stretched Mode smooths the 2 px edge into a few shades: (43-55, 54-67,
62-78) on vm12 and vm15 (2026-12-14)."""
MIN_BOX_HEIGHT = 30
MIN_BOX_WIDTH = 60
SEARCH_BUDGET = 1.0
"""Seconds a search for panels may take at most: where the game itself is
the edge colour all over (vm12, 2026-12-15: the Grand Exchange's floor,
1,725 column runs) pairing every run with every other took over 17 minutes;
past this the search stops with what it found (left to right, so the panels
at the left first)."""
EDGE_SHARE = 0.85
"""Share of an edge's pixels that must be edge-coloured (the game seen
through a panel can look like its edge in places: only a closed rectangle
counts)."""
SLACK = 3
MAX_EDGE = 9
"""Thickest a smoothed 2 px edge is drawn (vm15: 6 rows)."""
INSIDE_SHARE = 0.9
"""Most share of edge colour just inside an edge (vm12: about 0.3, vm15 up
to 0.84 where the game behind the panel is dark grey)."""
"""Pixels the ends of the top / bottom edges may differ by (smoothing)."""
TEXT_SPREAD = 30
"""The writing is grey-white (vm12: 198, 203, 204); the game seen through
the panel's dark fill is never that bright and grey at once."""
WORD_SEARCH_EVERY = 30.0
"""Seconds between searches of the whole area for the word "Tile" (slow:
10-16 s on vm12) when no panel edges are found."""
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


def _thick(mask: numpy.ndarray, axis: int) -> numpy.ndarray:
    """mask OR'd with itself moved 1 and 2 px along ``axis``: a smoothed
    2 px edge is a few rows / columns that are each only partly edge
    coloured."""
    out = mask.copy()
    for k in (1, 2):
        if axis == 0:
            out[:-k] |= mask[k:]
        else:
            out[:, :-k] |= mask[:, k:]
    return out


def _col_runs(mask: numpy.ndarray, min_length: int):
    """(x, y1, y2) of each vertical run of True at least ``min_length``; of
    neighbouring columns with about the same run only the leftmost."""
    m = mask.astype(numpy.int8)
    pad = numpy.zeros((1, m.shape[1]), numpy.int8)
    d = numpy.diff(numpy.vstack([pad, m, pad]), axis=0)
    out = []
    for x in numpy.flatnonzero((d != 0).any(axis=0)):
        starts = numpy.flatnonzero(d[:, x] == 1)
        ends = numpy.flatnonzero(d[:, x] == -1)
        for y1, y2 in zip(starts, ends):
            if y2 - y1 >= min_length:
                out.append((int(x), int(y1), int(y2)))
    kept = []
    for r in sorted(out):
        if any(r[0] - k[0] <= SLACK and abs(r[1] - k[1]) <= SLACK and abs(r[2] - k[2]) <= SLACK
               for k in kept[-6:]):
            continue
        kept.append(r)
    return kept


def _edge(mask: numpy.ndarray, y1: int, y2: int, x1: int, x2: int) -> bool:
    """Some row (or column) of the band [y1:y2, x1:x2] is edge-coloured
    along its length."""
    band = mask[max(0, y1):y2, max(0, x1):x2]
    if band.size == 0:
        return False
    tall = band.shape[0] >= band.shape[1]
    share = band.mean(axis=0 if tall else 1)
    return bool(share.max() >= EDGE_SHARE)


def _thin(mask, lx, top, rx, bottom) -> bool:
    """An edge is thin: past its few rows / columns (smoothing makes it 2-6
    px) the panel is see-through, never solidly the edge colour (a wall
    beside the panel isn't its edge). The game seen through can match in
    patches (vm15: up to 0.84), so only nearly solid counts."""
    if bottom - top < 16 or rx - lx < 20:
        return False

    def inner(share, start, step):
        k = start
        while share(k) >= EDGE_SHARE:
            k += step
            if abs(k - start) >= MAX_EDGE:
                return None         # (too thick for an edge)
        return k + 2 * step
    ys = slice(top + 8, bottom - 4)
    xs = slice(lx + 8, rx - 4)
    t = inner(lambda y: mask[y, xs].mean(), top, 1)
    b = inner(lambda y: mask[y, xs].mean(), bottom, -1)
    l_ = inner(lambda x: mask[ys, x].mean(), lx, 1)
    r = inner(lambda x: mask[ys, x].mean(), min(rx + 2, mask.shape[1] - 1), -1)
    if None in (t, b, l_, r) or b - t < 6 or r - l_ < 6:
        return False
    return (mask[t:b, l_:l_ + 3].mean() <= INSIDE_SHARE and mask[t:b, r - 2:r + 1].mean() <= INSIDE_SHARE
            and mask[t:t + 3, l_:r].mean() <= INSIDE_SHARE and mask[b - 2:b + 1, l_:r].mean() <= INSIDE_SHARE)


def _close(mask, full, o1, lx, rx, stop=None):
    """(top, bottom) rows closing the left / right edges into a panel: a
    full row where the edges start, and the first full row under it with
    see-through between (rows of the game's own edge colour under the
    panel don't stretch it)."""
    full = [int(y) for y in full]
    for top in (y for y in full if y <= o1 + SLACK):
        for bottom in (y for y in full if y - top >= MIN_BOX_HEIGHT):
            if stop is not None and time.monotonic() > stop:
                return None
            if _thin(mask, lx, top, rx, bottom):
                return top, bottom
    return None


def _exact(mask, lx, top, rx, bottom) -> BBox:
    """The outer corners of a panel found on the thickened mask (which
    reaches 2 px up / left of the real edge): the outermost rows / columns
    at least half edge-coloured."""
    h, w = mask.shape
    ys = slice(top + 4, max(top + 5, bottom - 2))
    xs = slice(lx + 4, max(lx + 5, rx))

    def first(cands, share):
        return next((c for c in cands if share(c) >= 0.5), cands[0])
    x1 = first(range(lx, min(w, lx + 5)), lambda x: mask[ys, x].mean())
    x2 = first(range(min(w - 1, rx + 4), rx - 1, -1), lambda x: mask[ys, x].mean()) + 1
    y1 = first(range(top, min(h, top + 5)), lambda y: mask[y, xs].mean())
    y2 = first(range(min(h - 1, bottom + 4), bottom - 1, -1), lambda y: mask[y, xs].mean()) + 1
    return x1, y1, x2, y2


def boxes_in(mask: numpy.ndarray, budget: float = SEARCH_BUDGET) -> List[BBox]:
    """Closed rectangles of edge colour in a mask, top to bottom: a left
    and a right edge (long vertical runs) joined by a top and a bottom edge
    (rows edge-coloured from one to the other). The game seen through a
    panel may match the colour in patches and runs may go on past a
    corner; a whole rectangle it doesn't make."""
    h, w = mask.shape
    rows = _thick(mask, 0)
    cum = numpy.hstack([numpy.zeros((h, 1), numpy.int32), rows.cumsum(axis=1, dtype=numpy.int32)])
    cols = _col_runs(_thick(mask, 1), MIN_BOX_HEIGHT)
    found = []
    stop = time.monotonic() + budget
    for i, (lx, ly1, ly2) in enumerate(cols):
        if time.monotonic() > stop:
            break
        for rx, ry1, ry2 in cols[i + 1:]:
            if rx - lx < MIN_BOX_WIDTH:
                continue
            if time.monotonic() > stop:
                break
            o1, o2 = max(ly1, ry1), min(ly2, ry2)
            if o2 - o1 < MIN_BOX_HEIGHT:
                continue
            a, b = lx, min(w, rx + 3)
            ys = numpy.arange(max(0, o1 - SLACK), min(h, o2 + 1))
            full = ys[(cum[ys, b] - cum[ys, a]) >= EDGE_SHARE * (b - a)]
            if len(full) < 2:
                continue
            box = _close(mask, full, o1, lx, rx, stop)
            if box is None:
                continue
            top, bottom = box
            found.append(_exact(mask, lx, top, rx, bottom))
    found.sort(key=lambda r: (r[2] - r[0]) * (r[3] - r[1]), reverse=True)
    out = []
    for r in found:
        # (a rectangle inside or across one already kept: the inner side of
        # a thick edge, or a patch of the game)
        if any(r[0] < o[2] and o[0] < r[2] and r[1] < o[3] and o[1] < r[3] for o in out):
            continue
        out.append(r)
    out.sort(key=lambda r: (r[1], r[0]))
    return out


def find_boxes(img: numpy.ndarray, area: BBox):
    """The overlay panels in ``area`` (client coordinates), as (x1, y1, x2,
    y2) of their opaque edges, top to bottom.

    A panel is a closed rectangle of its edge colour (user, 2026-12-14: the
    2 px edge is solid, the inside see-through, so the game behind it can
    look like the edge in places, but never as a whole rectangle). Only the
    closed ones count: on vm12 a wall behind the panel made the old
    left-column search take a 57 x 220 box for the 255 x 110 one."""
    x1, y1, x2, y2 = area
    mask = border_mask(img[y1:y2, x1:x2])
    if not mask.any():
        return []
    return [(x1 + a, y1 + b, x1 + c, y1 + d) for a, b, c, d in boxes_in(mask)]


def box_still_there(img: numpy.ndarray, box: BBox) -> bool:
    """The four edges of a panel found before are still where they were
    (cheap: checked every frame instead of a search)."""
    x1, y1, x2, y2 = box
    h, w = img.shape[:2]
    if x1 < 0 or y1 < 0 or x2 > w or y2 > h:
        return False
    mask = border_mask(img[y1:y2, x1:x2])
    bw, bh = x2 - x1, y2 - y1
    return (_edge(mask, 0, SLACK + 2, 2, bw - 2) and _edge(mask, bh - SLACK - 2, bh, 2, bw - 2)
            and _edge(mask, 2, bh - 2, 0, SLACK + 2) and _edge(mask, 2, bh - 2, bw - SLACK - 2, bw))


def first_line(img: numpy.ndarray, box: BBox, lowest: int = 120):
    """(crop, line height) of the first line of writing inside a panel."""
    x1, y1, x2, y2 = box
    inner = img[y1 + EDGE:y2 - EDGE, x1 + EDGE:x2 - EDGE]
    if inner.size == 0:
        return None, 0
    rows = white_text(inner, lowest, TEXT_SPREAD).any(axis=1)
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
        self.box: Optional[BBox] = None
        """That panel, while its edges are still there (no search)."""
        self.word_search_at = 0.0
        # (no new search for panel edges before then: the last one ran out
        # of time, the game behind being the edge colour all over)
        self.box_search_after = 0.0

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
        if self.box is not None and box_still_there(img, self.box):
            crop, height = first_line(img, self.box)
            tile = None if crop is None else self._vote(crop, height)
            if tile is not None:
                return tile
        self.box = None
        if self.line is not None:
            # (found by the word last time: cheap to read there again)
            tile = self._read_line(img)
            if tile is not None:
                return tile
        h, w = img.shape[:2]
        area = (int(self.search[0] * w), int(self.search[1] * h),
                int(self.search[2] * w), int(self.search[3] * h))
        boxes = []
        now = time.monotonic()
        if now >= self.box_search_after:
            boxes = find_boxes(img, area)
            if time.monotonic() - now >= SEARCH_BUDGET:
                # (vm12, 2026-12-15, the Grand Exchange: the floor and the
                # panel's inside both the edge colour; the word finds it)
                self.box_search_after = time.monotonic() + WORD_SEARCH_EVERY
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
                    self.box = box
                    self.line = None
                    return tile
        if self.line is None:
            # (no panel edges: the slow search for the word, now and then)
            now = time.monotonic()
            if now - self.word_search_at < WORD_SEARCH_EVERY:
                return None
            self.word_search_at = now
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
