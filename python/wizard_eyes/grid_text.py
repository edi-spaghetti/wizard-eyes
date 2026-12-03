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
VARIANTS = ((120, 30), (120, 45), (120, 60), (135, 30))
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


def parse(text: str) -> Optional[Tile]:
    m = TILE.search(text.replace(' ', ' '))
    if not m:
        return None
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


class GridText:
    """``read(client_img)`` -> the player's tile, or None."""

    def __init__(self, ocr, search=SEARCH):
        self.ocr = ocr
        self.search = search
        self.line: Optional[BBox] = None
        """The "Tile ..." line in client image coordinates, once found."""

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
        """Read the remembered line; if that fails, find the line again
        (the box moves when other top-left overlays change size) and read
        it once more."""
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
        """Read the line a few ways; a tile two of them agree on.

        One reading alone mixes up 3 / 5 / 6 now and then in the stretched
        font, and a 3205 read as 3203 would look like a real step."""
        from tesserocr import PSM
        seen = []
        for lowest, height in VARIANTS:
            self._ocr(for_ocr(white_text(crop, lowest), line_height,
                              height), PSM.SINGLE_LINE, 'Tile0123456789, ')
            text = self.ocr.GetUTF8Text() or ''
            # the remembered place may now hold another line of the box
            # ("Chunk 400, 434, 5, 0"): only the Tile line counts
            tile = parse(text) if TILE_LINE.match(text) else None
            if tile is not None and not plausible(tile):
                tile = None
            if tile is not None and tile in seen:
                return tile
            seen.append(tile)
        return None
