"""The player's tile from RuneLite's tile info overlay ("Tile x, y, z").

The overlay's text is read with the engine's digit templates (the gauges'
``NUMBERS``), so no OCR. The tile line is the row of three numbers shaped
4 + 4 + 1 digits (the Chunk / Region lines below it have other shapes).

:func:`find_tile` searches a picture (or a part of it) once;
:class:`TileInfoReader` remembers where the line was and reads only that
small box after the first find, searching the whole picture again when it
stops reading (the overlay moved). Cheap enough for every frame.
"""
from typing import List, Optional, Tuple

import cv2
import numpy

Tile = Tuple[int, int, int]
Box = Tuple[int, int, int, int]
THRESHOLD = 0.9
"""Template match score for a digit."""
WHITE = 200
"""The overlay's text is white: every channel above this."""


def _hits(img: numpy.ndarray) -> List[Tuple[int, int, int, int]]:
    """Digit matches in a picture: (y, x, digit, width)."""
    from wizard_eyes.game_objects.gauges.constants import NUMBERS
    white = ((img[..., :3].min(axis=2) > WHITE) * 255).astype(numpy.uint8)
    hits = []
    for d, t in NUMBERS.items():
        if not isinstance(d, int) or white.shape[0] < t.shape[0] or white.shape[1] < t.shape[1]:
            continue
        r = cv2.matchTemplate(white, t, cv2.TM_CCOEFF_NORMED)
        ys, xs = numpy.where(r >= THRESHOLD)
        hits += [(int(y), int(x), d, t.shape[1]) for x, y in zip(xs, ys)]
    return hits


def _rows(hits) -> List[list]:
    rows: List[list] = []
    for hit in sorted(hits):
        for row in rows:
            if abs(row[0][0] - hit[0]) <= 2:
                row.append(hit)
                break
        else:
            rows.append([hit])
    return rows


def _numbers(row) -> Tuple[List[str], List[Tuple[int, int]]]:
    """The numbers along a row (digits more than 6 px apart split them),
    with each number's x span."""
    row = sorted(row, key=lambda h: h[1])
    numbers, spans, cur, start, end = [], [], '', None, None
    for y, x, d, tw in row:
        if end is not None and x - end > 6:
            numbers.append(cur)
            spans.append((start, end))
            cur, start = '', None
        if start is None:
            start = x
        cur += str(d)
        end = x + tw - 2
    if cur:
        numbers.append(cur)
        spans.append((start, end))
    return numbers, spans


def find_tile(img: numpy.ndarray, region: Optional[Box] = None) -> Optional[Tuple[Tile, Box]]:
    """The tile line in ``img`` (only inside ``region``, x1 y1 x2 y2, if
    given): (tile, a box round the line in ``img``'s coordinates)."""
    ox = oy = 0
    if region is not None:
        ox, oy, x2, y2 = region
        img = img[oy:y2, ox:x2]
    for row in sorted(_rows(_hits(img)), key=lambda r: r[0][0]):
        numbers, spans = _numbers(row)
        for i in range(len(numbers) - 2):
            if len(numbers[i]) == 4 and len(numbers[i + 1]) == 4 and len(numbers[i + 2]) == 1:
                y = row[0][0]
                x1, x2 = spans[i][0], spans[i + 2][1]
                h, w = img.shape[:2]
                box = (ox + max(0, x1 - 40), oy + max(0, y - 8), ox + min(w, x2 + 60), oy + min(h, y + 28))
                tile = int(numbers[i]), int(numbers[i + 1]), int(numbers[i + 2])
                return tile, box
    return None


class TileInfoReader:
    """Reads the tile line where it was last found, else anywhere."""

    def __init__(self):
        self.box: Optional[Box] = None
        """Where the line was last read (picture coordinates)."""

    def read(self, img: numpy.ndarray) -> Optional[Tile]:
        if self.box is not None:
            got = find_tile(img, self.box)
            if got is not None:
                return got[0]
        got = find_tile(img)
        if got is None:
            self.box = None
            return None
        self.box = got[1]
        return got[0]
