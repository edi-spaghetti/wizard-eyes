"""Read a line of overlay writing by matching each character against
reference glyphs of the same font and size (captured from the client).

More reliable than tesseract for the World Location panel in a stretched
client: tesseract mixes up 3 / 5 / 6 / 8 in that font, often the same way
frame after frame, which looks like the player teleporting.
"""
from typing import List, Optional, Tuple

import cv2
import numpy

SIZE = (12, 20)
"""Every glyph is compared at this size (width, height)."""


def components(mask: numpy.ndarray, min_area: int = 4):
    """Character boxes (x1, y1, x2, y2) left to right; parts of one
    character that overlap horizontally (the dot of an i) are merged."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(
        (mask > 0).astype(numpy.uint8), connectivity=8)
    boxes = sorted((s[0], s[1], s[0] + s[2], s[1] + s[3])
                   for s in stats[1:] if s[4] >= min_area)
    merged: List[List[int]] = []
    for b in boxes:
        if merged and b[0] < merged[-1][2] - 1:
            m = merged[-1]
            merged[-1] = [min(m[0], b[0]), min(m[1], b[1]),
                          max(m[2], b[2]), max(m[3], b[3])]
        else:
            merged.append(list(b))
    return [tuple(m) for m in merged]


def features(mask: numpy.ndarray, box, line_height: int) -> numpy.ndarray:
    x1, y1, x2, y2 = box
    glyph = mask[y1:y2, x1:x2].astype(numpy.float32) / 255
    shape = cv2.resize(glyph, SIZE, interpolation=cv2.INTER_AREA).ravel()
    h = max(1, line_height)
    # where it sits in the line and how big it is matter too (a comma is a
    # small blob low down)
    extra = numpy.array([(y2 - y1) / h, (x2 - x1) / h, y1 / h, y2 / h],
                        dtype=numpy.float32) * 6
    return numpy.concatenate([shape, extra])


class GlyphReader:

    def __init__(self, path: str):
        data = numpy.load(path)
        self.features = data['features']
        self.labels = [str(c) for c in data['labels']]

    def read(self, mask: numpy.ndarray, allowed: str = '') -> Tuple[str, float]:
        """(text, worst match distance) of a binary line mask; ``allowed``:
        only these characters (e.g. digits: a 9 isn't taken for a g)."""
        rows = numpy.where(mask.any(axis=1))[0]
        if not len(rows):
            return '', 0.0
        top, bottom = rows[0], rows[-1] + 1
        line = mask[top:bottom]
        text, worst = [], 0.0
        for box in components(line):
            f = features(line, box, bottom - top)
            d = numpy.linalg.norm(self.features - f, axis=1)
            if allowed:
                d = numpy.where([c in allowed for c in self.labels], d, numpy.inf)
            i = int(d.argmin())
            text.append(self.labels[i])
            worst = max(worst, float(d[i]))
        return ''.join(text), worst


def label_line(mask: numpy.ndarray, text: str
               ) -> Optional[List[Tuple[str, numpy.ndarray]]]:
    """(character, features) for each glyph of a line whose text is known
    (spaces ignored), or None when the glyph count doesn't match."""
    chars = [c for c in text if not c.isspace()]
    rows = numpy.where(mask.any(axis=1))[0]
    if not len(rows):
        return None
    top, bottom = rows[0], rows[-1] + 1
    line = mask[top:bottom]
    boxes = components(line)
    if len(boxes) != len(chars):
        return None
    return [(c, features(line, b, bottom - top)) for c, b in zip(chars, boxes)]
