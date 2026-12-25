"""The bank in a stretched profile (RuneLite's Stretched Mode, the "good"
profile hand play uses): where it is, from the same 1:1 corner templates
matched on the picture shrunk back to the game's own size
(:attr:`wizard_eyes.client.Client.ui_scale`).

Only its place and whether it's open (user, 2026-12-18: the phone scrolls
inside it); slots, buttons and tags are still 1:1 only.
"""
from typing import Optional, Tuple

import cv2
import numpy

Box = Tuple[int, int, int, int]

MATCH = 0.85
"""The bottom-right corner's least score (0.94 at the bank on vm12, the
next best place 0.58)."""
TOP_MATCH = 0.5
"""The top-left corner's, looked for only straight above (its template
takes in the title bar, which the mouse's options text can cover: 0.67)."""
WIDTH = 488
"""The bank's width in the game's own pixels."""
GAME_MIN = (765, 503)
"""The smallest the game is drawn at (its own pixels, resizable mode): on a
small window RuneLite stretches it LESS than the profile says, to fit
(user, 2026-12-25: phone-size screen, 1280 x 800: 1.3 instead of 2.0)."""
TITLE = 28
"""RuneLite's own title bar, at the top of the client picture."""
SIDE = (46, 46 + 225, 46 + 237, 46 + 249)
"""What RuneLite's sidebar may take from the game's width: its icon strip
alone, or with a panel open (237 wide on vm12; the scale must be within
about 1.5% for the corner to match, so a few widths round it)."""


def scales(shape, scale: float) -> list:
    """The scales the game may be stretched by in a client picture of
    ``shape``: the profile's, or less where the window is too small for the
    game at that size (whether a sidebar panel is open is not known here, so
    each case), the profile's first."""
    h, w = shape[:2]
    by_height = (h - TITLE) / GAME_MIN[1]
    out = [scale]
    for side in SIDE:
        s = round(min(scale, by_height, (w - side) / GAME_MIN[0]), 3)
        if s >= 1.0 and all(abs(s - o) > 0.008 for o in out):
            out.append(s)
    return out


def _score(img, template, mask) -> numpy.ndarray:
    r = cv2.matchTemplate(img, template, cv2.TM_CCOEFF_NORMED, mask=mask)
    r[~numpy.isfinite(r)] = 0
    return r


def _shrink(gray, scale: float):
    if abs(scale - 1.0) < 1e-6:
        return gray
    return cv2.resize(gray, None, fx=1 / scale, fy=1 / scale,
                      interpolation=cv2.INTER_AREA)


def find_bank_at(gray, top_left, tl_mask, bottom_right, br_mask,
                 candidates) -> Optional[Tuple[Box, float]]:
    """The bank's box and the scale it was found at, trying each of
    ``candidates`` (see :func:`scales`) and keeping the best match."""
    best = None
    for scale in candidates:
        found = find_bank(gray, top_left, tl_mask, bottom_right, br_mask, scale,
                          with_score=True)
        if found is not None and (best is None or found[1] > best[1]):
            best = (found[0], found[1], scale)
    return None if best is None else (best[0], best[2])


def find_bank(gray, top_left, tl_mask, bottom_right, br_mask,
              scale: float, with_score: bool = False):
    """The bank's box in the picture (x1, y1, x2, y2 inclusive), or None
    (``with_score``: (box, its corner's score)). About 40 ms on a
    1920 x 1200 picture."""
    small = _shrink(gray, scale)
    r = _score(small, bottom_right, br_mask)
    _, best, _, (bx, by) = cv2.minMaxLoc(r)
    if best < MATCH:
        return None
    h, w = bottom_right.shape[:2]
    x2, y2 = bx + w - 1, by + h - 1
    x1 = max(0, x2 - WIDTH + 1)
    # the top: the top-left corner straight above, else the picture's top
    y1 = 0
    th, tw = top_left.shape[:2]
    column = small[:max(0, by), x1:x1 + tw]
    if column.shape[0] >= th and column.shape[1] == tw:
        rt = _score(column, top_left, tl_mask)
        _, top, _, (_, ty) = cv2.minMaxLoc(rt)
        if top >= TOP_MATCH:
            y1 = ty
    s = scale
    box = (int(round(x1 * s)), int(round(y1 * s)),
           int(round((x2 + 1) * s)) - 1, int(round((y2 + 1) * s)) - 1)
    return (box, best) if with_score else box


def still_there(gray, box: Box, bottom_right, br_mask, scale: float) -> bool:
    """The bank's bottom-right corner still where it was (a few ms)."""
    h, w = bottom_right.shape[:2]
    pad = 4
    x2, y2 = box[2], box[3]
    x1 = max(0, int(x2 + 1 - (w + pad) * scale))
    y1 = max(0, int(y2 + 1 - (h + pad) * scale))
    part = gray[y1:int(y2 + 1 + pad * scale), x1:int(x2 + 1 + pad * scale)]
    small = _shrink(part, scale)
    if small.shape[0] < h or small.shape[1] < w:
        return False
    return float(_score(small, bottom_right, br_mask).max()) >= MATCH
