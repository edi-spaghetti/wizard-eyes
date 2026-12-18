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


def _score(img, template, mask) -> numpy.ndarray:
    r = cv2.matchTemplate(img, template, cv2.TM_CCOEFF_NORMED, mask=mask)
    r[~numpy.isfinite(r)] = 0
    return r


def _shrink(gray, scale: float):
    if abs(scale - 1.0) < 1e-6:
        return gray
    return cv2.resize(gray, None, fx=1 / scale, fy=1 / scale,
                      interpolation=cv2.INTER_AREA)


def find_bank(gray, top_left, tl_mask, bottom_right, br_mask,
              scale: float) -> Optional[Box]:
    """The bank's box in the picture (x1, y1, x2, y2 inclusive), or None.
    About 40 ms on a 1920 x 1200 picture."""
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
    return (int(round(x1 * s)), int(round(y1 * s)),
            int(round((x2 + 1) * s)) - 1, int(round((y2 + 1) * s)) - 1)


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
