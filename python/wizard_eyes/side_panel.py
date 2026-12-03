"""Which side-panel tab is open, and the levels on the Skills tab, for a
client whose interface is scaled (RuneLite's Stretched Mode, the "good"
profile) so the engine's 1:1 templates don't fit.

Templates (``data/side_panel/<layout>/``, captured from that client at its
window size, local only):

- ``tab_strip.png``: the two rows of tab buttons, bottom right; found by
  template matching. ``layout.json`` gives each button's centre inside it
  and the Skills panel's cells relative to the strip.
- A tab is open when its button has the red background the game draws
  behind the selected tab.
"""
import json
import os
import re
from typing import Dict, Optional, Tuple

import cv2
import numpy

from .file_path_utils import get_root

LAYOUT = 'good-1920x1200'
GLYPH_DISTANCE = 5.0
MATCH = 0.7

SKILLS = ('attack', 'hitpoints', 'mining', 'strength', 'agility', 'smithing',
          'defence', 'herblore', 'fishing', 'ranged', 'thieving', 'cooking',
          'prayer', 'crafting', 'firemaking', 'magic', 'fletching',
          'woodcutting', 'runecraft', 'slayer', 'farming', 'construction',
          'hunter', 'sailing')
"""The Skills tab, row by row (three to a row)."""

NUMBER = re.compile(r'(\d{1,2})\s*/?\s*(\d{1,2})?')


def red_background(cell: numpy.ndarray, ring: int = 5) -> bool:
    """The button's edge (not its icon: the Skills icon is red itself)."""
    c = cell[..., :3]
    edge = numpy.concatenate([c[:ring].reshape(-1, 3), c[-ring:].reshape(-1, 3),
                              c[:, :ring].reshape(-1, 3),
                              c[:, -ring:].reshape(-1, 3)])
    b, g, r = edge.astype(float).mean(axis=0)
    return r - g > 20 and r > 1.8 * b


def yellow_text(img: numpy.ndarray) -> numpy.ndarray:
    bgr = img[..., :3].astype(numpy.int16)
    b, g, r = bgr[..., 0], bgr[..., 1], bgr[..., 2]
    return (((r > 170) & (g > 170) & (b < 110)) * 255).astype(numpy.uint8)


class PanelReader:

    def __init__(self, client, layout: str = LAYOUT):
        self.client = client
        self.dir = os.path.join(get_root(), 'data', 'side_panel', layout)
        with open(os.path.join(self.dir, 'layout.json'), encoding='utf-8') \
                as f:
            self.layout = json.load(f)
        strip = cv2.imread(os.path.join(self.dir, 'tab_strip.png'))
        self.strip = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
        self.origin: Optional[Tuple[int, int]] = None
        self.glyphs = None
        path = os.path.join(self.dir, 'skill_glyphs.npz')
        if os.path.exists(path):
            from .glyphs import GlyphReader
            self.glyphs = GlyphReader(path)

    def locate(self, img: numpy.ndarray) -> bool:
        gray = cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        # bottom right quarter only (the strip is there in every layout)
        x0, y0 = w // 2, h // 2
        res = cv2.matchTemplate(gray[y0:, x0:], self.strip,
                                cv2.TM_CCOEFF_NORMED)
        _, best, _, (mx, my) = cv2.minMaxLoc(res)
        self.origin = (x0 + mx, y0 + my) if best >= MATCH else None
        return self.origin is not None

    def open_tab(self, img: numpy.ndarray) -> Optional[str]:
        """Name of the open tab (e.g. 'skills', 'inventory'), or None."""
        if self.origin is None and not self.locate(img):
            return None
        ox, oy = self.origin
        half = self.layout['button_half']
        for name, (cx, cy) in self.layout['buttons'].items():
            cell = img[oy + cy - half[1]:oy + cy + half[1],
                       ox + cx - half[0]:ox + cx + half[0]]
            if cell.size and red_background(cell):
                return name
        # nothing selected looks like a moved strip: find it again next time
        self.origin = None
        return None

    def read_skills(self, img: numpy.ndarray) -> Dict[str, int]:
        """Base levels from the open Skills tab, plus 'total' (sum)."""
        from PIL import Image
        from tesserocr import PSM
        cells = self.layout.get('skills')
        if not cells or self.origin is None or self.client.ocr is None:
            return {}
        ox, oy = self.origin
        x1, y1 = ox + cells['x'], oy + cells['y']
        cw, ch = cells['w'], cells['h']
        part = cells['level_box']     # where the "base level" number sits
        levels = {}
        ocr = self.client.ocr
        for i, name in enumerate(SKILLS):
            r, c = divmod(i, 3)
            cx, cy = x1 + c * cw, y1 + r * ch
            crop = img[cy + part[1]:cy + part[3], cx + part[0]:cx + part[2]]
            mask = yellow_text(crop)
            if not mask.any():
                continue
            if self.glyphs is not None:
                # the font's own digits first (tesseract reads 11 as 1 and
                # 8 as 3 in this font)
                text, worst = self.glyphs.read(mask)
                if worst <= GLYPH_DISTANCE and text.isdigit() and \
                        1 <= int(text) <= 99:
                    levels[name] = int(text)
                    continue
            scale = 30 / max(1, crop.shape[0])
            prepared = cv2.resize(255 - mask, None, fx=scale, fy=scale,
                                  interpolation=cv2.INTER_LINEAR)
            prepared = cv2.copyMakeBorder(prepared, 8, 8, 8, 8,
                                          cv2.BORDER_CONSTANT, value=255)
            ocr.SetPageSegMode(PSM.SINGLE_LINE)
            ocr.SetVariable('tessedit_char_whitelist', '0123456789/')
            ocr.SetImage(Image.fromarray(prepared))
            m = NUMBER.search(ocr.GetUTF8Text() or '')
            if m:
                level = int(m.group(2) or m.group(1))
                if 1 <= level <= 99:
                    levels[name] = level
        if len(levels) < len(SKILLS):
            return {}       # half a read is worse than none
        levels['total'] = sum(levels.values())
        shown = self._total(img)
        if shown is not None and shown != levels['total']:
            return {}       # a misread level: the tab's own total disagrees
        return levels

    def _total(self, img: numpy.ndarray) -> Optional[int]:
        """The "Total level: N" line under the skills, if it reads."""
        from PIL import Image
        from tesserocr import PSM
        box = self.layout['skills'].get('total_box')
        if not box:
            return None
        ox, oy = self.origin
        crop = img[oy + box[1]:oy + box[3], ox + box[0]:ox + box[2], :3]
        # (light writing on black: not quite the levels' yellow)
        mask = ((crop[..., 1] > 150) & (crop[..., 2] > 150)).astype(
            numpy.uint8) * 255
        if not mask.any():
            return None
        prepared = cv2.copyMakeBorder(255 - mask, 8, 8, 8, 8,
                                      cv2.BORDER_CONSTANT, value=255)
        self.client.ocr.SetPageSegMode(PSM.SINGLE_LINE)
        self.client.ocr.SetVariable('tessedit_char_whitelist', '')
        self.client.ocr.SetImage(Image.fromarray(prepared))
        m = re.search(r'(\d{2,4})', self.client.ocr.GetUTF8Text() or '')
        return int(m.group(1)) if m else None
