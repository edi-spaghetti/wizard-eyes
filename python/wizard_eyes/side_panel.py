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
- The game puts the tab buttons in two rows of seven when the game area is
  narrow (RuneLite's side bar open) and in one row of fourteen when it's
  wide: the strip's first row alone finds the one-row layout (``wide``).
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
CELL_MATCH = 0.9
DIGIT_MATCH = 0.75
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

    ROW_PITCH = 70
    """The two rows of tab buttons are this far apart (layout.json)."""
    CELL_SHIFT = (0, -5)
    """A cell found by its shape is this far from layout.json's fixed cell."""
    ROW_SHIFT = 7 * 66
    """One row: the second row's buttons follow the first's, this far on."""

    def __init__(self, client, layout: str = LAYOUT):
        self.client = client
        self.dir = os.path.join(get_root(), 'data', 'side_panel', layout)
        with open(os.path.join(self.dir, 'layout.json'), encoding='utf-8') \
                as f:
            self.layout = json.load(f)
        strip = cv2.imread(os.path.join(self.dir, 'tab_strip.png'))
        self.strip = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
        # the first row of buttons (the strip is two rows, ROW_PITCH apart)
        self.row = self.strip[:self.ROW_PITCH - 8]
        self.wide = False
        self.origin: Optional[Tuple[int, int]] = None
        self.cells_at: Optional[Tuple[int, int]] = None
        self.glyphs = None
        path = os.path.join(self.dir, 'skill_glyphs.npz')
        if os.path.exists(path):
            from .glyphs import GlyphReader
            self.glyphs = GlyphReader(path)
        # templates: one skill cell (frame + slash) and the yellow digits
        self.cell = self.cell_mask = None
        if os.path.exists(os.path.join(self.dir, 'skill_cell.png')):
            self.cell = cv2.imread(os.path.join(self.dir, 'skill_cell.png'))
            self.cell_mask = cv2.imread(
                os.path.join(self.dir, 'skill_cell_mask.png'),
                cv2.IMREAD_GRAYSCALE)
        self.digits = []
        ddir = os.path.join(self.dir, 'skill_digits')
        if os.path.isdir(ddir):
            for name in sorted(os.listdir(ddir)):
                t = cv2.imread(os.path.join(ddir, name), cv2.IMREAD_GRAYSCALE)
                if t is not None:
                    self.digits.append((name[0], t))

    def find_cells(self, img: numpy.ndarray):
        """The 24 skill cells (x, y of each cell's top left), found by the
        shape of the cell (its frame and the slash between the two numbers),
        row by row; [] when they aren't all there."""
        if self.cell is None or self.origin is None:
            return []
        ox, oy = self.origin
        x1, y1 = max(0, ox), max(0, oy - 620)
        # (one row: the panel stands over the right end of the row)
        x2 = img.shape[1] if self.wide else ox + 470
        area = img[y1:oy, x1:x2, :3]
        if area.shape[0] < self.cell.shape[0] or \
                area.shape[1] < self.cell.shape[1]:
            return []
        res = cv2.matchTemplate(area, self.cell, cv2.TM_CCORR_NORMED,
                                mask=self.cell_mask)
        res = numpy.nan_to_num(res)
        found = []
        h, w = self.cell.shape[:2]
        for _ in range(len(SKILLS)):
            _, best, _, (mx, my) = cv2.minMaxLoc(res)
            if best < CELL_MATCH:
                break
            found.append((x1 + mx, y1 + my))
            res[max(0, my - h // 2):my + h // 2,
                max(0, mx - w // 2):mx + w // 2] = 0
        if len(found) != len(SKILLS):
            return []
        # row by row: rows are a cell height apart
        top = min(p[1] for p in found)
        found.sort(key=lambda p: (round((p[1] - top) / h), p[0]))
        self.cells_at = found[0]
        return found

    def read_number(self, mask: numpy.ndarray) -> str:
        """Digits in a binary mask by template matching, left to right."""
        hits = []
        for digit, t in self.digits:
            if mask.shape[0] < t.shape[0] or mask.shape[1] < t.shape[1]:
                continue
            res = cv2.matchTemplate(mask, t, cv2.TM_CCOEFF_NORMED)
            ys, xs = numpy.where(res >= DIGIT_MATCH)
            hits += [(float(res[y, x]), int(x), digit, t.shape[1])
                     for y, x in zip(ys, xs)]
        chosen = []
        for score, x, digit, w in sorted(hits, reverse=True):
            if all(abs(x - cx) >= 0.6 * min(w, cw) for _, cx, _, cw in chosen):
                chosen.append((score, x, digit, w))
        return ''.join(d for _, _, d, _ in sorted(chosen, key=lambda c: c[1]))

    def locate(self, img: numpy.ndarray) -> bool:
        gray = cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        # bottom right quarter only (the strip is there in every layout)
        x0, y0 = w // 2, h // 2
        self.origin, self.cells_at = None, None
        for template, wide in ((self.strip, False), (self.row, True)):
            area = gray[y0:, x0:]
            if area.shape[0] < template.shape[0] or \
                    area.shape[1] < template.shape[1]:
                continue
            res = cv2.matchTemplate(area, template, cv2.TM_CCOEFF_NORMED)
            _, best, _, (mx, my) = cv2.minMaxLoc(res)
            if best >= MATCH:
                self.origin, self.wide = (x0 + mx, y0 + my), wide
                break
        return self.origin is not None

    def button(self, name: str) -> Tuple[int, int]:
        """A tab button's centre from the strip's origin."""
        cx, cy = self.layout['buttons'][name]
        if self.wide and cy >= self.ROW_PITCH:
            cx, cy = cx + self.ROW_SHIFT, cy - self.ROW_PITCH
        return cx, cy

    def open_tab(self, img: numpy.ndarray) -> Optional[str]:
        """Name of the open tab (e.g. 'skills', 'inventory'), or None."""
        if self.origin is None and not self.locate(img):
            return None
        ox, oy = self.origin
        half = self.layout['button_half']
        for name in self.layout['buttons']:
            cx, cy = self.button(name)
            cell = img[oy + cy - half[1]:oy + cy + half[1],
                       ox + cx - half[0]:ox + cx + half[0]]
            if cell.size and red_background(cell):
                return name
        # nothing selected looks like a moved strip: find it again next time
        self.origin = None
        return None

    def read_skills(self, img: numpy.ndarray) -> Dict[str, int]:
        """Base levels from the open Skills tab, plus 'total' (sum).

        Each cell is found by its shape and its base level read by digit
        template matching; only digits without a template fall back to
        glyph matching / tesseract. The sum must match the tab's own total
        (when it reads), else nothing is returned."""
        levels = {}
        found = self.find_cells(img)
        if found and self.digits:
            box = self.layout['skill_cells']['level_box']
            for name, (cx, cy) in zip(SKILLS, found):
                mask = yellow_text(img[cy + box[1]:cy + box[3],
                                       cx + box[0]:cx + box[2]])
                text = self.read_number(mask)
                # every glyph must be a known digit (a 14 with no 4
                # template would otherwise read as 1)
                if text.isdigit() and 1 <= int(text) <= 99 and \
                        len(text) == self._glyph_count(mask):
                    levels[name] = int(text)
        if len(levels) == len(SKILLS):
            return self._checked(img, levels)
        levels = self._read_skills_fixed(img, levels)
        if levels and found:
            # read with help (and the total agreed): learn the new digits
            self._learn(img, found, levels)
        return levels

    TOP_BOX = (64, 4, 100, 30)
    """The current (boosted / drained) level, relative to a cell."""

    def _glyph_count(self, mask: numpy.ndarray) -> int:
        from .glyphs import components
        return len(components(mask, 6))

    def unknown_digits(self, img: numpy.ndarray) -> bool:
        """Is any number on the open Skills tab (base or current level)
        made of a digit there is no template for yet?"""
        boxes = [self.layout['skill_cells']['level_box'], self.TOP_BOX]
        for cx, cy in self.find_cells(img):
            for b in boxes:
                mask = yellow_text(img[cy + b[1]:cy + b[3],
                                       cx + b[0]:cx + b[2]])
                if len(self.read_number(mask)) < self._glyph_count(mask):
                    return True
        return False

    def save_capture(self, img: numpy.ndarray, why: str) -> Optional[str]:
        """The side panel as a PNG in ``captures/`` (at most 50 kept), for
        cutting new templates from."""
        if self.origin is None:
            return None
        import time
        ox, oy = self.origin
        folder = os.path.join(self.dir, 'captures')
        os.makedirs(folder, exist_ok=True)
        old = sorted(os.listdir(folder))
        for name in old[:max(0, len(old) - 49)]:
            os.remove(os.path.join(folder, name))
        path = os.path.join(folder, time.strftime('%Y%m%d-%H%M%S')
                            + f'-{why}.png')
        cv2.imwrite(path, img[max(0, oy - 560):oy + 140,
                              max(0, ox):ox + 470, :3])
        return path

    def _learn(self, img: numpy.ndarray, found, levels: Dict[str, int]):
        """Base levels the templates couldn't read but the (total-checked)
        fallback did: keep their digits as new templates."""
        from .glyphs import components
        box = self.layout['skill_cells']['level_box']
        ddir = os.path.join(self.dir, 'skill_digits')
        os.makedirs(ddir, exist_ok=True)
        for name, (cx, cy) in zip(SKILLS, found):
            mask = yellow_text(img[cy + box[1]:cy + box[3],
                                   cx + box[0]:cx + box[2]])
            text = str(levels[name])
            if self.read_number(mask) == text:
                continue
            parts = components(mask, 6)
            if len(parts) != len(text):
                continue
            for ch, (x1, y1, x2, y2) in zip(text, parts):
                glyph = numpy.pad(mask[y1:y2, x1:x2], 2)
                n = sum(1 for d, _ in self.digits if d == ch)
                cv2.imwrite(os.path.join(ddir, f'{ch}_auto{n}.png'), glyph)
                self.digits.append((ch, glyph))

    def _checked(self, img, levels: Dict[str, int]) -> Dict[str, int]:
        levels['total'] = sum(levels.values())
        shown = self._total(img)
        if shown is not None and shown != levels['total']:
            return {}       # a misread level: the tab's own total disagrees
        return levels

    def _read_skills_fixed(self, img: numpy.ndarray,
                           known: Dict[str, int]) -> Dict[str, int]:
        """The cells at fixed places below the tab strip; levels already
        read by templates (``known``) are kept."""
        from PIL import Image
        from tesserocr import PSM
        cells = self.layout.get('skills')
        if not cells or self.origin is None or self.client.ocr is None:
            return {}
        ox, oy = self.origin
        if self.cells_at is not None:
            x1, y1 = self.cells_at
        elif self.wide:
            return {}       # (the fixed places are for the two-row layout)
        else:
            x1, y1 = ox + cells['x'], oy + cells['y']
        cw, ch = cells['w'], cells['h']
        part = cells['level_box']     # where the "base level" number sits
        levels = dict(known)
        ocr = self.client.ocr
        for i, name in enumerate(SKILLS):
            if name in levels:
                continue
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
        if self.cells_at is not None:
            # (the box is given from the strip's origin in the two-row
            # layout: move it to where the cells actually are)
            s = self.layout['skills']
            ox = self.cells_at[0] - self.CELL_SHIFT[0] - s['x']
            oy = self.cells_at[1] - self.CELL_SHIFT[1] - s['y']
        elif self.wide:
            return None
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
