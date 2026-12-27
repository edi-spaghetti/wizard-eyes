"""The grid info panel's line found by its writing (grid_text.GridText).

    python -m unittest tests.unit.test_grid_text
"""
import unittest
import unittest.mock

import cv2
import numpy

from wizard_eyes import grid_text as gt

EDGE = (51, 64, 75)


def scene(wall=False):
    """A game picture with the grid info panel at (12, 40)-(270, 152): a
    2 px edge (smoothed: a lighter row inside it), a see-through inside,
    a white line of writing. ``wall``: edge-coloured game behind and
    beside the panel (vm12, 2026-12-14)."""
    img = numpy.full((700, 900, 3), (40, 90, 30), numpy.uint8)        # grass
    if wall:
        img[0:500, 0:60] = (43, 54, 62)            # a wall down the left
        img[150:170, 0:400] = (48, 58, 67)        # and a ledge under the panel
    x1, y1, x2, y2 = 12, 40, 270, 152
    img[y1 + 2:y2 - 2, x1 + 2:x2 - 2] = (img[y1 + 2:y2 - 2, x1 + 2:x2 - 2] * 0.5 + 25).astype(numpy.uint8)
    for t in range(2):
        img[y1 + t, x1:x2] = EDGE
        img[y2 - 1 - t, x1:x2] = EDGE
        img[y1:y2, x1 + t] = EDGE
        img[y1:y2, x2 - 1 - t] = EDGE
    img[y1 + 2, x1 + 2:x2 - 2] = (60, 74, 84)
    img[y1 + 12:y1 + 26, x1 + 10:x1 + 200:3] = (198, 203, 204)        # writing
    return img


class TestSmallWriting(unittest.TestCase):
    """user, 2026-12-27: coordinates at any screen size. At 1:1 (1056x660,
    the game not stretched) the box's writing is about 9 px high."""

    def test_small_glyphs_learnt_from_an_agreed_reading(self):
        g = gt.GridText(ocr=None)
        crop = numpy.zeros((40, 300, 3), numpy.uint8)
        cv2.putText(crop, 'Tile 3084, 3506, 0', (2, 30), cv2.FONT_HERSHEY_PLAIN,
                    1.6, (255, 255, 255), 2)
        mask = gt.white_text(crop, 120)
        self.assertIsNone(g.learnt)
        g._learn(mask, 40, (3084, 3506, 0))
        self.assertEqual(g.learnt[0], 40)
        self.assertEqual(g._learnt_read(mask), (3084, 3506, 0))
        # a digit not learnt yet doesn't fit: None (tesseract reads it)
        other = numpy.zeros_like(crop)
        cv2.putText(other, 'Tile 3084, 3506, 7', (2, 30), cv2.FONT_HERSHEY_PLAIN,
                    1.6, (255, 255, 255), 2)
        self.assertIsNone(g._learnt_read(gt.white_text(other, 120)))

    def test_consistent_reading_taken_when_no_three_agree(self):
        """vm15 2026-12-27: tesseract dropped the 1:1 font's 4s, so no
        three readings agreed; the one with a glyph per character whose
        same characters look alike is right."""
        g = gt.GridText(ocr=None)
        crop = numpy.zeros((40, 400, 3), numpy.uint8)
        x = 2
        for ch in 'Tile 3244, 3244, 0':  # (apart: one blob each)
            cv2.putText(crop, ch, (x, 30), cv2.FONT_HERSHEY_PLAIN, 1.6,
                        (255, 255, 255), 2)
            x += 22
        mask = gt.white_text(crop, 120)
        self.assertTrue(g._consistent(mask, 40, (3244, 3244, 0)))
        # a dropped digit: the glyph count is wrong
        self.assertFalse(g._consistent(mask, 40, (324, 3244, 0)))
        # a 4 read as a 1: two glyphs alike, labelled differently
        self.assertFalse(g._consistent(mask, 40, (3241, 3244, 0)))


class TestReader(unittest.TestCase):
    """The panel's first line found by its writing (user, 2026-12-16), read
    there until that fails, looked for again now and then."""

    def reader(self, reads):
        g = gt.GridText(ocr=None)
        found = []

        def locate(img, area=None, upscale=1):
            found.append(area)
            g.line = (13, 101, 298, 131)
            return True
        g.locate = locate
        g._read_line = lambda img: reads.pop(0) if reads else None
        return g, found

    def test_found_once_then_read_there(self):
        g, found = self.reader([(3164, 3486, 0), (3165, 3486, 0)])
        self.assertEqual(g.read(scene()), (3164, 3486, 0))
        self.assertEqual(g.read(scene()), (3165, 3486, 0))
        self.assertEqual(len(found), 1)

    def test_moved_looked_for_at_once(self):
        g, found = self.reader([(3164, 3486, 0), None, (3164, 3487, 0)])
        g.read(scene())
        self.assertEqual(g.read(scene()), (3164, 3487, 0))  # (the line moved)
        self.assertEqual(len(found), 2)

    def test_not_there_looked_for_now_and_then(self):
        g = gt.GridText(ocr=None)
        looked = []
        g.locate = lambda img, area=None, upscale=1: looked.append(1) and False
        for _ in range(5):
            self.assertIsNone(g.read(scene()))
        self.assertEqual(len(looked), 1)
        g.word_search_at -= gt.WORD_SEARCH_EVERY
        g.read(scene())
        self.assertEqual(len(looked), 2)

    def test_lost_line_looked_for_near_first_then_everywhere(self):
        g = gt.GridText(ocr=None)
        areas = []

        def locate(img, area=None, upscale=1):
            areas.append(area)
            if len(areas) == 1:         # found once, at the bottom right
                g.line = (700, 600, 880, 620)
                g.near = gt.grown(g.line, 80)
                return True
            return False
        g.locate = locate
        reads = [(3164, 3486, 0), None]
        g._read_line = lambda img: reads.pop(0) if reads else None
        self.assertEqual(g.read(scene()), (3164, 3486, 0))
        self.assertIsNone(g.read(scene()))      # lost: near, then everywhere
        # (near: at each size; everywhere: one size a time)
        n = len(gt.UPSCALES)
        self.assertEqual(areas[1:1 + n], [(620, 520, 960, 700)] * n)
        self.assertIsNone(areas[1 + n])
        self.assertIsNone(g.read(scene()))      # both too soon to look again
        self.assertEqual(len(areas), 2 + n)
        g.near_search_at -= gt.NEAR_SEARCH_EVERY
        g.read(scene())                          # near again, not everywhere
        self.assertEqual(areas[2 + n:], [g.near] * n)

    def test_searches_the_whole_client_by_default(self):
        self.assertEqual(gt.SEARCH, (0.0, 0.0, 1.0, 1.0))

    def test_a_line_that_reads_as_no_tile_is_dropped(self):
        g, found = self.reader([None])
        self.assertIsNone(g.read(scene()))
        self.assertIsNone(g.line)


class TestGaugeByProfile(unittest.TestCase):
    """The grid info gauge's way of finding is fixed by the client's
    profile, never guessed."""

    def gauge(self, stretched):
        from types import SimpleNamespace
        from wizard_eyes.game_objects.gauges.grid_info import Coordinate, GridInfo
        g = GridInfo.__new__(GridInfo)
        client = SimpleNamespace(stretched=stretched, ocr=object(), original_img=scene(wall=True),
                                 time=0.0)
        g.client = client
        g.located, g.elements, g._text = False, [], None
        g.stretched = stretched
        tile = Coordinate.__new__(Coordinate)
        tile.client, tile._state, tile.state_changed_at = client, None, None
        tile.logger = SimpleNamespace(debug=lambda *a: None)
        g.tile = tile
        return g

    def test_stretched_reads_by_the_writing(self):
        g = self.gauge(True)
        reader = gt.GridText(ocr=None)
        reader.locate = lambda img, area=None, upscale=1: setattr(reader, 'line', (13, 41, 260, 70)) or True
        reader._read_line = lambda img: (3002, 3312, 0)
        g._text = reader
        g.update()
        self.assertTrue(g.located)
        self.assertEqual(g.tile.coordinates(), (3002, 3312, 0))
        g.relocate()
        self.assertFalse(g.located)
        self.assertIsNone(reader.line)

    def test_one_to_one_never_uses_the_edge_reader(self):
        from wizard_eyes.game_objects.gauges.grid_info import GridInfo
        g = self.gauge(False)
        with unittest.mock.patch.object(GridInfo, '_update_stretched') as st, \
                unittest.mock.patch('wizard_eyes.dynamic_menus.locatable.Locatable.update'):
            g.update()
        st.assert_not_called()


if __name__ == '__main__':
    unittest.main()
