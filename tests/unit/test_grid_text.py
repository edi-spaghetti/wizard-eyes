"""The grid info panel found by its closed edge (grid_text.find_boxes).

    python -m unittest tests.unit.test_grid_text
"""
import unittest
import unittest.mock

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


AREA = (0, 0, 405, 560)
PANEL = (12, 40, 270, 152)


def near(case, box, want=PANEL, px=4):
    """(edge-coloured game right against an edge blurs where it starts)"""
    case.assertIsNotNone(box)
    case.assertTrue(all(abs(a - b) <= px for a, b in zip(box, want)), f'{box} is not {want}')


class TestBoxes(unittest.TestCase):
    def test_panel(self):
        self.assertEqual(gt.find_boxes(scene(), AREA), [(12, 40, 270, 152)])

    def test_edge_coloured_game_around_it(self):
        boxes = gt.find_boxes(scene(wall=True), AREA)
        self.assertEqual(len(boxes), 1)
        near(self, boxes[0])

    def test_no_closed_rectangle(self):
        img = scene()
        img[40:152, 268:270] = (40, 90, 30)         # no right edge
        self.assertEqual(gt.find_boxes(img, AREA), [])

    def test_edge_colour_everywhere_stops_in_time(self):
        # (vm12, 2026-12-15: the Grand Exchange's floor, a 17 minute search)
        import time
        mask = numpy.zeros((700, 860), bool)
        mask[:, ::7] = True                          # 120 column runs
        mask[::5, :] = True
        t = time.monotonic()
        gt.boxes_in(mask, 0.3)
        self.assertLess(time.monotonic() - t, 2.0)

    def test_still_there(self):
        img = scene(wall=True)
        self.assertTrue(gt.box_still_there(img, (12, 40, 270, 152)))
        img[30:200, 100:300] = (40, 90, 30)         # a menu over it
        self.assertFalse(gt.box_still_there(img, (12, 40, 270, 152)))

    def test_first_line_is_the_writing(self):
        crop, height = gt.first_line(scene(wall=True), (12, 40, 270, 152))
        self.assertIsNotNone(crop)
        self.assertLess(height, 40)


class TestReader(unittest.TestCase):
    def test_remembered_panel_and_slow_search_now_and_then(self):
        g = gt.GridText(ocr=None)
        g._vote = lambda crop, h: (3002, 3312, 0)
        img = scene(wall=True)
        self.assertEqual(g.read(img), (3002, 3312, 0))
        near(self, g.box)
        g.find = None
        self.assertEqual(g.read(img), (3002, 3312, 0))      # (no search)
        searched = []
        g._read_by_word = lambda im: searched.append(1)
        blank = numpy.full_like(img, (40, 90, 30))
        g.read(blank)
        g.read(blank)
        self.assertEqual(len(searched), 1)                   # (not every frame)

    def test_found_by_the_word_read_there_first(self):
        # (no panel edge search while the line found by the word still reads)
        g = gt.GridText(ocr=None)
        g.line = (10, 10, 200, 40)
        g._read_line = lambda im: (3164, 3486, 0)
        with unittest.mock.patch.object(gt, 'find_boxes') as fb:
            self.assertEqual(g.read(scene()), (3164, 3486, 0))
        fb.assert_not_called()

    def test_a_search_out_of_time_waits_and_the_word_is_tried(self):
        g = gt.GridText(ocr=None)
        tried = []
        g._read_by_word = lambda im: tried.append(1) or (3164, 3486, 0)

        def slow(img, area):
            import time
            time.sleep(gt.SEARCH_BUDGET + 0.05)
            return [(0, 0, 100, 50)]                 # (a wrong box)
        g._vote = lambda crop, h: None
        with unittest.mock.patch.object(gt, 'SEARCH_BUDGET', 0.05), \
                unittest.mock.patch.object(gt, 'find_boxes', side_effect=slow) as fb:
            self.assertEqual(g.read(scene()), (3164, 3486, 0))
            g.line = None
            g.word_search_at = 0.0
            g.read(scene())
        self.assertEqual(fb.call_count, 1)           # (not again straight away)
        self.assertEqual(len(tried), 2)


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

    def test_stretched_reads_by_the_edge(self):
        g = self.gauge(True)
        reader = gt.GridText(ocr=None)
        reader._vote = lambda crop, h: (3002, 3312, 0)
        g._text = reader
        g.update()
        self.assertTrue(g.located)
        self.assertEqual(g.tile.coordinates(), (3002, 3312, 0))
        g.relocate()
        self.assertFalse(g.located)
        self.assertIsNone(reader.box)

    def test_one_to_one_never_uses_the_edge_reader(self):
        from wizard_eyes.game_objects.gauges.grid_info import GridInfo
        g = self.gauge(False)
        with unittest.mock.patch.object(GridInfo, '_update_stretched') as st, \
                unittest.mock.patch('wizard_eyes.dynamic_menus.locatable.Locatable.update'):
            g.update()
        st.assert_not_called()


if __name__ == '__main__':
    unittest.main()
