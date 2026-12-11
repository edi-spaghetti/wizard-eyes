"""RuneLite tile info overlay: the Tile line read with the digit templates."""
from unittest import TestCase

import numpy

from wizard_eyes.tile_info import TileInfoReader, find_tile


def draw(img, text: str, x: int, y: int):
    """White digits (the engine's own templates) at x, y; a space is a gap."""
    from wizard_eyes.game_objects.gauges.constants import NUMBERS
    for ch in text:
        if ch == ' ':
            x += 12
            continue
        t = NUMBERS[int(ch)]
        h, w = t.shape
        img[y:y + h, x:x + w][t > 0] = 255
        x += w + 1
    return img


def overlay(x=600, y=400):
    img = numpy.zeros((800, 1200, 3), numpy.uint8)
    draw(img, '3187 3242 0', x, y)          # Tile
    draw(img, '398 405 3', x, y + 14)       # Chunk (not 4 + 4 + 1)
    draw(img, '49 50 59', x, y + 28)        # Region
    return img


class TileInfo(TestCase):

    def test_find_anywhere(self):
        got = find_tile(overlay())
        self.assertIsNotNone(got)
        self.assertEqual(got[0], (3187, 3242, 0))

    def test_region(self):
        img = overlay(600, 400)
        self.assertIsNone(find_tile(img, (0, 0, 500, 300)))
        self.assertEqual(find_tile(img, (550, 380, 900, 460))[0], (3187, 3242, 0))

    def test_reader_follows_the_overlay(self):
        r = TileInfoReader()
        self.assertEqual(r.read(overlay(600, 400)), (3187, 3242, 0))
        x1, y1, x2, y2 = r.box
        self.assertTrue(x1 <= 600 <= x2 and y1 <= 400 <= y2)
        self.assertEqual(r.read(overlay(600, 400)), (3187, 3242, 0))     # (from its box)
        self.assertEqual(r.read(overlay(100, 100)), (3187, 3242, 0))     # (moved: found again)
        self.assertIsNone(r.read(numpy.zeros((800, 1200, 3), numpy.uint8)))
        self.assertIsNone(r.box)
