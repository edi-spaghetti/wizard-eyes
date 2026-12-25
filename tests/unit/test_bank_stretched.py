"""The bank in a stretched profile: found by its 1:1 corners on the picture
shrunk back to the game's size (user, 2026-12-18: the phone scrolls in it)."""
from unittest import TestCase

import cv2
import numpy

from wizard_eyes.game_objects.bank import stretched as st


def corner(seed, h, w):
    rng = numpy.random.default_rng(seed)
    t = rng.integers(0, 255, (h, w), dtype=numpy.uint8)
    return t, numpy.full((h, w), 255, numpy.uint8)


class TestStretchedBank(TestCase):

    def setUp(self):
        self.tl, self.tlm = corner(1, 35, 80)
        self.br, self.brm = corner(2, 43, 80)
        rng = numpy.random.default_rng(3)
        game = rng.integers(60, 90, (450, 640), dtype=numpy.uint8)
        # the bank 1:1: bottom right ends at (599, 422), so it starts at x 112
        game[380:423, 520:600] = self.br
        game[20:55, 112:192] = self.tl
        self.game = game

    def find(self, img, scale):
        return st.find_bank(img, self.tl, self.tlm, self.br, self.brm, scale)

    def test_found_twice_its_size(self):
        img = cv2.resize(self.game, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        box = self.find(img, 2.0)
        self.assertEqual(box, (224, 40, 1199, 845))
        self.assertTrue(st.still_there(img, box, self.br, self.brm, 2.0))
        # gone (closed): not there, not found
        img[760:846, 1040:1200] = 70
        self.assertFalse(st.still_there(img, box, self.br, self.brm, 2.0))
        self.assertIsNone(self.find(img, 2.0))

    def test_1_to_1(self):
        self.assertEqual(self.find(self.game, 1.0), (112, 20, 599, 422))

    def test_top_covered_is_the_pictures_top(self):
        self.game[20:55, 112:192] = 75          # (the title bar covered)
        self.assertEqual(self.find(self.game, 1.0)[1], 0)

    def test_small_window_stretches_less(self):
        # (user, 2026-12-25: the phone-size screen, 1280 x 800: the "good"
        # profile's 2.0 doesn't fit, RuneLite stretches the game 1.3 times)
        self.assertEqual(st.scales((1200, 1920), 2.0), [2.0])
        found = st.scales((774, 1281), 2.0)
        self.assertEqual(found[0], 2.0)
        self.assertTrue(any(abs(s - 1.3) < 0.02 for s in found), found)
        # (smooth corners: random noise doesn't survive a 1.3 times stretch,
        # the game's own drawing does)
        self.br = cv2.GaussianBlur(self.br, (0, 0), 2)
        self.tl = cv2.GaussianBlur(self.tl, (0, 0), 2)
        self.game[380:423, 520:600] = self.br
        self.game[20:55, 112:192] = self.tl
        scale = 998 / 765
        img = numpy.full((774, 1281), 75, numpy.uint8)
        big = cv2.resize(self.game, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
        img[28:28 + big.shape[0], 5:5 + big.shape[1]] = big[:746]
        self.assertIsNone(self.find(img, 2.0))
        box, at = st.find_bank_at(img, self.tl, self.tlm, self.br, self.brm, found)
        self.assertLess(abs(at - scale), 0.02)
        self.assertLess(abs(box[2] - (5 + 600 * scale - 1)), 4)
        self.assertTrue(st.still_there(img, box, self.br, self.brm, at))
