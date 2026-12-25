"""RuneLite's XP Tracker box: found by its border rows, the skill by its
icon, the number by the font's glyphs (user, 2026-12-18)."""
from unittest import TestCase

import numpy

from wizard_eyes import xp_box


class FakeGlyphs:
    def __init__(self, text, worst=1.0):
        self.text, self.worst, self.allowed = text, worst, None

    def read(self, mask, allowed=''):
        self.allowed = allowed
        return self.text, self.worst


def icon(seed):
    rng = numpy.random.default_rng(seed)
    a = rng.integers(0, 255, (25, 25, 4), dtype=numpy.uint8)
    a[..., 3] = 255
    a[:3, :3, 3] = 0
    return a


class TestXpBox(TestCase):

    def setUp(self):
        self.icons = {'magic': icon(1), 'prayer': icon(2)}
        self.img = numpy.full((400, 700, 3), 40, numpy.uint8)
        # a 2x box: rows 7 and 78, columns 357..609 (vm12's)
        self.img[7, 357:610] = xp_box.BORDER_BGR
        self.img[78, 357:610] = xp_box.BORDER_BGR
        big = numpy.repeat(numpy.repeat(self.icons['prayer'][..., :3], 2, 0), 2, 1)
        self.img[12:62, 365:415] = big

    def reader(self, text='10,313', worst=1.0):
        return xp_box.XpBox(2.0, FakeGlyphs(text, worst), icons=self.icons)

    def test_box_skill_and_number(self):
        r = self.reader()
        self.assertEqual(r.read(self.img), ('prayer', 10313))
        self.assertEqual(r.box, (357, 7, 609, 78))
        self.assertEqual(r.glyphs.allowed, '0123456789,')

    def test_faded_or_hidden_is_nothing(self):
        r = self.reader()
        r.read(self.img)
        self.img[7, 357:610] = (55, 66, 70)          # (fading: the border isn't exact)
        self.assertIsNone(r.read(self.img))
        self.assertEqual(r.box, (357, 7, 609, 78))   # (kept: it comes back there)

    def test_bad_number_or_unknown_icon(self):
        self.assertIsNone(self.reader('2,18g').read(self.img))
        self.assertIsNone(self.reader('2,189', worst=20).read(self.img))
        r = self.reader()
        r.icons = {k: v for k, v in r.icons.items() if k != 'prayer'}
        self.assertIsNone(r.read(self.img))

    def test_not_there_looked_for_now_and_then(self):
        img = numpy.full((400, 700, 3), 40, numpy.uint8)
        r = self.reader()
        self.assertIsNone(r.read(img))
        searched = r.searched
        self.assertIsNone(r.read(self.img))           # (too soon to look again)
        self.assertEqual(r.searched, searched)
        r.searched -= xp_box.SEARCH_EVERY
        self.assertEqual(r.read(self.img), ('prayer', 10313))

    def test_small_window_draws_it_smaller(self):
        # (user, 2026-12-25: the phone-size screen: the game 1.3 times its
        # size, not the profile's 2.0; vm12's box was 163 x 46)
        img = numpy.full((400, 700, 3), 40, numpy.uint8)
        img[56, 553:717] = xp_box.BORDER_BGR
        img[102, 553:717] = xp_box.BORDER_BGR
        import cv2
        small = cv2.resize(self.icons['prayer'][..., :3], None, fx=1.3, fy=1.3, interpolation=cv2.INTER_LINEAR)
        img[60:60 + small.shape[0], 558:558 + small.shape[1]] = small
        r = self.reader()
        self.assertEqual(r.read(img), ('prayer', 10313))
        self.assertAlmostEqual(r.scale, 1.3, delta=0.02)
        # another window size: looked for again
        r.searched = 0.0
        self.assertIsNone(r.read(img[:300, :600].copy() * 0 + 40))
        self.assertIsNone(r.box)
