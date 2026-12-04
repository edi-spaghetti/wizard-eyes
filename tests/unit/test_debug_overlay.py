"""Debug mode (--show): draw calls draw on a canvas of their own, never on
the image the bot reads; the overlay gets only what was drawn."""
import unittest

import numpy

try:
    import cv2
except ImportError:     # (the planner's venv has no OpenCV)
    cv2 = None


@unittest.skipIf(cv2 is None, 'needs OpenCV')
class TestFrames(unittest.TestCase):

    def canvas(self):
        c = numpy.zeros((120, 200, 4), numpy.uint8)
        # (a 3-value colour, as the draw calls use: alpha stays 0)
        cv2.rectangle(c, (30, 40), (60, 70), (0, 255, 0), 1)
        cv2.putText(c, 'idle', (100, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.33,
                    (255, 255, 255), thickness=1)
        return c

    def test_finish_makes_drawn_pixels_opaque_and_the_rest_clear(self):
        from wizard_eyes.debug_overlay import finish
        c = finish(self.canvas())
        self.assertEqual(c[40, 30].tolist(), [0, 255, 0, 255])
        self.assertEqual(c[0, 0].tolist(), [0, 0, 0, 0])
        self.assertEqual(set(numpy.unique(c[..., 3])), {0, 255})

    def test_crop_and_round_trip(self):
        from wizard_eyes.debug_overlay import (HEADER, crop, decode, encode,
                                               finish)
        c = finish(self.canvas())
        x, y, part = crop(c)
        self.assertEqual((x, y), (30, 40))
        self.assertLess(part.size, c.size)
        frame = encode(1234, c)
        handle, back = decode(frame[:HEADER.size], frame[HEADER.size:])
        self.assertEqual(handle, 1234)
        self.assertTrue(numpy.array_equal(back, c))

    def test_an_empty_canvas_clears_the_overlay(self):
        from wizard_eyes.debug_overlay import HEADER, crop, decode, encode
        c = numpy.zeros((50, 80, 4), numpy.uint8)
        self.assertIsNone(crop(c))
        frame = encode(7, c)
        self.assertEqual(len(frame), HEADER.size)
        handle, back = decode(frame, b'')
        self.assertEqual((handle, back.shape, int(back.sum())),
                         (7, (50, 80, 4), 0))


class TestShape(unittest.TestCase):

    def test_runs_cover_exactly_the_drawn_pixels(self):
        from wizard_eyes.debug_overlay import runs
        mask = numpy.zeros((6, 10), bool)
        mask[1, 2:5] = True
        mask[1, 7] = True
        mask[3, 0:10] = True
        mask[5, 9] = True
        rects = runs(mask)
        self.assertEqual(rects, [(2, 1, 3, 1), (7, 1, 1, 1), (0, 3, 10, 1),
                                 (9, 5, 1, 1)])
        back = numpy.zeros_like(mask)
        for x, y, w, h in rects:
            back[y:y + h, x:x + w] = True
        self.assertTrue(numpy.array_equal(back, mask))
        self.assertEqual(runs(numpy.zeros((3, 3), bool)), [])


@unittest.skipIf(cv2 is None, 'needs OpenCV')
class TestDrawImg(unittest.TestCase):

    def test_the_overlay_canvas_is_transparent_and_the_bot_image_untouched(
            self):
        from wizard_eyes.client import Client
        c = Client.__new__(Client)
        c._original_img = numpy.full((10, 20, 4), 90, numpy.uint8)
        c._draw_img = None
        cv2.rectangle(c.draw_img, (1, 1), (5, 5), (0, 0, 255), 1)
        self.assertEqual(int(c.original_img[1, 1, 2]), 90)
        self.assertEqual(c.draw_img[1, 1].tolist(), [0, 0, 255, 0])
        self.assertEqual(c.draw_img[8, 8].tolist(), [0, 0, 0, 0])
        self.assertIs(c.draw_img, c.draw_img)       # (one per frame)


if __name__ == '__main__':
    unittest.main()
