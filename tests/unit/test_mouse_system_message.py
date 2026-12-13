"""The game's loading boxes, found in the client image's top-left corner."""
import unittest
from types import SimpleNamespace as NS

import numpy

from wizard_eyes.mouse_options import MouseOptions


def options(img):
    mo = MouseOptions.__new__(MouseOptions)
    mo.client = NS(img=img)
    box = numpy.zeros((21, 80), numpy.uint8)
    box[2:19, 2:78] = 255
    box[8:12, 10:70] = 0
    mo.system_templates = {'waiting': box}
    return mo, box


class TestSystemMessage(unittest.TestCase):

    def test_box_at_the_top_left(self):
        img = numpy.full((600, 800), 60, numpy.uint8)
        mo, box = options(img)
        self.assertIsNone(mo.system_message())
        img[29:50, 6:86] = box
        self.assertEqual(mo.system_message(), 'waiting')

    def test_elsewhere_is_not_looked_at(self):
        img = numpy.full((600, 800), 60, numpy.uint8)
        mo, box = options(img)
        img[300:321, 300:380] = box
        self.assertIsNone(mo.system_message())

    def test_no_image(self):
        mo, _ = options(None)
        self.assertIsNone(mo.system_message())


if __name__ == '__main__':
    unittest.main()
