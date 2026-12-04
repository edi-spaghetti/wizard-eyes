"""RightClickMenu.locate: only near the click, never on a bad score, and a
menu that never shows is forgotten (2026-11-30: a cleaner spent 46 min with
10-20 s frames, "More than one TL bounding box detected" every frame)."""
import logging
import unittest
from unittest import mock

import numpy

from wizard_eyes.game_objects.right_click_menu import RightClickMenu

TEMPLATE = numpy.full((21, 99), 85, numpy.uint8)
TEMPLATE[1:, 1:] = 0
TEMPLATE[-2:, 2:] = 85


class Client:
    BGRA = 'bgra'

    def __init__(self, img):
        self.img = img
        self.time = 0.0
        self.calls = []

    def get_bbox(self):
        h, w = self.img.shape[:2]
        return 0, 0, w - 1, h - 1

    def get_img_at(self, bbox, mode=None):
        self.calls.append(bbox)
        x1, y1, x2, y2 = bbox
        img = self.img[y1:y2 + 1, x1:x2 + 1]
        if mode == self.BGRA:
            img = numpy.dstack([img] * 4)
        return img


def menu(client, x, y):
    m = RightClickMenu.__new__(RightClickMenu)
    m.client = client
    m.parent = client
    m.logger = logging.getLogger('test')
    m._templates = {'top_left': 255 - TEMPLATE,
                   'bottom_right': 255 - TEMPLATE}
    m.x, m.y = x, y
    m.located = False
    m.items = []
    m._looking_since = None
    m.clear_bbox = lambda: None
    return m


class LocateTest(unittest.TestCase):

    def test_searches_only_up_and_left_of_the_click(self):
        client = Client(numpy.zeros((800, 1200), numpy.uint8))
        self.assertFalse(menu(client, 600, 400).locate())
        x1, y1, x2, y2 = client.calls[0]
        self.assertEqual((x1, y1), (300, 250))
        self.assertEqual((x2, y2), (600 + 99, 400 + 21))

    def test_bad_scores_never_match(self):
        client = Client(numpy.zeros((800, 1200), numpy.uint8))
        scores = numpy.full((200, 300), numpy.nan, numpy.float32)
        scores[5, 5] = -numpy.inf
        with mock.patch('cv2.matchTemplate', return_value=scores):
            self.assertFalse(menu(client, 600, 400).locate())
        self.assertEqual(len(client.calls), 1)     # no candidate followed up

    def test_follows_up_only_the_best_few(self):
        client = Client(numpy.zeros((800, 1200), numpy.uint8))
        scores = numpy.zeros((200, 300), numpy.float32)   # all "perfect"
        with mock.patch('cv2.matchTemplate', return_value=scores):
            menu(client, 600, 400).locate()
        self.assertEqual(len(client.calls),
                         1 + RightClickMenu.MAX_CANDIDATES)

    def test_a_menu_that_never_shows_is_forgotten(self):
        client = Client(numpy.zeros((800, 1200), numpy.uint8))
        m = menu(client, 600, 400)
        m.reset = mock.Mock()
        with mock.patch.object(RightClickMenu, 'locate', return_value=False):
            m.update()
            client.time = 2
            m.update()
            m.reset.assert_not_called()
            client.time = 3.5
            m.update()
        m.reset.assert_called_once()


if __name__ == '__main__':
    unittest.main()
