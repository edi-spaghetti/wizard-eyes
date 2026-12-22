from unittest import TestCase, mock

from wizard_eyes.application import Application
from wizard_eyes.dynamic_menus.widget import AbstractWidget


def widget(auto_locate, located):
    # skip __init__ (loads templates): only the click guard is under test
    cls = type('Widget', (AbstractWidget,), {
        'interface_class': None, '__abstractmethods__': frozenset()})
    w = object.__new__(cls)
    w.name, w.auto_locate, w.located = 'inventory', auto_locate, located
    w.client, w._clicked = mock.MagicMock(), []
    w._bbox = (0, 0, 10, 10)
    w.client.screen.click_aoi.return_value = (5, 5)
    w.client.screen.map_between.return_value = 1
    return w


class TestWidgetClickable(TestCase):

    def test_unlocated_is_not_clicked(self):
        w = widget(auto_locate=True, located=False)
        self.assertEqual(w.click(), (-1, -1))
        w.client.screen.click_aoi.assert_not_called()

    def test_located_is_clicked(self):
        w = widget(auto_locate=True, located=True)
        self.assertEqual(w.click(), (5, 5))

    def test_hand_positioned_is_clicked(self):
        w = widget(auto_locate=False, located=False)
        self.assertEqual(w.click(), (5, 5))

    def test_click_tab_waits(self):
        app, w = mock.MagicMock(msg=[]), widget(True, False)
        Application._click_tab(app, w)
        w.client.screen.click_aoi.assert_not_called()
        self.assertIn('not located yet', app.msg[0])


class TestWidgetLocateFlatPatch(TestCase):
    """A flat patch of screen (snow, a black cave) scores +-inf / nan on a
    normed match (OpenCV divides by its ~0 variance): it must never be taken
    for the widget (2026-12-22: the chat's All tab was located in the snow
    and clicked as "Walk here" for 2 h)."""

    def test_inf_score_is_not_the_widget(self):
        import numpy
        template = numpy.full((22, 56), 120, dtype=numpy.uint8)
        img = numpy.full((300, 400), 120, dtype=numpy.uint8)
        scores = numpy.zeros((300 - 22 + 1, 400 - 56 + 1), numpy.float32)
        scores[20, 300] = numpy.inf      # the flat patch, found first
        scores[21, 301] = numpy.nan
        scores[250, 10] = 0.999          # the tab
        w = widget(auto_locate=True, located=False)
        # (a fresh subclass per test: class attributes shadow properties)
        type(w).templates = {'all': template}
        type(w).masks = {'all': numpy.full_like(template, 255)}
        w.METHOD_MAPPING = {}
        w.match_threshold = .99
        w.client.img = img
        w.client.globalise = lambda x1, y1, x2, y2: (x1, y1, x2, y2)
        w.client.get_img_at = \
            lambda b: img[b[1]:b[3] + 1, b[0]:b[2] + 1]
        found = []
        w.set_aoi = lambda *b: found.append(b)
        w.logger, w.parent = mock.MagicMock(), mock.MagicMock()
        with mock.patch('cv2.matchTemplate', return_value=scores):
            self.assertTrue(w.locate())
        self.assertEqual(found, [(10, 250, 65, 271)])
