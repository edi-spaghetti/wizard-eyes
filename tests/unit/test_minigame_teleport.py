import os
import tempfile
from pathlib import Path
from unittest import TestCase, mock

import cv2
import numpy

from wizard_eyes import minigame_teleport as mt
from wizard_eyes.minigame_teleport import (Cooldowns, MenuLayout,
                                           MinigameTeleport, is_locked)
from wizard_eyes.teleports import Teleports


class TestMinigameTeleport(TestCase):

    def setUp(self):
        rng = numpy.random.RandomState(0)
        self.templates = {n: rng.randint(0, 255, s, numpy.uint8) for n, s in
                          (('title', (16, 78)), ('spell', (21, 21)),
                           ('soul_wars', (64, 62)), ('continue', (16, 149)))}
        mock.patch.object(mt, 'load_template',
                          side_effect=self.templates.get).start()
        self.down = mock.patch.object(mt.pyautogui, 'mouseDown').start()
        mock.patch.object(mt.pyautogui, 'mouseUp').start()
        self.move = mock.patch.object(mt.pyautogui, 'moveTo').start()
        mock.patch.object(mt.time, 'sleep').start()
        self.saved = mock.patch.object(MinigameTeleport,
                                       '_save_debug').start()
        self.now = 1000.0
        mock.patch.object(mt.time, 'time',
                          side_effect=lambda: self.now).start()
        self.addCleanup(mock.patch.stopall)
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.cooldowns = Cooldowns('x', Path(self.dir.name) / 'x.local.json')
        self.app = mock.MagicMock()
        self.app.msg = []
        c = self.app.client
        c.get_bbox.return_value = (0, 0, 1400, 1000)
        c.tabs.inventory.located = True
        c.tabs.inventory.get_bbox.return_value = (1039, 966, 1071, 1001)
        self.pos = (2536, 3573, 0)
        c.gauges.minimap.gps.get_coordinates.side_effect = lambda: self.pos
        self.layout = MenuLayout.load()
        self.img = numpy.full((1000, 1400), 60, numpy.uint8)
        self.put('spell', 1200, 700)
        self.show()
        self.tele = MinigameTeleport(
            self.app, Teleports().methods['minigame_soul_wars'],
            self.cooldowns)

    def put(self, name, x, y):
        t = self.templates[name]
        self.img[y:y + t.shape[0], x:x + t.shape[1]] = t

    def show(self):
        self.app.client.img = self.img
        self.app.client.original_img = numpy.dstack([self.img] * 4)

    def steps(self, n):
        for _ in range(n):
            self.now += 0.5
            result = self.tele.step()
            if result is not None:
                return result

    TITLE = (540, 274)

    def draw_menu(self, scroll, emblem=True):
        """The menu at ``scroll``: title, scroll bar (thumb 80 high) and the
        soul wars emblem where the layout says, if it's in the view."""
        lay, (tx, ty) = self.layout, self.TITLE
        self.img[ty:ty + 340, tx - 220:tx + 290] = 60
        self.put('title', tx, ty)
        x, y1 = tx + lay.bar_x, ty + lay.track_top
        self.img[y1:y1 + lay.track_height, x - 6:x + 7] = 30
        top = y1 + round(scroll * (lay.track_height - 80) / lay.max_scroll)
        self.img[top:top + 80, x - 6:x + 7] = 90
        dx, dy = lay.emblem_at('soul_wars', scroll)
        if emblem and lay.view_top <= dy and \
                dy + 64 <= lay.view_top + lay.view_height:
            self.put('soul_wars', tx + dx, ty + dy)
        self.show()

    def open_menu(self, emblem=True, scroll=None):
        self.steps(2)
        self.assertEqual(self.tele.state, 'menu')
        self.draw_menu(self.layout.target('soul_wars')
                       if scroll is None else scroll, emblem)

    def test_casts_and_lands(self):
        self.open_menu()
        self.steps(3)
        self.assertEqual(self.tele.state, 'leaving')
        x1, y1, x2, y2 = self.app.client.screen.click_aoi.call_args[0]
        dx, dy = self.layout.emblem_at('soul_wars',
                                       self.layout.target('soul_wars'))
        ex, ey = self.TITLE[0] + dx, self.TITLE[1] + dy
        self.assertTrue(ex < x1 < x2 < ex + 220 and ey < y1 < y2 < ey + 64)
        self.down.assert_not_called()       # no drag: it was showing
        self.steps(20)
        self.pos = (2211, 2858, 0)
        self.assertTrue(self.steps(10))
        self.assertGreater(self.cooldowns.left('minigame'), 1100)

    def test_interrupted(self):
        self.open_menu()
        self.assertIs(self.steps(100), False)
        self.assertEqual(self.cooldowns.left('minigame'), 0)

    def test_continues_the_dialogue(self):
        self.open_menu()
        self.steps(3)
        self.assertEqual(self.tele.state, 'leaving')
        self.put('continue', 186, 966)      # (chat box, bottom left)
        self.show()
        self.steps(1)
        keys = self.app.client.screen.press_key
        keys.assert_called_once_with('space')
        self.steps(3)                       # still showing: not again yet
        self.assertEqual(keys.call_count, 1)
        self.img[:] = 60                    # gone
        self.show()
        self.steps(30)                      # the 25 s count from the press
        self.assertEqual(keys.call_count, 1)
        self.pos = (2211, 2858, 0)
        self.assertTrue(self.steps(10))

    def test_continues_twice_at_most(self):
        self.open_menu()
        self.steps(3)
        self.put('continue', 186, 966)
        self.show()
        self.steps(30)
        self.assertEqual(
            [c[0][0] for c in self.app.client.screen.press_key.call_args_list],
            ['space', 'space'])

    def test_no_dialogue_no_keys(self):
        self.open_menu()
        self.steps(3)
        self.steps(20)
        self.app.client.screen.press_key.assert_not_called()

    def test_drags_the_scroll_bar_to_it(self):
        self.open_menu(scroll=0)            # (the list at the top)
        self.steps(3)
        self.assertEqual(self.down.call_count, 1)
        lay = self.layout
        # from the thumb's middle, down by what scrolls to its row
        start = self.app.client.screen.mouse_to.call_args[0]
        end = self.move.call_args[0]
        self.assertAlmostEqual(start[0], self.TITLE[0] + lay.bar_x, delta=1)
        self.assertAlmostEqual(start[1], self.TITLE[1] + lay.track_top + 40,
                               delta=3)
        self.assertAlmostEqual(end[1] - self.TITLE[1] - lay.track_top - 40,
                               lay.thumb_move(80, lay.target('soul_wars')),
                               delta=5)
        self.draw_menu(lay.target('soul_wars'))
        self.steps(3)
        self.assertEqual(self.tele.state, 'leaving')
        self.assertEqual(self.down.call_count, 1)

    def test_gives_up_after_two_drags(self):
        self.open_menu(emblem=False)
        self.assertIs(self.steps(20), False)
        self.assertEqual(self.down.call_count, mt.MAX_DRAGS)
        self.app.client.screen.press_key.assert_called_once_with('esc')
        self.saved.assert_called_once()
        self.assertIn('not where the layout says', self.tele.failed)

    def test_locked(self):
        self.open_menu()
        with mock.patch.object(mt, 'is_locked', return_value=True):
            self.assertIs(self.steps(5), False)
        self.assertEqual(
            self.app.client.screen.click_aoi.call_count, 1)  # the spell

    def test_opens_the_magic_tab_twice_at_most(self):
        self.img[:] = 60
        self.show()
        self.assertIs(self.steps(60), False)
        calls = self.app.client.screen.click_aoi.call_args_list
        self.assertEqual(len(calls), 2)
        x1, y1, x2, y2 = calls[0][0]
        self.assertTrue(1138 < x1 < 1154 < x2 < 1171)

    def test_cooldown(self):
        self.cooldowns.start('minigame', 600)
        self.assertIs(self.steps(1), False)
        self.app.client.screen.click_aoi.assert_not_called()

    def test_menu_does_not_open(self):
        self.assertIs(self.steps(30), False)

    def test_red_text(self):
        tile = numpy.full((70, 220, 4), 60, numpy.uint8)
        self.assertFalse(is_locked(tile))
        tile[30:34, 100:110] = (0, 0, 255, 255)
        self.assertTrue(is_locked(tile))

    def test_every_minigame_has_a_template_name(self):
        methods = Teleports().methods
        for key, m in methods.items():
            if key.startswith('minigame_'):
                self.assertEqual(m.minigame, key[len('minigame_'):])


class TestMenuLayout(TestCase):
    """Against the real menu (vm10, 2026-12-15): crops with the title's top
    left at (213, 5)."""

    def setUp(self):
        self.layout = MenuLayout.load()

    def read(self, name):
        path = os.path.join(os.path.dirname(__file__), '..', 'fixtures',
                            name)
        img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2GRAY)
        thumb = self.layout.thumb(img, 213, 5)
        return thumb, self.layout.scroll_of(*thumb, 5)

    def test_thumb_and_scroll(self):
        self.assertEqual(self.read('minigame_menu_top.png'), ((48, 80), 0))
        thumb, scroll = self.read('minigame_menu_scrolled.png')
        self.assertEqual(thumb, (166, 80))
        self.assertAlmostEqual(scroll, 417, delta=4)    # (measured)

    def test_every_minigame_teleport_is_in_the_layout(self):
        for key, m in Teleports().methods.items():
            if m.minigame:
                self.assertIn(m.minigame, self.layout.order, key)

    def test_targets_show_the_whole_row(self):
        lay = self.layout
        self.assertEqual(lay.max_scroll, 621)
        for name in lay.order:
            t = lay.target(name)
            self.assertTrue(0 <= t <= lay.max_scroll)
            # (and anywhere a drag's jitter may end)
            lo, hi = lay.showing(name)
            self.assertTrue(lo <= t <= hi, name)
            for s in (t, lo, hi):
                _, y = lay.emblem_at(name, s)       # (the tile: 4 above)
                self.assertGreaterEqual(y - 4, lay.view_top, name)
                self.assertLessEqual(y - 4 + 72,
                                     lay.view_top + lay.view_height, name)
        self.assertEqual(lay.place('nightmare_zone'), (6, 0))
        self.assertEqual(lay.place('pest_control'), (6, 1))
