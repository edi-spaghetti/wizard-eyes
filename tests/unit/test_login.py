import json
import os
import shutil
import tempfile
from unittest import TestCase, mock

from wizard_eyes import login


class TestOldSchoolPage(TestCase):
    """Play + the "RuneLite" box (or the logo) = the Old School page; Play
    alone could be another game's page (user, 2026-12-02)."""

    def page(self, *shown):
        with mock.patch.object(login, 'find',
                               side_effect=lambda img, n: n in shown or None):
            return login.old_school_page(None)

    def test_page(self):
        self.assertTrue(self.page('launcher_play', 'launcher_runelite'))
        self.assertTrue(self.page('launcher_play', 'launcher_osrs_logo'))
        self.assertIsNone(self.page('launcher_play'))       # another game's
        self.assertIsNone(self.page('launcher_runelite'))

    def test_runelite_box_template_ships(self):
        t = login.template('launcher_runelite')
        self.assertEqual(t.ndim, 2)                         # grayscale

    def test_select_clicks_the_top_bar_icon_at_most_twice(self):
        clicks = []
        with mock.patch.object(login, 'grab_window',
                               return_value=(None, (100, 50))), \
                mock.patch.object(login, 'old_school_page',
                                  return_value=None), \
                mock.patch.object(login, 'focus_window'), \
                mock.patch.object(login, 'drag_window'), \
                mock.patch.object(login, 'click_box',
                                  side_effect=lambda *b: clicks.append(b)), \
                mock.patch.object(login, 'LAUNCHER_SELECT_EVERY', 0), \
                mock.patch.object(login.time, 'sleep'):
            t = [0.0]

            def clock():
                t[0] += 2
                return t[0]
            with mock.patch.object(login.time, 'time', side_effect=clock):
                _, _, play = login.wait_for_launcher_page(1, timeout=60)
        self.assertIsNone(play)
        self.assertEqual(len(clicks), login.LAUNCHER_SELECT_TRIES)
        x, y = login.LAUNCHER_OSRS_TAB
        self.assertEqual(clicks[0], (100 + x - 12, 50 + y - 12,
                                     100 + x + 12, 50 + y + 12))


class TestLauncherSettings(TestCase):

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir)
        os.makedirs(os.path.join(self.dir, 'Jagex Launcher'))

    def write_settings(self, data):
        with open(os.path.join(self.dir, 'Jagex Launcher', 'settings.json'), 'w') as f:
            json.dump(data, f)

    def test_selected_character_id(self):
        self.write_settings({'gamePreferences': {
            'lastGameAccountByGameId': {'osrs': '123', 'runescape': None}}})
        with mock.patch.dict(os.environ, {'LOCALAPPDATA': self.dir}):
            self.assertEqual(login.launcher_selected_character_id(), '123')

    def test_missing_settings(self):
        with mock.patch.dict(os.environ, {'LOCALAPPDATA': self.dir}):
            self.assertIsNone(login.launcher_selected_character_id())


class TestAccountCache(TestCase):

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir)
        p = mock.patch.object(login, 'accounts_cache_path',
                              return_value=os.path.join(self.dir, 'a.json'))
        p.start()
        self.addCleanup(p.stop)

    def test_remember_is_case_insensitive(self):
        self.assertEqual(login.load_account_cache(), {})
        login.remember_account('Afantii', '42')
        self.assertEqual(login.load_account_cache(), {'afantii': '42'})
        login.remember_account('AFANTII', '43')
        self.assertEqual(login.load_account_cache(), {'afantii': '43'})
