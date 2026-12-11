import os
import tempfile
from unittest import TestCase, mock

from wizard_eyes import login
from wizard_eyes.runelite_profile import Profile, set_values


class TestMembership(TestCase):

    def test_members_by_default(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertTrue(login.members())
        for v in ('0', 'false', 'No'):
            with mock.patch.dict(os.environ, {'WIZARD_EYES_MEMBERS': v}):
                self.assertFalse(login.members())

    def test_free_world_without_the_list_is_stable_and_free(self):
        with mock.patch.dict(os.environ, {}, clear=True), \
                mock.patch('wizard_eyes.worlds.quiet_world', return_value=None):
            w = login.free_world('RawDogXtreme')
            self.assertIn(w, login.FREE_WORLDS)
            self.assertEqual(w, login.free_world('rawdogxtreme'))
        with mock.patch.dict(os.environ, {'WIZARD_EYES_WORLD': '335'}):
            self.assertEqual(login.free_world('anyone'), 335)
        self.assertNotIn(301, login.FREE_WORLDS)

    def test_free_world_is_a_quiet_one_from_the_list(self):
        from wizard_eyes.worlds import World
        quiet = World(456, 0, 'a', '-', 7, 100)
        with mock.patch.dict(os.environ, {}, clear=True), \
                mock.patch('wizard_eyes.worlds.quiet_world',
                           return_value=quiet) as q:
            self.assertEqual(login.free_world('x'), 456)
        q.assert_called_once_with(members=False)

    def test_set_values(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'p.properties')
            with open(path, 'w', newline='') as f:
                f.write('#c\r\ndefaultworld.defaultWorld=0\r\nother=1\r\n')
            changed = set_values(path, {'defaultworld.defaultWorld': '301',
                                        'runelite.defaultworldplugin': 'true'})
            self.assertEqual(changed, ['defaultworld.defaultWorld',
                                       'runelite.defaultworldplugin'])
            with open(path, newline='') as f:
                text = f.read()
            self.assertEqual(text, '#c\r\ndefaultworld.defaultWorld=301\r\n'
                                   'other=1\r\n'
                                   'runelite.defaultworldplugin=true\r\n')
            self.assertEqual(set_values(path, {'other': '1'}), [])

    def test_use_free_world_sets_the_active_profile(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'naughty-1.properties')
            open(path, 'w').close()
            with mock.patch('wizard_eyes.runelite_profile.active_profile',
                            return_value=Profile('naughty', 1, path)), \
                    mock.patch.dict(os.environ, {'WIZARD_EYES_WORLD': '308'}):
                self.assertEqual(login.use_free_world('x'), 308)
            with open(path) as f:
                self.assertIn('defaultworld.defaultWorld=308', f.read())

    def test_free_account_on_members_world_moves_once(self):
        window = login.ClientWindow(1, 'RuneLite', 2, 'runelite.exe')
        tries = []

        def log_in(w, timeout, username):
            tries.append(w)
            if len(tries) == 1:
                raise login.MembersWorld("members' world")
            return w
        with mock.patch.object(login, 'find_runelite_for',
                               return_value=window), \
                mock.patch.object(login, 'log_in', side_effect=log_in), \
                mock.patch.object(login, 'close_client') as close, \
                mock.patch.object(login, 'launch_from_launcher',
                                  return_value=window) as launch, \
                mock.patch.dict(os.environ, {'WIZARD_EYES_MEMBERS': '0'}):
            self.assertIs(login.ensure_logged_in('x'), window)
        close.assert_called_once()
        launch.assert_called_once()

    def test_member_on_members_world_stops(self):
        window = login.ClientWindow(1, 'RuneLite', 2, 'runelite.exe')
        with mock.patch.object(login, 'find_runelite_for',
                               return_value=window), \
                mock.patch.object(login, 'log_in',
                                  side_effect=login.MembersWorld('m')), \
                mock.patch.dict(os.environ, {'WIZARD_EYES_MEMBERS': '1'}):
            with self.assertRaises(login.MembersWorld) as e:
                login.ensure_logged_in('x')
        self.assertIn('membership ended', str(e.exception))
