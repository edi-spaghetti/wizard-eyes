"""The plugin catalog (wizard_eyes.planner.plugins): manifests beside the bot
scripts, found under the repos' bots/ folders (user, 2026-12-03)."""
import json
import os
import tempfile
import unittest
from pathlib import Path

from wizard_eyes.planner import plugins

MIXER = {
    'plugin': 1, 'name': 'potion-mixer', 'title': 'Potion mixer',
    'script': 'potion-mixer.py',
    'needs': {'members': True, 'teleports': True},
    'partners': {'cleaner': {'plugin': 'herb-cleaner', 'optional': True,
                             'arg': '--partner'}},
    'settings': {
        'herbs': {'type': 'choices', 'multiple': True, 'arg': '--herbs',
                  'choices': ['irit', 'guam', 'ranarr'],
                  'default': ['irit', 'guam']},
        'world_hops': {'type': 'flag', 'default': True, 'arg': '--world-hops',
                       'off_arg': '--no-world-hops'},
        'overlay': {'type': 'flag', 'default': False, 'arg': '--log-overlay'},
        'wait': {'type': 'number', 'default': 15, 'min': 1, 'max': 60,
                 'arg': '--collect-every'}},
    'args': ['--username', '{account}', '--teleports', '{teleports}',
             '--coordinator', '{planner}'],
    'chores': {'bank_move': {'every': [4, 8]}},
    'checklist': ['bank tags'],
}
CLEANER = {'plugin': 1, 'name': 'herb-cleaner', 'script': 'herb-cleaner.py',
           'args': ['--username', '{account}']}


class TestPlugins(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.repo = Path(self.tmp.name) / 'experiments'
        (self.repo / '.git').mkdir(parents=True)
        self.herbs = self.repo / 'bots' / 'herblore'
        self.herbs.mkdir(parents=True)

    def put(self, manifest, script=True, where=None):
        d = where or self.herbs
        d.mkdir(parents=True, exist_ok=True)
        if script:
            (d / manifest['script']).write_text('# bot')
        (d / (manifest['script'][:-3] + plugins.SUFFIX)).write_text(
            json.dumps(manifest))

    def test_found_under_bots_and_checked(self):
        self.put(MIXER)
        self.put(CLEANER)
        group = self.repo / 'botfarm' / 'herbitrage'
        group.mkdir(parents=True)
        self.assertEqual(plugins.repo_root(group), self.repo)
        found, problems = plugins.discover([self.repo, self.repo])
        self.assertEqual(problems, [])
        self.assertEqual(sorted(found), ['herb-cleaner', 'potion-mixer'])
        m = found['potion-mixer']
        self.assertEqual(m['script'], os.path.join('bots', 'herblore',
                                                   'potion-mixer.py')
                         .replace('/', '\\'))
        self.assertEqual(m['needs'], {'members': True, 'teleports': True,
                                      'vm_types': ['windows', 'linux']})
        self.assertEqual([s['name'] for s in m['settings']],
                         ['herbs', 'world_hops', 'overlay', 'wait'])

    def test_a_broken_manifest_is_a_problem_not_the_end(self):
        self.put(MIXER)
        self.put(dict(CLEANER, name='Bad Name'))
        self.put(dict(CLEANER, name='lost', script='lost.py'), script=False,
                 where=self.repo / 'bots' / 'other')
        self.put(dict(MIXER, script='mixer2.py'))              # same name
        (self.herbs / 'junk.plugin.json').write_text('{not json')
        found, problems = plugins.discover([self.repo])
        self.assertEqual(sorted(found), ['potion-mixer'])
        said = ' | '.join(p['problem'] for p in problems)
        for bit in ('Bad Name', 'not found', 'also in', 'JSON',
                    'no plugin herb-cleaner'):
            self.assertIn(bit, said)

    def test_bad_settings_refused(self):
        for bad in ({'type': 'slider'},
                    {'type': 'choices', 'choices': []},
                    {'type': 'choices', 'choices': ['a'], 'default': 'b'},
                    {'type': 'flag', 'arg': 'no-dash'},
                    {'type': 'number', 'default': 99, 'max': 10}):
            self.put(dict(MIXER, settings={'x': bad}, partners={}))
            found, problems = plugins.discover([self.repo])
            self.assertNotIn('potion-mixer', found, bad)
        self.put(dict(MIXER, partners={}, args=['--x', '{nope}']))
        self.assertIn('placeholder',
                      plugins.discover([self.repo])[1][0]['problem'])

    def test_controls(self):
        """A plugin's own buttons on the VM window's strip (2026-12-07)."""
        self.put(dict(CLEANER, controls=[
            {'command': 'sync_levels', 'label': 'Sync levels',
             'when': 'working'}]))
        c = plugins.discover([self.repo])[0]['herb-cleaner']
        self.assertEqual(c['controls'], [{'command': 'sync_levels',
                                          'label': 'Sync levels',
                                          'when': ['working']}])
        for bad in ([{'command': 'Bad Name'}], [{'command': 'pause'}],
                    {'command': 'x'}, [{'command': 'x', 'when': 3}]):
            self.put(dict(CLEANER, controls=bad))
            self.assertNotIn('herb-cleaner', plugins.discover([self.repo])[0],
                             bad)

    def test_command_line(self):
        self.put(MIXER)
        self.put(CLEANER)
        m = plugins.discover([self.repo])[0]['potion-mixer']
        ctx = {'account': 'LootGoblin50', 'teleports': ['minigame_a', 'b'],
               'planner': 'http://10.0.2.2:18766',
               'partners': {'cleaner': 'Afantii'}}
        self.assertEqual(plugins.command_args(m, {}, ctx), [
            '--herbs', 'irit', 'guam', '--world-hops', '--collect-every', '15',
            '--username', 'LootGoblin50', '--teleports', 'minigame_a', 'b',
            '--coordinator', 'http://10.0.2.2:18766', '--partner', 'Afantii'])
        out = plugins.command_args(
            m, {'herbs': ['ranarr'], 'world_hops': False, 'overlay': True},
            {'account': 'X', 'teleports': [], 'planner': 'u'})
        self.assertEqual(out, ['--herbs', 'ranarr', '--no-world-hops',
                               '--log-overlay', '--collect-every', '15',
                               '--username', 'X', '--coordinator', 'u'])
        with self.assertRaises(plugins.BadPlugin):
            plugins.command_args(m, {'herbs': ['snapdragon']}, ctx)

    def test_the_herb_plugins_in_the_farm_repo(self):
        """The real manifests (experiments repo beside the engine), if
        it's there."""
        repo = Path(__file__).resolve().parents[3] / 'wizard-eyes-experiments'
        if not (repo / 'bots').is_dir():
            self.skipTest('no experiments repo beside the engine')
        found, problems = plugins.discover([repo])
        self.assertEqual(problems, [])
        self.assertIn('potion-mixer', found)
        self.assertIn('herb-cleaner', found)
        self.assertIn('bank_move', found['potion-mixer']['chores'])


if __name__ == '__main__':
    unittest.main()
