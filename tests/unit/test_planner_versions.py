"""Groups versioned by tags (planner/versions.py, user 2026-12-14), the page's
version labels (code.pretty) and the planner reading a farm's files again
before a deploy / start (farms.fresh)."""
import json
import os
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

from wizard_eyes.planner import code, farms, versions
from wizard_eyes.planner.store import PlannerStore


def git(repo, *args):
    return subprocess.run(['git', '-C', str(repo), *args], check=True,
                          capture_output=True, text=True).stdout.strip()


def farm_json(engine='v1.0.0', note=''):
    return json.dumps({'name': 'Herbs', 'state_dir': 'data/test',
                       'code': {'engine': engine}, 'note': note,
                       'roles': {'mixer': {'script': 'bots/mix.py',
                                           'vm': 'vm10'}}}, indent=2)


class Repo:
    """A group's repo (a remote with tags) and the planner's checkout of it."""

    def __init__(self, root: Path):
        self.origin = root / 'origin'
        self.origin.mkdir()
        git(self.origin, 'init', '-q', '-b', 'main')
        git(self.origin, 'config', 'user.email', 't@t')
        git(self.origin, 'config', 'user.name', 't')
        (self.origin / 'groups' / 'herbs').mkdir(parents=True)
        (self.origin / '.gitignore').write_text('*.local.json\n')
        self.commit('first', 'v1.0.0')
        self.clone = root / 'clone'
        subprocess.run(['git', 'clone', '-q', str(self.origin),
                        str(self.clone)], check=True)
        self.folder = self.clone / 'groups' / 'herbs'

    def commit(self, note, tag=None, engine='v1.0.0'):
        (self.origin / 'groups' / 'herbs' / 'farm.json').write_text(
            farm_json(engine, note))
        git(self.origin, 'add', '-A')
        git(self.origin, 'commit', '-q', '-m', note)
        if tag:
            git(self.origin, 'tag', tag)


class TestVersions(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.r = Repo(Path(self.tmp.name))
        self.follow = {'version': {'follow': 'tags', 'locked': None}}

    def tearDown(self):
        self.tmp.cleanup()

    def note(self):
        return json.loads((self.r.folder / 'farm.json').read_text())['note']

    def test_tags_newest_first_and_semver_only(self):
        git(self.r.origin, 'tag', 'v1.10.0')
        git(self.r.origin, 'tag', 'v1.9.2')
        git(self.r.origin, 'tag', 'not-a-version')
        git(self.r.origin, 'tag', 'v2.0.0-rc1')
        self.assertEqual(versions.tags(self.r.origin),
                         ['v1.10.0', 'v1.9.2', 'v1.0.0'])

    def test_a_group_not_following_tags_is_left_alone(self):
        self.assertIsNone(versions.update(self.r.folder, {}))
        self.assertIsNone(versions.state(self.r.folder, {}))

    def test_moves_to_the_newest_tag_at_start(self):
        self.r.commit('two', 'v1.1.0', engine='v1.2.0')
        self.r.commit('untagged work')
        out = versions.update(self.r.folder, self.follow)
        self.assertEqual((out['moved'], out['to'], out['error']),
                         (True, 'v1.1.0', None))
        self.assertEqual(self.note(), 'two')     # (not the untagged commit)
        st = versions.state(self.r.folder, self.follow)
        self.assertEqual((st['current'], st['latest'], st['locked']),
                         ('v1.1.0', 'v1.1.0', None))
        # again: nothing to do
        self.assertFalse(versions.update(self.r.folder, self.follow)['moved'])

    def test_locked_stays_until_latest(self):
        self.r.commit('two', 'v1.1.0')
        locked = {'version': {'follow': 'tags', 'locked': 'v1.0.0'}}
        out = versions.update(self.r.folder, locked)
        self.assertEqual(out['to'], 'v1.0.0')
        self.assertEqual(self.note(), 'first')
        self.r.commit('three', 'v1.2.0')
        self.assertEqual(versions.update(self.r.folder, locked)['to'],
                         'v1.0.0')
        self.assertEqual(versions.state(self.r.folder, locked)['latest'],
                         'v1.2.0')
        self.assertEqual(versions.update(self.r.folder, self.follow)['to'],
                         'v1.2.0')
        self.assertEqual(self.note(), 'three')

    def test_a_checkout_with_its_own_changes_is_not_moved(self):
        self.r.commit('two', 'v1.1.0')
        (self.r.folder / 'farm.json').write_text('{"name": "edited"}')
        out = versions.update(self.r.folder, self.follow)
        self.assertFalse(out['moved'])
        self.assertIn('changes of its own', out['error'])
        # (its git-ignored farm.local.json doesn't count)
        git(self.r.clone, 'checkout', '-q', '--', '.')
        (self.r.folder / 'farm.local.json').write_text('{}')
        self.assertTrue(versions.update(self.r.folder, self.follow)['moved'])

    def test_no_network_uses_the_tags_already_fetched(self):
        git(self.r.clone, 'remote', 'set-url', 'origin',
            str(Path(self.tmp.name) / 'gone'))
        out = versions.update(self.r.folder, self.follow)
        self.assertEqual(out['to'], 'v1.0.0')
        self.assertIn('fetching tags failed', out['error'])

    def test_labels(self):
        head = git(self.r.origin, 'rev-parse', 'HEAD')
        self.assertEqual(versions.label(self.r.origin, head), 'v1.0.0')
        self.r.commit('more')
        self.r.commit('more2')
        head = git(self.r.origin, 'rev-parse', 'HEAD')
        self.assertEqual(versions.label(self.r.origin, head),
                         f'v1.0.0+2 ({head[:7]})')
        self.assertEqual(code.pretty('v1.0.0-2-gabcdef12'),
                         'v1.0.0+2 (abcdef1)')
        self.assertEqual(code.pretty('v1.3.0'), 'v1.3.0')
        self.assertEqual(code.pretty('6cd6759'), '6cd6759')
        self.assertEqual(code.pretty(None, 'abc1234'), 'abc1234')
        self.assertEqual(code.label({'engine': {'version': 'v1.0.0-0-g1234567'},
                                     'farm': {'short': '730d912'}}),
                         'engine v1.0.0 · farm 730d912')


class TestFresh(unittest.TestCase):
    """The planner re-reads a farm whose files changed (a pulled pin) before
    a deploy / start."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name) / 'herbs'
        self.folder.mkdir()
        (self.folder / 'farm.json').write_text(farm_json('6cd6759'))
        self.store = PlannerStore(':memory:')

    def tearDown(self):
        self.store.db.close()
        self.tmp.cleanup()

    def pin(self):
        f = next(f for f in self.store.farms() if f['name'] == 'Herbs')
        return f, (f['definition'].get('code') or {}).get('engine')

    def test_a_changed_farm_json_is_read_again(self):
        farms.import_farm(self.store, self.folder, engine=self.tmp.name)
        f, pin = self.pin()
        self.assertIs(farms.fresh(self.store, f), f)    # (unchanged)
        time.sleep(0.02)
        (self.folder / 'farm.json').write_text(farm_json('v1.1.0'))
        st = (self.folder / 'farm.json').stat()
        os.utime(self.folder / 'farm.json', ns=(st.st_atime_ns,
                                                st.st_mtime_ns + 10**9))
        new = farms.fresh(self.store, f)
        self.assertEqual(new['definition']['code']['engine'], 'v1.1.0')
        self.assertEqual(self.pin()[1], 'v1.1.0')


if __name__ == '__main__':
    unittest.main()
