import json
import os
import shutil
import tempfile
from unittest import TestCase
from unittest import mock

from wizard_eyes import runelite_profile
from wizard_eyes.runelite_profile import (
    REQUIRED, RECOMMENDED, Rule, RuneLiteRunning, active_profile,
    check_active_profile, check_properties, default_rules_path,
    fix_profile, import_profile, load_rules, parse_properties,
)

PROPS = r"""#RuneLite configuration
#Sat Nov 21 17:14:12 GMT 2026
runelite.stretchedmodeplugin=false
tileindicators.highlightCurrentColor=-16711681
banktaglayouts.layout_potion\ maker=227\:0,14244\:64
timestamp.format=[HH\:mm]
notes.text=line one\nline two
multi=first \
    second
unicode=café
"""


class TestParseProperties(TestCase):

    def test_escapes(self):
        p = parse_properties(PROPS)
        self.assertEqual(p['runelite.stretchedmodeplugin'], 'false')
        self.assertEqual(p['banktaglayouts.layout_potion maker'], '227:0,14244:64')
        self.assertEqual(p['timestamp.format'], '[HH:mm]')
        self.assertEqual(p['notes.text'], 'line one\nline two')
        self.assertEqual(p['multi'], 'first second')
        self.assertEqual(p['unicode'], 'café')
        self.assertNotIn('#RuneLite configuration', p)


class TestCheck(TestCase):

    def test_mismatch_missing_and_default(self):
        rules = [
            Rule('a', 'true'),
            Rule('b', 'false', default='false'),   # missing, default matches
            Rule('c', 'true'),                     # missing, no default
            Rule('d', 'x', level=RECOMMENDED),
        ]
        m = check_properties({'a': 'false', 'd': 'x'}, rules)
        self.assertEqual([x.rule.key for x in m], ['a', 'c'])
        self.assertEqual(m[0].actual, 'false')
        self.assertIsNone(m[1].actual)
        self.assertIn('not set', str(m[1]))

    def test_repo_rules_load(self):
        rules = load_rules(default_rules_path())
        self.assertTrue(any(r.level == REQUIRED for r in rules))
        self.assertTrue(any(r.level == RECOMMENDED for r in rules))


class TestActiveProfile(TestCase):

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir)
        p2 = os.path.join(self.dir, 'profiles2')
        os.makedirs(p2)
        with open(os.path.join(p2, 'profiles.json'), 'w') as f:
            json.dump({'profiles': [
                {'id': 1, 'name': 'default', 'active': False},
                {'id': 42, 'name': 'bot', 'active': True},
            ]}, f)
        with open(os.path.join(p2, 'bot-42.properties'), 'w') as f:
            f.write('x=1\ny=2\n')
        self.rules = os.path.join(self.dir, 'rules.json')
        with open(self.rules, 'w') as f:
            json.dump({'required': [{'key': 'x', 'expected': '1'}],
                       'recommended': [{'key': 'y', 'expected': '3'}]}, f)

    def test_finds_active(self):
        p = active_profile(self.dir)
        self.assertEqual((p.name, p.id), ('bot', 42))

    def test_check(self):
        r = check_active_profile(self.dir, self.rules)
        self.assertTrue(r.ok)
        self.assertEqual(r.checked, 2)
        self.assertEqual([m.rule.key for m in r.recommended_failures], ['y'])

    def test_required_failure(self):
        with open(self.rules, 'w') as f:
            json.dump({'required': [{'key': 'x', 'expected': '9'}]}, f)
        self.assertFalse(check_active_profile(self.dir, self.rules).ok)

    def test_stretched_from_the_profile(self):
        self.assertFalse(runelite_profile.is_stretched(runelite_dir=self.dir))
        with open(os.path.join(self.dir, 'profiles2', 'bot-42.properties'), 'w') as f:
            f.write('runelite.stretchedmodeplugin=true\n')
        self.assertTrue(runelite_profile.is_stretched(runelite_dir=self.dir))
        # (no file: by name, the hand profile is the stretched one)
        self.assertTrue(runelite_profile.is_stretched(name='good'))
        self.assertFalse(runelite_profile.is_stretched(name='naughty'))

    def test_stretch_scale(self):
        # (user, 2026-12-18: "good" at 100 % draws the interface twice its size)
        self.assertEqual(runelite_profile.stretch_scale(runelite_dir=self.dir), 1.0)
        path = os.path.join(self.dir, 'profiles2', 'bot-42.properties')
        with open(path, 'w') as f:
            f.write('runelite.stretchedmodeplugin=true\n')
        self.assertEqual(runelite_profile.stretch_scale(runelite_dir=self.dir), 1.5)
        with open(path, 'a') as f:
            f.write('stretchedmode.scalingFactor=100\n')
        self.assertEqual(runelite_profile.stretch_scale(runelite_dir=self.dir), 2.0)
        self.assertEqual(runelite_profile.stretch_scale(name='good'), 2.0)
        self.assertEqual(runelite_profile.stretch_scale(name='naughty'), 1.0)

    def test_client_knows_its_profile(self):
        from types import SimpleNamespace
        from wizard_eyes.client import Client
        c = Client.__new__(Client)
        c.logger = mock.Mock()
        with mock.patch.dict(os.environ, {'WIZARD_RUNELITE_DIR': self.dir}):
            c.args = SimpleNamespace(profile=None)
            c.load_profile()
            self.assertEqual((c.profile, c.stretched), ('bot', False))
            c.args = SimpleNamespace(profile='good')     # (--profile: as told)
            c.load_profile()
            self.assertEqual((c.profile, c.stretched), ('good', True))

    def test_no_runelite(self):
        r = check_active_profile(os.path.join(self.dir, 'nope'), self.rules)
        self.assertFalse(r.ok)
        self.assertIn('No active', r.error)


class TestNotRule(TestCase):

    def test_must_not_equal(self):
        rules = [Rule('sky', '!-16711686')]
        self.assertEqual(len(check_properties({'sky': '-16711686'}, rules)), 1)
        self.assertEqual(check_properties({'sky': '-1'}, rules), [])
        self.assertEqual(check_properties({}, rules), [])
        self.assertIn('must not be', str(check_properties({'sky': '-16711686'}, rules)[0]))


class TestImportProfile(TestCase):

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.src = os.path.join(self.dir, 'src.properties')
        with open(self.src, 'w', encoding='utf-8') as f:
            f.write(PROPS)
        self.rl = os.path.join(self.dir, '.runelite')
        patcher = mock.patch.object(runelite_profile, 'runelite_running',
                                    return_value=False)
        patcher.start()
        self.addCleanup(patcher.stop)

    def index(self):
        path = os.path.join(self.rl, 'profiles2', 'profiles.json')
        with open(path, encoding='utf-8') as f:
            return json.load(f)

    def test_new_runelite_dir(self):
        p = import_profile(self.src, 'naughty', self.rl)
        self.assertTrue(os.path.isfile(p.path))
        self.assertEqual(open(p.path, encoding='utf-8').read(), PROPS)
        self.assertEqual(active_profile(self.rl).name, 'naughty')
        self.assertEqual(active_profile(self.rl).id, p.id)

    def test_existing_profiles_kept_and_the_import_activated(self):
        os.makedirs(os.path.join(self.rl, 'profiles2'))
        with open(os.path.join(self.rl, 'profiles2', 'profiles.json'), 'w') as f:
            json.dump({'profiles': [
                {'id': 7, 'name': 'good', 'sync': False, 'active': True,
                 'rev': -1},
                {'id': -1, 'name': '$rsprofile', 'sync': True,
                 'active': False, 'rev': -1, 'defaultForRsProfiles': []}]}, f)
        import_profile(self.src, 'naughty', self.rl)
        names = {p['name']: p['active'] for p in self.index()['profiles']}
        self.assertEqual(names, {'good': False, '$rsprofile': False,
                                 'naughty': True})

    def test_same_name_is_replaced_not_duplicated(self):
        first = import_profile(self.src, 'naughty', self.rl)
        with open(self.src, 'w', encoding='utf-8') as f:
            f.write('a=b')
        second = import_profile(self.src, 'naughty', self.rl)
        self.assertEqual(first.id, second.id)
        self.assertEqual(len(self.index()['profiles']), 1)
        self.assertEqual(open(second.path, encoding='utf-8').read(), 'a=b')

    def test_replaced_profile_backed_up_and_reference_tracked(self):
        p = import_profile(self.src, 'naughty', self.rl)
        self.assertTrue(runelite_profile.reference_is_current(
            self.src, 'naughty', self.rl))
        # RuneLite rewrites the file: still the same reference
        with open(p.path, 'a', encoding='utf-8') as f:
            f.write('\nwindow.x=5\n')
        self.assertTrue(runelite_profile.reference_is_current(
            self.src, 'naughty', self.rl))
        # a new reference: not current; importing it keeps a backup
        with open(self.src, 'w', encoding='utf-8') as f:
            f.write('banktags.new=1')
        self.assertFalse(runelite_profile.reference_is_current(
            self.src, 'naughty', self.rl))
        import_profile(self.src, 'naughty', self.rl)
        backups = [n for n in os.listdir(os.path.dirname(p.path))
                   if '.bak-' in n]
        self.assertEqual(len(backups), 1)
        self.assertTrue(runelite_profile.reference_is_current(
            self.src, 'naughty', self.rl))

    def test_identical_profile_without_marker_counts_as_current(self):
        p = import_profile(self.src, 'naughty', self.rl)
        os.remove(os.path.join(self.rl, 'profiles2',
                               runelite_profile.REFERENCE_MARKER))
        self.assertTrue(runelite_profile.reference_is_current(
            self.src, 'naughty', self.rl))
        with open(p.path, 'a', encoding='utf-8') as f:
            f.write('\nx=1\n')
        os.remove(os.path.join(self.rl, 'profiles2',
                               runelite_profile.REFERENCE_MARKER))
        self.assertFalse(runelite_profile.reference_is_current(
            self.src, 'naughty', self.rl))

    def test_not_while_runelite_runs(self):
        with mock.patch.object(runelite_profile, 'runelite_running',
                               return_value=True):
            with self.assertRaises(RuneLiteRunning):
                import_profile(self.src, 'naughty', self.rl)
            self.assertFalse(os.path.exists(self.rl))
            import_profile(self.src, 'naughty', self.rl, force=True)
        self.assertTrue(os.path.exists(self.rl))

    def test_missing_source(self):
        with self.assertRaises(FileNotFoundError):
            import_profile(os.path.join(self.dir, 'nope'), 'naughty', self.rl)

    def test_fix_profile_sets_expected_values(self):
        path = os.path.join(self.dir, 'p.properties')
        with open(path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(['#c', 'runelite.gpuplugin=true', 'other=1', '']))
        rules = [Rule('runelite.gpuplugin', 'false'),
                 Rule('runelite.stretchedmodeplugin', 'false'),
                 Rule('other', '!2'), Rule('x', '3', default='3')]
        changed = fix_profile(path, rules)
        self.assertEqual(changed, ['runelite.gpuplugin',
                                   'runelite.stretchedmodeplugin'])
        props = parse_properties(open(path, encoding='utf-8').read())
        self.assertEqual(props['runelite.gpuplugin'], 'false')
        self.assertEqual(props['runelite.stretchedmodeplugin'], 'false')
        self.assertEqual(props['other'], '1')
        self.assertEqual(fix_profile(path, rules), [])      # nothing more


class TestActivateProfile(TestCase):

    def setUp(self):
        self.rl = tempfile.mkdtemp()
        os.makedirs(os.path.join(self.rl, 'profiles2'))
        self.index = os.path.join(self.rl, 'profiles2', 'profiles.json')
        with open(self.index, 'w') as f:
            json.dump({'profiles': [
                {'id': 1, 'name': 'naughty', 'active': False, 'rev': -1},
                {'id': 2, 'name': 'good', 'active': True, 'rev': -1, 'sync': False},
            ]}, f)

    def tearDown(self):
        shutil.rmtree(self.rl, ignore_errors=True)

    def names(self):
        with open(self.index) as f:
            return [(p['name'], p['active']) for p in json.load(f)['profiles']]

    def test_swap_and_back(self):
        with mock.patch.object(runelite_profile, 'runelite_running', return_value=False):
            self.assertEqual(runelite_profile.activate_profile('naughty', self.rl), 'good')
            self.assertEqual(self.names(), [('naughty', True), ('good', False)])
            self.assertEqual(runelite_profile.activate_profile('good', self.rl), 'naughty')
            self.assertEqual(self.names(), [('naughty', False), ('good', True)])
            # already active: nothing written, the name given back
            self.assertEqual(runelite_profile.activate_profile('good', self.rl), 'good')

    def test_unknown_profile(self):
        with mock.patch.object(runelite_profile, 'runelite_running', return_value=False):
            with self.assertRaises(KeyError):
                runelite_profile.activate_profile('nope', self.rl)
        self.assertEqual(self.names(), [('naughty', False), ('good', True)])

    def test_refused_while_running(self):
        with mock.patch.object(runelite_profile, 'runelite_running', return_value=True):
            with self.assertRaises(RuneLiteRunning):
                runelite_profile.activate_profile('naughty', self.rl)

class TestHandProfile(TestCase):
    """The hand-play profile 'good' beside the bot's (user, 2026-12-04)."""

    def setUp(self):
        self.rl = tempfile.mkdtemp()
        self.src = os.path.join(self.rl, 'good.properties')
        with open(self.src, 'w') as f:
            f.write('a.b=1\n')

    def tearDown(self):
        shutil.rmtree(self.rl, ignore_errors=True)

    def profiles(self):
        with open(os.path.join(self.rl, 'profiles2', 'profiles.json')) as f:
            return [(p['name'], p['active']) for p in json.load(f)['profiles']]

    def test_placed_beside_never_activated(self):
        with mock.patch.object(runelite_profile, 'runelite_running', return_value=False):
            runelite_profile.import_profile(self.src, 'naughty', self.rl)
            self.assertEqual(runelite_profile.place_profile(self.src, 'good', self.rl), 'imported')
            self.assertEqual(self.profiles(), [('naughty', True), ('good', False)])
            self.assertEqual(runelite_profile.place_profile(self.src, 'good', self.rl), 'current')
            with open(self.src, 'w') as f:
                f.write('a.b=2\n')
            self.assertEqual(runelite_profile.place_profile(self.src, 'good', self.rl), 'imported')
            self.assertEqual(self.profiles(), [('naughty', True), ('good', False)])

    def test_one_made_by_hand_is_left_alone(self):
        os.makedirs(os.path.join(self.rl, 'profiles2'))
        with open(os.path.join(self.rl, 'profiles2', 'profiles.json'), 'w') as f:
            json.dump({'profiles': [{'id': 5, 'name': 'good', 'active': True}]}, f)
        with mock.patch.object(runelite_profile, 'runelite_running', return_value=False):
            self.assertEqual(runelite_profile.place_profile(self.src, 'good', self.rl), 'kept')
        self.assertEqual(self.profiles(), [('good', True)])

    def test_strip_personal(self):
        text = ('# made by hand\n'
                'discordlootlogger.webhook=https\\://discord.com/api/webhooks/1/x\n'
                'discordlootlogger.sendScreenshot=true\n'
                'rsprofile.loginSalt=abc\n'
                'banktags.tagtabs=x\r\n')
        out, removed = runelite_profile.strip_personal(text)
        self.assertEqual(out, '# made by hand\ndiscordlootlogger.sendScreenshot=true\n'
                              'banktags.tagtabs=x\r\n')
        self.assertEqual(removed, ['discordlootlogger.webhook', 'rsprofile.loginSalt'])


class TestCompose(TestCase):
    """A standard base profile + one bot's own overlay (e.g. the herb mixer's
    bank tags), laid on key by key."""

    def test_overlay_wins_in_place_and_new_keys_go_last(self):
        overlay = ('# the mixer\n'
                   'banktaglayouts.layout_potion\\ maker=1\\:0\n'
                   'banktags.tagtabs=potion maker\n')
        text = runelite_profile.compose_text(PROPS, [overlay])
        props = parse_properties(text)
        self.assertEqual(props['banktaglayouts.layout_potion maker'], '1:0')
        self.assertEqual(props['banktags.tagtabs'], 'potion maker')
        self.assertEqual(props['multi'], 'first second')
        self.assertEqual(props['unicode'], 'café')
        lines = text.splitlines()
        self.assertEqual(lines[4], 'banktaglayouts.layout_potion\\ maker=1\\:0')
        self.assertEqual(lines[-1], 'banktags.tagtabs=potion maker')
        self.assertNotIn('# the mixer', text)

    def test_later_overlay_wins_and_a_multi_line_value_is_replaced_whole(self):
        text = runelite_profile.compose_text(
            PROPS, ['multi=a\nnew=1', 'multi=b \\\n  c\r\nnew=2\n'])
        props = parse_properties(text)
        self.assertEqual(props['multi'], 'b c')
        self.assertEqual(props['new'], '2')
        self.assertEqual(text.count('second'), 0)
        self.assertEqual(text.count('new='), 1)

    def test_a_key_twice_in_the_base(self):
        text = runelite_profile.compose_text('a=1\nb=2\na=3\n', ['a=9'])
        self.assertEqual(text, 'b=2\na=9\n')

    def test_no_overlays_is_the_base_itself(self):
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, True)
        base = os.path.join(d, 'naughty.properties')
        with open(base, 'w') as f:
            f.write('a=1')
        out = os.path.join(d, 'out.properties')
        self.assertEqual(runelite_profile.compose_profile(base, [], out), base)
        self.assertFalse(os.path.exists(out))
        over = os.path.join(d, 'mixer.properties')
        with open(over, 'w') as f:
            f.write('b=2\n')
        self.assertEqual(runelite_profile.compose_profile(base, [over], out), out)
        with open(out) as f:
            self.assertEqual(f.read(), 'a=1\nb=2\n')


def read(path):
    with open(path) as f:
        return f.read()


class TestOverlayCli(TestCase):
    """utility/runelite_profile.py --overlay: a changed overlay is imported
    again, an unchanged composite is not."""

    def setUp(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            'runelite_profile_cli', os.path.join(
                os.path.dirname(__file__), '..', '..', 'utility',
                'runelite_profile.py'))
        self.cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.cli)
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.rl = os.path.join(self.dir, '.runelite')
        self.base = os.path.join(self.dir, 'naughty.properties')
        self.over = os.path.join(self.dir, 'mixer.properties')
        with open(self.base, 'w') as f:
            f.write('a=1\nb=2\n')
        with open(self.over, 'w') as f:
            f.write('b=3\n')
        for name in ('runelite_running',):
            p = mock.patch.object(runelite_profile, name, return_value=False)
            p.start()
            self.addCleanup(p.stop)

    def place(self, *overlays):
        args = ['--runelite-dir', self.rl, '--import-profile', self.base,
                '--no-activate']
        for o in overlays:
            args += ['--overlay', o]
        with mock.patch('builtins.print') as out:
            code = self.cli.main(args)
        return code, out.call_args[0][0]

    def test_overlay_change_imports_again(self):
        self.assertEqual(self.place(self.over), (0, 'Imported naughty (not active)'))
        path = next(os.path.join(self.rl, 'profiles2', f)
                    for f in os.listdir(os.path.join(self.rl, 'profiles2'))
                    if f.startswith('naughty-'))
        self.assertEqual(read(path), 'a=1\nb=3\n')
        self.assertEqual(self.place(self.over), (0, 'Profile naughty is up to date'))
        with open(self.over, 'w') as f:
            f.write('b=4\n')
        self.assertEqual(self.place(self.over), (0, 'Imported naughty (not active)'))
        self.assertEqual(read(path), 'a=1\nb=4\n')
        # the overlay dropped: the base alone is a change too
        self.assertEqual(self.place(), (0, 'Imported naughty (not active)'))
        self.assertEqual(read(path), 'a=1\nb=2\n')

    def test_missing_overlay_fails(self):
        code, said = self.place(os.path.join(self.dir, 'nope.properties'))
        self.assertEqual(code, 1)
        self.assertIn('overlay not found', said)
