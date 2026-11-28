"""The planner service (wizard_eyes.planner). Needs the planner's venv
(latest Python + FastAPI); skipped in the bots' 3.9 venv."""
import json
import socket
import tempfile
import threading
import time
import unittest
from pathlib import Path
from urllib import request as urlrequest

try:
    import fastapi  # noqa: F401
    import uvicorn
except ImportError:
    raise unittest.SkipTest('no FastAPI here (the planner has its own venv)')

from wizard_eyes import game_status
from wizard_eyes.coordination import (CoordinationError, Coordinator,
                                      CoordinatorRefused)
from wizard_eyes.planner import farms
from wizard_eyes.planner.app import create_app
from wizard_eyes.planner.store import LockConflict, PlannerStore
from wizard_eyes.planner.watch import Watcher

from . import test_coordination


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


# ---------------------------------------------------------------- store

class TestCoordinationRules(test_coordination.TestStore):
    """The coordination service's rules hold in the planner's store."""

    def setUp(self):
        self.clock = Clock()
        self.store = PlannerStore(clock=self.clock)

    def test_persists(self):
        with tempfile.TemporaryDirectory() as d:
            path = str(Path(d) / 'p.sqlite')
            s = PlannerStore(path, clock=self.clock)
            s.set_status('a', {'coins': 5})
            s.set_shared('prices', {'x': 1}, 'a')
            m = s.propose('a', 'b', {}, 60)
            c = s.command('a', 'stop')
            s.close()
            s2 = PlannerStore(path, clock=self.clock)
            self.assertEqual(s2.bots()['a']['status'], {'coins': 5})
            self.assertEqual(s2.shared()['prices']['value'], {'x': 1})
            self.assertEqual(s2.meetings('b')[0]['id'], m['id'])
            self.assertEqual(s2.take_commands('a')[0]['id'], c['id'])
            s2.close()

    def test_dropped_entries_go(self):
        with tempfile.TemporaryDirectory() as d:
            path = str(Path(d) / 'p.sqlite')
            s = PlannerStore(path, clock=self.clock)
            s.propose('a', 'b', {}, 60)
            s.act(s.meetings()[0]['id'], 'b', 'decline')
            self.clock.t += 8 * 24 * 3600
            self.assertEqual(s.meetings(), [])      # (expired + dropped)
            s.close()
            s2 = PlannerStore(path, clock=self.clock)
            self.assertEqual(s2.meetings(), [])
            s2.close()


class TestPlannerStore(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.store = PlannerStore(clock=self.clock)

    def test_state_changes_are_events(self):
        self.store.set_state('mixer', {'state': 'working'})
        self.store.set_state('mixer', {'state': 'working'})
        self.store.set_state('mixer', {'state': 'resting',
                                       'reason': 'sleep'})
        texts = [e['text'] for e in self.store.events(subject='mixer')]
        self.assertEqual(texts, ['- -> working', 'working -> resting: sleep'])

    def test_import_coordination_once(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'state.local.json'
            path.write_text(json.dumps({
                'bots': {}, 'commands': {}, 'meetings': {},
                'shared': {'prices': {'value': {'x': 1}, 'by': 'a',
                                      'updated': 5}}}))
            self.assertTrue(self.store.import_coordination(str(path)))
            self.assertEqual(self.store.shared()['prices']['value'], {'x': 1})
            self.assertFalse(self.store.import_coordination(str(path)))

    def test_account_lock(self):
        self.store.lock_account('Afantii', 'vm1', 'cleaner')
        self.store.lock_account('Afantii', 'vm1', 'cleaner')   # again: fine
        with self.assertRaises(LockConflict):
            self.store.lock_account('Afantii', 'vm2', 'cleaner')
        self.store.release_account('Afantii')
        self.store.lock_account('Afantii', 'vm2', 'cleaner')
        self.assertEqual(self.store.locks()[0]['vm'], 'vm2')

    def test_placement_seen_beats_preferred(self):
        self.store.place('cleaner', 'vm1', observed=False)
        self.store.place('cleaner', 'vm3', observed=True)
        self.store.place('cleaner', 'vm1', observed=False)
        (p,) = self.store.placements()
        self.assertEqual((p['vm'], p['observed']), ('vm3', 1))

    def test_blackouts(self):
        b = self.store.add_blackout(2000, 3000, 'update')
        self.assertEqual(self.store.in_blackout(1999), [])
        self.assertEqual(self.store.in_blackout(2500)[0]['id'], b['id'])
        self.assertEqual(self.store.in_blackout(3000), [])
        open_ = self.store.add_blackout(4000, None, 'offline', 'status_page')
        self.assertEqual(self.store.in_blackout(99999)[0]['id'], open_['id'])
        self.store.end_blackout(open_['id'], 5000)
        self.assertEqual(self.store.in_blackout(5001), [])
        with self.assertRaises(CoordinationError):
            self.store.add_blackout(10, 5, 'backwards')
        self.assertTrue(self.store.delete_blackout(b['id']))


# ---------------------------------------------------------------- farms

def write_farm(folder: Path, name='Herbs', roles=None, groups=None,
               accounts=None):
    folder.mkdir(parents=True, exist_ok=True)
    d = {'name': name, 'state_dir': 'data/x',
         'roles': roles or {
             'cleaner': {'vm': 'vm1', 'script': 'clean.py',
                         'args': ['--sleep', '23:00-07:00', '--x', '1']},
             'mixer': {'vm': 'vm2', 'script': 'mix.py', 'args': []}}}
    if groups is not None:
        d['groups'] = groups
    (folder / 'farm.json').write_text(json.dumps(d))
    (folder / 'farm.local.json').write_text(json.dumps(
        {'accounts': accounts if accounts is not None else
         {'cleaner': 'Afantii', 'mixer': 'Goblin'}}))
    return folder


class TestFarms(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.store = PlannerStore()

    def test_import(self):
        folder = write_farm(self.root / 'herbs', groups={
            'herbs': {'roles': ['cleaner', 'mixer'], 'start': 'together'}})
        farms.import_farm(self.store, folder, engine=self.root)
        roles = {r['name']: r for r in self.store.roles()}
        self.assertEqual(roles['cleaner']['account'], 'Afantii')
        self.assertEqual(roles['cleaner']['grp'], 'herbs')
        self.assertEqual(roles['cleaner']['rests'], [
            {'kind': 'sleep', 'daily': True, 'from': '23:00',
             'to': '07:00'}])
        (g,) = self.store.groups()
        self.assertEqual(g['rules']['start'], 'together')
        self.assertEqual(g['rules']['if_one_stops'], 'carry_on')
        self.assertEqual({p['role']: p['vm'] for p in
                          self.store.placements()},
                         {'cleaner': 'vm1', 'mixer': 'vm2'})
        self.assertEqual({v['name'] for v in self.store.vms()},
                         {'vm1', 'vm2'})

    def test_reimport_replaces_and_names_are_unique(self):
        folder = write_farm(self.root / 'herbs')
        farms.import_farm(self.store, folder, engine=self.root)
        write_farm(folder, roles={'cleaner': {'vm': 'vm1'}})
        farms.import_farm(self.store, folder, engine=self.root)
        self.assertEqual([r['name'] for r in self.store.roles()],
                         ['cleaner'])
        other = write_farm(self.root / 'other', name='Other',
                           roles={'cleaner': {'vm': 'vm9'}})
        with self.assertRaises(CoordinationError):
            farms.import_farm(self.store, other, engine=self.root)

    def test_wanted(self):
        (self.root / 'wanted-mixer.local').write_text('stop\n')
        self.assertEqual(farms.wanted(self.root, 'mixer'), 'stop')
        self.assertIsNone(farms.wanted(self.root, 'cleaner'))


# -------------------------------------------------------------- watcher

class FakeVBox:
    exe = 'VBoxManage'

    def __init__(self):
        self.all = ['vm1', 'vm2', 'tpl', 'someone-elses']
        self.on = ['vm1']

    def vms(self):
        return list(self.all)

    def running(self):
        return list(self.on)

    def extradata(self, vm, key):
        return 'sysprep' if vm == 'tpl' else None

    def version(self):
        return '7.2.22'


class TestWatcher(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        (root / 'machine-names.json').write_text(json.dumps(
            {'vm1': 'sillygoose', 'vm2': 'babakoala'}))
        (root / 'vm-users.json').write_text(json.dumps(
            {'vm2': {'user': 'dave', 'full': 'Dave Smith'}}))
        self.clock = Clock()
        self.store = PlannerStore(clock=self.clock)
        farms.import_farm(self.store, write_farm(root / 'herbs'),
                          engine=root)
        self.store.save_vm('tpl')
        self.vbox = FakeVBox()
        self.status = None
        self.w = Watcher(self.store, self.vbox, settings=root, host='mb',
                         fetch_status=lambda: self.status)

    def test_vms(self):
        self.w.poll_vms()
        vms = {v['name']: v for v in self.store.vms()}
        self.assertNotIn('someone-elses', vms)
        self.assertEqual(vms['vm1']['state'], 'running')
        self.assertEqual(vms['vm1']['computer_name'], 'sillygoose')
        self.assertEqual(vms['vm1']['windows_user'], 'bot')
        self.assertEqual(vms['vm2']['windows_user'], 'dave')
        self.assertTrue(vms['tpl']['template'])
        self.vbox.on = []
        self.vbox.all.remove('vm2')
        self.w.poll_vms()
        vms = {v['name']: v for v in self.store.vms()}
        self.assertEqual(vms['vm1']['state'], 'off')
        self.assertEqual(vms['vm2']['state'], 'missing')
        self.assertIn('running -> off',
                      [e['text'] for e in self.store.events(subject='vm1')])

    def test_bots_place_and_lock(self):
        self.vbox.on = ['vm1', 'vm2']
        self.w.poll_vms()
        # the cleaner's heartbeat comes from babakoala = vm2
        self.store.beat('cleaner', {'vm': 'BABAKOALA'})
        self.w.poll_bots()
        place = {p['role']: p for p in self.store.placements()}
        self.assertEqual((place['cleaner']['vm'],
                          place['cleaner']['observed']), ('vm2', 1))
        (lock,) = self.store.locks()
        self.assertEqual((lock['account'], lock['vm']), ('Afantii', 'vm2'))
        # silent, still logged in maybe: the lock stays
        self.clock.t += 600
        self.w.poll_bots()
        self.assertEqual(len(self.store.locks()), 1)
        self.assertIn('silent', [e['text'] for e in
                                 self.store.events(subject='cleaner')])
        # silent after saying it stopped: let go
        self.store.set_state('cleaner', {'state': 'stopping'})
        self.clock.t += 600
        self.w.poll_bots()
        self.assertEqual(self.store.locks(), [])

    def test_same_account_twice_is_an_alarm(self):
        self.w.poll_vms()
        self.store.lock_account('Afantii', 'vm1', 'cleaner')
        self.store.beat('cleaner', {'vm': 'babakoala'})
        self.w.poll_bots()
        self.assertEqual([e['kind'] for e in
                          self.store.events(subject='Afantii')
                          if e['kind'] == 'alarm'], ['alarm'])

    def test_game_status_blackout(self):
        self.status = game_status.OFFLINE
        self.w.poll_game_status()
        self.w.poll_game_status()
        (b,) = self.store.open_blackouts()
        self.assertEqual(b['source'], 'status_page')
        self.status = None              # unknown: leave it
        self.w.poll_game_status()
        self.assertEqual(len(self.store.open_blackouts()), 1)
        self.status = game_status.ONLINE
        self.clock.t += 60
        self.w.poll_game_status()
        self.assertEqual(self.store.open_blackouts(), [])
        self.assertEqual(self.store.blackouts()[0]['ends'], 1060)

    def test_tick_survives_a_failing_poll(self):
        def boom():
            raise RuntimeError('VBoxManage hung')
        self.vbox.vms = boom
        self.w.tick()
        self.assertIn('vms', self.w.errors)


# ----------------------------------------------------------------- HTTP

def free_port() -> int:
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


class Served:
    """A planner on a free port, in a thread."""

    def __init__(self, store, token=None):
        self.port = free_port()
        self.url = f'http://127.0.0.1:{self.port}'
        config = uvicorn.Config(create_app(store, token), host='127.0.0.1',
                                port=self.port, log_level='warning')
        self.server = uvicorn.Server(config)
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.thread.start()
        deadline = time.time() + 10
        while not self.server.started:
            if time.time() > deadline:
                raise RuntimeError('planner did not start')
            time.sleep(0.02)

    def stop(self):
        self.server.should_exit = True
        self.thread.join(5)


class TestCoordinationAddresses(test_coordination.TestHttp):
    """The coordination service's HTTP tests, against the planner."""

    def setUp(self):
        self.served = Served(PlannerStore(), token='t')
        self.url = self.served.url
        self.a = Coordinator(self.url, 'a', token='t')
        self.b = Coordinator(self.url, 'b', token='t')

    def tearDown(self):
        self.served.stop()


class TestApi(unittest.TestCase):
    def setUp(self):
        self.store = PlannerStore()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        farms.import_farm(self.store, write_farm(root / 'herbs'),
                          engine=root)
        self.served = Served(self.store)
        self.addCleanup(self.served.stop)

    def get(self, path):
        with urlrequest.urlopen(self.served.url + path, timeout=5) as r:
            return json.loads(r.read())

    def send(self, method, path, body=None):
        req = urlrequest.Request(
            self.served.url + path, method=method,
            data=None if body is None else json.dumps(body).encode())
        with urlrequest.urlopen(req, timeout=5) as r:
            return json.loads(r.read())

    def test_protocol_round_trip(self):
        bot = Coordinator(self.served.url, 'mixer')
        page = Coordinator(self.served.url, 'page')
        bot.set_state('working', 'mixing', {'potions': 3})
        bot.set_step('mix', 3, 14)
        page.command('mixer', 'pause')
        (cmd,) = bot.heartbeat({'vm': 'babakoala'})['commands']
        self.assertEqual(cmd['name'], 'pause')
        bot.command_done(cmd['id'], True, 'paused')
        with self.assertRaises(CoordinatorRefused):
            bot.command_done(cmd['id'])
        with self.assertRaises(CoordinatorRefused):
            bot.set_state('dancing')
        roles = {r['name']: r for r in self.get('/api/roles')}
        self.assertEqual(roles['mixer']['state']['state'], 'working')
        self.assertEqual(roles['mixer']['step']['total'], 14)
        self.assertTrue(roles['mixer']['heard'])
        self.assertFalse(roles['cleaner']['heard'])
        self.assertEqual(roles['cleaner']['account'], 'Afantii')

    def test_api(self):
        self.assertEqual(self.get('/api/health')['farms'], ['Herbs'])
        b = self.send('POST', '/api/blackouts',
                      {'start': 1, 'end': 2, 'reason': 'test'})
        self.assertEqual([x['id'] for x in self.get('/api/blackouts')],
                         [b['id']])
        self.send('DELETE', f"/api/blackouts/{b['id']}")
        self.assertEqual(self.get('/api/blackouts'), [])
        o = self.get('/api/overview')
        self.assertEqual({r['name'] for r in o['roles']},
                         {'cleaner', 'mixer'})
        with urlrequest.urlopen(self.served.url + '/', timeout=5) as r:
            self.assertIn(b'Farm planner', r.read())

    def test_errors_look_like_the_coordination_service(self):
        for method, path, body, code in (
                ('GET', '/nothing', None, 404),
                ('POST', '/commands/x', {'args': {}}, 400),
                ('POST', '/meetings/nope/accept', {'bot': 'a'}, 409)):
            with self.assertRaises(urlrequest.HTTPError) as e:
                self.send(method, path, body)
            self.assertEqual(e.exception.code, code)
            self.assertIn('error', json.loads(e.exception.read()))
            e.exception.close()
            e.exception.close()


if __name__ == '__main__':
    unittest.main()
