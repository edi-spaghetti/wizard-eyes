"""The planner service (wizard_eyes.planner). Needs the planner's venv
(latest Python + FastAPI); skipped in the bots' 3.9 venv."""
import json
import socket
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock
from urllib import request as urlrequest

try:
    import fastapi  # noqa: F401
    import uvicorn
except ImportError:
    raise unittest.SkipTest('no FastAPI here (the planner has its own venv)')

from wizard_eyes import game_status
from wizard_eyes.coordination import (CoordinationError, Coordinator,
                                      CoordinatorRefused)
from wizard_eyes.planner import app as app_mod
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


class TestSchedule(unittest.TestCase):
    """A bot's play hours: blocks, jitter, --sleep as the first schedule."""

    def test_check(self):
        from wizard_eyes.planner import schedule as s
        ok = s.check([{'from': '13:00', 'to': '24:00', 'days': [6, 5, 5]},
                      {'from': '07:00', 'to': '12:00', 'jitter': 20}])
        self.assertEqual(ok, [
            {'from': '07:00', 'to': '12:00', 'days': 'daily', 'jitter': 20},
            {'from': '13:00', 'to': '24:00', 'days': [5, 6], 'jitter': 0}])
        self.assertEqual(s.check([{'from': '01:00', 'to': '02:00',
                                   'days': list(range(7))}])[0]['days'],
                         'daily')
        for bad in ([{'from': '22:00', 'to': '02:00'}],
                    [{'from': '7:00', 'to': '08:00'}],
                    [{'from': '24:00', 'to': '24:00'}],
                    [{'from': '07:00', 'to': '08:00', 'jitter': 500}],
                    [{'from': '07:00', 'to': '08:00', 'days': [7]}],
                    [{'from': '07:00', 'to': '08:00', 'colour': 1}],
                    [{'from': '07:00', 'to': '09:00'},
                     {'from': '08:00', 'to': '10:00', 'days': [2]}],
                    'daily'):
            with self.assertRaises(s.BadSchedule, msg=str(bad)):
                s.check(bad)
        # touching blocks are fine
        s.check([{'from': '07:00', 'to': '09:00'},
                 {'from': '09:00', 'to': '10:00'}])

    def test_from_rests(self):
        from wizard_eyes.planner import schedule as s
        self.assertEqual(
            s.from_rests([{'kind': 'sleep', 'from': '23:00', 'to': '07:00'}]),
            [{'from': '07:00', 'to': '23:00', 'days': 'daily', 'jitter': 0}])
        self.assertEqual(
            [(b['from'], b['to']) for b in s.from_rests(
                [{'kind': 'sleep', 'from': '12:00', 'to': '13:00'}])],
            [('00:00', '12:00'), ('13:00', '24:00')])
        self.assertEqual(s.from_rests([]), [])

    def test_windows_and_state(self):
        import datetime as dt
        from wizard_eyes.planner import schedule as s
        monday = dt.datetime(2026, 12, 7)            # a Monday
        t = lambda h, m=0, day=0: (monday + dt.timedelta(
            days=day, hours=h, minutes=m)).timestamp()
        blocks = s.check([{'from': '07:00', 'to': '12:00'},
                          {'from': '12:00', 'to': '15:00', 'days': [0]},
                          {'from': '20:00', 'to': '24:00', 'days': [0]},
                          {'from': '00:00', 'to': '01:00', 'days': [1]}])
        ws = s.windows(blocks, 'vm9', t(10), days=2)
        # touching blocks and the play across midnight are joined
        self.assertIn({'start': t(7), 'end': t(15)}, ws)
        self.assertIn({'start': t(20), 'end': t(1, day=1)}, ws)
        self.assertEqual(s.state_at(blocks, 'vm9', t(10)),
                         {'playing': True, 'until': t(15)})
        self.assertEqual(s.state_at(blocks, 'vm9', t(16)),
                         {'playing': False, 'until': t(20)})
        self.assertEqual(s.state_at(blocks, 'vm9', t(23, 30)),
                         {'playing': True, 'until': t(1, day=1)})
        self.assertEqual(s.state_at([], 'vm9', t(3)),
                         {'playing': True, 'until': None})
        # jitter: within Ã‚Â± its minutes, the same every time, not the same
        # every day or for every bot
        j = s.check([{'from': '07:00', 'to': '23:00', 'jitter': 30}])
        a = s.windows(j, 'vm9', t(12), days=7)
        self.assertEqual(a, s.windows(j, 'vm9', t(12), days=7))
        starts = []
        for w in a:
            day = dt.datetime.fromtimestamp(w['start']).replace(
                hour=7, minute=0, second=0).timestamp()
            self.assertLessEqual(abs(w['start'] - day), 30 * 60)
            starts.append(w['start'] - day)
        self.assertGreater(len(set(starts)), 1)
        self.assertNotEqual(a, s.windows(j, 'vm10', t(12), days=7))


class TestClaims(unittest.TestCase):
    """One planner acts on a real farm; others only watch it."""

    def setUp(self):
        from wizard_eyes.planner import claims as c
        self.c = c
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'planners.json'
        self.up = {}                    # id -> port of planners "running"
        self.old_watchdog = None

    def planner(self, pid, port, farms):
        p = self.c.Claims(pid, port, self.path,
                          alive=lambda port, i: self.up.get(i) == port,
                          watchdog=lambda d: self.old_watchdog
                          if d.get('services') else None)
        for name, (definition, vms) in farms.items():
            p.register(name, definition, vms)
        p.save()
        self.up[pid] = port
        return p

    def test_one_acts_on_a_real_farm(self):
        herbs = ({'name': 'Herbitrage'}, ['vm8'])
        live = self.planner('aaaa', 18766, {'Herbitrage': herbs})
        dev = self.planner('bbbb', 18767, {'Herbitrage': herbs})
        live.act('Herbitrage')
        with self.assertRaises(self.c.ClaimRefused) as e:
            dev.act('Herbitrage')                   # watching is fine
        self.assertIn('port 18766 already acts on Herbitrage',
                      str(e.exception))
        with self.assertRaises(self.c.ClaimRefused):
            dev.hands()                             # nor via an agent
        # the first one gone (doesn't answer): its claim is stale
        del self.up['aaaa']
        dev.act('Herbitrage')
        self.assertTrue(dev.acting('Herbitrage'))
        self.assertEqual(list(json.loads(self.path.read_text())['planners']),
                         ['bbbb'])

    def test_test_farms_and_vms(self):
        test = ({'name': 'VMTest', 'test': True}, ['vm5', 'vm9'])
        a = self.planner('aaaa', 18765, {'VMTest': test})
        b = self.planner('bbbb', 18775, {'VMTest': ({'test': True},
                                                    ['vm10'])})
        a.act('VMTest')
        b.act('VMTest')                 # test farms: several, other VMs
        c = self.planner('cccc', 18785, {'VMTest': ({'test': True},
                                                    ['vm9'])})
        with self.assertRaises(self.c.ClaimRefused) as e:
            c.act('VMTest')             # never the same VM
        self.assertIn('acts on vm9', str(e.exception))
        live = self.planner('dddd', 18766, {'Herbitrage': ({}, ['vm9'])})
        with self.assertRaises(self.c.ClaimRefused):
            live.act('Herbitrage')

    def test_old_watchdog_first(self):
        d = {'services': [{'args': ['--watchdog']}]}
        p = self.planner('aaaa', 18766, {'Herbitrage': (d, ['vm8'])})
        self.old_watchdog = 'WizardEyesPlanner'
        with self.assertRaises(self.c.ClaimRefused) as e:
            p.act('Herbitrage')
        self.assertIn('old watchdog (WizardEyesPlanner)', str(e.exception))
        self.old_watchdog = None
        p.act('Herbitrage')

    def test_agent_keeps_it_acting(self):
        p = self.planner('aaaa', 18766, {'Herbitrage': ({}, ['vm8'])})
        p.hands()
        p.act('Herbitrage', False)      # loop back to watching: the agent
        self.assertTrue(p.acting('Herbitrage'))     # still takes its jobs
        p.release()
        self.assertEqual(json.loads(self.path.read_text())['planners'], {})

    def test_watchdog_answers(self):
        self.assertIsNone(self.c.watchdog_answers(
            {'services': [{'args': ['--watchdog'],
                           'check': 'http://127.0.0.1:9/x'}]}, timeout=0.5))
        self.assertIsNone(self.c.watchdog_answers({'services': [
            {'args': [], 'check': 'http://127.0.0.1:9/x'}]}))


class TestGroupLoop(unittest.TestCase):
    """What each bot should do (play hours, group rules) vs what it does:
    only watching until switched to act."""

    def setUp(self):
        import datetime as dt
        from wizard_eyes.planner.loop import GroupLoop
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.clock = Clock()
        self.clock.t = dt.datetime(2026, 12, 7, 12, 0).timestamp()  # Mon noon
        self.store = PlannerStore(clock=self.clock)
        self.folder = write_farm(self.root / 'herbs', groups={
            'herbs': {'roles': ['cleaner', 'mixer']}})
        farms.import_farm(self.store, self.folder, engine=self.root)
        for vm in ('vm1', 'vm2'):
            self.store.save_vm(vm, host='pc', state='running')
        self.store.save_host('pc', 'agent', {})
        self.loop = GroupLoop(self.store, warmup=0)

    def test_watches_first_after_the_planner_starts(self):
        from wizard_eyes.planner.loop import GroupLoop, WARMUP
        farms.set_loop(self.store, True)
        self.store.beat('mixer', {'vm': 'mixer'})   # working all along...
        self.store.set_state('mixer', {'state': 'working'})
        self.clock.t += 600                         # ...planner was down
        self.loop = GroupLoop(self.store)
        p = self.plans()
        self.assertIn('planner just started', p['vm2']['why'])
        self.assertIsNone(p['vm2']['action'])
        self.assertEqual(self.jobs(), [])
        self.store.beat('mixer', {'vm': 'mixer'})   # heard from again
        self.clock.t += WARMUP
        self.store.beat('mixer', {'vm': 'mixer'})
        p = self.plans()
        self.assertEqual((p['vm2']['action'], p['vm2']['why']),
                         (None, 'no play hours: any time'))

    def plans(self):
        (r,) = self.loop.tick().values()
        return {p['vm']: p for p in r['bots']}

    def jobs(self):
        return [(j['kind'], j['role']) for j in self.store.jobs(50)]

    def alive(self, *roles, state='working'):
        for r in roles:
            self.store.beat(r, {'vm': r})
            self.store.set_state(r, {'state': state})

    def test_watching_only(self):
        p = self.plans()
        self.assertEqual((p['vm1']['want'], p['vm1']['action'],
                          p['vm1']['why']), (True, 'start', 'play time'))
        self.assertEqual(p['vm2']['why'], 'no play hours: any time')
        self.assertEqual(self.jobs(), [])           # watching: no jobs
        would = [e['text'] for e in self.store.events()
                 if e['kind'] == 'loop']
        self.assertIn('would start cleaner: play time', would)
        self.plans()                                # said once
        self.assertEqual(len([e for e in self.store.events()
                              if e['kind'] == 'loop']), len(would))

    def test_acting(self):
        farms.set_loop(self.store, True)
        self.plans()
        self.assertEqual(sorted(self.jobs()),
                         [('bot_start', 'cleaner'), ('bot_start', 'mixer')])
        # (not a person's start / stop: bot-control -Auto leaves "wanted")
        self.assertTrue(all(j['args'].get('auto')
                            for j in self.store.jobs(50)))
        from wizard_eyes.agent import COMMANDS
        self.assertIn('-Auto', COMMANDS['bot_stop'](
            {'role': 'r', 'vm': 'v', 'farm': 'f', 'auto': True}))
        self.assertNotIn('-Auto', COMMANDS['bot_stop'](
            {'role': 'r', 'vm': 'v', 'farm': 'f'}))
        # starting up: left alone; then running in play time: nothing
        self.store._x("update jobs set state = 'done'")
        self.assertEqual(self.plans()['vm1']['why'], 'just acted on: waiting')
        self.clock.t += 400
        self.alive('cleaner', 'mixer')
        p = self.plans()
        self.assertEqual((p['vm1']['action'], p['vm2']['action']),
                         (None, None))
        # rest time (the cleaner's --sleep 23:00-07:00): stop it
        self.clock.t += 11 * 3600
        self.alive('cleaner', 'mixer')
        p = self.plans()
        self.assertEqual((p['vm1']['want'], p['vm1']['action']),
                         (False, 'stop'))
        self.assertIn(('bot_stop', 'cleaner'), self.jobs())

    def test_a_persons_stop_wins_and_hand_play_is_left_alone(self):
        (self.root / 'data' / 'x').mkdir(parents=True)
        (self.root / 'data' / 'x' / 'wanted-cleaner.local').write_text('stop')
        self.store.lock_account('Goblin', 'vm2', 'by hand')
        p = self.plans()
        self.assertEqual((p['vm1']['want'], p['vm1']['why']),
                         (None, 'stopped by a person'))
        self.assertEqual((p['vm2']['want'], p['vm2']['why']),
                         (None, 'played by hand'))

    def test_together_and_pause_partners(self):
        farms.set_group(self.store, 'herbs', start='together',
                        if_one_stops='pause_partners')
        self.alive('cleaner', 'mixer')
        self.clock.t += 11 * 3600                   # 23:00: cleaner rests
        self.alive('cleaner', 'mixer')
        p = self.plans()
        self.assertEqual((p['vm1']['action'], p['vm2']['action']),
                         ('stop', 'stop'))
        self.assertIn('group plays together: vm1 (rest time)',
                      p['vm2']['why'])
        # back in play time, the mixer failed: the cleaner is paused
        farms.set_group(self.store, 'herbs', start='any')
        self.clock.t += 10 * 3600                   # 09:00
        self.alive('cleaner')
        self.store.set_state('mixer', {'state': 'failed'})
        self.clock.t += 600
        self.alive('cleaner')
        p = self.plans()
        self.assertEqual((p['vm1']['want'], p['vm1']['action']),
                         (False, 'stop'))
        self.assertEqual(p['vm1']['why'], 'partner vm2 down: paused')
        self.assertEqual(p['vm2']['action'], 'start')

    def test_other_trouble_gives_up_after_too_many_starts(self):
        """Crashed / stuck: at most MAX_STARTS in 2 h, then stopped for
        good (a stop job), an alarm and a message."""
        from wizard_eyes.planner import loop as loop_mod
        said = []
        self.loop.alert = lambda f, text: said.append(text)
        farms.set_loop(self.store, True)
        for _ in range(loop_mod.MAX_STARTS + 1):
            self.store._x("update jobs set state = 'done'")
            self.alive('cleaner', state='failed')
            self.store.set_state('cleaner', {'state': 'failed',
                                             'reason': "KeyError('bank')"})
            self.clock.t += 200                     # silent since
            self.plans()
            self.clock.t += loop_mod.GRACE + 1
        cleaner = [j for j in self.jobs() if j[1] == 'cleaner']
        self.assertEqual(cleaner.count(('bot_start', 'cleaner')),
                         loop_mod.MAX_STARTS)
        self.assertEqual(cleaner[0], ('bot_stop', 'cleaner'))   # (newest)
        said = [t for t in said if t.startswith('cleaner')]   # (the mixer
        self.assertEqual(len(said), 1, said)                  # never ran)
        self.assertIn('cleaner: 3 restarts in 2 h', said[0])
        self.assertNotIn('Afantii', said[0])          # roles, never accounts
        self.store._x("update jobs set state = 'done'")
        p = self.plans()
        self.assertIn('given up on', p['vm1']['why'])
        self.loop.forget('cleaner')                   # a person's start
        self.assertEqual(self.plans()['vm1']['action'], 'restart'
                         if p['vm1'].get('stuck') else 'start')

    def test_network_trouble_backs_off(self):
        """Network trouble: it keeps trying, with longer breaks (2, 5, 15,
        30, 60 min), and says so at the 3rd try."""
        from wizard_eyes.planner import loop as loop_mod
        said = []
        self.loop.alert = lambda f, text: said.append(text)
        farms.set_loop(self.store, True)
        tries, gaps, last = 0, [], None
        start = self.clock.t

        def fails():                # it starts, then can't reach the game
            self.store.beat('cleaner', {'vm': 'cleaner'})
            self.store.set_state('cleaner', {'state': 'starting'})
            self.store.set_state('cleaner', {
                'state': 'failed',
                'reason': 'network: still connecting after 75s'})
        fails()
        while self.clock.t - start < 4 * 3600:
            self.clock.t += 60
            self.alive('mixer')
            self.store._x("update jobs set state = 'done'")
            p = self.plans()['vm1']
            self.assertEqual(p.get('cause'), 'network', p['why'])
            if p['action'] == 'start':
                tries += 1
                if last is not None:
                    gaps.append(self.clock.t - last)
                last = self.clock.t
                self.clock.t += 30
                fails()
        self.assertGreater(tries, loop_mod.MAX_STARTS)      # never gives up
        self.assertNotIn('cleaner', self.loop.gave_up)
        mins = [round(g / 60) for g in gaps]
        self.assertTrue(all(b >= a for a, b in zip(mins, mins[1:])), mins)
        self.assertGreaterEqual(mins[0], 2)
        self.assertGreaterEqual(mins[-1], 55)
        self.assertEqual(len([t for t in said if 'network trouble' in t]), 1)
        # working again: the count starts over
        self.alive('cleaner')
        self.plans()
        self.assertNotIn('cleaner', self.loop.net)

    def test_old_reports_are_never_acted_on(self):
        """(serve --mirror: the copy stopped coming in) bots look silent,
        but nothing is restarted."""
        farms.set_loop(self.store, True)
        self.loop.stale = lambda: 'no reports for 90 s'
        p = self.plans()
        self.assertEqual((p['vm1']['why'], p['vm1']['action']),
                         ('no reports for 90 s', None))
        self.assertEqual(self.jobs(), [])

    def test_cause(self):
        from wizard_eyes.planner.loop import cause
        down = {'state': 'failed', 'stuck': False}
        e = lambda reason: {'state': {'state': 'failed', 'reason': reason}}
        self.assertEqual(cause(down, e('network: disconnected'), None),
                         'network')
        self.assertEqual(cause(down, e("TimeoutError('timed out')"), None),
                         'network')
        self.assertEqual(cause(down, e("KeyError('bank')"), None), 'other')
        self.assertEqual(cause({'stuck': True}, e('network: x'), None),
                         'other')
        job = {'result': {'error': 'the VPN in vm1 is not connected'},
               'last': ''}
        self.assertEqual(cause({'state': 'stopping'}, {}, job), 'network')


class TestBots(unittest.TestCase):
    """One bot per VM, the VM its home; phases; groups edited into
    farm.local.json."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.store = PlannerStore()
        self.folder = write_farm(self.root / 'herbs', groups={
            'herbs': {'roles': ['cleaner', 'mixer'], 'start': 'together'}})
        farms.import_farm(self.store, self.folder, engine=self.root)

    def homes(self):
        return {h['vm']: h for h in self.store.homes()}

    def local(self):
        return json.loads((self.folder / 'farm.local.json').read_text())

    def test_farm_roles_make_bots(self):
        h = self.homes()
        self.assertEqual(set(h), {'vm1', 'vm2'})
        self.assertEqual((h['vm1']['account'], h['vm1']['phase'],
                          h['vm1']['grp'], h['vm1']['roles'],
                          h['vm1']['source']),
                         ('Afantii', 'bot', 'herbs', ['cleaner'], 'farm'))
        (g,) = self.store.groups()
        self.assertEqual(g['rules']['members'], ['vm1', 'vm2'])
        self.assertEqual(self.store.farms()[0]['problems'], [])

    def test_vm_overlay(self):
        """The VM window's strip (vm-lock.ps1): what the bot is doing, a
        scheduled break said plainly (user, 2026-12-04)."""
        import datetime as dt
        from wizard_eyes.planner.app import vm_overlay
        o = vm_overlay(self.store, 'vm9')
        self.assertEqual((o['bot'], o['mood']), (False, 'idle'))
        o = vm_overlay(self.store, 'vm2')
        self.assertEqual(o['mood'], 'stopped')
        self.assertIn('Goblin: not running', o['headline'])
        self.store.beat('mixer', {'line': 'Time 0h 1m 2s 0.5 - opening bank'})
        self.store.set_state('mixer', {'state': 'working'})
        o = vm_overlay(self.store, 'vm2')
        self.assertEqual((o['mood'], o['line']),
                         ('working', 'Time 0h 1m 2s 0.5 - opening bank'))
        self.store.set_state('mixer', {'state': 'resting', 'reason': 'break'})
        self.assertEqual(vm_overlay(self.store, 'vm2')['mood'], 'resting')
        # a stopped bot's last line isn't shown (only a running bot's)
        self.store.set_state('mixer', {'state': 'stopping'})
        self.assertIsNone(vm_overlay(self.store, 'vm2')['line'])
        # its play hours are over: stopped for the break
        self.store.set_state('mixer', {'state': 'stopping'})
        # (a play block away from now that never crosses midnight)
        later, end = (('13:00', '14:00') if dt.datetime.now().hour < 12
                      else ('02:00', '03:00'))
        farms.set_schedule(self.store, 'vm2', [
            {'from': later, 'to': end, 'days': 'daily', 'jitter': 0}])
        o = vm_overlay(self.store, 'vm2')
        self.assertEqual(o['mood'], 'resting')
        self.assertIn('SCHEDULED BREAK - back at', o['headline'])
        self.assertTrue(o['back_at'])

    def test_vm_overlay_vpn(self):
        """The VM's VPN on its strip (user, 2026-12-10), never Active from an
        old look or another host's."""
        from wizard_eyes.planner.app import vm_overlay
        ok = {'state': 'Connected', 'server': 'UK#2', 'lock': True,
              'leak': False}

        def said(s, age=5, host='pc'):
            self.store.save_host(host, 'agent', {
                'vpn': {'age': age, 'vms': {'vm2': s}}})
            v = vm_overlay(self.store, 'vm2')['vpn']
            return v['level'], v['text']
        self.store.save_vm('vm2', host='pc', state='running')
        self.assertEqual(vm_overlay(self.store, 'vm2')['vpn']['level'],
                         'unknown')
        self.assertEqual(said(ok, host='other')[0], 'unknown')
        self.assertEqual(said(ok), ('ok', 'VPN: Active - UK#2'))
        self.assertEqual(said({**ok, 'server': None}), ('ok', 'VPN: Active'))
        self.assertEqual(said(ok, age=900)[0], 'unknown')
        self.assertEqual(said({**ok, 'leak': True})[0], 'bad')
        self.assertEqual(said({**ok, 'lock': False})[0], 'warn')
        self.assertEqual(said({**ok, 'state': 'Connecting'}),
                         ('warn', 'VPN: No connection - UK#2'))
        self.assertEqual(said({**ok, 'state': 'Disconnected'}),
                         ('bad', 'VPN: Off'))
        self.assertEqual(said({'state': 'none'})[0], 'bad')
        self.assertEqual(said({'state': 'unknown'})[0], 'unknown')

    def test_vm_overlay_one_strip(self):
        """ONE strip (user, 2026-12-07): the running bot's line, even a
        diagnostic one's; its buttons (Pause / Resume + its plugin's); a bot
        hand play paused gets none (Done resumes it)."""
        from wizard_eyes.planner.app import vm_overlay
        write_farm(self.folder, roles={
            'cleaner': {'vm': 'vm1'}, 'mixer': {'vm': 'vm2'},
            'recorder': {'vm': 'vm2', 'diagnostic': True}},
            accounts={'cleaner': 'Afantii', 'mixer': 'Goblin'})
        farms.import_farm(self.store, self.folder, engine=self.root)
        extra = [{'command': 'sync_levels', 'label': 'Sync levels',
                  'when': ['working']}]
        of = lambda role: extra if role == 'recorder' else []
        self.store.beat('recorder', {'line': 'REC 3m 3213,3221'})
        self.store.set_state('recorder', {'state': 'working'})
        o = vm_overlay(self.store, 'vm2', of)
        self.assertEqual((o['role'], o['line'], o['mood']),
                         ('recorder', 'REC 3m 3213,3221', 'working'))
        self.assertEqual([c['command'] for c in o['controls']],
                         ['pause', 'sync_levels'])
        self.store.command('recorder', 'pause')
        self.store.set_state('recorder', {'state': 'paused'})
        o = vm_overlay(self.store, 'vm2', of)
        self.assertEqual(o['controls'], [{'command': 'resume',
                                          'label': 'Resume', 'busy': False}])
        # a person playing: the recorder keeps its buttons
        with mock.patch.object(app_mod.jobs_mod, 'hand_state',
                               return_value='playing'):
            o = vm_overlay(self.store, 'vm2', of)
            self.assertIn('recorder paused', o['headline'])
            self.assertEqual(o['mood'], 'hand')
            self.assertEqual(len(o['controls']), 1)
            # ... a bot it paused gets none
            self.store.set_state('recorder', {'state': 'stopping'})
            self.store.beat('mixer', {'line': 'x'})
            self.store.set_state('mixer', {'state': 'paused'})
            o = vm_overlay(self.store, 'vm2', of)
            self.assertEqual((o['role'], o['controls']), ('mixer', []))
            self.assertIn('(mixer paused)', o['headline'])

    def test_two_accounts_in_one_vm_is_a_problem(self):
        write_farm(self.folder, roles={
            'cleaner': {'vm': 'vm1'}, 'mixer': {'vm': 'vm1'},
            'tester': {'vm': 'vm3', 'args': ['{account:mixer}']}},
            accounts={'cleaner': 'Afantii', 'mixer': 'Goblin',
                      'tester': 'Goblin'})
        farms.import_farm(self.store, self.folder, engine=self.root)
        (problems,) = [f['problems'] for f in self.store.farms()]
        self.assertEqual(len(problems), 2)
        self.assertIn('vm1 has 2 accounts', problems[0])
        self.assertIn('account Goblin is on vm1 and vm3', problems[1])
        self.assertEqual(len([e for e in self.store.events()
                              if e['kind'] == 'alarm']), 2)
        # several roles of one account on one VM: one bot (VMTest)
        write_farm(self.folder, roles={
            'tester': {'vm': 'vm5'}, 'tutorial': {'vm': 'vm5'},
            'check': {'vm': 'vm5'}}, accounts={'tester': 'Hef',
                                               'tutorial': 'Hef'})
        farms.import_farm(self.store, self.folder, engine=self.root)
        h = self.homes()
        self.assertEqual(list(h), ['vm5'])
        self.assertEqual(h['vm5']['account'], 'Hef')
        self.assertEqual(self.store.farms()[0]['problems'], [])
        self.assertEqual(self.store.role('check')['account'], 'Hef')

    def test_add_a_bot(self):
        self.store.save_vm('tpl', template=True)
        b = farms.add_bot(self.store, 'vm9', group='herbs',
                          notes='alt for the mixer')
        self.assertEqual((b['phase'], b['group'], b['roles']),
                         ('new', 'herbs', []))
        self.assertEqual(self.local()['bots']['vm9'],
                         {'group': 'herbs', 'notes': 'alt for the mixer',
                          'phase': 'new'})
        self.assertEqual(self.homes()['vm9']['source'], 'local')
        self.assertIn('vm9', [v['name'] for v in self.store.vms()])
        for bad in (dict(vm='vm1'), dict(vm='tpl'), dict(vm='a b'),
                    dict(vm='vm8', group='nope'),
                    dict(vm='vm8', phase='sleeping'),
                    dict(vm='vm8', account='Afantii'),
                    dict(vm='vm8', hand_until='soon'),
                    dict(vm='vm8', colour='red')):
            with self.assertRaises(farms.FarmEditRefused, msg=str(bad)):
                farms.add_bot(self.store, **bad)
        # the planner restarting reads it back from farm.local.json
        again = PlannerStore()
        farms.import_farm(again, self.folder, engine=self.root)
        self.assertEqual({h['vm'] for h in again.homes()},
                         {'vm1', 'vm2', 'vm9'})

    def test_giving_a_bot_a_role(self):
        """Roles are a catalog: a page bot takes one, two bots may share
        one, it runs under its VM's name; requirements are checked."""
        from wizard_eyes.planner.jobs import Jobs, Refused
        d = json.loads((self.folder / 'farm.json').read_text())
        d['roles']['mixer']['requires'] = {'members': True,
                                           'vm_types': ['windows']}
        d['accounts'] = {'Freebie': {'members': False}}
        (self.folder / 'farm.json').write_text(json.dumps(d))
        farms.import_farm(self.store, self.folder, engine=self.root)
        farms.add_bot(self.store, 'vm9', group='herbs', account='Nine')
        b = farms.set_bot(self.store, 'vm9', role='mixer')
        self.assertEqual((b['role'], b['roles'], b['source']),
                         ('mixer', ['vm9'], 'local'))
        r = self.store.role('vm9')
        self.assertEqual((r['kind'], r['script'], r['account'], r['vm'],
                          r['grp']), ('mixer', 'mix.py', 'Nine', 'vm9',
                                      'herbs'))
        self.assertEqual(self.store.role('mixer')['vm'], 'vm2')  # still
        self.assertEqual(self.local()['bots']['vm9']['role'], 'mixer')
        # what it can't take
        for bad in (dict(role='nope'), dict(vm_type='linux'),
                    dict(account='Freebie')):
            with self.assertRaises(farms.FarmEditRefused, msg=str(bad)):
                farms.set_bot(self.store, 'vm9', **bad)
        with self.assertRaises(farms.FarmEditRefused):     # farm.json's
            farms.set_bot(self.store, 'vm1', role='mixer')
        # the page shows what it could take, and why not
        from wizard_eyes.planner.app import overview
        o = overview(self.store)
        (h,) = [h for h in o['bots'] if h['vm'] == 'vm9']
        self.assertEqual([x['name'] for x in h['role_options']],
                         ['cleaner', 'mixer'])
        self.assertEqual(h['runs'][0]['label'], 'mixer@vm9')
        self.assertEqual([x for x in o['bots'] if x['vm'] == 'vm1'][0][
            'role_options'], [])
        # it runs (phase bot), and can't be given another role meanwhile
        farms.set_bot(self.store, 'vm9', phase='bot')
        self.store.save_vm('vm9', host='pc', state='running')
        self.store.save_host('pc', 'agent', {})
        j = Jobs(self.store).bot('vm9', 'start')
        self.assertEqual((j['args']['role'], j['args']['vm']), ('vm9', 'vm9'))
        self.store.beat('vm9', {'vm': 'vm9'})
        with self.assertRaises(farms.FarmEditRefused) as e:
            farms.set_bot(self.store, 'vm9', role='cleaner')
        self.assertIn('stop it', str(e.exception))
        self.store.set_state('vm9', {'state': 'stopping'})
        farms.set_bot(self.store, 'vm9', role='')
        self.assertIsNone(self.store.role('vm9'))
        with self.assertRaises(Refused):
            Jobs(self.store).bot('vm9', 'start')

    def test_play_hours(self):
        """Per bot, kept in farm.local.json; --sleep is the first one."""
        h = self.homes()
        self.assertEqual((h['vm1']['schedule'], h['vm1']['schedule_source']),
                         ([{'from': '07:00', 'to': '23:00', 'days': 'daily',
                            'jitter': 0}], 'sleep'))
        self.assertIsNone(h['vm2']['schedule'])
        blocks = [{'from': '08:00', 'to': '12:00', 'jitter': 15},
                  {'from': '13:00', 'to': '22:00', 'days': [5, 6]}]
        b = farms.set_schedule(self.store, 'vm2', blocks)
        self.assertEqual(b['schedule_source'], 'page')
        self.assertEqual(self.local()['bots']['vm2']['schedule'][0],
                         {'from': '08:00', 'to': '12:00', 'days': 'daily',
                          'jitter': 15})
        self.assertEqual(self.homes()['vm2']['schedule'][1]['days'], [5, 6])
        with self.assertRaises(farms.FarmEditRefused):
            farms.set_schedule(self.store, 'vm2', [{'from': '09:00',
                                                    'to': '08:00'}])
        with self.assertRaises(farms.FarmEditRefused):
            farms.set_schedule(self.store, 'nowhere', [])
        # the page: the real windows, and whether it plays now
        from wizard_eyes.planner.app import overview
        (o,) = [x for x in overview(self.store)['bots'] if x['vm'] == 'vm2']
        self.assertTrue(o['plan'])
        self.assertIn('playing', o['play_now'])
        # reset: back to none (vm1: back to its --sleep)
        farms.set_schedule(self.store, 'vm1', [])
        self.assertEqual(self.homes()['vm1']['schedule'], [])
        farms.set_schedule(self.store, 'vm1', None)
        self.assertEqual(self.homes()['vm1']['schedule_source'], 'sleep')

    def test_phases_gate_the_scripts(self):
        from wizard_eyes.planner.jobs import Jobs, Refused
        self.store.save_vm('vm1', host='pc', state='running')
        self.store.save_host('pc', 'agent', {})
        jobs = Jobs(self.store)
        farms.set_bot(self.store, 'vm1', phase='hand',
                      hand_until='2026-12-20')
        with self.assertRaises(Refused) as e:
            jobs.bot('cleaner', 'start')
        self.assertIn('hand, by hand until 2026-12-20', str(e.exception))
        self.assertEqual(self.store.locks(), [])
        # a stop is always fine
        jobs.bot('cleaner', 'stop')
        farms.set_bot(self.store, 'vm1', phase='bot', hand_until=None)
        self.assertEqual(self.local()['bots']['vm1'], {'phase': 'bot'})
        self.assertEqual(jobs.bot('cleaner', 'start')['args']['vm'], 'vm1')

    def test_scripts_on_linux_vms(self):
        """Since the engine's Linux port a Linux VM's bot runs scripts."""
        from wizard_eyes.planner.jobs import Jobs, Refused
        farms.set_bot(self.store, 'vm1', vm_type='linux')
        self.store.save_vm('vm1', host='pc', state='running')
        self.store.save_host('pc', 'agent', {})
        try:
            Jobs(self.store).bot('cleaner', 'start')
        except Refused as e:
            self.assertNotIn('Linux', str(e))

    def test_debug_mode(self):
        """A start / restart in debug mode (--show sections; user,
        2026-12-04): checked names only."""
        from wizard_eyes.agent import COMMANDS
        from wizard_eyes.planner.jobs import Jobs, Refused
        self.store.save_vm('vm1', host='pc', state='running')
        self.store.save_host('pc', 'agent', {})
        jobs = Jobs(self.store)
        j = jobs.bot('cleaner', 'restart', show=['*bbox', 'mouse'])
        self.assertEqual(j['args']['show'], ['*bbox', 'mouse'])
        cmd = COMMANDS['bot_restart'](j['args'])
        self.assertEqual(cmd[-2:], ['-Show', '*bbox mouse'])
        self.assertNotIn('-Show', COMMANDS['bot_start'](
            {'role': 'r', 'vm': 'v', 'farm': 'f'}))
        self.store.finish_job(j['id'], 'done', {})
        for bad in (['a b"&calc'], ['x;y']):
            with self.assertRaises(Refused):
                jobs.bot('cleaner', 'start', show=bad)
        # (Linux too: its bots read their window by itself as well)
        self.store.save_vm('vm1', host='pc', state='missing')
        farms.set_bot(self.store, 'vm1', vm_type='linux')
        self.store.save_vm('vm1', host='pc', state='running')
        j = jobs.bot('cleaner', 'start', show='*bbox')
        self.assertEqual(j['args']['show'], ['*bbox'])

    def test_play_by_hand(self):
        """Play by hand: the account locked to its VM for the person, no
        script there meanwhile; Done lets it go."""
        from wizard_eyes.planner.jobs import HAND, Jobs, Refused
        jobs = Jobs(self.store)
        self.store.save_vm('vm1', host='pc', state='running')
        self.store.save_host('pc', 'agent', {})
        j = jobs.hand('vm1', 'start')
        self.assertEqual((j['kind'], j['args']['vm']), ('hand_start', 'vm1'))
        lock = self.store.locks()[0]
        self.assertEqual((lock['account'], lock['vm'], lock['role']),
                         ('Afantii', 'vm1', HAND))
        with self.assertRaises(Refused) as e:
            jobs.bot('cleaner', 'start')
        self.assertIn('by hand', str(e.exception))
        done = jobs.hand('vm1', 'stop')
        jobs.finished({**done, 'state': 'done', 'result': {}})
        self.assertEqual(self.store.locks(), [])
        with self.assertRaises(Refused):
            jobs.hand('nowhere', 'start')

    def test_diagnostic_bots_run_beside_hand_play(self):
        """A diagnostic role (only watches) may start while a person plays
        by hand, in phase 'hand' too, takes no account lock, doesn't stop
        hand play from starting, and its stop leaves the person's lock."""
        from unittest import mock
        from wizard_eyes.agent import COMMANDS  # noqa: F401
        from wizard_eyes.planner.jobs import HAND, Jobs, Refused
        write_farm(self.folder, roles={
            'cleaner': {'vm': 'vm1', 'script': 'clean.py', 'args': []},
            'watcher': {'vm': 'vm1', 'script': 'watch.py', 'args': [],
                        'diagnostic': True},
            'mixer': {'vm': 'vm2', 'script': 'mix.py', 'args': []}})
        farms.import_farm(self.store, self.folder, engine=self.root)
        jobs = Jobs(self.store)
        self.store.save_vm('vm1', host='pc', state='running')
        self.store.save_host('pc', 'agent', {})
        # the loop's: vm1 has one runnable role (the diagnostic one isn't)
        from wizard_eyes.planner.app import overview
        diag = {r['name']: r['diagnostic'] for r in overview(self.store)[
            'roles']}
        self.assertEqual((diag['watcher'], diag['cleaner']), (True, False))
        farms.set_bot(self.store, 'vm1', phase='hand')
        h = jobs.hand('vm1', 'start')
        self.store.finish_job(h['id'], 'done', {})
        with self.assertRaises(Refused) as e:
            jobs.bot('cleaner', 'start')
        self.assertIn('phase', str(e.exception))
        farms.set_bot(self.store, 'vm1', phase='bot')
        with self.assertRaises(Refused) as e:
            jobs.bot('cleaner', 'start')
        self.assertIn('diagnostic', str(e.exception))
        farms.set_bot(self.store, 'vm1', phase='hand')
        j = jobs.bot('watcher', 'start')
        self.assertEqual(j['kind'], 'bot_start')
        (lock,) = self.store.locks()
        self.assertEqual((lock['account'], lock['role']), ('Afantii', HAND))
        # hand play may (re)start with only a diagnostic bot heard
        with mock.patch.object(Jobs, 'heard_on', side_effect=lambda vm, diagnostic=True:
                               ['watcher'] if diagnostic else []):
            jobs.hand('vm1', 'start')
        # its stop keeps the person's lock
        s = jobs.bot('watcher', 'stop')
        jobs.finished({**s, 'state': 'done', 'result': {}})
        self.assertEqual(self.store.locks()[0]['role'], HAND)
        # one bot in a VM at a time, diagnostic or not (user, 2026-12-07)
        with mock.patch.object(Jobs, 'heard_on', side_effect=lambda vm, diagnostic=True:
                               ['cleaner'] if vm == 'vm1' else []):
            with self.assertRaises(Refused) as e:
                jobs.bot('watcher', 'start')
            self.assertIn('cleaner is running in vm1', str(e.exception))
        # retired / banned: not even a diagnostic one
        farms.set_bot(self.store, 'vm1', phase='retired')
        with self.assertRaises(Refused):
            jobs.bot('watcher', 'start')

    def test_play_by_hand_in_a_vm_with_no_bot(self):
        """Any VM can be played by hand (user, 2026-12-03): no account to
        lock, no farm; the page sees it playing until Done."""
        from wizard_eyes.agent import COMMANDS
        from wizard_eyes.planner.app import overview
        from wizard_eyes.planner.jobs import Jobs, Refused, hand_state
        jobs = Jobs(self.store)
        self.store.save_vm('spare', host='pc', state='off')
        self.store.save_host('pc', 'agent', {})
        self.assertIsNone(hand_state(self.store, 'spare'))
        j = jobs.hand('spare', 'start')
        self.assertEqual((j['kind'], j['args']), ('hand_start', {'vm': 'spare'}))
        self.assertEqual(self.store.locks(), [])
        cmd = COMMANDS['hand_start'](j['args'])
        self.assertIn('hand-play.ps1', ' '.join(cmd))
        self.assertNotIn('-Farm', cmd)
        self.assertEqual(hand_state(self.store, 'spare'), 'starting')
        self.store.finish_job(j['id'], 'done', {})
        self.store.save_vm('spare', host='pc', state='running')
        (v,) = [v for v in overview(self.store)['vms'] if v['name'] == 'spare']
        self.assertEqual(v['hand'], 'playing')
        # the VM shut down since: nobody plays there
        self.assertIsNone(hand_state(self.store, 'spare', running=False))
        d = jobs.hand('spare', 'stop')
        self.assertEqual(hand_state(self.store, 'spare'), 'stopping')
        self.store.finish_job(d['id'], 'failed', {})
        self.assertEqual(hand_state(self.store, 'spare'), 'playing')
        # no Stop VM under a person playing (the page's Stop VM, 2026-12-04)
        with self.assertRaises(Refused):
            jobs.power('spare', 'stop')
        d = jobs.hand('spare', 'stop')
        self.store.finish_job(d['id'], 'done', {})
        self.assertIsNone(hand_state(self.store, 'spare'))
        s = jobs.power('spare', 'stop')
        self.assertEqual((s['kind'], s['args']), ('vm_stop', {'vm': 'spare'}))
        self.store.finish_job(s['id'], 'done', {})
        # a bot's VM played by hand without an account still keeps scripts off
        farms.set_bot(self.store, 'vm2', account='')
        self.store.save_vm('vm2', host='pc', state='running')
        h = jobs.hand('vm2', 'start')
        self.store.finish_job(h['id'], 'done', {})
        r = next((r['name'] for r in self.store.roles() if r['vm'] == 'vm2'),
                 None)
        if r:
            with self.assertRaises(Refused) as e:
                jobs.bot(r, 'start')
            self.assertIn('by hand', str(e.exception))
        self.store.save_vm('tpl', host='pc', state='off', template=True)
        with self.assertRaises(Refused):
            jobs.hand('tpl', 'start')

    def test_decommission(self):
        """A VM and its account done with for good: phase set at once, the
        VM deleted by the job, then the bot written down and gone from the
        planner (a farm.json bot's roles stay, with no VM)."""
        from unittest import mock
        from wizard_eyes.agent import COMMANDS
        from wizard_eyes.planner.jobs import Jobs, Refused
        jobs = Jobs(self.store)
        self.store.save_host('pc', 'agent', {})
        # a page bot with an account, banned
        farms.add_bot(self.store, 'vm7', phase='hand', account='Gone')
        self.store.save_vm('vm7', host='pc', state='running')
        self.store.lock_account('Gone', 'vm7', 'vm7')
        with self.assertRaises(Refused):
            jobs.decommission('vm7', 'bored')
        with mock.patch.object(Jobs, 'heard_on', return_value=['vm7']):
            with self.assertRaises(Refused) as e:
                jobs.decommission('vm7', 'banned')
        self.assertIn('stop the bot', str(e.exception))
        j = jobs.decommission('vm7', 'banned')
        self.assertEqual(j['args'], {'vm': 'vm7', 'account': 'Gone',
                                     'forget_account': True,
                                     'farm_name': 'Herbs'})
        self.assertEqual(self.homes()['vm7']['phase'], 'banned')
        cmd = COMMANDS['vm_delete'](j['args'])
        self.assertEqual(cmd[-5:], ['-Vm', 'vm7', '-Account', 'Gone',
                                    '-ForgetAccount'])
        with self.assertRaises(Refused) as e:      # (a job open on it)
            jobs.decommission('vm7', 'banned')
        jobs.finished({**self.store.finish_job(j['id'], 'done', {}),
                       'state': 'done', 'result': {}})
        self.assertEqual(self.store.vm('vm7')['state'], 'missing')
        self.assertNotIn('vm7', self.homes())
        self.assertEqual(self.store.locks(), [])
        loc = self.local()
        self.assertNotIn('vm7', loc.get('bots', {}))
        self.assertNotIn('vm7', loc.get('accounts', {}))
        (d,) = loc['decommissioned']
        self.assertEqual((d['vm'], d['account'], d['reason']),
                         ('vm7', 'Gone', 'banned'))
        with self.assertRaises(Refused):           # (gone)
            jobs.decommission('vm7', 'banned')
        # a farm.json bot, retired: logins kept
        self.store.save_vm('vm1', host='pc', state='off')
        j = jobs.decommission('vm1', 'retired')
        self.assertFalse(j['args']['forget_account'])
        self.assertNotIn('-ForgetAccount', COMMANDS['vm_delete'](j['args']))
        jobs.finished({**j, 'state': 'done', 'result': {}})
        self.assertNotIn('vm1', self.homes())      # (user, 2026-12-10)
        self.assertEqual(self.local()['decommissioned'][1]['account'],
                         'Afantii')
        r = self.store.role('cleaner')
        self.assertEqual((r['vm'], r['account']), (None, None))
        self.assertNotIn('vm1', [p['vm'] for p in self.store.placements()])
        with self.assertRaises(Refused):
            jobs.bot('cleaner', 'start')
        # its name given to a new bot: the roles are that bot's, without the
        # old account
        farms.add_bot(self.store, 'vm1', phase='hand', account='Fresh')
        h = self.homes()['vm1']
        self.assertEqual((h['phase'], h['account']), ('hand', 'Fresh'))
        self.assertEqual(self.store.role('cleaner')['account'], 'Fresh')
        # a VM with no bot; a template never
        self.store.save_vm('spare', host='pc', state='off')
        j = jobs.decommission('spare', 'retired')
        self.assertEqual(j['args'], {'vm': 'spare'})
        self.assertEqual(COMMANDS['vm_delete'](j['args'])[-2:],
                         ['-Vm', 'spare'])
        self.store.save_vm('tpl', host='pc', state='off', template=True)
        with self.assertRaises(Refused):
            jobs.decommission('tpl', 'retired')

    def test_hand_play_pauses_a_running_bot(self):
        """Hand play over a running bot pauses it (user, 2026-12-04): the
        window opens only once it says it's paused; Done gives it its
        account back and resumes it; a bot that won't pause, and nobody
        plays; one stopped meanwhile isn't resumed."""
        from unittest import mock
        from wizard_eyes.planner.jobs import HAND, Jobs, Refused, hand_state
        from wizard_eyes.planner.store import PAUSE_WAIT
        jobs = Jobs(self.store)
        self.store.save_vm('vm1', host='pc', state='running')
        self.store.save_host('pc', 'agent', {})
        self.store.lock_account('Afantii', 'vm1', 'cleaner', observed=True)
        heard = mock.patch.object(Jobs, 'heard_on', return_value=['cleaner'])
        with heard:
            h = jobs.hand('vm1', 'start')
        (p,) = h['args']['paused']
        self.assertEqual(p['role'], 'cleaner')
        # a quick look over a paused bot: its RuneLite profile isn't switched
        from wizard_eyes.agent import COMMANDS
        self.assertIn('-BotPaused', COMMANDS['hand_start'](h['args']))
        self.assertNotIn('-BotPaused', COMMANDS['hand_start']({'vm': 'vm1'}))
        (lock,) = self.store.locks()
        self.assertEqual((lock['account'], lock['role']), ('Afantii', HAND))
        # not until the bot has it, and answers
        self.assertEqual(jobs.take('pc', 2), [])
        (c,) = self.store.take_commands('cleaner')
        self.assertEqual((c['id'], c['name']), (p['command'], 'pause'))
        self.assertEqual(jobs.take('pc', 2), [])
        self.store.command_done('cleaner', c['id'])
        (j,) = jobs.take('pc', 2)
        self.assertEqual(j['id'], h['id'])
        self.store.finish_job(h['id'], 'done', {})
        self.assertEqual(hand_state(self.store, 'vm1', True), 'playing')
        with self.assertRaises(Refused):
            jobs.bot('cleaner', 'start')
        # Done: its account back, resumed
        d = jobs.hand('vm1', 'stop')
        with heard:
            jobs.finished({**self.store.finish_job(d['id'], 'done', {}), 'state': 'done'})
        (lock,) = self.store.locks()
        self.assertEqual((lock['account'], lock['role']), ('Afantii', 'cleaner'))
        (c,) = self.store.take_commands('cleaner')
        self.assertEqual(c['name'], 'resume')

        # a bot that doesn't answer: the hand play fails, nobody plays
        with heard:
            h = jobs.hand('vm1', 'start')
        self.store.take_commands('cleaner')
        t0 = self.store.clock()
        with mock.patch.object(self.store, 'clock',
                               return_value=t0 + PAUSE_WAIT + 1), heard:
            self.assertEqual(jobs.take('pc', 2), [])
        self.assertEqual(self.store.job(h['id'])['state'], 'failed')
        self.assertIn("didn't pause", str(self.store.job(h['id'])['result']))
        (lock,) = self.store.locks()
        self.assertEqual(lock['role'], 'cleaner')
        self.assertEqual([c['name'] for c in
                          self.store.take_commands('cleaner')], ['resume'])

        # stopped for good while the person plays: not resumed
        with heard:
            h = jobs.hand('vm1', 'start')
        (c,) = self.store.take_commands('cleaner')
        self.store.command_done('cleaner', c['id'])
        self.store.finish_job(jobs.take('pc', 1)[0]['id'], 'done', {})
        s = jobs.bot('cleaner', 'stop')
        jobs.finished({**self.store.finish_job(s['id'], 'done', {}), 'state': 'done'})
        d = jobs.hand('vm1', 'stop')
        with mock.patch.object(Jobs, 'heard_on', return_value=[]):
            jobs.finished({**self.store.finish_job(d['id'], 'done', {}), 'state': 'done'})
        self.assertEqual(self.store.locks(), [])
        self.assertEqual(self.store.take_commands('cleaner'), [])

    def test_set_and_remove(self):
        farms.set_bot(self.store, 'vm1', account='Newname', group='')
        self.assertEqual(self.local()['accounts']['cleaner'], 'Newname')
        h = self.homes()['vm1']
        self.assertEqual((h['account'], h['grp']), ('Newname', None))
        self.assertEqual(self.store.role('cleaner')['grp'], None)
        with self.assertRaises(farms.FarmEditRefused):
            farms.set_bot(self.store, 'vm1', account='Goblin')
        with self.assertRaises(farms.FarmEditRefused):
            farms.set_bot(self.store, 'nowhere', phase='bot')
        with self.assertRaises(farms.FarmEditRefused):
            farms.remove_bot(self.store, 'vm1')      # (farm.json's)
        farms.add_bot(self.store, 'vm9')
        farms.set_bot(self.store, 'vm9', account='Fresh', phase='hand')
        self.assertEqual(self.homes()['vm9']['account'], 'Fresh')
        farms.remove_bot(self.store, 'vm9')
        self.assertNotIn('vm9', self.homes())
        self.assertNotIn('vm9', self.local()['bots'])

    def test_groups(self):
        g = farms.set_group(self.store, 'alts', create=True, rests='own')
        self.assertEqual((g['source'], g['rests'], g['members']),
                         ('local', 'own', []))
        farms.add_bot(self.store, 'vm9', group='alts')
        farms.set_group(self.store, 'alts', start='together',
                        if_one_stops='stop_all')
        g = {x['name']: x for x in self.store.groups()}['alts']
        self.assertEqual((g['rules']['start'], g['rules']['if_one_stops'],
                          g['rules']['members']),
                         ('together', 'stop_all', ['vm9']))
        for bad in (dict(name='alts', create=True), dict(name='nope'),
                    dict(name='alts', rests='sometimes'),
                    dict(name='alts', colour='red'),
                    dict(name='alts', module='os; rm')):
            with self.assertRaises(farms.FarmEditRefused, msg=str(bad)):
                farms.set_group(self.store, **bad)
        # a farm.json group's rules changed, then undone
        farms.set_group(self.store, 'herbs', rests='staggered')
        self.assertEqual(self.local()['groups']['herbs'],
                         {'rests': 'staggered'})
        farms.remove_group(self.store, 'herbs')
        g = {x['name']: x for x in self.store.groups()}
        self.assertEqual(g['herbs']['rules']['rests'], 'own')
        self.assertEqual(g['herbs']['rules']['members'], ['vm1', 'vm2'])
        # a group of the page's: gone, its bots in none
        farms.remove_group(self.store, 'alts')
        self.assertNotIn('alts', {x['name'] for x in self.store.groups()})
        self.assertIsNone(self.homes()['vm9']['grp'])

    def test_vm_type_and_host(self):
        b = farms.add_bot(self.store, 'vm9', vm_type='linux', host='mac',
                          account='Alt')
        self.assertEqual((b['vm_type'], b['host'], b['account']),
                         ('linux', 'mac', 'Alt'))
        # (a bot with no role keeps its account under its VM's name)
        self.assertEqual(self.local()['accounts']['vm9'], 'Alt')
        self.assertEqual(self.homes()['vm9']['vm_type'], 'linux')
        self.assertEqual(self.homes()['vm1']['vm_type'], 'windows')
        with self.assertRaises(farms.FarmEditRefused):
            farms.add_bot(self.store, 'vm8', vm_type='mac')
        farms.set_bot(self.store, 'vm9', vm_type='windows')
        # once built, its type and host stay
        self.store.save_vm('vm9', state='off')
        with self.assertRaises(farms.FarmEditRefused):
            farms.set_bot(self.store, 'vm9', vm_type='linux')
        farms.set_bot(self.store, 'vm9', phase='hand')
        farms.remove_bot(self.store, 'vm9')
        self.assertNotIn('vm9', self.local().get('accounts', {}))

    def test_one_account_per_vm_lock(self):
        self.store.lock_account('Afantii', 'vm1', 'cleaner')
        with self.assertRaises(LockConflict):
            self.store.lock_account('Goblin', 'vm1', 'mixer')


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

    MAC_OUT = ('{"name":"vm14","status":"Running","arch":"aarch64"}\n'
               '{"name":"other","status":"Stopped"}\n'
               'WIZARD-EYES-HOST\n17179869184\n10\n'
               'System-wide memory free percentage: 84%\n'
               '/dev/disk3s5 239362496 180000000 37748736 83% 1 1 0% '
               '/System/Volumes/Data\n26.1\n')

    def test_remote_host_output_read(self):
        from wizard_eyes.planner.watch import RemoteHosts
        info, vms = RemoteHosts.parse(self.MAC_OUT)
        self.assertEqual(vms, {'vm14': 'Running', 'other': 'Stopped'})
        self.assertEqual(info['memory_gb'], 16.0)
        self.assertEqual(info['cpus'], 10)
        self.assertEqual(info['memory_free_gb'], 13.4)
        self.assertEqual(info['disk_free_gb'], 36.0)
        self.assertEqual(info['os'], 'macOS 26.1')

    def test_remote_hosts_vms_and_their_jobs_driver(self):
        root = Path(self.tmp.name)
        (root / 'hosts.json').write_text(json.dumps({'mac': {
            'ssh': 'u@100.1.2.3', 'key': 'k', 'vms': {'vm14': {}}}}))
        (root / 'machine-names.json').write_text(json.dumps(
            {'vm14': 'pilgrimtoad'}))
        calls = []

        def run(cmd, **kw):
            calls.append(cmd)
            return types.SimpleNamespace(stdout=self.MAC_OUT, stderr='',
                                         returncode=0)
        self.w.remote.run = run
        self.vbox.on = ['vm1']
        self.w.poll_vms()
        self.w.poll_remote()
        self.w.poll_vms()       # (another host's VM is never 'missing' here)
        vms = {v['name']: v for v in self.store.vms()}
        self.assertEqual((vms['vm14']['host'], vms['vm14']['state'],
                          vms['vm14']['computer_name']),
                         ('mac', 'running', 'pilgrimtoad'))
        self.assertNotIn('other', vms)      # (not in the register)
        self.assertEqual(calls[0][-2], 'u@100.1.2.3')
        host = {h['name']: h for h in self.store.hosts()}['mac']
        self.assertEqual((host['kind'], host['info']['driver']),
                         ('ssh', 'mb'))
        # its jobs go to the agent that drives it
        from wizard_eyes.planner.jobs import Jobs, Refused
        jobs = Jobs(self.store)
        with self.assertRaises(Refused):
            jobs.pick_host(vm='vm14')       # (no agent on mb yet)
        self.store.save_host('mb', 'agent', {})
        self.assertEqual(jobs.pick_host(vm='vm14'), 'mb')

        # taken off the register and gone from Lima: 'missing'
        self.store.save_vm('vm13', host='mac', state='running')
        self.w.poll_remote()
        self.assertEqual(self.store.vm('vm13')['state'], 'missing')
        self.assertEqual(self.store.vm('vm14')['state'], 'running')

        # unreachable: 'unknown', not 'missing'
        def down(cmd, **kw):
            return types.SimpleNamespace(stdout='', stderr='timed out',
                                         returncode=255)
        self.w.remote.run = down
        self.w.poll_remote()
        self.assertEqual(self.store.vm('vm14')['state'], 'unknown')
        host = {h['name']: h for h in self.store.hosts()}['mac']
        self.assertIn('timed out', host['info']['error'])

    def test_remote_vm_built_and_deleted_through_its_driver(self):
        """user, 2026-12-12: a Linux VM on a Mac built from the page (a
        lima_create job on the agent that drives the Mac, a kept VPN config
        taken over on request) and decommissioned there, its VPN config kept
        on request."""
        from unittest import mock
        from wizard_eyes.agent import COMMANDS
        from wizard_eyes.planner.jobs import Jobs, Refused
        self.store.save_host('mb', 'agent', {})
        self.store.save_host('mac', 'ssh', {'driver': 'mb'})
        self.store.save_vm('vm14', host='mac', state='running')
        jobs = Jobs(self.store)
        with mock.patch.object(Jobs, '_code', return_value={}):
            with self.assertRaises(Refused):        # (not a driven host)
                jobs.create_remote_vm('vm15', 'robobutler')
            with self.assertRaises(Refused):        # (exists)
                jobs.create_remote_vm('vm14', 'mac')
            with self.assertRaises(Refused):        # (its config is its own)
                jobs.create_remote_vm('vm15', 'mac', vpn_from='vm14')
            with self.assertRaises(Refused):
                jobs.create_remote_vm('vm15', 'mac', vpn_from='a b')
            # vm14 decommissioned, its VPN config kept
            j = jobs.decommission('vm14', 'retired', 'me', keep_vpn=True)
            self.assertEqual((j['host'], j['args']['keep_vpn']), ('mb', True))
            self.assertEqual(COMMANDS['vm_delete'](j['args'])[-3:],
                             ['-Vm', 'vm14', '-KeepVpn'])
            self.assertNotIn('-KeepVpn', COMMANDS['vm_delete']({'vm': 'vm9'}))
            jobs.finished({**self.store.finish_job(j['id'], 'done', {}),
                           'state': 'done', 'result': {}})
            j = jobs.create_remote_vm('vm15', 'mac', 'Herbs', 'me',
                                      vpn_from='vm14')
        self.assertEqual(j['host'], 'mb')
        self.assertEqual((j['args']['host'], j['args']['vpn_from']), ('mac', 'vm14'))
        cmd = COMMANDS['lima_create'](j['args'])
        self.assertIn('vm\\new-lima-vm.ps1', ' '.join(cmd))
        self.assertEqual(cmd[cmd.index('-Name') + 1:cmd.index('-Name') + 4],
                         ['vm15', '-HostName', 'mac'])
        self.assertEqual(cmd[cmd.index('-VpnFrom') + 1], 'vm14')
        with mock.patch.object(Jobs, '_code', return_value={}):
            with self.assertRaises(Refused):        # (a job open on it)
                jobs.create_remote_vm('vm15', 'mac')
        code = {'engine': {'commit': 'a' * 40}, 'farm': {'commit': 'b' * 40}}
        jobs.finished({**self.store.finish_job(j['id'], 'done', {'code': code}),
                       'state': 'done', 'result': {'code': code}})
        self.assertEqual(self.store.vm('vm15')['host'], 'mac')

    def test_hand_play_screen_goes_to_a_workstation_or_the_page(self):
        """user, 2026-12-12: Play by hand opens the screen on the person's
        home workstation (a remote VM's own host shows it on its own display),
        or in the page (Play on this phone); Done closes it where it went."""
        from wizard_eyes.planner.jobs import BROWSER, Jobs, Refused, hand_on
        self.store.save_host('mb', 'agent', {})
        self.store.save_host('mac', 'ssh', {'driver': 'mb'})
        self.store.save_vm('vm14', host='mac', state='running')
        self.store.save_vm('vm1', state='running')
        jobs = Jobs(self.store)
        j = jobs.hand('vm14', 'start', 'Rob', 'mac')
        self.assertEqual((j['host'], j['args']['screen_on']), ('mb', 'mac'))
        self.assertEqual(hand_on(self.store, 'vm14'), 'mac')
        self.store._x("update jobs set state = 'done' where id = ?", (j['id'],))
        stop = jobs.hand('vm14', 'stop', 'Rob')
        self.assertEqual(stop['args']['screen_on'], 'mac')
        self.store._x("update jobs set state = 'done' where id = ?", (stop['id'],))
        # this PC's own name: no screen_on (a window here, as before)
        j = jobs.hand('vm14', 'start', 'me', 'mb')
        self.assertNotIn('screen_on', j['args'])
        self.store._x("update jobs set state = 'done' where id = ?", (j['id'],))
        j = jobs.hand('vm14', 'start', 'me', BROWSER)
        self.assertEqual(j['args']['screen_on'], BROWSER)
        self.store._x("update jobs set state = 'done' where id = ?", (j['id'],))
        # never another host's display
        with self.assertRaises(Refused):
            jobs.hand('vm14', 'start', 'me', 'robobutler')
        with self.assertRaises(Refused):
            jobs.hand('vm1', 'start', 'me', 'mac')
        # this PC's own VMs in the page too (user, 2026-12-13: x11vnc in the
        # VM, hand-play.ps1 sets it up); not a VM on a host not driven here
        j = jobs.hand('vm1', 'start', 'me', BROWSER)
        self.assertEqual(j['args']['screen_on'], BROWSER)
        self.store.save_host('other-pc', 'agent', {})
        self.store.save_vm('vm2', host='other-pc', state='running')
        with self.assertRaises(Refused):
            jobs.hand('vm2', 'start', 'me', BROWSER)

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

    def test_a_running_bot_tells_its_vms_code(self):
        self.vbox.on = ['vm1', 'vm2']
        self.w.poll_vms()
        code = {'engine': {'commit': 'abc', 'short': 'abc'},
                'farm': {'commit': 'def', 'short': 'def'}}
        self.store.beat('cleaner', {'vm': 'sillygoose', 'code': code})
        self.w.poll_bots()
        self.assertEqual(self.store.vm('vm1')['info']['code'], code)

    def test_a_stopped_bot_leaves_the_hand_lock_alone(self):
        self.vbox.on = ['vm1', 'vm2']
        self.w.poll_vms()
        self.store.beat('cleaner', {'vm': 'sillygoose'})
        self.store.set_state('cleaner', {'state': 'stopping'})
        self.clock.t += 600
        self.store.lock_account('Afantii', 'vm1', 'by hand')
        self.w.poll_bots()
        (lock,) = self.store.locks()
        self.assertEqual(lock['role'], 'by hand')

    def test_heard_away_from_home_is_an_alarm(self):
        self.w.poll_vms()
        self.store.beat('cleaner', {'vm': 'babakoala'})     # (vm2)
        self.w.poll_bots()
        self.w.poll_bots()
        alarms = [e['text'] for e in self.store.events(subject='cleaner')
                  if e['kind'] == 'alarm']
        self.assertEqual(alarms, ['heard from vm2, but its bot lives in '
                                  'vm1'])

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


class TestFarmConfig(unittest.TestCase):
    """The FARM (the whole planner, above its groups) in the machine file."""

    def test_defaults_and_values(self):
        from unittest import mock
        from wizard_eyes.botfarm import farm as farm_mod
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / 'botfarm.json'
            with mock.patch.object(farm_mod, 'machine_file', lambda: f):
                c = farm_mod.farm_config()          # no file
                self.assertEqual((c['name'], c['port'], c['groups'],
                                  c['agent_vms']),
                                 ('Farm', None, [], ['wizard-eyes-vm*']))
                f.write_text(json.dumps({
                    'default': 'x', 'name': 'motherbear', 'port': 18766,
                    'groups': ['C:/g/herbitrage', ''],
                    'planner_args': ['--no-setup']}), 'utf-8-sig')
                c = farm_mod.farm_config()
                self.assertEqual((c['name'], c['port'], c['groups'],
                                  c['planner_args']),
                                 ('motherbear', 18766, ['C:/g/herbitrage'],
                                  ['--no-setup']))
                f.write_text('[1, 2]')
                self.assertEqual(farm_mod.farm_config()['groups'], [])


class TestNewGroups(unittest.TestCase):
    """Groups made on the page from the plugin catalog (restructure step
    3): their own folder, the farm's list, the store."""

    def setUp(self):
        from unittest import mock
        from wizard_eyes.botfarm import farm as farm_mod
        from wizard_eyes.planner import groups, plugins
        self.groups, self.plugins = groups, plugins
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.repo = root / 'experiments'
        (self.repo / '.git').mkdir(parents=True)
        bots = self.repo / 'bots' / 'herblore'
        bots.mkdir(parents=True)
        for name, partner in (('potion-mixer', 'herb-cleaner'),
                              ('herb-cleaner', 'potion-mixer')):
            (bots / f'{name}.py').write_text('# bot')
            (bots / f'{name}.plugin.json').write_text(json.dumps({
                'plugin': 1, 'name': name, 'title': name.title(),
                'script': f'{name}.py',
                'needs': {'members': True, 'teleports': True},
                'vpn': 'proton',
                'partners': {'other': {'plugin': partner, 'optional': True,
                                       'arg': '--partner'}},
                'settings': {'herbs': {'type': 'choices', 'multiple': True,
                                       'arg': '--herbs',
                                       'choices': ['irit', 'guam'],
                                       'default': ['irit']}},
                'args': ['--username', '{account}', '--teleports',
                         '{teleports}', '--coordinator', '{planner}'],
                'chores': {'bank_move': {'every': [4, 8]}},
                'checklist': ['bank tags']}))
        self.catalog, problems = plugins.discover([self.repo])
        self.assertEqual(problems, [])
        self.machine = root / 'botfarm.json'
        self.machine.write_text(json.dumps({'default': 'x', 'groups': ['x']}))
        for target, value in ((groups, 'groups_dir'), (groups, 'machine_file'),
                              (farm_mod, 'machine_file')):
            p = mock.patch.object(target, value, (lambda: root / 'groups')
                                  if value == 'groups_dir'
                                  else (lambda: self.machine))
            p.start()
            self.addCleanup(p.stop)
        self.store = PlannerStore()
        farms.import_farm(self.store, write_farm(root / 'herbs'),
                          engine=root)        # Herbs: cleaner vm1, mixer vm2
        for vm, tpl in (('vm1', 0), ('vm2', 0), ('vm5', 0), ('tpl1', 1)):
            self.store.save_vm(vm, state='poweroff', template=tpl)

    def body(self, **kw):
        b = {'name': 'Alchemy', 'members': [
            {'plugin': 'potion-mixer', 'vm': 'vm5', 'account': 'Newbie',
             'teleports': 'minigame_a minigame_b',
             'settings': {'herbs': ['guam']}},
            {'plugin': 'herb-cleaner', 'vm': 'wizard-eyes-vm10'}]}
        b.update(kw)
        return b

    def test_made_from_plugins(self):
        p = self.groups.create(self.store, self.body(), self.catalog, 18766)
        self.assertEqual(p['to_build'], ['wizard-eyes-vm10'])
        folder = Path(p['folder'])
        d = json.loads((folder / 'farm.json').read_text())
        mixer = d['roles']['alchemy-potion-mixer']
        self.assertEqual(mixer['vm'], 'vm5')
        self.assertEqual(mixer['script'], 'bots\\herblore\\potion-mixer.py')
        self.assertEqual(mixer['args'], [
            '--herbs', 'guam', '--username', '{account}', '--teleports',
            '{teleports}', '--coordinator', 'http://10.0.2.2:18766',
            '--partner', '{account:alchemy-herb-cleaner}'])
        cleaner = d['roles']['alchemy-herb-cleaner']
        self.assertNotIn('--teleports', cleaner['args'])   # none given
        self.assertEqual(d['repo'], str(self.repo.resolve()))
        self.assertEqual(d['accounts'], {'Newbie': {'teleports': [
            'minigame_a', 'minigame_b']}})
        self.assertEqual(d['template'], 'tpl1')
        local = json.loads((folder / 'farm.local.json').read_text())
        self.assertEqual(local['accounts'], {'alchemy-potion-mixer': 'Newbie'})
        self.assertEqual(local['bots']['vm5']['phase'], 'bot')
        self.assertEqual(local['bots']['wizard-eyes-vm10']['phase'], 'new')
        self.assertFalse(local['loop']['act'])
        # in the farm and the store
        self.assertIn(str(folder), json.loads(self.machine.read_text())['groups'])
        self.assertEqual({h['vm'] for h in self.store.homes()
                          if h['farm'] == 'Alchemy'},
                         {'vm5', 'wizard-eyes-vm10'})
        self.assertEqual(self.store.role('alchemy-potion-mixer')['account'],
                         'Newbie')
        # and out again
        self.groups.remove(self.store, 'Alchemy', lambda s, vm: False)
        self.assertNotIn('Alchemy', [f['name'] for f in self.store.farms()])
        self.assertNotIn(str(folder),
                         json.loads(self.machine.read_text())['groups'])
        self.assertFalse(folder.exists())
        with self.assertRaises(farms.FarmEditRefused):     # a repo's group
            self.groups.remove(self.store, 'Herbs', lambda s, vm: False)

    def test_a_repo_group_moved_over_as_it_is(self):
        herbs = Path(self.tmp.name) / 'herbs'
        # (Herbs' roles run the plugins' scripts: tie them)
        d = json.loads((herbs / 'farm.json').read_text())
        d['roles']['mixer'].update(script='bots\\herblore\\potion-mixer.py',
                                   args=['--herbs', 'guam', '--x', '1'])
        (herbs / 'farm.json').write_text(json.dumps(d))
        (herbs / 'icon.ico').write_text('ico')
        farms.import_farm(self.store, herbs, engine=Path(self.tmp.name))
        # (write_farm's folder isn't in a repo: make it one)
        (herbs / '.git').mkdir()
        self.machine.write_text(json.dumps({'default': str(herbs),
                                            'groups': [str(herbs), 'other']}))
        before = {r['name']: r for r in self.store.roles()}
        out = self.groups.adopt(self.store, 'Herbs', self.catalog)
        dst = Path(out['folder'])
        self.assertEqual(out['plugins'], {'mixer': 'potion-mixer'})
        self.assertEqual(out['untied'], ['cleaner'])        # clean.py
        moved = json.loads((dst / 'farm.json').read_text())
        self.assertEqual(moved['made_by'], 'planner page')
        self.assertEqual(moved['repo'], str(herbs))
        self.assertEqual(moved['plugins']['mixer']['settings'],
                         {'herbs': ['guam']})
        self.assertEqual(moved['roles']['mixer']['args'],
                         ['--herbs', 'guam', '--x', '1'])    # as it was
        self.assertEqual((dst / 'icon.ico').read_text(), 'ico')
        self.assertEqual(json.loads((dst / 'farm.local.json').read_text()),
                         json.loads((herbs / 'farm.local.json').read_text()))
        m = json.loads(self.machine.read_text())
        self.assertEqual((m['default'], m['groups']), (str(dst),
                                                        [str(dst), 'other']))
        row = next(f for f in self.store.farms() if f['name'] == 'Herbs')
        self.assertEqual(Path(row['folder']), dst.resolve())
        after = {r['name']: r for r in self.store.roles()}
        self.assertEqual({k: (v['account'], v['vm']) for k, v in after.items()},
                         {k: (v['account'], v['vm']) for k, v in before.items()})
        with self.assertRaises(farms.FarmEditRefused):
            self.groups.adopt(self.store, 'Herbs', self.catalog)   # done

    def test_groups_folder_in_the_plugins_repo(self):
        """farm.json under version control: no machine paths in it."""
        from unittest import mock
        with mock.patch.object(self.groups, 'groups_dir',
                               lambda: self.repo / 'groups'):
            p = self.groups.plan(self.store, self.body(), self.catalog, 18766)
            self.assertNotIn('repo', p['definition'])
            self.assertEqual(Path(p['folder']), self.repo / 'groups' / 'alchemy')
        other = Path(self.tmp.name) / 'other-repo'
        (other / '.git').mkdir(parents=True)
        with mock.patch.object(self.groups, 'groups_dir',
                               lambda: other / 'groups'):
            with self.assertRaises(farms.FarmEditRefused) as e:
                self.groups.plan(self.store, self.body(), self.catalog, 18766)
            self.assertIn('one repo', str(e.exception))

    def _no_group(self):
        from wizard_eyes.planner import nogroup
        root = Path(self.tmp.name)
        where = nogroup.ensure(18766, [root / 'herbs'], self.store,
                               where=root / 'no-group')
        d = json.loads((where / 'farm.json').read_text())
        self.assertEqual((d['name'], d['holding'], d['roles'], d['template']),
                         ('No group', True, {}, 'tpl1'))
        farms.import_farm(self.store, where, engine=root)
        farms.add_bot(self.store, 'vm7', 'No group', phase='hand',
                      account='Handy', notes='trying it out', vm_type='linux')
        farms._edit_local(where, lambda local: local.setdefault(
            'emails', {}).update({'vm7': 'handy@example.com'}))
        farms.import_farm(self.store, where, engine=root)
        return where

    def test_no_group_bot_moves_to_a_group(self):
        """A VM made and played by hand before its group is picked (user,
        2026-12-04)."""
        where = self._no_group()
        self.assertEqual(self.store.home('vm7')['farm'], 'No group')
        # (another group can't just add it: it's moved)
        with self.assertRaises(farms.FarmEditRefused) as e:
            farms.add_bot(self.store, 'vm7', 'Herbs')
        self.assertIn('Move to group', str(e.exception))
        b = farms.move_bot(self.store, 'vm7', 'Herbs')
        self.assertEqual((b['account'], b['phase'], b['notes'], b['vm_type']),
                         ('Handy', 'hand', 'trying it out', 'linux'))
        self.assertEqual(self.store.home('vm7')['farm'], 'Herbs')
        herbs = Path(self.tmp.name) / 'herbs'
        hl = json.loads((herbs / 'farm.local.json').read_text())
        self.assertEqual(hl['emails']['vm7'], 'handy@example.com')
        nl = json.loads((where / 'farm.local.json').read_text())
        self.assertNotIn('vm7', nl.get('bots') or {})
        self.assertNotIn('vm7', nl.get('accounts') or {})
        # a farm.json bot stays where it is; no group twice
        with self.assertRaises(farms.FarmEditRefused):
            farms.move_bot(self.store, 'vm2', 'No group')
        with self.assertRaises(farms.FarmEditRefused):
            farms.move_bot(self.store, 'vm7', 'Herbs')
        # and back
        farms.move_bot(self.store, 'vm7', 'No group')
        self.assertEqual(self.store.home('vm7')['farm'], 'No group')
        with self.assertRaises(farms.FarmEditRefused):     # it stays
            self.groups.remove(self.store, 'No group', lambda s, vm: False)

    def test_no_group_bot_picked_for_a_new_group(self):
        where = self._no_group()
        self.assertIn({'name': 'vm7', 'state': 'not built', 'no_group': True,
                       'account': 'Handy', 'vm_type': 'linux'},
                      self.groups.free_vms(self.store))
        body = self.body(members=[{'plugin': 'potion-mixer', 'vm': 'vm7'}])
        # (its account is its own; nobody else's)
        other = self.body(members=[{'plugin': 'potion-mixer', 'vm': 'vm5',
                                    'account': 'Handy'}])
        with self.assertRaises(farms.FarmEditRefused) as e:
            self.groups.plan(self.store, other, self.catalog, 18766)
        self.assertIn('lives in vm7', str(e.exception))
        p = self.groups.create(self.store, body, self.catalog, 18766)
        local = json.loads((Path(p['folder']) / 'farm.local.json').read_text())
        self.assertEqual(local['accounts'], {'alchemy-potion-mixer': 'Handy'})
        self.assertEqual(local['emails'],
                         {'alchemy-potion-mixer': 'handy@example.com'})
        bot = local['bots']['vm7']
        self.assertEqual((bot['phase'], bot['vm_type'], bot['notes']),
                         ('hand', 'linux', 'trying it out'))
        self.assertEqual(self.store.home('vm7')['farm'], 'Alchemy')
        nl = json.loads((where / 'farm.local.json').read_text())
        self.assertEqual((nl.get('bots'), nl.get('accounts'), nl.get('emails')),
                         ({}, {}, {}))

    def test_settings_read_back_from_args(self):
        m = self.catalog['potion-mixer']
        self.assertEqual(self.plugins.settings_from_args(
            m, ['--herbs', 'irit', 'guam', '--username', 'x']),
            {'herbs': ['irit', 'guam']})
        self.assertEqual(self.plugins.settings_from_args(
            m, ['--herbs', 'snapdragon']), {})         # not a choice: left

    def test_refused(self):
        bad = [
            ({'name': '9lives'}, 'group name'),
            ({'name': 'herbs'}, 'already'),
            ({'members': []}, 'at least one'),
            ({'members': [{'plugin': 'nope', 'vm': 'vm5'}]}, 'no plugin'),
            ({'members': [{'plugin': 'potion-mixer', 'vm': 'vm2'}]},
             'home to a bot of group Herbs'),
            ({'members': [{'plugin': 'potion-mixer', 'vm': 'tpl1'}]},
             'template'),
            ({'members': [{'plugin': 'potion-mixer', 'vm': 'vm5',
                           'account': 'Goblin'}]}, 'one group at a time'),
            ({'members': [{'plugin': 'potion-mixer', 'vm': 'vm5'},
                          {'plugin': 'herb-cleaner', 'vm': 'vm5'}]},
             'one bot per VM'),
            ({'members': [{'plugin': 'potion-mixer', 'vm': 'vm5',
                           'settings': {'herbs': ['snapdragon']}}]},
             'not among'),
            ({'members': [{'plugin': 'potion-mixer', 'vm': 'vm5',
                           'teleports': 'a b'}]}, 'give its name'),
            ({'rules': {'start': 'whenever'}}, 'start'),
        ]
        for change, said in bad:
            with self.assertRaises(farms.FarmEditRefused) as e:
                self.groups.plan(self.store, self.body(**change),
                                 self.catalog, 18766)
            self.assertIn(said, str(e.exception), change)
        self.assertEqual([v['name'] for v in self.groups.free_vms(self.store)],
                         ['vm5'])


class TestTimetable(unittest.TestCase):
    """The planner owns each bot's timetable: chores drawn once, in play
    hours, kept across the bot's restarts (user, 2026-12-03)."""

    def setUp(self):
        import datetime as dt
        from wizard_eyes.planner.timetable import Timetable
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.clock = Clock()
        self.clock.t = dt.datetime(2026, 12, 7, 9, 0).timestamp()  # Mon 09:00
        self.store = PlannerStore(clock=self.clock)
        self.folder = write_farm(self.root / 'herbs')
        farms.import_farm(self.store, self.folder, engine=self.root)
        self.tt = Timetable(self.store)

    def beat(self, done=None, every=(4, 8)):
        return {'chores': {'bank_move': {'every': list(every),
                                         'done': done}}}

    def test_drawn_once_and_kept_across_restarts(self):
        at = self.tt.answer('mixer', self.beat())['chores']['bank_move']
        self.assertTrue(4 * 3600 <= at - self.clock.t <= 8 * 3600)
        self.clock.t += 600
        # every later heartbeat (a restarted bot too: done is None)
        self.assertEqual(self.tt.answer('mixer', self.beat())['chores'],
                         {'bank_move': at})
        self.assertEqual(self.tt.chores_of('mixer'), {'bank_move': at})
        # done: the next is drawn from then, once
        self.clock.t = at + 60
        nxt = self.tt.answer('mixer', self.beat(done=at + 30))[
            'chores']['bank_move']
        self.assertTrue(at + 30 + 4 * 3600 <= nxt <= at + 30 + 8 * 3600)
        self.assertEqual(self.tt.answer('mixer', self.beat(done=at + 30))[
            'chores']['bank_move'], nxt)

    def test_counts_play_hours_only(self):
        from wizard_eyes.planner.timetable import advance
        blocks = [{'from': '08:00', 'to': '12:00', 'days': 'daily',
                   'jitter': 0},
                  {'from': '13:00', 'to': '17:00', 'days': 'daily',
                   'jitter': 0}]
        start = self.clock.t                            # 09:00
        # 3 h left in the morning, then 2 h after the 13:00 start = 15:00
        self.assertEqual(advance(blocks, 'vm2', start, 5) - start, 6 * 3600)
        # 7 h left today (3 + 4): the 8th is 08:00-09:00 the next morning
        self.assertEqual(advance(blocks, 'vm2', start, 8) - start, 24 * 3600)
        self.assertEqual(advance(None, 'vm2', start, 5) - start, 5 * 3600)
        farms.set_schedule(self.store, 'vm2', blocks)
        a = self.tt.answer('mixer', self.beat(every=(5, 5)))
        self.assertEqual(a['chores']['bank_move'] - start, 6 * 3600)
        self.assertEqual(a['play_until'] - start, 3 * 3600)     # 12:00

    def test_farm_json_sets_how_often(self):
        d = json.loads((self.folder / 'farm.json').read_text())
        d['roles']['mixer']['chores'] = {'bank_move': {'every': [1, 1]}}
        (self.folder / 'farm.json').write_text(json.dumps(d))
        at = self.tt.answer('mixer', self.beat())['chores']['bank_move']
        self.assertEqual(at - self.clock.t, 3600)

    def test_bad_chores_ignored(self):
        for beat in ({}, {'chores': 'x'}, {'chores': {'a': 5}},
                     {'chores': {'a': {'every': [8, 4]}}},
                     {'chores': {'a': {'every': 'x'}}}):
            self.assertEqual(self.tt.answer('mixer', beat)['chores'], {},
                             beat)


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

    def test_heartbeat_answers_with_the_timetable(self):
        from wizard_eyes.chores import Chores
        from wizard_eyes.planner_client import Reporter
        r = Reporter(self.served.url, 'mixer', lambda: {
            'chores': chores.declared()})
        chores = Chores(lambda: r, 'mixer')
        chores.add('bank_move', (4, 8))
        self.assertTrue(r.send_heartbeat())
        at = chores.due_at('bank_move')
        self.assertTrue(4 * 3600 <= at - time.time() <= 8 * 3600 + 5)
        r2 = Reporter(self.served.url, 'mixer', lambda: {
            'chores': chores.declared()})               # restarted
        r2.send_heartbeat()
        self.assertEqual(r2.timetable['chores']['bank_move'], at)
        roles = {x['name']: x for x in self.get('/api/overview')['roles']}
        self.assertEqual(roles['mixer']['chores'], {'bank_move': at})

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
            self.assertIn(b'VMs and bots', r.read())

    def test_bots_and_groups(self):
        o = self.get('/api/overview')
        self.assertEqual({b['vm'] for b in o['bots']}, {'vm1', 'vm2'})
        self.assertIn('hand', o['phases'])
        self.assertEqual(self.send('POST', '/api/groups', {
            'name': 'alts', 'rests': 'staggered'})['rests'], 'staggered')
        b = self.send('POST', '/api/bots', {'vm': 'vm9', 'group': 'alts'})
        self.assertEqual(b['phase'], 'new')
        b = self.send('PATCH', '/api/bots/vm9', {
            'phase': 'hand', 'hand_until': '2026-12-20', 'account': 'Fresh'})
        self.assertEqual((b['phase'], b['account']), ('hand', 'Fresh'))
        bots = {b['vm']: b for b in self.get('/api/bots')}
        self.assertEqual(bots['vm9']['hand_until'], '2026-12-20')
        self.assertEqual(bots['vm1']['runs'][0]['role'], 'cleaner')
        with self.assertRaises(urlrequest.HTTPError) as e:
            self.send('PATCH', '/api/bots/vm9', {'phase': 'asleep'})
        self.assertEqual(e.exception.code, 409)
        e.exception.close()
        with self.assertRaises(urlrequest.HTTPError) as e:
            self.send('DELETE', '/api/bots/vm1')
        self.assertEqual(e.exception.code, 409)
        e.exception.close()
        # building: Windows or Linux VMs on this PC, through the setup page
        # (off in this planner)
        for vm, fields in (('vm7', {'vm_type': 'linux'}),
                           ('vm6', {'host': 'faraway'}), ('vm9', {})):
            if vm != 'vm9':
                self.send('POST', '/api/bots', {'vm': vm, **fields})
            with self.assertRaises(urlrequest.HTTPError) as e:
                self.send('POST', f'/api/bots/{vm}/build', {})
            self.assertEqual(e.exception.code, 409)
            why = json.loads(e.exception.read())['error']
            e.exception.close()
            self.assertIn({'vm7': 'setup page is off',
                           'vm6': 'other machines',
                           'vm9': 'setup page is off'}[vm], why)
        self.send('DELETE', '/api/bots/vm7')
        self.send('DELETE', '/api/bots/vm6')
        self.send('PATCH', '/api/groups/alts', {'start': 'together'})
        self.send('DELETE', '/api/groups/alts')
        self.send('DELETE', '/api/bots/vm9')
        self.assertEqual({b['vm'] for b in self.get('/api/bots')},
                         {'vm1', 'vm2'})
        self.assertEqual(self.get('/api/groups'), [])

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
