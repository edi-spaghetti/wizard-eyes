"""The bot-to-planner protocol (wizard_eyes.planner_client), the
coordination service's side of it, and the Application's use of it."""
import time
import unittest
from unittest import mock

from wizard_eyes import planner_client as pc
from wizard_eyes.application import Application
from wizard_eyes.coordination import (STATES, CoordinationError, Coordinator,
                                      CoordinatorRefused,
                                      CoordinatorUnavailable, Store, serve)


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


class TestStore(unittest.TestCase):

    def setUp(self):
        self.clock = Clock()
        self.store = Store(clock=self.clock)

    def test_state(self):
        with self.assertRaises(CoordinationError):
            self.store.set_state('mixer', {'state': 'dancing'})
        self.store.set_state('mixer', {'state': 'working', 'reason': 'x',
                                       'numbers': {'herbs': 3}})
        self.clock.t = 1100
        e = self.store.set_state('mixer', {'state': 'working'})
        self.assertEqual(e['state']['since'], 1000)      # same state
        self.assertEqual(e['state']['updated'], 1100)
        self.assertEqual(e['alive'], 1100)
        self.clock.t = 1200
        e = self.store.set_state('mixer', {'state': 'resting'})
        self.assertEqual((e['state']['state'], e['state']['since']),
                         ('resting', 1200))
        # the heartbeat and the bot's own report are left alone
        self.store.beat('mixer', {'frames': 1})
        self.store.set_status('mixer', {'stock': 1})
        b = self.store.bots()['mixer']
        self.assertEqual((b['heartbeat'], b['status'], b['state']['state']),
                         ({'frames': 1}, {'stock': 1}, 'resting'))

    def test_steps_count(self):
        with self.assertRaises(CoordinationError):
            self.store.set_step('mixer', {'name': ''})
        self.store.set_step('mixer', {'name': 'bank', 'done': 1, 'total': 28})
        e = self.store.set_step('mixer', {'name': 'bank', 'done': 5,
                                          'total': 28, 'steps': 4})
        self.assertEqual((e['step']['done'], e['step']['count']), (5, 5))

    def test_commands(self):
        c = self.store.command('mixer', 'pause', by='page')
        self.store.command('mixer', 'rest_now', {'minutes': 5},
                           expires_in=10)
        self.assertEqual(self.store.take_commands('other'), [])
        got = self.store.take_commands('mixer')
        self.assertEqual([g['name'] for g in got], ['pause', 'rest_now'])
        self.assertEqual(self.store.take_commands('mixer'), [])   # once
        done = self.store.command_done('mixer', c['id'], True, 'ok')
        self.assertEqual((done['state'], done['result']), ('done', 'ok'))
        with self.assertRaises(CoordinationError):    # answered already
            self.store.command_done('mixer', c['id'])
        with self.assertRaises(CoordinationError):
            self.store.command_done('mixer', 'nope')
        # not picked up in time: dropped
        late = self.store.command('mixer', 'stop', expires_in=10)
        self.clock.t += 11
        self.assertEqual(self.store.take_commands('mixer'), [])
        states = {x['id']: x['state']
                  for x in self.store.commands('mixer')['mixer']}
        self.assertEqual(states[late['id']], 'expired')

    def test_old_state_file_has_no_commands(self):
        import json
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 's.json'
            p.write_text(json.dumps({'bots': {}, 'shared': {},
                                     'meetings': {}}))
            store = Store(str(p))
            store.command('mixer', 'stop')
            self.assertIn('mixer', Store(str(p)).commands())


class Server(unittest.TestCase):

    def setUp(self):
        self.store = Store()
        server = serve(self.store, port=0)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.url = f'http://127.0.0.1:{server.server_address[1]}'


class TestReportOnce(Server):
    """Why a bot went down before its reporter started (its first login
    failed): told to the planner once."""

    def test_report_once(self):
        from wizard_eyes import heartbeat, login
        env = {heartbeat.ENV_URL: self.url, heartbeat.ENV_ROLE: 'mixer'}
        e = login.NetworkTrouble('still connecting after 75s')
        self.assertTrue(e.network)
        self.assertFalse(login.ClientStuck('x').network)
        self.assertTrue(pc.report_once('failed', f'network: {e}', env))
        st = self.store.bots()['mixer']['state']
        self.assertEqual((st['state'], st['reason']),
                         ('failed', 'network: still connecting after 75s'))
        self.assertFalse(pc.report_once('failed', 'x', {}))      # no farm
        self.assertFalse(pc.report_once('nonsense', 'x', env))


class TestHttp(Server):

    def test_round_trip(self):
        bot = Coordinator(self.url, 'mixer')
        page = Coordinator(self.url, 'page')
        bot.set_state('working', 'cleaning', {'herbs': 28})
        bot.set_step('clean', 3, 28)
        cmd = page.command('mixer', 'pause')
        answer = bot.heartbeat({'frames': 2})
        self.assertEqual([c['id'] for c in answer['commands']], [cmd['id']])
        self.assertEqual(bot.heartbeat({})['commands'], [])
        bot.command_done(cmd['id'], False, 'no')
        self.assertEqual(bot.commands()['mixer'][0]['state'], 'failed')
        b = page.bots()['mixer']
        self.assertEqual((b['state']['numbers'], b['step']['done']),
                         ({'herbs': 28}, 3))
        with self.assertRaises(CoordinatorRefused):
            bot.set_state('dancing')
        with self.assertRaises(CoordinatorRefused):
            bot.command_done('nope')

    def test_reporter_over_http(self):
        r = pc.Reporter(self.url, 'mixer', lambda: {}, step_gap=0)
        r.report('working')
        r.send_changes(0)
        page = Coordinator(self.url, 'page')
        page.command('mixer', 'pause')
        r.step('clean', 1, 28)
        r.send_changes(time.time())       # (no heartbeat needed)
        cmd = r.next_command()
        self.assertEqual(cmd.name, 'pause')
        page.command('mixer', 'resume')
        r.flush()
        # stopping with a command never done answers it
        r.stop()
        got = {c['name']: (c['state'], c['result'])
               for c in Coordinator(self.url, 'mixer').commands()['mixer']}
        self.assertEqual(got['pause'][0], 'sent')       # bot's to answer
        self.assertEqual(got['resume'], ('failed', 'the bot stopped first'))

    def test_unreachable_is_not_refused(self):
        gone = Coordinator('http://127.0.0.1:9', 'mixer', timeout=0.3)
        with self.assertRaises(CoordinatorUnavailable) as e:
            gone.set_state('working')
        self.assertNotIsInstance(e.exception, CoordinatorRefused)


class FlakyClient:
    """A coordinator that can be switched off."""

    def __init__(self, store: Store, bot: str):
        self.store, self.bot = store, bot
        self.up = True
        self.calls = []

    def _check(self, what):
        self.calls.append(what)
        if not self.up:
            raise CoordinatorUnavailable('down')

    def heartbeat(self, beat):
        self._check('heartbeat')
        e = self.store.beat(self.bot, beat)
        e['commands'] = self.store.take_commands(self.bot)
        return e

    def set_state(self, state, reason='', numbers=None):
        self._check('state')
        return self.store.set_state(self.bot, {
            'state': state, 'reason': reason, 'numbers': numbers})

    def set_step(self, name, done=None, total=None, steps=1):
        self._check('step')
        return self.store.set_step(self.bot, {
            'name': name, 'done': done, 'total': total, 'steps': steps})

    def command_done(self, command_id, ok=True, result=None):
        self._check('answer')
        try:
            return self.store.command_done(self.bot, command_id, ok, result)
        except CoordinationError as e:
            raise CoordinatorRefused(str(e))


class TestReporter(unittest.TestCase):

    def setUp(self):
        self.store = Store()
        self.client = FlakyClient(self.store, 'tester')
        self.r = pc.Reporter('', 'tester', lambda: {'frames': 1},
                             client=self.client, step_gap=0)

    def bot(self):
        return self.store.bots()['tester']

    def test_status_and_steps(self):
        self.assertFalse(self.r.report('dancing'))
        self.assertTrue(self.r.report('working', 'x' * 500, {'herbs': 1}))
        for i in range(5):
            self.r.step('clean', i + 1, 28)
        self.assertTrue(self.r.flush())
        b = self.bot()
        self.assertEqual(b['state']['state'], 'working')
        self.assertEqual(len(b['state']['reason']), pc.REASON_LENGTH)
        self.assertEqual((b['step']['done'], b['step']['count']), (5, 5))
        self.assertEqual(b['heartbeat']['vm'], self.r.vm)
        # nothing changed: only a heartbeat
        self.client.calls.clear()
        self.r.report('working', 'x' * 500, {'herbs': 1})
        self.r.flush()
        self.assertEqual(self.client.calls, ['heartbeat'])

    def test_planner_down_keeps_the_latest(self):
        self.client.up = False
        self.r.report('working')
        self.r.step('a')
        self.assertFalse(self.r.flush())
        self.assertTrue(self.r.failing)
        self.r.report('waiting', 'on the mixer')
        self.r.step('b')
        self.client.up = True
        self.assertTrue(self.r.flush())
        b = self.bot()
        self.assertEqual(b['state']['state'], 'waiting')
        self.assertEqual((b['step']['name'], b['step']['count']), ('b', 2))
        self.assertFalse(self.r.failing)

    def test_commands(self):
        self.store.command('tester', 'pause')
        self.r.flush()
        cmd = self.r.next_command()
        self.assertEqual(cmd.name, 'pause')
        self.assertIsNone(self.r.next_command())
        cmd.done('paused')
        cmd.failed('twice')         # only the first answer counts
        self.client.up = False
        self.assertFalse(self.r.flush())     # answer kept for later
        self.client.up = True
        self.r.flush()
        c = self.store.commands('tester')['tester'][0]
        self.assertEqual((c['state'], c['result']), ('done', 'paused'))
        # a refused answer isn't sent again
        pc.Command({'id': 'nope', 'name': 'x'}, self.r).done()
        self.r.flush()
        self.client.calls.clear()
        self.r.flush()
        self.assertNotIn('answer', self.client.calls)

    def test_thread(self):
        r = pc.Reporter('', 'tester', lambda: {}, client=self.client,
                        interval=60, step_gap=0).start()
        r.report('working')
        deadline = time.time() + 2
        while 'state' not in self.store.bots().get('tester', {}) \
                and time.time() < deadline:
            time.sleep(0.01)
        self.assertEqual(self.bot()['state']['state'], 'working')
        r.report('stopping')
        r.stop()
        self.assertFalse(r.thread.is_alive())
        self.assertEqual(self.bot()['state']['state'], 'stopping')

    def test_start_for(self):
        self.assertIsNone(pc.start_for(object(), {}))


class TestApplication(unittest.TestCase):

    def setUp(self):
        cls = type('App', (Application,), {})
        cls.__abstractmethods__ = frozenset()
        self.app = app = object.__new__(cls)
        app.client = mock.MagicMock()
        app.client.continue_ = True
        app.continue_ = True
        app.sleeping = False
        self.store = Store()
        self.client = FlakyClient(self.store, 'tester')
        app.farm_heartbeat = self.r = pc.Reporter(
            '', 'tester', lambda: {}, client=self.client, step_gap=0)

    def state(self):
        self.r.flush()
        return self.store.bots()['tester']['state']['state']

    def test_no_farm(self):
        self.app.farm_heartbeat = None
        self.assertFalse(self.app.report_state('working'))
        self.app.step('x')
        self.app.handle_commands()
        self.app.stop()

    def test_states(self):
        app = self.app
        app.report_state('starting')
        self.assertEqual(self.state(), 'starting')
        app._working_again()
        self.assertEqual(self.state(), 'working')
        app.report_state('waiting', 'on the mixer', herbs=3)
        app._working_again()        # a bot's own state stays
        self.assertEqual(self.state(), 'waiting')
        self.assertEqual(self.store.bots()['tester']['state']['numbers'],
                         {'herbs': 3})
        app.sleeping = True
        app.handle_commands()
        self.assertEqual(self.state(), 'paused')
        app.sleeping = False
        app.handle_commands()
        self.assertEqual(self.state(), 'working')
        app.stop()
        self.assertEqual(self.store.bots()['tester']['state']['state'],
                         'stopping')
        self.assertFalse(app.continue_)

    def test_working_reason(self):
        app = self.app
        app.working_reason = 'mode b: buys clean herbs'
        app.report_state('working')
        self.r.flush()
        st = self.store.bots()['tester']['state']
        self.assertEqual((st['state'], st['reason']),
                         ('working', 'mode b: buys clean herbs'))
        app.report_state('working', 'its own')
        self.r.flush()
        self.assertEqual(self.store.bots()['tester']['state']['reason'],
                         'its own')
        app.report_state('waiting', '')
        self.r.flush()
        self.assertEqual(self.store.bots()['tester']['state']['reason'], '')

    def test_banned_stays_banned(self):
        self.app.report_state('banned', 'banned')
        self.app.stop()
        self.assertEqual(self.store.bots()['tester']['state']['state'],
                         'banned')

    def command(self, name, args=None):
        c = self.store.command('tester', name, args)
        self.r.flush()
        self.app.handle_commands()
        self.r.flush()
        return [x for x in self.store.commands('tester')['tester']
                if x['id'] == c['id']][0]

    def test_engine_commands(self):
        self.assertEqual(self.command('pause')['state'], 'done')
        self.assertTrue(self.app.sleeping)
        self.assertEqual(self.state(), 'paused')
        self.command('resume')
        self.assertFalse(self.app.sleeping)
        with mock.patch.object(self.app, 'rest') as rest:
            self.command('rest_now', {'minutes': 2})
        period = rest.call_args[0][0]
        self.assertEqual(period.kind, 'rest_now')
        self.assertAlmostEqual(period.end - period.start, 120)
        self.assertEqual(self.command('stop')['state'], 'done')
        self.assertFalse(self.app.continue_)

    def test_farm_commands(self):
        c = self.command('sell_herbs')
        self.assertEqual(c['state'], 'failed')
        self.assertIn('no command', c['result'])
        self.app.on_command = lambda name, args: {'sold': args['n']}
        c = self.command('sell_herbs', {'n': 3})
        self.assertEqual((c['state'], c['result']), ('done', {'sold': 3}))

        def broken(name, args):
            raise RuntimeError('no bank')
        self.app.on_command = broken
        c = self.command('sell_herbs')
        self.assertEqual(c['state'], 'failed')
        self.assertIn('no bank', c['result'])

    def test_steps(self):
        self.app.step('bank: withdraw herbs', 3, 28)
        self.r.flush()
        s = self.store.bots()['tester']['step']
        self.assertEqual((s['name'], s['done'], s['total']),
                         ('bank: withdraw herbs', 3, 28))


if __name__ == '__main__':
    unittest.main()
