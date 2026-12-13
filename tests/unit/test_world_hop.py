"""World hops: the cached set-up, picking a world, both methods."""
import random
import time
import unittest
from types import SimpleNamespace as NS
from unittest import mock

from wizard_eyes import world_hop as wh
from wizard_eyes.worlds import MEMBERS, World


def world(i, members=True, location=1, players=100, activity='-', flags=0):
    return World(i, flags | (MEMBERS if members else 0), 'x', activity,
                 location, players)


WORLDS = [
    world(302, activity='Trade - Members'),          # activity world
    world(303, players=900), world(304, players=50), world(305, players=10),
    world(306, location=0),                           # USA
    world(310, location=7, players=20),               # Germany
    world(308, members=False),                        # free
    world(325, flags=1 << 2),                         # special flag
]


class TestSetup(unittest.TestCase):

    def setUp(self):
        self.cache = {}
        p1 = mock.patch.object(wh.startup_checks, 'load_cache',
                               side_effect=lambda: self.cache)
        p2 = mock.patch.object(wh.startup_checks, 'save_cache',
                               side_effect=lambda c: self.cache.update(c))
        p1.start(), p2.start()
        self.addCleanup(mock.patch.stopall)

    def test_allowed_worlds(self):
        self.assertEqual(wh.allowed_worlds(True, WORLDS),
                         [303, 304, 305, 310])

    def test_method_drawn_once_and_kept(self):
        fetch = mock.Mock(return_value=WORLDS)
        first = wh.account_setup('Bob', True, fetch=fetch, now=1000.0,
                                 rng=random.Random(1))
        self.assertIn(first['method'], wh.METHODS)
        for seed in range(10):
            again = wh.account_setup('bob', True, fetch=fetch, now=2000.0,
                                     rng=random.Random(seed))
            self.assertEqual(again['method'], first['method'])
        fetch.assert_called_once()                    # list cached too
        forced = wh.account_setup('bob', True, method=wh.SWITCHER,
                                  fetch=fetch, now=2000.0)
        self.assertEqual(forced['method'], wh.SWITCHER)

    def test_list_refreshed_after_a_day_or_a_change(self):
        fetch = mock.Mock(return_value=WORLDS)
        wh.account_setup('bob', True, fetch=fetch, now=1000.0)
        wh.account_setup('bob', True, fetch=fetch, now=1000.0 + 2 * 86400)
        self.assertEqual(fetch.call_count, 2)
        wh.account_setup('bob', False, fetch=fetch, now=1000.0 + 2 * 86400)
        self.assertEqual(fetch.call_count, 3)

    def test_no_list(self):
        fetch = mock.Mock(side_effect=OSError('offline'))
        entry = wh.account_setup('bob', True, fetch=fetch, now=1000.0)
        self.assertEqual(entry['worlds'], [])


class TestPick(unittest.TestCase):

    def test_quiet_allowed_never_the_current(self):
        fetch = mock.Mock(return_value=WORLDS)
        allowed = wh.allowed_worlds(True, WORLDS)
        picks = {wh.pick_world(allowed, True, avoid=[305], fetch=fetch,
                               rng=random.Random(s)) for s in range(40)}
        self.assertTrue(picks <= {303, 304, 310})
        self.assertNotIn(305, picks)

    def test_without_the_list_any_allowed(self):
        fetch = mock.Mock(side_effect=OSError('offline'))
        self.assertIn(wh.pick_world([304, 305], True, fetch=fetch),
                      [304, 305])
        self.assertIsNone(wh.pick_world([305], True, avoid=[305],
                                        fetch=fetch))


def hops(method, can_hop=True):
    icon = NS(state='', clicked=False)
    ui = NS(logout=icon, switch=icon, icons={}, located=True)
    app = NS(
        args=NS(world_hops=True, first_hop=None, username='bob',
                hop_method=None),
        msg=[], opened=0, login_state=mock.Mock(return_value='in_game'),
        client=NS(time=100.0, bank=NS(tabINF=NS(state='')),
                  tabs=NS(logout=NS(state='logout', interface=ui)),
                  screen=mock.MagicMock(),
                  logger=mock.MagicMock()))
    app._click_tab = lambda tab: setattr(app, 'opened', app.opened + 1)
    h = wh.WorldHops(app, can_hop=lambda: can_hop)
    h.method = method
    h.allowed = [304, 305]
    h.next_at = time.time() - 1
    return h, app


class TestSwitcher(unittest.TestCase):

    def test_opens_the_tab_only_when_seen_closed(self):
        h, app = hops(wh.SWITCHER)
        self.assertTrue(h.step())
        self.assertEqual(app.opened, 1)
        app.client.tabs.logout.state = ''
        self.assertTrue(h.step())
        self.assertEqual(app.opened, 1)

    def test_gives_up_and_tries_again_soon(self):
        h, app = hops(wh.SWITCHER)
        h.step()
        h.since -= wh.HOP_SECONDS + 1
        self.assertFalse(h.step())
        self.assertFalse(h.hopping)
        self.assertLess(h.next_at - time.time(), 1300)

    def test_not_due_busy_or_off(self):
        h, _ = hops(wh.SWITCHER)
        h.next_at = time.time() + 100
        self.assertFalse(h.step())
        self.assertFalse(hops(wh.SWITCHER, can_hop=False)[0].step())
        h, _ = hops(wh.SWITCHER)
        h.on = False
        self.assertFalse(h.step())


class TestCommand(unittest.TestCase):

    def frames(self, h, n, servers=None):
        """``n`` frames (or until the hop ends), no waits between keys or
        looks; ``servers``: what the connection reads, in turn."""
        typed = []
        servers = iter(servers or [])
        with mock.patch.object(wh, 'pick_world', return_value=305), \
                mock.patch.object(wh.keyboard, 'write', typed.append), \
                mock.patch.object(wh.worlds, 'fetch', return_value=[]), \
                mock.patch.object(wh.worlds, 'world_ip',
                                  side_effect=lambda w, _: self.to_ip), \
                mock.patch.object(wh.WorldHops, 'server',
                                  lambda _: next(servers, self.last)), \
                mock.patch.object(wh.time, 'sleep') as sleep:
            for _ in range(n):
                h.key_at = h.looked_at = 0.0
                busy = h.step()
                if not busy or not h.hopping:
                    break
        sleep.assert_not_called()
        return ''.join(typed)

    def setUp(self):
        self.to_ip, self.last = None, None

    def test_types_the_command_and_sees_the_hop(self):
        h, app = hops(wh.COMMAND)
        app.login_state.side_effect = ['loading', 'in_game']
        typed = self.frames(h, 30)
        self.assertEqual(typed, '::hop 305')
        self.assertEqual(h.current, 305)
        self.assertFalse(h.hopping)
        self.assertGreater(h.next_at - time.time(), 3000)
        keys = [c.args[0] for c in app.client.screen.press_key.call_args_list]
        self.assertEqual(keys, ['enter', 'enter'])

    def test_one_key_a_frame_on_a_timer(self):
        h, app = hops(wh.COMMAND)
        with mock.patch.object(wh, 'pick_world', return_value=305), \
                mock.patch.object(wh.worlds, 'fetch', return_value=[]), \
                mock.patch.object(wh.keyboard, 'write') as write:
            h.step()                        # enter: chat open
            h.step()                        # too soon for the next key
            write.assert_not_called()
            h.key_at = 0.0
            h.step()
            h.step()
            write.assert_called_once_with(':')

    def test_unseen_hop_counts_as_done(self):
        # (connection unreadable, and a ::hop needn't leave the game screen:
        # no quick retry)
        h, app = hops(wh.COMMAND)
        self.frames(h, 12)
        self.assertTrue(h.hopping)
        h.sent_at -= wh.LEAVE_SECONDS + 1
        self.frames(h, 1)
        self.assertEqual(h.current, 305)
        self.assertFalse(h.hopping)
        self.assertGreater(h.next_at - time.time(), 3000)

    def test_confirmed_by_the_connection(self):
        h, app = hops(wh.COMMAND)
        self.to_ip, self.last = '2.2.2.2', '2.2.2.2'
        # before the hop on the old server, then (tabs on screen) the new
        self.frames(h, 30, servers=['1.1.1.1', '1.1.1.1', None])
        self.assertEqual(h.current, 305)
        self.assertFalse(h.hopping)
        app.client.logger.info.assert_any_call(
            'World hop complete: world 305 (connected to its server)')

    def test_still_on_the_old_server_tries_again_soon(self):
        h, app = hops(wh.COMMAND)
        self.to_ip, self.last = '2.2.2.2', '1.1.1.1'
        self.frames(h, 12)
        self.assertTrue(h.hopping)          # not yet: give it LEAVE_SECONDS
        h.sent_at -= wh.LEAVE_SECONDS + 1
        self.frames(h, 1)
        self.assertFalse(h.hopping)
        self.assertIsNone(h.current)
        self.assertLess(h.next_at - time.time(), 1300)

    def test_between_servers_keeps_waiting(self):
        h, app = hops(wh.COMMAND)
        self.to_ip = '2.2.2.2'
        self.frames(h, 30, servers=['1.1.1.1'])     # then no connection
        h.sent_at -= wh.LEAVE_SECONDS + 1
        self.frames(h, 3)
        self.assertTrue(h.hopping)


class TestServer(unittest.TestCase):

    def test_game_server_reads_the_game_port(self):
        from wizard_eyes import worlds
        conn = lambda ip, port, st='ESTABLISHED': NS(
            raddr=NS(ip=ip, port=port), status=st)
        proc = mock.Mock()
        proc.children.return_value = []
        proc.net_connections.return_value = [
            conn('104.26.8.233', 443), conn('::ffff:9.9.9.9', 43594, 'SYN_SENT'),
            conn('::ffff:81.31.201.168', 43594)]
        with mock.patch('psutil.Process', return_value=proc):
            self.assertEqual(worlds.game_server(1), '81.31.201.168')
            proc.net_connections.return_value = [conn('1.2.3.4', 443)]
            self.assertIsNone(worlds.game_server(1))

    def test_world_ip_from_the_list(self):
        from wizard_eyes import worlds
        ws = [World(504, MEMBERS, 'oldschool204.example', '-', 1, 10)]
        with mock.patch.object(worlds.socket, 'gethostbyname',
                               return_value='5.5.5.5') as look:
            self.assertEqual(worlds.world_ip(504, ws), '5.5.5.5')
            self.assertEqual(worlds.world_ip(504, ws), '5.5.5.5')
            self.assertIsNone(worlds.world_ip(999, ws))
        look.assert_called_once_with('oldschool204.example')


if __name__ == '__main__':
    unittest.main()
