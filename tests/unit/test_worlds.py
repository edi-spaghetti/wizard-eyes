import io
import random
import struct
from unittest import TestCase

from wizard_eyes import worlds
from wizard_eyes.worlds import MEMBERS, World


def slr(rows):
    """An slr.ws body: (id, flags, address, activity, location, players)."""
    body = struct.pack('>H', len(rows))
    for wid, flags, address, activity, location, players in rows:
        body += struct.pack('>Hi', wid, flags)
        body += address.encode('cp1252') + b'\0'
        body += activity.encode('cp1252') + b'\0'
        body += struct.pack('>Bh', location, players)
    return struct.pack('>I', len(body)) + body


ROWS = [
    (301, 0, 'oldschool1.runescape.com', 'Trade - Free', 0, 900),
    (308, 0, 'oldschool8.runescape.com', '-', 1, 700),
    (316, 0, 'oldschool16.runescape.com', 'Wilderness PK - Free', 1, 50),
    (326, 1 << 14, 'oldschool26.runescape.com', 'LMS Casual', 1, 40),
    (414, 1 << 7, 'oldschool114.runescape.com', '750 skill total', 7, 30),
    (456, 0, 'oldschool156.runescape.com', '-', 7, 110),
    (451, 0, 'oldschool151.runescape.com', '-', 7, 80),
    (537, 0, 'oldschool237.runescape.com', '-', 3, 20),       # Australia
    (999, 0, 'oldschool999.runescape.com', '-', 1, -1),       # offline
    (302, MEMBERS, 'oldschool2.runescape.com', 'Trade - Members', 1, 1400),
    (390, MEMBERS, 'oldschool90.runescape.com', '-', 0, 120),
    (335, 0, 'oldschool35.runescape.com', '', 0, 300),
]


class TestWorlds(TestCase):

    def setUp(self):
        worlds._cache.update(at=0.0, worlds=None)

    def test_parse(self):
        ws = worlds.parse(slr(ROWS))
        self.assertEqual(len(ws), len(ROWS))
        self.assertEqual(ws[0], World(301, 0, 'oldschool1.runescape.com',
                                      'Trade - Free', 0, 900))
        self.assertTrue(ws[9].members)
        self.assertFalse(ws[8].online)

    def test_quiet_free_worlds(self):
        ws = worlds.parse(slr(ROWS))
        self.assertEqual([w.id for w in worlds.quiet_worlds(ws)],
                         [451, 456, 335])
        self.assertEqual([w.id for w in worlds.quiet_worlds(ws, avoid=[451])],
                         [456, 335])
        self.assertEqual([w.id for w in worlds.quiet_worlds(ws, members=True)],
                         [390])

    def test_quiet_world_picks_among_the_quietest(self):
        ws = worlds.parse(slr(ROWS))
        seen = {worlds.quiet_world(worlds=ws, rng=random.Random(s)).id
                for s in range(30)}
        self.assertEqual(seen, {451, 456, 335})

    def test_fetch_caches_and_unreadable_is_none(self):
        calls = []

        def opener(request, timeout):
            calls.append(request.full_url)
            return io.BytesIO(slr(ROWS))
        self.assertEqual(len(worlds.fetch(opener)), len(ROWS))
        worlds.fetch(opener)
        self.assertEqual(len(calls), 1)

        worlds._cache.update(at=0.0, worlds=None)

        def broken(request, timeout):
            raise OSError('no network')
        orig = worlds.fetch
        worlds.fetch = lambda: orig(broken)
        try:
            self.assertIsNone(worlds.quiet_world())
        finally:
            worlds.fetch = orig
