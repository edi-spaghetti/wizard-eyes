import io
import json
import unittest

from wizard_eyes.route_log import (
    Leg, Sample, TileFilter, add_shortest, cheb, load, split)


def lines(*records):
    return [json.dumps(r) for r in records]


class TestTileFilter(unittest.TestCase):

    def test_first_reading_needs_a_second_one(self):
        f = TileFilter()
        self.assertIsNone(f.feed(0.0, (3222, 3218, 0)))
        self.assertEqual(f.feed(0.3, (3222, 3218, 0)), (3222, 3218, 0))
        self.assertIsNone(f.feed(0.6, (3222, 3218, 0)))   # no change

    def test_running_two_tiles_a_tick(self):
        f = TileFilter()
        f.feed(0.0, (3200, 3200, 0))
        f.feed(0.1, (3200, 3200, 0))
        self.assertEqual(f.feed(0.7, (3202, 3200, 0)), (3202, 3200, 0))
        self.assertEqual(f.feed(1.9, (3206, 3201, 0)), (3206, 3201, 0))

    def test_one_misread_frame_is_ignored(self):
        f = TileFilter()
        f._accept(0.0, (3200, 3200, 0))
        self.assertIsNone(f.feed(0.3, (3290, 3200, 0)))   # misread
        self.assertEqual(f.feed(0.6, (3201, 3200, 0)), (3201, 3200, 0))

    def test_a_teleport_is_taken_when_two_readings_agree(self):
        f = TileFilter()
        f._accept(0.0, (3100, 3400, 0))
        self.assertIsNone(f.feed(5.0, (3222, 3218, 0)))
        self.assertEqual(f.feed(5.3, (3222, 3218, 0)), (3222, 3218, 0))

    def test_plane_change_needs_confirming(self):
        f = TileFilter()
        f._accept(0.0, (3205, 3209, 0))
        self.assertIsNone(f.feed(1.0, (3205, 3209, 1)))
        self.assertEqual(f.feed(1.3, (3205, 3209, 1)), (3205, 3209, 1))

    def test_rubbish_is_ignored(self):
        f = TileFilter()
        self.assertIsNone(f.feed(0.0, None))
        self.assertIsNone(f.feed(0.0, (-1, -1, -1)))
        self.assertIsNone(f.feed(0.0, (12, 34, 0)))


class TestSplit(unittest.TestCase):

    def recording(self):
        t = 1000.0
        recs = [{'t': t, 'event': 'start', 'label': 'test'}]
        # walk east 10 tiles, 2 a tick
        for i in range(6):
            recs.append({'t': t + i * 0.6, 'tile': [3200 + 2 * i, 3200, 0]})
        # stand 30 s, then 3 more steps
        t2 = t + 5 * 0.6 + 30
        for i in range(1, 4):
            recs.append({'t': t2 + i * 0.6, 'tile': [3210 + i, 3200, 0]})
        # teleport to Lumbridge, then walk 2
        t3 = t2 + 10
        recs += [{'t': t3, 'tile': [3222, 3218, 0]},
                 {'t': t3 + 0.6, 'tile': [3223, 3218, 0]},
                 {'t': t3 + 1.2, 'tile': [3224, 3218, 0]}]
        # unreadable (logged out) 60 s, then back somewhere close
        recs += [{'t': t3 + 2, 'event': 'lost'},
                 {'t': t3 + 3, 'event': 'state', 'state': 'login'},
                 {'t': t3 + 62, 'event': 'found'},
                 {'t': t3 + 63, 'tile': [3225, 3218, 0]},
                 {'t': t3 + 63.6, 'tile': [3226, 3218, 0]},
                 {'t': t3 + 64, 'event': 'stop'}]
        return lines(*recs)

    def test_load(self):
        samples, gaps, header = load(self.recording())
        self.assertEqual(header['label'], 'test')
        self.assertEqual(len(samples), 14)
        self.assertEqual(len(gaps), 1)
        self.assertEqual(gaps[0].reason, 'login')

    def test_split(self):
        samples, gaps, _ = load(self.recording())
        items = split(samples, gaps)
        kinds = [type(i).__name__ for i in items]
        # (standing 8 s before the teleport = casting it: a stop)
        self.assertEqual(kinds, ['Leg', 'Stop', 'Leg', 'Stop', 'Transport',
                                 'Leg', 'Leg'])
        first = items[0]
        self.assertEqual(first.walked, 10)
        self.assertAlmostEqual(first.seconds, 3.0)
        self.assertEqual(items[1].tile, (3210, 3200, 0))
        self.assertGreaterEqual(items[1].seconds, 30)
        self.assertEqual(items[2].start.tile, (3210, 3200, 0))
        self.assertEqual(items[2].walked, 3)
        self.assertEqual(items[4].kind,
                         'to Lumbridge (Home Teleport or death)')
        self.assertEqual(items[5].start.tile, (3222, 3218, 0))
        self.assertEqual(items[6].start.tile, (3225, 3218, 0))

    def test_shortest_and_flags(self):
        leg = Leg()
        t = 0.0
        # 40 tiles round three sides of a square for a 10-tile trip, walking
        tiles = [(3200 + i, 3200, 0) for i in range(21)] + \
                [(3220, 3200 + i, 0) for i in range(1, 11)] + \
                [(3220 - i, 3210, 0) for i in range(1, 11)]
        for tile in tiles:
            leg.samples.append(Sample(t, tile))
            t += 0.6
        add_shortest([leg], lambda a, b: [a] * (cheb(a, b) + 1))
        self.assertEqual(leg.walked, 40)
        self.assertEqual(leg.shortest, 10)
        flags = leg.flags()
        self.assertIn('detour +30 tiles', flags)
        self.assertIn('walking, not running', flags)


class TestPause(unittest.TestCase):

    def test_pause_is_a_gap(self):
        recs = lines({'t': 0, 'tile': [3200, 3200, 0]},
                     {'t': 0.6, 'tile': [3201, 3200, 0]},
                     {'t': 1, 'event': 'pause'},
                     {'t': 1, 'event': 'lost'},
                     {'t': 600, 'event': 'resume'},
                     {'t': 601, 'tile': [3300, 3300, 0]},
                     {'t': 601.6, 'tile': [3301, 3300, 0]},
                     {'t': 602, 'event': 'skills', 'levels': {'total': 52}})
        samples, gaps, _ = load(recs)
        self.assertEqual(len(gaps), 1)
        self.assertEqual(gaps[0].reason, 'paused')
        kinds = [type(i).__name__ for i in split(samples, gaps)]
        self.assertEqual(kinds, ['Leg', 'Leg'])


class TestReport(unittest.TestCase):

    def test_report_runs(self):
        import os
        import tempfile
        import utility.route_report as rr
        rec = TestSplit().recording()
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'r.jsonl')
            with open(path, 'w', encoding='utf-8') as f:
                f.write('\n'.join(rec))
            r = rr.report(path, lambda a, b: [a] * (cheb(a, b) + 1))
            out = io.StringIO()
            rr.print_report(r, out)
        text = out.getvalue()
        self.assertIn('stop  30s', text.replace('31s', '30s'))
        self.assertIn('Home Teleport', text)
        self.assertIn('unreadable', text)
        self.assertEqual(r['tiles_walked'], 10 + 3 + 2 + 1)


if __name__ == '__main__':
    unittest.main()
