"""A bot's chores: the planner's timetable when run by a farm, a local timer
carried over between runs when alone (wizard_eyes.chores)."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from wizard_eyes.chores import Chores


class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


class TestChores(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'chores-mixer.json'
        self.clock = Clock()
        self.said = []

    def chores(self, reporter=None):
        c = Chores(lambda: reporter, 'mixer', clock=self.clock,
                   path=self.path, log=self.said.append)
        c.add('bank_move', (4, 8))
        return c

    def test_with_a_planner_only_its_timetable_counts(self):
        sent = []
        r = SimpleNamespace(timetable=None, send=lambda: sent.append(1))
        c = self.chores(r)
        self.assertIsNone(c.due_at('bank_move'))     # not heard yet
        self.assertFalse(c.due('bank_move'))
        r.timetable = {'chores': {'bank_move': 5000.0}}
        self.assertFalse(c.due('bank_move'))
        self.assertIn('planner', self.said[-1])
        self.clock.t = 5000.0
        self.assertTrue(c.due('bank_move'))
        c.done('bank_move')
        self.assertEqual(sent, [1])                  # told at once
        self.assertEqual(c.declared(), {'bank_move': {'every': [4.0, 8.0],
                                                      'done': 5000.0}})
        # until the planner's next time comes back: not due again
        self.assertFalse(c.due('bank_move'))
        self.assertFalse(self.path.exists())         # nothing of its own

    def test_a_restarted_bot_gets_the_same_time(self):
        tt = {'chores': {'bank_move': 9000.0}}
        a = self.chores(SimpleNamespace(timetable=tt))
        b = self.chores(SimpleNamespace(timetable=tt))   # after a restart
        self.assertEqual(a.due_at('bank_move'), b.due_at('bank_move'))

    def test_alone_the_play_time_left_carries_over(self):
        c = self.chores()
        at = c.due_at('bank_move')
        self.assertTrue(1000 + 4 * 3600 <= at <= 1000 + 8 * 3600)
        self.clock.t += 3600                         # played an hour...
        c._save()
        self.clock.t += 10 * 3600                    # ...rested ten
        c2 = self.chores()
        self.assertAlmostEqual(c2.due_at('bank_move') - self.clock.t,
                               at - 1000 - 3600, delta=1)
        self.clock.t = c2.due_at('bank_move')
        self.assertTrue(c2.due('bank_move'))
        c2.done('bank_move')
        self.assertFalse(c2.due('bank_move'))
        left = json.loads(self.path.read_text())['bank_move']
        self.assertTrue(4 * 3600 <= left <= 8 * 3600)

    def test_alone_a_bad_file_gives_a_fresh_time(self):
        for text in ('nonsense', '[]', '{"bank_move": -5}',
                     '{"bank_move": 99999999}'):
            self.path.write_text(text)
            at = self.chores().due_at('bank_move')
            self.assertTrue(4 * 3600 <= at - self.clock.t <= 8 * 3600, text)

    def test_bad_ranges_refused(self):
        with self.assertRaises(ValueError):
            Chores(lambda: None).add('x', (5, 2))


if __name__ == '__main__':
    unittest.main()
