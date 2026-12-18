import unittest
from types import SimpleNamespace as NS

from wizard_eyes import heartbeat, results
from wizard_eyes.application import Application


class TestResults(unittest.TestCase):

    def test_clean(self):
        r = results.clean(money={'coins': 73_000_000, 'items': 1.5e6,
                                 'total': 1},
                          skills={'Herblore': 13_034_431},
                          targets={'objectives': {'done': 37, 'total': 120},
                                   'kills': {'done': 4}})
        self.assertEqual(r['money'], {'coins': 73_000_000,
                                      'items': 1_500_000,
                                      'total': 74_500_000})
        self.assertEqual(r['skills'], {'herblore': 13_034_431})
        self.assertEqual(r['targets']['kills'], {'done': 4, 'total': None})
        self.assertEqual(results.clean(), {})
        for bad in (dict(money={'coins': '5'}), dict(money={'': 5}),
                    dict(skills={'x': True}), dict(targets={'a': 5}),
                    dict(targets={'a': {'total': 5}})):
            with self.assertRaises(ValueError, msg=str(bad)):
                results.clean(**bad)

    def test_steps_with_estimates(self):
        # (user, 2026-12-18: not all steps take the same time)
        r = results.clean(targets={'route': {'steps': [
            {'name': "Cook's Assistant", 'estimate': 900, 'done': True},
            {'name': 'Sheep Shearer', 'estimate': 600.0},
            {'estimate': 30, 'label': 'Magic 20'},
            {'name': 'Rune Mysteries', 'done': True, 'done_at': 1.7e9,
             'took': 1200}]}})['targets']['route']
        self.assertEqual((r['done'], r['total']), (2, 4))
        self.assertEqual(r['steps'], [
            {'name': "Cook's Assistant", 'estimate': 900, 'done': True},
            {'name': 'Sheep Shearer', 'estimate': 600, 'done': False},
            {'label': 'Magic 20', 'estimate': 30, 'done': False},
            {'name': 'Rune Mysteries', 'done': True, 'done_at': 1_700_000_000,
             'took': 1200}])
        for bad in ({'steps': 5}, {'steps': [5]},
                    {'steps': [{'estimate': -1}]},
                    {'steps': [{'estimate': 'long'}]},
                    {'steps': [{'took': -5}]},
                    {'steps': [{}] * (results.MAX_STEPS + 1)}):
            with self.assertRaises(ValueError, msg=str(bad)[:60]):
                results.clean(targets={'t': bad})

    def test_reported_and_sent(self):
        warned = []
        app = NS(client=NS(logger=NS(warning=warned.append)))
        Application.report_results(app, money={'coins': 5})
        Application.report_results(app, skills={'cooking': 10})
        Application.report_results(app, money={'coins': 'lots'})   # kept
        self.assertEqual(app.results, {'money': {'coins': 5, 'total': 5},
                                       'skills': {'cooking': 10}})
        self.assertEqual(len(warned), 1)
        app.start_time = 0.0
        self.assertEqual(heartbeat.snapshot(app)['results'], app.results)
        self.assertNotIn('results', heartbeat.snapshot(NS(start_time=0.0)))
