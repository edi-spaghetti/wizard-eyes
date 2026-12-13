"""Application.later: steps that follow each other with a pause, over
frames, never a sleep in a frame."""
import unittest
from collections import deque
from unittest import mock

from wizard_eyes import application


def app():
    cls = type('App', (application.Application,), {})
    cls.__abstractmethods__ = frozenset()
    a = cls.__new__(cls)
    a._later, a.msg = deque(), []
    return a


class LaterTest(unittest.TestCase):

    def test_in_order_each_after_its_pause_from_the_last(self):
        a, done = app(), []
        clock = mock.patch.object(application.time, 'time')
        now = clock.start()
        self.addCleanup(clock.stop)
        now.return_value = 100.0
        a.later(.5, lambda: done.append('herb'), 'clicking herb')
        a.later(.3, lambda: done.append('close'), 'closing bank')
        self.assertTrue(a.later_queued)
        self.assertTrue(a._later_step())             # not due: frame used
        self.assertEqual(done, [])
        now.return_value = 100.6
        self.assertTrue(a._later_step())
        self.assertEqual(done, ['herb'])
        now.return_value = 100.8                     # .2 after the herb
        self.assertTrue(a._later_step())
        self.assertEqual(done, ['herb'])
        now.return_value = 100.95
        self.assertTrue(a._later_step())
        self.assertEqual(done, ['herb', 'close'])
        self.assertFalse(a._later_step())            # action() again
        self.assertFalse(a.later_queued)


if __name__ == '__main__':
    unittest.main()
