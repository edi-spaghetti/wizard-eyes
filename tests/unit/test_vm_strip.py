import io
import json
import os
import time
import unittest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from wizard_eyes import vm_strip  # noqa: E402


class FakeAnswer(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class TestWhere(unittest.TestCase):

    def test_on_runelites_title_bar(self):
        self.assertEqual(vm_strip.where_to((0, 0, 1920, 1200), 1920),
                         (vm_strip.LEFT, 1, 1920 - vm_strip.LEFT - vm_strip.RIGHT))
        # (no RuneLite: the top of the screen; minimised: hidden)
        self.assertEqual(vm_strip.where_to(None, 1920)[:2], (vm_strip.LEFT, 1))
        self.assertIsNone(vm_strip.where_to((0, 0, 1920, 1200), 1920, minimised=True))
        # (never narrower than its minimum)
        self.assertEqual(vm_strip.where_to((100, 50, 400, 600), 1920)[2], vm_strip.MIN_WIDTH)


class TestPlannerFeed(unittest.TestCase):

    def feed(self, answers):
        calls = []

        def opener(req, timeout=0):
            calls.append(req)
            a = answers.pop(0) if answers else None
            if a is None:
                raise OSError('down')
            return FakeAnswer(json.dumps(a).encode())
        f = vm_strip.PlannerFeed('http://10.0.2.2:18766/', 'wizard-eyes-vm12', opener)
        return f, calls

    def wait(self, f):
        for _ in range(100):
            if not f.asking:
                return
            time.sleep(0.01)

    def test_shows_the_planners_answer(self):
        f, calls = self.feed([{'mood': 'working', 'headline': 'weestoater: working', 'account': 'weestoater',
                               'line': 'REC 3m',
                               'vpn': {'text': 'VPN: Active', 'level': 'ok'},
                               'controls': [{'command': 'pause', 'label': 'Pause', 'busy': False}]}])
        self.assertIn('asking the planner', f.state()['headline'])
        f.ask()
        self.wait(f)
        self.assertEqual(calls[0], 'http://10.0.2.2:18766/api/vms/wizard-eyes-vm12/overlay?strip=vm')
        s = f.state()
        self.assertEqual((s['mood'], s['headline'], s['line']), ('working', 'vm12|weestoater', 'REC 3m'))
        self.assertEqual(s['controls'][0]['command'], 'pause')
        # (no account: the headline)
        f.latest = {'mood': 'idle', 'headline': 'idle'}
        self.assertEqual(f.state()['headline'], 'vm12|idle')

    def test_planner_down(self):
        f, _ = self.feed([])
        for _ in range(vm_strip.DOWN_AFTER):
            f.asked = 0.0
            f.ask()
            self.wait(f)
        self.assertIn("doesn't answer", f.state()['headline'])
        self.assertEqual(f.state()['controls'], [])

    def test_a_button_sends_its_command(self):
        f, calls = self.feed([{}])
        f.send('pause')
        for _ in range(100):
            if calls:
                break
            time.sleep(0.01)
        req = calls[0]
        self.assertTrue(req.full_url.endswith('/api/vms/wizard-eyes-vm12/control'))
        self.assertEqual(json.loads(req.data)['command'], 'pause')


class TestStrip(unittest.TestCase):

    def test_row_and_buttons(self):
        clicked = []
        s = vm_strip.Strip(clicked.append)
        s.set_state('working', 'vm12 | working', 'Time 0h 1m 2s 0.5 - banking', {'text': 'VPN: Active', 'level': 'ok'},
                    [{'command': 'pause', 'label': 'Pause'}, {'command': 'sync', 'label': 'Sync', 'busy': True}])
        s.place((330, 1, 900))
        self.assertTrue(s.window.isVisible())
        self.assertEqual(s.full_line, '0h 1m 2s  banking')
        self.assertEqual([b.text() for b in s.buttons], ['Pause', 'Sync...'])
        self.assertFalse(s.buttons[1].isEnabled())
        self.assertEqual((s.vpn.text(), s.vpn.toolTip()), ('VPN', 'VPN: Active'))
        s.buttons[0].click()
        self.assertEqual(clicked, ['pause'])
        self.assertFalse(s.buttons[0].isEnabled())
        # (the next state, the same as before, draws the buttons again: Pause usable once more)
        s.set_state('working', 'vm12 | working', None, None, [{'command': 'pause', 'label': 'Pause'}])
        self.assertTrue(s.buttons[0].isEnabled())
        self.assertFalse(s.vpn.isVisibleTo(s.window))
        s.place(None)
        self.assertFalse(s.window.isVisible())
        s.close()

    def test_slim_keeps_only_the_tail(self):
        _c, _g, QtWidgets = vm_strip._qt()
        s = vm_strip.Strip(height=28)
        mine = QtWidgets.QPushButton('Unlock mouse')
        s.tail.addWidget(mine)
        s.set_state('working', 'h', 'a line', {'text': 'VPN', 'level': 'ok'}, [{'command': 'pause', 'label': 'Pause'}])
        s.place((0, 0, 600))
        self.assertEqual(s.window.height(), 28)
        s.slim(True)
        s.set_state('working', 'h', 'a line', {'text': 'VPN', 'level': 'ok'}, [{'command': 'pause', 'label': 'Pause'}])
        shown = [w for w in (s.head, s.vpn, s.line, *s.buttons, mine) if w.isVisibleTo(s.window)]
        self.assertEqual(shown, [mine])
        s.slim(False)
        self.assertTrue(s.head.isVisibleTo(s.window) and s.buttons[0].isVisibleTo(s.window))
        s.close()

    def test_a_long_line_is_cut(self):
        s = vm_strip.Strip()
        s.place((330, 1, 400))
        s.set_state('working', 'h', 'x' * 500)
        vm_strip.app().processEvents()
        s._elide()
        self.assertLess(len(s.line.text()), 500)
        self.assertTrue(s.line.text().endswith('…'))
        s.close()


if __name__ == '__main__':
    unittest.main()
