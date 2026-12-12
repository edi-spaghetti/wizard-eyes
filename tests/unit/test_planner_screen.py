"""A VM's live screen for the planner's page / app (wizard_eyes.planner.screen)."""
import os
import io
import unittest

try:
    from PIL import Image
except ImportError:         # (the bots' 3.9 venv: the planner's own has it)
    Image = None


@unittest.skipIf(Image is None, 'no Pillow here (the planner has its own venv)')
class TestScreens(unittest.TestCase):

    def png(self, w=1920, h=1200):
        out = io.BytesIO()
        Image.new('RGB', (w, h), (10, 120, 30)).save(out, 'PNG')
        return out.getvalue()

    def test_smaller_jpeg_shared_by_viewers_close_together(self):
        from wizard_eyes.planner.screen import Screens, NoPicture
        grabs, t = [], [0.0]

        def grab(vm):
            grabs.append(vm)
            return self.png()
        s = Screens(grab=grab, clock=lambda: t[0])
        jpeg = s.picture('vm8')
        img = Image.open(io.BytesIO(jpeg))
        self.assertEqual((img.format, img.size), ('JPEG', (960, 600)))
        t[0] = 0.1
        self.assertIs(s.picture('vm8'), jpeg)          # shared
        t[0] = 1.0
        s.picture('vm8')
        s.picture('vm5')
        self.assertEqual(grabs, ['vm8', 'vm8', 'vm5'])

        def off(vm):
            raise NoPicture('the VM is off')
        with self.assertRaises(NoPicture):
            Screens(grab=off).picture('vm9')
        with self.assertRaises(NoPicture):
            Screens(grab=lambda vm: b'not a png').picture('vm9')


if __name__ == '__main__':
    unittest.main()


class FakeGrabber:
    """A grabber session: answers each "<width> <quality>" line with a
    picture (b'J' * width, or the full one)."""

    def __init__(self, cmd, **kw):
        import io as _io
        import threading
        self.cmd = cmd
        self.asked = []
        self._r, self._w = os.pipe()
        self.stdout = os.fdopen(self._r, 'rb')
        self._out = os.fdopen(self._w, 'wb')
        outer = self

        class In(_io.RawIOBase):
            def writable(self):
                return True

            def write(self, b):
                w, q = (int(x) for x in bytes(b).split())
                outer.asked.append((w, q))
                pic = b'J' * (w or 7)
                outer._out.write(b'%d\n' % len(pic) + pic)
                outer._out.flush()
                return len(b)
        self.stdin = _io.BufferedWriter(In())
        self.code = None

    def poll(self):
        return self.code

    def kill(self):
        self.code = -9

    def wait(self, t=None):
        self.code = 0


class TestRemoteScreens(unittest.TestCase):

    def setUp(self):
        from wizard_eyes.planner import screen
        self.screen = screen
        self.now = [100.0]
        self.made = []

        def popen(cmd, **kw):
            p = FakeGrabber(cmd, **kw)
            self.made.append(p)
            return p
        self.rs = screen.RemoteScreens(
            lambda vm: {'ssh': 'u@h', 'key': 'k'} if vm == 'vm14' else None,
            clock=lambda: self.now[0], popen=popen)

    def test_one_session_many_pictures(self):
        self.assertEqual(self.rs.picture('vm14'), b'J' * self.screen.WIDTH)
        self.now[0] += 1
        self.assertEqual(self.rs.picture('vm14', full=True), b'J' * 7)
        self.now[0] += 0.01             # (fresh: shared, not asked again)
        self.rs.picture('vm14', full=True)
        self.assertEqual(len(self.made), 1)
        self.assertEqual(self.made[0].asked, [(self.screen.WIDTH, self.screen.QUALITY),
                                              (0, self.screen.FULL_QUALITY)])

    def test_command_only_plain_words_and_base64(self):
        import base64
        import re
        self.rs.picture('vm14')
        cmd = self.made[0].cmd
        self.assertEqual(cmd[:2], ['ssh', '-o'])
        self.assertIn('u@h', cmd)
        remote = cmd[-1]
        code = re.search(r'echo (\S+) \| base64 -d', remote).group(1)
        self.assertIn(b'def main', base64.b64decode(code))
        self.assertTrue(remote.startswith('~/wizard-eyes-host/lima/bin/limactl shell vm14 bash -c '))
        with self.assertRaises(self.screen.NoPicture):
            self.rs.picture('vm9; rm -rf ~')

    def test_unknown_host_and_dead_session(self):
        with self.assertRaises(self.screen.NoPicture):
            self.rs.picture('vm15')
        self.rs.picture('vm14')
        self.made[0].code = 1           # (the session died: a new one)
        self.now[0] += 1
        self.rs.picture('vm14')
        self.assertEqual(len(self.made), 2)
