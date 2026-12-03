"""A VM's live screen for the planner's page / app (wizard_eyes.planner.screen)."""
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
        t[0] = 0.5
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
