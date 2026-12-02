from unittest import TestCase, mock, skipUnless

import numpy

from wizard_eyes import desktop
from wizard_eyes.screen_tools import Screen

BLACK = numpy.zeros((10, 10, 4), numpy.uint8)
IMAGE = BLACK + 50


class TestWindowGrab(TestCase):

    def setUp(self):
        self.screen = Screen(None)
        self.window = mock.patch.object(Screen, 'grab_window').start()
        self.desktop = mock.patch.object(Screen, 'grab_screen').start()
        self.addCleanup(mock.patch.stopall)
        self.desktop.return_value = IMAGE

    def test_uses_window(self):
        self.window.return_value = IMAGE
        self.screen.grab_client(1, 0, 0, 9, 9)
        # once it has worked, a black frame (loading) doesn't switch it
        self.window.return_value = BLACK
        self.screen.grab_client(1, 0, 0, 9, 9)
        self.desktop.assert_not_called()

    def test_black_falls_back(self):
        self.window.return_value = BLACK
        with self.assertLogs('wizard_eyes.screen_tools', 'WARNING') as logs:
            for _ in range(2):
                self.assertIs(self.screen.grab_client(1, 0, 0, 9, 9), IMAGE)
        self.assertEqual(len(logs.output), 1)
        self.assertEqual(self.window.call_count, 1)

    @skipUnless(desktop.WINDOWS, 'Windows grabs')
    def test_opaque(self):
        """Windows are grabbed with alpha 0; BGRA checks expect 255."""
        mock.patch.stopall()
        path = 'wizard_eyes.desktop._win.'
        with mock.patch(path + 'win32gui'), mock.patch(path + 'win32ui') as ui:
            ui.CreateBitmap().GetBitmapBits.return_value =                 bytes([1, 0, 0, 0] * 4)
            img = desktop.grab(7, 0, 0, 1, 1)
        self.assertEqual(img.shape, (2, 2, 4))
        self.assertTrue((img == [1, 0, 0, 255]).all())

    def test_window_coordinates(self):
        mock.patch.stopall()
        with mock.patch('wizard_eyes.desktop.window_rect',
                        return_value=(-8, -8, 100, 100)),                 mock.patch('wizard_eyes.desktop.grab') as grab:
            self.screen.grab_window(7, -8, 12, 92, 92)
        grab.assert_called_once_with(7, 0, 20, 100, 100)
