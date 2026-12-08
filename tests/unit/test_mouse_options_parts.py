"""MouseOptions.parts: the mouse-over text split by colour."""
from unittest import TestCase

from wizard_eyes.mouse_options import MouseOptions


def reader(state, names=('white', 'cyan', 'orange', 'yellow')):
    mo = MouseOptions.__new__(MouseOptions)        # (no client: only the text handling)
    mo._state = state
    mo.colour_names = list(names)
    return mo


class Parts(TestCase):

    def test_split_by_colour(self):
        # (as read on vm9, 2026-12-08)
        self.assertEqual(reader('Chopdown 2moreoptions | Uillowtree |  | ').parts(),
                         {'white': 'Chopdown', 'cyan': 'Uillowtree', 'orange': '', 'yellow': ''})
        self.assertEqual(reader('Use 2moreoptions |  | Tinderbox | ').parts()['orange'], 'Tinderbox')
        self.assertEqual(reader('Walkhere |  |  | ').parts()['white'], 'Walkhere')
        self.assertEqual(reader('Walkhere/1moreoptions |  |  | ').parts()['white'], 'Walkhere')

    def test_not_one_read_per_colour(self):
        self.assertEqual(reader('loading').parts(), {})
        self.assertEqual(reader(None).parts(), {})


class Says(TestCase):

    def test_fuzzy(self):
        mo = reader('Chopdown 2moreoptions | Uillowtree |  | ')
        self.assertTrue(mo.says('white', 'Chop down'))
        self.assertTrue(mo.says('cyan', 'Willow tree'))
        self.assertFalse(mo.says('cyan', 'Oak tree'))
        self.assertFalse(mo.says('cyan', 'Tree'))
        self.assertTrue(mo.says('orange', ''))
        self.assertFalse(mo.says('cyan', ''))
        self.assertFalse(reader('loading').says('white', ''))
