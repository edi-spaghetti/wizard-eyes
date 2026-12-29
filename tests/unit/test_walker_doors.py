"""Walker at doors and gates: walking straight through, the minimap flag
showing a shut door, opening it by its own edge (Taverley gate 2026-12-21,
Castle Wars door 2026-12-28)."""
import random
from unittest import TestCase, mock

import numpy

from wizard_eyes.game_objects.gauges.minimap import find_flag
from wizard_eyes.navigation.collision_map import STEPS
from wizard_eyes.navigation.walker import Walker, door_action

from .test_bank_route import Base, inside, open_field


def walled_field(door_y=2):
    """open_field with a wall between x 3 and 4, a door in it at door_y."""
    cm = open_field()

    def crosses(x, dx):
        return {x, x + dx} == {3, 4}
    cm.mask = lambda x, y, z: sum(
        bit for bit, dx, dy in STEPS
        if inside(x, y) and inside(x + dx, y + dy) and not crosses(x, dx))
    cm.door_mask = lambda x, y, z: sum(
        bit for bit, dx, dy in STEPS
        if y == door_y and dy == 0 and crosses(x, dx))
    return cm

# our tile on screen, 80 px: the edge to the west at x 180
BBOX = (180, 200, 260, 280)
GATE = (166, 172)
"""x where the gate is drawn: just beyond the edge, as seen in game."""


class Screen(Base):

    def setUp(self):
        super().setUp()
        self.mouse = (0, 0)
        self.shut = True
        self.opens = True
        self.clicks = []
        client = self.app.client
        type(client.screen).mouse_xy = mock.PropertyMock(
            side_effect=lambda: self.mouse)
        client.screen.mouse_to_object.side_effect = self.mouse_to
        client.screen.mouse_to.side_effect = \
            lambda x, y, **k: setattr(self, 'mouse', (x, y))
        type(client.mouse_options).state = mock.PropertyMock(
            side_effect=self.text)
        client.screen.click_aoi.side_effect = self.click_aoi
        # door clicks leave a red mark (an action) unless a test says not
        self.app.click_checker.start.side_effect = \
            lambda x, y, red=None, on_success=None, on_failure=None: \
            on_success()
        client.game_screen.create_game_entity.side_effect = self.entity
        client.get_bbox.return_value = (-1000, -1000, 1500, 1500)
        client.game_screen.is_clickable.return_value = True
        random.seed(1)

    def entity(self, *a, **k):
        # tile boxes are the insides of grid cells: 66 px of an 80 px step
        e = mock.MagicMock()

        def bbox():
            x, y = e.set_global_coordinates.call_args[0][:2]
            dx, dy = (x - 4) * 80, (2 - y) * 80
            x1, y1, x2, y2 = BBOX
            return x1 + 7 + dx, y1 + 7 + dy, x2 - 7 + dx, y2 - 7 + dy
        e.get_bbox.side_effect = bbox

        def is_inside(x, y, method=None):
            x1, y1, x2, y2 = method() if method else bbox()
            return x1 <= x <= x2 and y1 <= y <= y2
        e.is_inside.side_effect = is_inside
        return e

    def mouse_to(self, entity, method=None):
        # as ScreenTools.distribute_normally
        x1, y1, x2, y2 = method()
        x = min(max(random.gauss((x1 + x2) / 2, (x2 - x1) / 8), x1), x2)
        y = min(max(random.gauss((y1 + y2) / 2, (y2 - y1) / 8), y1), y2)
        self.mouse = (int(x), int(y))
        return self.mouse

    def on_gate(self):
        return GATE[0] <= self.mouse[0] <= GATE[1]

    def text(self):
        if self.shut and self.on_gate():
            return 'Open Gate'
        return 'Walk here'  # an open gate swung out of the way

    def click_aoi(self, x1, y1, x2, y2, **k):
        # a click where the mouse is: only door clicks are recorded
        if (x1, y1) == self.mouse and self.text().startswith('Open'):
            self.clicks.append(self.mouse)
            if self.opens:
                self.shut = False

    def door_walker(self):
        w = Walker(self.app, [(0, 2, 0)], cm=open_field())
        w.door_entity((4, 2, 0), (3, 2, 0))
        return w

    def click(self, w, frames, key=((4, 2, 0), (3, 2, 0))):
        result = None
        for _ in range(frames):
            self.now += 0.5
            result = w.click_door(key)
            if result is not None:
                break
        return result


class TestDoorEdge(Screen):

    def test_strips_lie_along_the_edge_between_the_tiles(self):
        w = self.door_walker()
        far, _, ours = Walker.DOOR_EDGE_BANDS
        pos = (4, 2, 0)
        # door to the west: the far side is screen left of the edge
        x1, y1, x2, y2 = w.door_edge_bbox(pos, (3, 2, 0), far)
        self.assertTrue(x1 < 180 and x2 <= 180 - 0.04 * 80 + 1)
        self.assertTrue(x1 <= GATE[0] and x2 >= GATE[1])
        self.assertTrue(200 < y1 < y2 < 280)
        self.assertTrue(x2 - x1 < 20)
        x1, _, x2, _ = w.door_edge_bbox(pos, (3, 2, 0), ours)
        self.assertTrue(x1 >= 180 + 0.04 * 80 - 1)
        # east: mirrored
        w.door_entity(pos, (5, 2, 0))
        x1, _, x2, _ = w.door_edge_bbox(pos, (5, 2, 0), far)
        self.assertTrue(x1 >= 263 and x2 <= 277)
        # north is screen up, south down
        w.door_entity(pos, (4, 3, 0))
        _, y1, _, y2 = w.door_edge_bbox(pos, (4, 3, 0), far)
        self.assertTrue(183 <= y1 < y2 <= 197)
        w.door_entity(pos, (4, 1, 0))
        _, y1, _, y2 = w.door_edge_bbox(pos, (4, 1, 0), far)
        self.assertTrue(283 <= y1 < y2 <= 297)
        # diagonal: our tile
        w.door_entity(pos, (3, 3, 0))
        self.assertEqual(w.door_edge_bbox(pos, (3, 3, 0), far),
                         (187, 207, 253, 273))

    def test_far_tile_unknown_uses_our_box(self):
        w = self.door_walker()
        w.door_far.get_bbox.side_effect = lambda: None
        x1, _, x2, _ = w.door_edge_bbox((4, 2, 0), (3, 2, 0),
                                        Walker.DOOR_EDGE_BANDS[0])
        self.assertTrue(x1 < 185 <= x2 < 187)

    def test_off_screen(self):
        w = self.door_walker()
        w.door.get_bbox.side_effect = lambda: None
        self.assertIsNone(
            w.door_edge_bbox((4, 2, 0), (3, 2, 0), Walker.DOOR_EDGE_BANDS[0]))


class TestDoorAction(TestCase):

    def test_reads(self):
        for text, want in [
                ('Open Door', 'open'), ('Opeh/2moreoptions | DNoor', 'open'),
                ('0pen | Gate', 'open'),
                ('2moreoptionsSEEEEE_BES | Door', 'door'),
                ('Close | Door', 'close'), ('Clo5e/1moreoptions | Gate',
                                           'close'),
                ('Walkhere | ', 'walk'), ('Walk here', 'walk'),
                ('Attack | Guard', None), ('Talk-to | Guard', None), ('', None),
        ]:
            self.assertEqual(door_action(text), want, text)


class TestFlag(TestCase):

    def flag_at(self, x, y, img=None):
        """Draw the flag as seen live: triangle 7x7 at (x - 6, y - 15),
        pole down to y."""
        img = numpy.zeros((150, 150, 3), numpy.uint8) if img is None else img
        for r in range(7):
            img[y - 15 + r, x - r:x + 1] = (0, 0, 255)
        img[y - 8:y, x] = (28, 75, 196)
        return img

    def test_found_at_its_foot(self):
        self.assertEqual(find_flag(self.flag_at(72, 51)), (72, 51))

    def test_doors_and_dots_are_not_flags(self):
        img = numpy.zeros((150, 150, 3), numpy.uint8)
        img[64, 70:74] = (0, 0, 242)  # a door
        img[100:103, 40:43] = (0, 0, 255)  # an item dot
        self.assertIsNone(find_flag(img))
        self.assertEqual(find_flag(self.flag_at(72, 51, img)), (72, 51))


class TestRenderLag(Screen):
    """The minimap is drawn around the player as rendered, which trails our
    true tile while running: clicks allow for it."""

    def test_lag_from_the_true_tiles_box(self):
        w = Walker(self.app, [(0, 2, 0)], cm=open_field())
        player = self.app.client.game_screen.player
        player._tile_bbox = (912, 590, 978, 656)  # at rest
        self.assertEqual(w.render_lag(moving=False), (0.0, 0.0))
        # true tile 3 tiles west of the drawn player (cell 82.5 px)
        player._tile_bbox = (912 - 247, 590, 978 - 247, 656)
        lx, ly = w.render_lag(moving=True)
        self.assertAlmostEqual(lx, -3, delta=0.05)
        self.assertAlmostEqual(ly, 0, delta=0.05)
        # a minimap click 5 west of the true tile: 8 west of the centre
        w.lag = (lx, ly)
        x, y = w.minimap_xy((10, 2, 0), (5, 2, 0))
        self.assertEqual((x, y), (75 - 32, 75))

    def test_resting_place_known_before_the_first_click(self):
        # live 2026-12-29: a fresh walker took its first frames as moving,
        # never saw us stand, and clicks while running had no lag
        w = Walker(self.app, [(12, 2, 0)], cm=open_field())
        player = self.app.client.game_screen.player
        player._tile_bbox = (912, 590, 978, 656)
        self.steps(w, 1)
        self.assertEqual(w.rest_xy, (945.0, 623.0))

    def test_unbelievable_lag_ignored(self):
        w = Walker(self.app, [(0, 2, 0)], cm=open_field())
        player = self.app.client.game_screen.player
        player._tile_bbox = (912, 590, 978, 656)
        w.render_lag(moving=False)
        player._tile_bbox = (100, 590, 166, 656)
        self.assertEqual(w.render_lag(moving=True), (0.0, 0.0))


class TestClickDoor(Screen):

    def test_clicks_open_on_the_doors_edge(self):
        w = self.door_walker()
        self.assertEqual(self.click(w, 40), 'clicked')
        self.assertEqual(len(self.clicks), 1)
        self.assertTrue(GATE[0] <= self.clicks[0][0] <= GATE[1])

    def test_close_means_open(self):
        w = self.door_walker()
        type(self.app.client.mouse_options).state = mock.PropertyMock(
            return_value='Close Door')
        self.assertEqual(self.click(w, 10), 'close')
        self.assertEqual(self.clicks, [])

    def test_missing(self):
        self.shut = False
        w = self.door_walker()
        self.assertEqual(self.click(w, 40), 'missing')
        self.assertEqual(self.clicks, [])

    def test_mouse_text_waits_for_the_hover_to_settle(self):
        w = self.door_walker()
        self.now += 0.5
        w.click_door(((4, 2, 0), (3, 2, 0)))  # moves the mouse
        moved = self.mouse
        w.click_door(((4, 2, 0), (3, 2, 0)))  # same instant: no reading
        self.assertEqual(self.mouse, moved)
        self.assertEqual(self.clicks, [])
        self.assertEqual(w.door_hovers, 0)


class TestThroughDoor(Screen):
    """West from (8, 2) to (0, 2) through a door at (4, 2) -> (3, 2)."""
    KEY = ((4, 2, 0), (3, 2, 0))

    def setUp(self):
        super().setUp()
        self.pos = (8, 2, 0)
        # the goal (0, 2) is 4 tiles from the near side
        mock.patch.object(Walker, 'CLEAR_TILES', 4).start()
        mm = self.app.client.gauges.minimap
        mm.flag_offset.side_effect = self.flag
        self.flag_tile = None

    def flag(self):
        if self.flag_tile is None:
            return None
        return (self.flag_tile[0] - self.pos[0],
                self.flag_tile[1] - self.pos[1])

    def walker(self):
        return Walker(self.app, [(0, 2, 0)], cm=walled_field())

    def test_open_door_walked_straight_through(self):
        w = self.walker()
        self.steps(w, 1)
        self.assertEqual(w.expect.goal, (0, 2, 0))
        self.assertEqual(w.expect.door, self.KEY)
        self.flag_tile = (0, 2, 0)  # the flag stays: it's open
        self.steps(w, 1)
        self.assertIsNotNone(w.expect)
        self.assertIsNone(w.door_shut)
        for x in (6, 4, 2, 0):
            self.pos = (x, 2, 0)
            self.steps(w, 1)
        self.assertTrue(self.steps(w, 6))
        self.assertEqual(w.clicks, 1)
        self.assertEqual(self.clicks, [])

    def test_shut_door_seen_by_the_flag_opened_then_through(self):
        w = self.walker()
        self.steps(w, 1)
        self.flag_tile = (4, 2, 0)  # moved back to the door: shut
        self.steps(w, 2)
        self.assertEqual(w.door_shut, self.KEY)
        self.assertIsNone(w.expect)
        self.assertFalse(w.settling)  # going to the door anyway
        self.flag_tile = None
        self.pos = (6, 2, 0)
        self.steps(w, 1)
        self.pos = (4, 2, 0)
        for _ in range(40):
            self.steps(w, 1)
            if w.opening:
                break
        self.assertEqual(len(self.clicks), 1)
        self.assertFalse(self.shut)
        for _ in range(10):
            self.steps(w, 1)
            if w.expect:
                break
        self.assertEqual(w.expect.goal, (0, 2, 0))
        self.assertEqual(w.expect.door, self.KEY)
        self.assertIsNone(w.door_shut)
        self.flag_tile = (0, 2, 0)
        self.pos = (0, 2, 0)
        self.assertTrue(self.steps(w, 6))
        self.assertEqual(w.clicks, 3)  # minimap, door, minimap

    def test_flag_seen_on_target_then_jumping_back(self):
        w = self.walker()
        self.steps(w, 1)
        self.flag_tile = (0, 2, 0)
        self.steps(w, 1)
        self.assertIsNone(w.door_shut)
        self.flag_tile = (4, 2, 0)
        self.steps(w, 1)
        self.assertIsNone(w.door_shut)  # one reading could be a slip
        self.steps(w, 1)
        self.assertEqual(w.door_shut, self.KEY)

    def test_flag_slipping_once_is_not_a_move(self):
        # readings are now and then a tile or two out (the render lag is
        # only roughly known): one off reading isn't a block
        w = self.walker()
        self.steps(w, 1)
        self.flag_tile = (0, 2, 0)
        self.steps(w, 1)
        for x, fx in ((6, 1), (5, -2), (4, 0), (3, -2), (2, 0)):
            self.pos, self.flag_tile = (x, 2, 0), (fx, 2, 0)
            self.steps(w, 1)
        self.assertIsNone(w.door_shut)
        self.assertIsNotNone(w.expect)

    def test_flag_taking_us_elsewhere_stops(self):
        w = self.walker()
        self.steps(w, 1)
        self.flag_tile = (4, 9, 0)  # not by the door
        self.pos = (7, 2, 0)
        self.steps(w, 2)
        self.assertEqual(w.door_shut, self.KEY)
        self.assertTrue(w.settling)

    def test_flag_a_little_off_is_no_shut_door(self):
        # live 2026-12-28 (Taverley gate, open): read 2 tiles off the target
        w = self.walker()
        self.steps(w, 1)
        self.flag_tile = (0, 4, 0)
        self.steps(w, 3)
        self.assertIsNone(w.door_shut)
        self.assertFalse(w.settling)
        self.assertIsNotNone(w.expect)

    def test_click_through_goes_where_a_shut_door_would_tell(self):
        w = self.walker()
        self.steps(w, 1)
        self.assertEqual(w.expect.goal, (0, 2, 0))  # 4 from the near side
        with mock.patch.object(Walker, 'CLEAR_TILES', 5):
            w = self.walker()
            self.steps(w, 1)
            # nowhere past it far enough: through anyway, the flag not
            # trusted to tell (stopping at the door still does)
            self.assertEqual(w.expect.goal, (0, 2, 0))
            self.assertEqual(w.expect.door, self.KEY)
            self.assertIsNone(w.flag_watch.door)

    def test_blind_click_through_lands_us_at_a_shut_door(self):
        # nowhere past the door far enough for the flag: the click goes
        # where a shut door would leave us at the door, not up the wall
        with mock.patch.object(Walker, 'CLEAR_TILES', 9):
            w = Walker(self.app, [(0, 8, 0)], cm=walled_field())
            self.pos = (6, 2, 0)
            self.steps(w, 1)
            goal = w.expect.goal
            self.assertEqual(w.expect.door, self.KEY)
            self.assertLess(goal[0], 4)  # past the door
            fb = w.fallback(goal, w.near_side(self.pos))
            self.assertLessEqual(max(abs(fb[0] - 4), abs(fb[1] - 2)), 1)

    def test_near_a_goal_past_a_door_is_not_there(self):
        with mock.patch.object(Walker, 'CLEAR_TILES', 9):
            w = Walker(self.app, [(0, 8, 0)], cm=walled_field())
            self.pos = (6, 2, 0)
            self.steps(w, 1)
            goal = w.expect.goal
            self.pos = (5, 2, 0)  # running, within 4 of it, not through
            self.steps(w, 1)
            self.pos = (4, 2, 0)
            self.steps(w, 1)
            self.assertIsNotNone(w.expect)
            self.assertEqual(w.expect.goal, goal)

    def test_clearance(self):
        w = self.walker()
        near = w.near_side((8, 2, 0))
        self.assertIn((4, 9, 0), near)
        self.assertNotIn((3, 2, 0), near)
        self.assertEqual(w.clearance((0, 2, 0), near), 4)
        self.assertEqual(w.clearance((2, 2, 0), near), 2)
        self.assertEqual(w.clearance((5, 2, 0), near), 0)

    def test_one_position_read_off_route_is_a_slip(self):
        w = self.walker()
        self.steps(w, 1)
        self.flag_tile = (0, 2, 0)
        self.pos = (7, 2, 0)
        self.steps(w, 1)
        self.pos = (8, 8, 0)  # one reading 6 tiles off, further away
        self.steps(w, 1)
        self.pos = (6, 2, 0)
        self.steps(w, 1)
        self.assertIsNotNone(w.expect)
        self.assertEqual(w.failures, 0)
        # two readings off route: it is
        self.pos = (8, 9, 0)
        self.steps(w, 1)
        self.assertEqual(w.failures, 0)
        self.pos = (8, 10, 0)
        self.steps(w, 1)
        self.assertEqual(w.failures, 1)

    def test_off_route_past_the_door_while_closing_in(self):
        # live 2026-12-28: past the Taverley gate the game walks another
        # way than the map's shortest routes (detour 3-4), getting closer
        w = self.walker()
        self.steps(w, 1)
        for p in ((6, 2), (4, 2), (3, 2), (2, 6), (1, 5), (0, 4)):
            self.pos = p + (0,)
            self.steps(w, 1)
            self.assertEqual(w.failures, 0, p)
        self.pos = (0, 2, 0)
        self.assertTrue(self.steps(w, 6))
        self.assertEqual(w.door_failures, {})

    def test_stopping_short_past_the_door_is_not_the_doors_fault(self):
        w = self.walker()
        self.steps(w, 1)
        for p in ((6, 2), (4, 2), (3, 2), (1, 2)):
            self.pos = p + (0,)
            self.steps(w, 1)
        self.steps(w, 4)  # stopped one short
        self.assertIn('stopped 1 tiles short',
                      str(self.app.client.logger.warning.call_args))
        self.assertEqual(w.door_failures, {})
        self.assertIsNone(w.door_shut)
        self.pos = (0, 2, 0)
        self.assertTrue(self.steps(w, 6))

    def test_door_not_hovered_while_the_screen_pans(self):
        self.pos = (4, 2, 0)
        w = self.walker()
        player = self.app.client.game_screen.player
        player._tile_bbox = (100, 590, 166, 656)
        self.steps(w, 1)
        w.door_entity(*self.KEY)
        for x in (110, 140, 170):  # the camera catching up after a stop
            player._tile_bbox = (x, 590, x + 66, 656)
            w.track_screen(self.now)
            self.assertIsNone(w.click_door(self.KEY))
            self.assertEqual(self.mouse, (0, 0))
            self.now += 0.1
        self.now += Walker.SCREEN_SETTLE_SECONDS
        w.track_screen(self.now)
        self.assertEqual(self.click(w, 40, self.KEY), 'clicked')

    def test_door_that_will_not_open_gives_up(self):
        self.opens = False
        w = self.walker()
        self.pos = (4, 2, 0)
        for _ in range(200):
            self.steps(w, 1)
            if w.expect is not None and w.expect.door == self.KEY:
                self.flag_tile = (4, 2, 0)  # still shut
            else:
                self.flag_tile = None
            if w.failed:
                break
        self.assertIn("can't get through door", w.failed)
        self.assertIn('still says "Open"', w.failed)
        # seen still shut after each "Open": no walking into it again
        self.assertEqual(len(self.clicks), Walker.DOOR_CLICKS)

    def test_beside_a_shut_door_walks_into_it_then_opens_it(self):
        # as any obstacle: through first (no look, 2026-12-29), the stop
        # says it's shut, then "Open"
        w = self.walker()
        self.pos = (4, 2, 0)
        for _ in range(20):
            self.steps(w, 1)
            if self.clicks:
                break
        self.assertEqual(len(self.clicks), 1)
        self.assertEqual(w.clicks, 2)  # minimap through, then the door
        self.assertIsNone(w.expect)
        self.assertIsNotNone(w.opening)

    def test_beside_an_open_door_walks_through(self):
        self.shut = False
        w = self.walker()
        self.pos = (4, 2, 0)
        for _ in range(20):
            self.steps(w, 1)
            if w.expect is not None:
                break
        self.assertEqual(self.clicks, [])
        self.assertEqual(w.expect.door, self.KEY)

    def test_missed_open_click_tries_the_next_strip(self):
        # the click's mark is yellow (a walk): the door is clicked again,
        # from the next hover strip
        marks = ['miss', 'hit']

        def start(x, y, red=None, on_success=None, on_failure=None):
            if marks.pop(0) == 'miss':
                self.shut = True  # it walked: the door's still shut
                on_failure()
            else:
                on_success()
        self.app.click_checker.start.side_effect = start
        w = self.walker()
        self.pos = (4, 2, 0)
        for _ in range(60):
            self.steps(w, 1)
            if not marks:
                break
        self.assertEqual(marks, [])
        self.assertEqual(w.door_misclicks, {self.KEY: 1})
        self.assertEqual(w.door_band_start, 1)
        self.assertEqual(w.opening.mark, 'red')

    def test_no_click_mark_counts_as_a_miss(self):
        self.app.click_checker.start.side_effect = None
        w = self.walker()
        self.pos = (4, 2, 0)
        for _ in range(30):
            self.steps(w, 1)
            if w.door_misclicks:
                break
        self.assertEqual(w.door_misclicks, {self.KEY: 1})
        self.assertIsNone(w.opening)

    def test_open_not_taken_is_clicked_again(self):
        # live 2026-12-28: a door can ignore an "Open" click; checking the
        # mouse text finds it still shut, so it's clicked again at once
        self.opens = False
        w = self.walker()
        self.pos = (4, 2, 0)
        opened = False
        for _ in range(200):
            self.steps(w, 1)
            if len(self.clicks) == 1 and not opened:
                opened, self.opens = True, True  # the 2nd click works
            if w.expect is not None and not self.shut:
                self.pos, self.flag_tile = w.expect.goal, None
            elif w.expect is not None and w.expect.door == self.KEY:
                self.flag_tile = (4, 2, 0)  # still shut
            else:
                self.flag_tile = None
            if w.failed or w.arrived:
                break
        self.assertIsNone(w.failed)
        self.assertEqual(len(self.clicks), 2)
        self.assertNotIn(self.KEY, w.door_failures)

    def test_shut_door_a_step_short_walked_into_then_opened(self):
        w = self.walker()
        self.pos = (5, 3, 0)
        for _ in range(20):
            self.steps(w, 1)
            if self.clicks:
                break
        self.assertEqual(len(self.clicks), 1)
        self.assertEqual(w.clicks, 2)
        self.assertIsNotNone(w.opening)

    def test_open_door_a_step_short_walked_straight_through(self):
        self.shut = False
        w = self.walker()
        self.pos = (6, 2, 0)
        for _ in range(20):
            self.steps(w, 1)
            if w.expect is not None:
                break
        self.assertEqual(self.clicks, [])
        self.assertEqual(w.expect.door, self.KEY)
        self.assertEqual(w.expect.goal, (0, 2, 0))

    def test_far_door_not_clicked_just_past(self):
        # the target only just past the door is fine: the flag still moves
        # 4 tiles; but a long way to go is clicked toward the door first
        # when the click can't reach well past it
        w = Walker(self.app, [(0, 2, 0)], cm=walled_field())
        w.max_click_tiles = lambda: 5.5
        self.steps(w, 1)
        self.assertEqual(w.expect.goal, (4, 2, 0))
        self.assertIsNone(w.expect.door)


class TestProbe(Screen):

    def test_probe_edge(self):
        w = Walker(self.app, [(12, 2, 0)], cm=open_field())
        pos = (6, 2, 0)
        self.assertEqual(w.probe_edge(pos, (7, 2, 0)), (7, 2, 0))
        self.assertEqual(w.probe_edge(pos, (7, 3, 0)), (7, 2, 0))
        self.assertIsNone(w.probe_edge(pos, (8, 2, 0)))
        w.cm.can_step = lambda x, y, z, dx, dy: dx == 0
        self.assertEqual(w.probe_edge(pos, (7, 3, 0)), (6, 3, 0))

    def test_stopped_short_probes_the_edge_ahead(self):
        w = Walker(self.app, [(12, 2, 0)], cm=open_field())
        w.PATH_SLACK = 0  # straight east
        self.steps(w, 1)
        self.assertEqual(w.clicks, 1)
        self.pos = (6, 2, 0)  # stopped short on the route: a gate?
        for _ in range(12):
            self.steps(w, 1)
            if w.probe:
                break
        # the first stop: clicked again (it could have landed short); the
        # second at the same place: looked into
        self.assertEqual(w.probe, ((6, 2, 0), (7, 2, 0)))
        self.assertEqual(w.clicks, 2)
        # east of us: the gate is drawn just east of the edge
        global GATE
        old, GATE = GATE, (426, 432)  # our tile 340-420
        try:
            for _ in range(40):
                self.steps(w, 1)
                if w.expect is not None:
                    break
        finally:
            GATE = old
        self.assertEqual(len(self.clicks), 1)
        self.assertIsNone(w.probe)
        self.assertEqual(w.clicks, 4)  # walk, again, gate, walk on

    def test_click_landing_short_is_clicked_again_not_probed(self):
        # live 2026-12-29: clicks while running landed 1-4 tiles short; a
        # look for a door there cost ~3 s each time
        w = Walker(self.app, [(12, 2, 0)], cm=open_field())
        self.steps(w, 1)
        self.pos = (6, 2, 0)
        for _ in range(12):
            self.steps(w, 1)
            if w.clicks == 2:
                break
        self.assertEqual(w.clicks, 2)
        self.assertIsNone(w.probe)
        self.assertEqual(w.failures, 0)
        self.assertEqual(w.expect.goal, (12, 2, 0))
        self.pos = (12, 2, 0)
        self.assertTrue(self.steps(w, 6))
        self.assertEqual(self.clicks, [])

    def test_probe_finding_nothing_walks_on(self):
        w = Walker(self.app, [(12, 2, 0)], cm=open_field())
        self.pos = (6, 2, 0)
        w.probe = ((6, 2, 0), (7, 2, 0))
        w.target = (12, 2, 0)
        self.shut = False
        for _ in range(40):
            self.steps(w, 1)
            if w.probe is None:
                break
        self.assertIsNone(w.probe)
        self.assertIsNone(w.failed)
        self.assertEqual(self.clicks, [])


class TestScreenWalk(Screen):
    """Short walks are clicked on the game screen once the tile says "Walk
    here": live 2026-12-27 one-tile minimap clicks north / east often
    landed on our own tile (the player never moved)."""

    def setUp(self):
        super().setUp()
        self.app.client.get_bbox.return_value = (-1000, -1000, 1500, 1500)
        self.app.client.game_screen.is_clickable.return_value = True
        self.texts = []

    def text(self):
        return self.texts.pop(0) if self.texts else 'Walk here'

    def walk(self, goal, frames=20):
        self.pos = (4, 2, 0)
        w = Walker(self.app, [goal], cm=open_field())
        for _ in range(frames):
            self.steps(w, 1)
            if w.expect is not None:
                break
        return w

    def test_next_tile_clicked_on_screen(self):
        w = self.walk((3, 2, 0))
        self.assertEqual(w.expect.goal, (3, 2, 0))
        click = self.app.client.screen.click_aoi.call_args[0]
        self.assertEqual(click[:2], self.mouse)
        # in the middle of the tile west of ours
        self.assertTrue(100 + 7 + 16 <= self.mouse[0] <= 180 - 7 - 16)

    def test_waits_for_walk_here(self):
        self.texts = ['Close Door', 'Close Door']
        w = self.walk((3, 2, 0))
        self.assertEqual(w.expect.goal, (3, 2, 0))
        self.assertEqual(self.app.client.screen.click_aoi.call_count, 1)

    def test_minimap_when_never_walk_here(self):
        self.texts = ['Talk-to Guard'] * 100
        w = self.walk((3, 2, 0), frames=60)
        self.assertEqual(w.expect.goal, (3, 2, 0))
        # the minimap click: tile west of the orb centre (75, 75), 4 px
        x1, y1, x2, y2 = self.app.client.screen.click_aoi.call_args[0][:4]
        self.assertEqual(((x1 + x2) / 2, (y1 + y2) / 2), (71, 75))

    def test_far_tiles_still_on_the_minimap(self):
        w = self.walk((12, 2, 0))
        self.assertIsNotNone(w.expect)
        self.assertIsNone(w.screen_walk)


class TestSplash(Screen):
    """Clicks on the way land a tile or two off the path, never where the
    game would take us off our way (2026-12-29)."""

    def walled(self):
        # a wall the whole height between x 3 and 4, no door
        cm = open_field()
        cm.mask = lambda x, y, z: sum(
            bit for bit, dx, dy in STEPS
            if inside(x, y) and inside(x + dx, y + dy)
            and {x, x + dx} != {3, 4})
        return cm

    def test_never_across_a_wall(self):
        w = Walker(self.app, [(4, 19, 0)], cm=self.walled())
        path = [(4, y, 0) for y in range(20)]
        seen = set()
        for _ in range(200):
            tile, cost = w.splash((4, 0, 0), path, 10, 20.0)
            seen.add(tile)
            self.assertGreaterEqual(tile[0], 4)
            self.assertEqual(cost, w.route_cost((4, 0, 0), tile))
        self.assertGreater(len(seen), 5)  # not always the path tile
        self.assertTrue(all(abs(t[0] - 4) <= 2 and abs(t[1] - 10) <= 2
                            for t in seen))

    def test_walk_clicks_off_the_path(self):
        targets = set()
        for _ in range(20):
            self.pos = (2, 2, 0)
            w = Walker(self.app, [(18, 18, 0)], cm=open_field())
            self.steps(w, 1)
            targets.add(w.expect.goal)
            self.assertFalse(w.expect.final)
        self.assertGreater(len(targets), 3)

    def test_path_followed_not_planned_again(self):
        w = Walker(self.app, [(18, 18, 0)], cm=open_field())
        self.pos = (2, 2, 0)
        self.assertTrue(w.plan(self.pos))
        planned = list(w.path)
        with mock.patch.object(w.cm, 'find_path',
                               wraps=w.cm.find_path) as fp:
            self.assertTrue(w.plan(planned[5]))  # on it
            self.assertEqual(w.path, planned[5:])
            fp.assert_not_called()
            off = (planned[8][0] + 1, planned[8][1] - 1, 0)
            self.assertTrue(w.plan(off))  # a tile off: joined
            self.assertEqual(w.path[0], off)
            self.assertEqual(w.path[-1], (18, 18, 0))
            self.assertEqual(fp.call_count, 1)

    def test_clicks_kept_off_walls(self):
        # a tile beside a wall: a click landing a tile off could be the
        # far side (2026-12-29 south of Falador)
        w = Walker(self.app, [(4, 19, 0)], cm=self.walled())
        self.assertFalse(w.safe_click((4, 10, 0), 1))
        self.assertFalse(w.safe_click((5, 10, 0), 2))
        self.assertTrue(w.safe_click((5, 10, 0), 1))
        self.assertTrue(w.safe_click((7, 10, 0), 2))
