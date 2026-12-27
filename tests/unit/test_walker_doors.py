"""Walker at doors and gates: hovering the door's own edge, and not taking
a missing "Open" as proof it's open (Taverley gate, 2026-12-21)."""
import random
from unittest import mock

from wizard_eyes.navigation.walker import Walker

from .test_bank_route import Base, open_field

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
        type(client.mouse_options).state = mock.PropertyMock(
            side_effect=self.text)
        self.app._click_entity.side_effect = self.click_entity
        client.game_screen.create_game_entity.side_effect = self.entity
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

    def click_entity(self, entity, tmin, tmax, text, method=None, **k):
        assert entity.is_inside(*self.mouse, method=method)
        if self.text().startswith('Open'):
            self.clicks.append(self.mouse)
            if self.opens:
                self.shut = False
            return True
        return False

    def door_walker(self):
        w = Walker(self.app, [(0, 2, 0)], cm=open_field())
        w.door_entity((4, 2, 0), (3, 2, 0))
        return w

    def check(self, w, frames, pos=(4, 2, 0), nxt=(3, 2, 0), probe=False):
        for _ in range(frames):
            self.now += 0.5
            w.check_door(pos, nxt, probe=probe)
            if w.door_open or w.door_blind or w.failed or \
                    (probe and w.probe is None):
                break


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


class TestCheckDoor(Screen):

    def test_opens_the_gate_by_its_edge_then_checks_before_walking(self):
        w = self.door_walker()
        self.check(w, 40)
        self.assertEqual(len(self.clicks), 1)
        self.assertTrue(GATE[0] <= self.clicks[0][0] <= GATE[1])
        self.assertFalse(self.shut)
        # "Open" gone: probably open, walked through to check; never
        # called open on the strength of one hover
        self.assertIsNone(w.door_open)
        self.assertEqual(w.door_blind, ((4, 2, 0), (3, 2, 0)))
        self.assertIsNone(w.failed)

    def test_still_saying_open_after_clicking_is_a_failure(self):
        w = self.door_walker()
        self.check(w, 40)
        self.shut = True
        w.door_blind = None
        w.door_clicked_at = self.now
        self.now += Walker.DOOR_OPEN_SECONDS
        hovers = 0
        key = ((4, 2, 0), (3, 2, 0))
        while not w.door_failures.get(key) and w.door_blind is None and \
                hovers < 20:
            self.now += 0.5
            w.check_door((4, 2, 0), (3, 2, 0))
            hovers += 1
        # the far band finds the gate still shut: a failure, not "open"
        self.assertIsNone(w.door_blind)
        self.assertEqual(w.door_failures[key], 1)
        self.assertIsNone(w.failed)

    def test_gate_that_will_not_open_gives_up(self):
        self.opens = False
        w = self.door_walker()
        self.check(w, 80)
        self.assertIn("won't open", w.failed)
        self.assertEqual(len(self.clicks), Walker.MAX_DOOR_FAILURES)

    def test_close_on_the_edge_is_open(self):
        w = self.door_walker()
        type(self.app.client.mouse_options).state = mock.PropertyMock(
            return_value='Close Door')
        self.check(w, 10)
        self.assertEqual(w.door_open, ((4, 2, 0), (3, 2, 0)))
        self.assertEqual(self.clicks, [])

    def test_mouse_text_waits_for_the_hover_to_settle(self):
        w = self.door_walker()
        self.now += 0.5
        w.check_door((4, 2, 0), (3, 2, 0))  # moves the mouse
        moved = self.mouse
        w.check_door((4, 2, 0), (3, 2, 0))  # same instant: no reading
        self.assertEqual(self.mouse, moved)
        self.assertEqual(self.clicks, [])
        self.assertEqual(w.door_hovers, 0)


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
        self.steps(w, 1)
        self.assertEqual(w.clicks, 1)
        self.pos = (6, 2, 0)  # stopped short on the route: a gate?
        for _ in range(6):
            self.steps(w, 1)
            if w.probe:
                break
        self.assertEqual(w.probe, ((6, 2, 0), (7, 2, 0)))
        self.assertEqual(w.clicks, 1)
        # east of us: the gate is drawn just east of the edge
        global GATE
        old, GATE = GATE, (426, 432)  # our tile 340-420
        try:
            for _ in range(40):
                self.steps(w, 1)
                if w.clicks > 1:
                    break
        finally:
            GATE = old
        self.assertEqual(len(self.clicks), 1)
        self.assertIsNone(w.probe)
        self.assertEqual(w.clicks, 2)  # walked on

    def test_probe_finding_nothing_walks_on(self):
        w = Walker(self.app, [(12, 2, 0)], cm=open_field())
        w.door_entity((6, 2, 0), (7, 2, 0))
        w.probe = ((6, 2, 0), (7, 2, 0))
        self.shut = False
        self.check(w, 40, pos=(6, 2, 0), nxt=(7, 2, 0), probe=True)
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
