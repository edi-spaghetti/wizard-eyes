import random
from unittest import TestCase, mock

from wizard_eyes.navigation import walker as walker_module
from wizard_eyes import item_teleport
from wizard_eyes.icon_teleport import IconTeleport
from wizard_eyes.item_teleport import ItemTeleport
from wizard_eyes.navigation.banks import BankTrip
from wizard_eyes.navigation.collision_map import STEPS, CollisionMap
from wizard_eyes.navigation import map_labels
from wizard_eyes.navigation.npc_map import NPCMap
from wizard_eyes.navigation.object_map import MapObject
from wizard_eyes.navigation.walker import Walker, in_view
from wizard_eyes.teleports import Teleports


def inside(x, y):
    return 0 <= x < 20 and 0 <= y < 20


def open_field():
    """20x20 open tiles, as a collision map without a data file."""
    cm = object.__new__(CollisionMap)
    cm.mask = lambda x, y, z: sum(
        bit for bit, dx, dy in STEPS
        if inside(x, y) and inside(x + dx, y + dy))
    cm.door_mask = lambda x, y, z: 0
    return cm


class Base(TestCase):

    def setUp(self):
        self.app = mock.MagicMock()
        self.app.msg = []
        self.pos = (2, 2, 0)
        mm = self.app.client.gauges.minimap
        mm.gps.get_coordinates.side_effect = lambda **k: self.pos
        mm.get_bbox.return_value = (0, 0, 150, 150)
        mm.orb_xy, mm.safe_radius, mm.tile_size = (75, 75), 65, 4
        mm.flag_offset.return_value = None  # no flag seen
        self.now = 1000.0
        mock.patch.object(walker_module.time, 'time',
                          side_effect=lambda: self.now).start()
        self.addCleanup(mock.patch.stopall)

    def steps(self, thing, n):
        result = None
        for _ in range(n):
            self.now += 0.5
            result = thing.step()
            if result is not None:
                break
        return result


class TestWalker(Base):

    def test_arrives(self):
        w = Walker(self.app, [(10, 10, 0), (19, 2, 0)], cm=open_field())
        self.assertIsNone(self.steps(w, 1))
        self.assertEqual(w.target, (10, 10, 0))
        self.assertEqual(w.clicks, 1)
        self.pos = (10, 10, 0)
        self.assertTrue(self.steps(w, 10))

    def test_already_there(self):
        w = Walker(self.app, [self.pos], cm=open_field())
        self.assertTrue(self.steps(w, 10))
        self.assertEqual(w.clicks, 0)

    def test_gives_up_when_not_moving(self):
        w = Walker(self.app, [(10, 10, 0)], cm=open_field())
        self.assertIs(self.steps(w, 100), False)
        # the first stop short is clicked again (the click may have landed
        # short), then each failure has had one click
        self.assertLessEqual(w.clicks, Walker.MAX_FAILURES + 1)
        self.assertTrue(w.failed)

    def test_off_course_corrected_without_stopping(self):
        # 2026-12-29 (user): off course with nothing known in the way is
        # clicked again at once from where we are, no stop
        w = Walker(self.app, [(12, 2, 0)], cm=open_field())
        self.steps(w, 1)
        self.pos = (0, 13, 0)  # off route and further away, moving
        self.steps(w, 1)
        self.assertEqual(w.corrections, 0)  # one reading could be a slip
        self.pos = (0, 14, 0)
        self.steps(w, 1)
        self.assertEqual(w.corrections, 1)
        self.assertFalse(w.settling)
        self.steps(w, 1)
        self.assertEqual(w.clicks, 2)
        self.assertFalse(w.settling)

    def test_stops_once_corrections_run_out(self):
        w = Walker(self.app, [(12, 2, 0)], cm=open_field())
        self.steps(w, 1)
        far = [(x, y, 0) for y in range(13, 20) for x in (0, 1)]
        for t in far + far[::-1] + far:
            self.pos = t  # wandering about far off our way, moving
            self.steps(w, 1)
            if w.settling:
                break
        self.assertEqual(w.corrections, Walker.MAX_CORRECTIONS)
        self.assertTrue(w.settling)
        self.assertEqual(w.failures, 1)

    def test_gives_up_without_path_or_position(self):
        w = Walker(self.app, [(90, 90, 0)], cm=open_field())
        self.assertIs(self.steps(w, 2), False)
        self.pos = (-1, -1, -1)
        w = Walker(self.app, [(5, 5, 0)], cm=open_field())
        self.assertIs(self.steps(w, 100), False)


    def test_done_ends_the_walk_while_moving(self):
        seen = []
        w = Walker(self.app, [(18, 2, 0)], cm=open_field(),
                   done=lambda: bool(seen))
        self.steps(w, 1)
        self.pos = (6, 2, 0)
        self.assertIsNone(self.steps(w, 1))
        seen.append(1)
        self.pos = (8, 2, 0)
        self.assertTrue(self.steps(w, 1))
        self.assertEqual(w.clicks, 1)

    def test_done_not_believed_through_a_wall(self):
        cm = open_field()
        w = Walker(self.app, [(6, 2, 0)], cm=cm, done=lambda: True)
        w.target = (6, 2, 0)
        cm.find_path = lambda *a, **k: None
        self.assertFalse(w.close_enough(self.pos))
        cm.find_path = lambda *a, **k: [self.pos] * 30
        self.assertFalse(w.close_enough(self.pos))

    def test_already_close_enough_needs_no_click(self):
        w = Walker(self.app, [(6, 2, 0)], cm=open_field(),
                   done=lambda: True)
        self.assertTrue(self.steps(w, 1))
        self.assertEqual(w.clicks, 0)

    def test_spread_click_is_followed_to_its_end(self):
        w = Walker(self.app, [(12, 2, 0)], cm=open_field(), spread=4,
                   done=lambda: False)
        self.steps(w, 1)
        goal = w.expect.goal
        self.pos = (goal[0] - 2, 2, 0)
        self.steps(w, 1)
        self.assertEqual(w.clicks, 1)
        # never in view: keeps going to the exact tile
        for _ in range(30):
            self.pos = w.expect.goal if w.expect else self.pos
            if self.steps(w, 1):
                break
        self.assertTrue(w.arrived)

    def test_spread_varies_the_last_click(self):
        goals = set()
        for _ in range(60):
            w = Walker(self.app, [(12, 2, 0)], cm=open_field(), spread=4)
            self.steps(w, 1)
            goals.add(w.expect.goal[0])
        self.assertGreater(len(goals), 2)
        self.assertTrue(goals <= {8, 9, 10, 11, 12})


class TestInView(Base):

    def test_in_view(self):
        client = self.app.client
        client.get_bbox.return_value = (0, 0, 1000, 1000)
        client.game_screen.is_clickable.return_value = True
        entity = mock.MagicMock()
        for bbox, expected in (((450, 450, 530, 530), True),
                               ((150, 450, 230, 530), True),
                               ((450, 750, 530, 830), True),
                               ((150, 750, 230, 830), False),
                               ((750, 150, 830, 230), False),
                               (None, False)):
            entity.get_bbox.return_value = bbox
            self.assertIs(in_view(client, entity), expected)
        entity.get_bbox.return_value = (450, 450, 530, 530)
        client.game_screen.is_clickable.return_value = False
        self.assertFalse(in_view(client, entity))


class TestBankTrip(Base):

    def setUp(self):
        super().setUp()
        self.obj = mock.MagicMock(x=11, y=10, plane=0, type=10,
                                  size=(1, 1), actions=['Bank'],
                                  spec=MapObject, id=1,
                                  names=['Bank booth'])
        self.obj.tile = (11, 10, 0)
        self.obj.distance.return_value = 1
        self.app.client.get_bbox.return_value = (0, 0, 1000, 1000)
        self.entity = \
            self.app.client.game_screen.create_game_entity.return_value
        self.entity.get_bbox.return_value = (900, 900, 980, 980)
        self.om = mock.MagicMock()
        self.om.find.return_value = [self.obj]
        self.om.interaction_tiles.return_value = [(10, 10, 0)]
        self.om.path_to.return_value = [(2, 2, 0), (10, 10, 0)]

    def route(self, teleports=()):
        return BankTrip(self.app, teleports, om=self.om, cm=open_field(),
                        rng=random.Random(1))

    def test_walks_then_has_entity(self):
        r = self.route()
        self.assertIsNone(self.steps(r, 3))
        self.assertIsNone(r.entity)
        self.pos = (10, 10, 0)
        self.assertTrue(self.steps(r, 10))
        self.assertIsNotNone(r.entity)
        self.assertIsNone(r.wall)

    def test_booth_in_view_is_enough(self):
        r = self.route()
        self.steps(r, 3)
        self.pos = (6, 6, 0)
        self.entity.get_bbox.return_value = (500, 500, 580, 580)
        self.assertTrue(self.steps(r, 1))
        self.assertIs(r.entity, self.entity)
        self.assertGreater(r.seconds_left, 0)

    def test_unreachable(self):
        self.om.interaction_tiles.return_value = [(90, 90, 0)]
        self.assertIs(self.steps(self.route(), 5), False)
        self.app.client.screen.click_aoi.assert_not_called()

    def test_unknown_or_unsupported_teleports(self):
        for name in ('nowhere', 'construction_cape_house'):
            with self.assertRaises(ValueError):
                self.route([name])

    def test_close_bank_is_walked_to(self):
        r = self.route(['strength_cape'])
        self.steps(r, 1)
        self.assertIsNone(r.tele)
        self.assertIsNotNone(r.walker)

    def test_move_teleports_away_from_a_close_bank(self):
        r = BankTrip(self.app, ['strength_cape'], om=self.om, cm=open_field(),
                     rng=random.Random(1), move=True)
        self.steps(r, 1)
        self.assertIsInstance(r.tele, IconTeleport)
        # every teleport failed: walk to the one here after all
        r.tele.failed = 'no'
        self.steps(r, 2)
        self.assertIsNone(r.tele)
        self.assertIsNotNone(r.walker)

    def test_teleports_then_walks(self):
        self.om.interaction_tiles.return_value = [(90, 90, 0)]
        r = self.route(['strength_cape'])
        self.steps(r, 1)
        self.assertIsInstance(r.tele, IconTeleport)
        r.tele = mock.MagicMock()
        r.tele.step.return_value = True
        self.om.interaction_tiles.return_value = [(10, 10, 0)]
        self.steps(r, 2)
        self.assertIsNotNone(r.walker)

    def test_each_teleport_tried_once(self):
        self.om.interaction_tiles.return_value = [(90, 90, 0)]
        r = self.route(['strength_cape', 'varrock_tablet'])
        tried = []
        for _ in range(2):
            self.steps(r, 1)
            tried.append(r.tele.method.key)
            r.tele.failed = 'no'
            self.steps(r, 1)
        self.assertEqual(sorted(tried), ['strength_cape', 'varrock_tablet'])
        self.assertIs(self.steps(r, 2), False)

    def test_bankers(self):
        npcs = NPCMap()
        self.assertTrue(npcs.find('banker'))
        self.assertEqual({n.wander for n in npcs.find('banker')}, {0})
        self.om.find.return_value = []
        home = npcs.find('banker')[0].tile
        found = map_labels.find_banks(home, 12, om=self.om, npcs=npcs)
        self.assertEqual(found[0].tile, home)
        upstairs = (home[0], home[1], 3)
        self.assertEqual(
            map_labels.find_banks(upstairs, 12, om=self.om, npcs=npcs), [])

    def test_counters_only_when_asked(self):
        self.obj.type = 0
        for walls in (True, False):
            found = map_labels.find_banks((11, 11, 0), 12, walls=walls,
                                          om=self.om, npcs=NPCMap())
            self.assertEqual(bool(found), walls)


class TestItemTeleport(Base):

    def setUp(self):
        super().setUp()
        self.inv = self.app.client.tabs.inventory
        self.inv.state = 'inventory_selected'
        self.icons = {str(i): mock.MagicMock(state='something')
                      for i in range(3)}
        self.inv.interface.icons = self.icons
        self.app.client.mouse_options.state = ''
        self.use = mock.patch.object(item_teleport, 'UseOption').start()
        self.use.return_value.step.return_value = True
        self.tele = ItemTeleport(
            self.app, Teleports().methods['strength_cape'])

    def run_to(self, state):
        for _ in range(10):
            self.steps(self.tele, 1)
            if self.tele.state == state:
                return
        self.fail(self.tele.state)

    def test_lands(self):
        self.app.client.mouse_options.state = 'Teleport | Strength cape(t)'
        self.run_to('leaving')
        self.pos = (2866, 3545, 0)
        self.assertTrue(self.steps(self.tele, 10))

    def test_wrong_landing(self):
        self.app.client.mouse_options.state = 'Teleport | Strength cape(t)'
        self.run_to('leaving')
        self.pos = (3000, 3000, 0)
        self.assertIs(self.steps(self.tele, 10), False)

    def test_does_not_move(self):
        self.app.client.mouse_options.state = 'Teleport | Strength cape(t)'
        self.run_to('leaving')
        self.assertIs(self.steps(self.tele, 100), False)

    def test_not_in_inventory(self):
        self.assertIs(self.steps(self.tele, 100), False)
        self.use.assert_not_called()


class TestJewellery(Base):
    """Jewellery: "Rub >" opens a submenu of destinations."""

    def setUp(self):
        super().setUp()
        inv = self.app.client.tabs.inventory
        inv.state = 'inventory_selected'
        inv.interface.icons = {'0': mock.MagicMock(state='something')}
        self.app.client.mouse_options.state = 'Wear | Ring of dueling(3)'
        self.sub = mock.patch.object(item_teleport, 'SubmenuOption').start()
        self.sub.return_value.step.return_value = True
        self.method = Teleports().methods['ring_of_dueling_castle_wars']

    def test_usable(self):
        usable = Teleports().usable()
        for key in ('ring_of_dueling_castle_wars', 'games_necklace_wintertodt',
                    'games_necklace_barbarian_outpost',
                    'ring_of_wealth_falador_park'):
            self.assertIn(key, usable)

    def test_worn_ring_of_wealth(self):
        from wizard_eyes.navigation.banks import make_teleport
        from wizard_eyes.worn_teleport import WornTeleport
        tele = make_teleport(
            self.app, Teleports().methods['ring_of_wealth_falador_park'])
        self.assertIsInstance(tele, WornTeleport)

    def test_submenu_then_lands(self):
        tele = ItemTeleport(self.app, self.method)
        for _ in range(20):
            self.steps(tele, 1)
            if tele.state == 'leaving':
                break
        args = self.sub.call_args[0]
        self.assertEqual((args[2], args[4]), ('Rub', 'Castle Wars'))
        self.pos = (2441, 3092, 0)
        self.assertTrue(self.steps(tele, 10))

    def test_wrong_destination_fails(self):
        tele = ItemTeleport(self.app, self.method)
        self.steps(tele, 20)
        self.pos = (3316, 3236, 0)      # (Emir's Arena)
        self.assertIs(self.steps(tele, 10), False)


class TestSubmenu(TestCase):
    """On a screenshot of LootGoblin50's "Rub >" on a Ring of dueling(3)
    (2026-12-14): menu at x 173-353, the submenu to its left."""

    def setUp(self):
        import os
        import cv2
        from wizard_eyes import submenu
        self.submenu = submenu
        path = os.path.join(os.path.dirname(__file__), '..', 'fixtures',
                            'submenu_rub.png')
        self.img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2BGRA)

    def test_found_with_its_lines(self):
        box = self.submenu.find_submenu(self.img, (173, 20, 353, 131))
        self.assertEqual(box, (49, 69, 169, 129))
        rows = self.submenu.submenu_lines(self.img, box)
        self.assertEqual(len(rows), 4)
        self.assertTrue(rows[1][1] <= 90 <= rows[1][3])     # Castle Wars

    def test_games_necklace_lines_cut_at_the_pitch(self):
        # Games necklace(2) (Castle Wars, 2026-12-14): a title bar above,
        # five lines whose tails touch ("Barbarian Outpost" / "Corporeal")
        import os
        import cv2
        path = os.path.join(os.path.dirname(__file__), '..', 'fixtures',
                            'submenu_rub_games.png')
        img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2BGRA)
        box = self.submenu.find_submenu(img, (178, 22, 362, 134))
        self.assertEqual(box, (47, 71, 173, 146))
        rows = self.submenu.submenu_lines(img, box)
        self.assertEqual(len(rows), 5)
        self.assertTrue(rows[1][1] <= 92 <= rows[1][3])   # Barbarian Outpost

    def test_sideways_then_clicks_the_choice(self):
        app = mock.MagicMock()
        client = app.client
        client.get_bbox.return_value = (0, 0, 369, 159)
        client.get_img_at.side_effect = lambda b, mode=None: \
            self.img[b[1]:b[3] + 1, b[0]:b[2] + 1]
        use = self.submenu.SubmenuOption(app, mock.MagicMock(), 'Rub',
                                         ['Ring of dueling(3)'], 'Castle Wars')
        use.state, use.menu, use.line = 'submenu', (173, 20, 353, 131), \
            (176, 70, 352, 84)
        with mock.patch.object(self.submenu, 'option_text', side_effect=[
                "Emir's Arena", 'Castle Wars', 'Ferox Enclave',
                'Fortis Colosseum']):
            self.assertTrue(use.step())
        x, y = client.screen.mouse_to.call_args[0]
        self.assertTrue(49 < x < 169 and 70 <= y <= 84)     # (sideways)
        x1, y1, x2, y2 = client.screen.click_aoi.call_args[0]
        self.assertTrue(84 <= y1 and y2 <= 99, (y1, y2))

    def test_no_submenu_tries_again_then_fails(self):
        app = mock.MagicMock()
        app.client.get_bbox.return_value = (0, 0, 369, 159)
        blank = self.img.copy()
        blank[:, :170] = 0
        app.client.get_img_at.side_effect = lambda b, mode=None: \
            blank[b[1]:b[3] + 1, b[0]:b[2] + 1]
        use = self.submenu.SubmenuOption(app, mock.MagicMock(), 'Rub',
                                         ['Ring of dueling(3)'], 'Castle Wars')
        use.state, use.menu, use.line = 'submenu', (173, 20, 353, 131), \
            (176, 70, 352, 84)
        use.tries = self.submenu.MAX_TRIES
        use.since -= 10
        self.assertIs(use.step(), False)
        app.client.screen.click_aoi.assert_not_called()


class TestFallback(Base):

    def test_fallback_after_every_teleport(self):
        om = mock.MagicMock()
        om.interaction_tiles.return_value = [(90, 90, 0)]
        om.path_to.return_value = None
        for seed in range(5):
            r = BankTrip(self.app, ['strength_cape', 'varrock_tablet'],
                         om=om, cm=open_field(), rng=random.Random(seed),
                         fallback=['ring_of_dueling_castle_wars',
                                   'games_necklace_wintertodt'])
            keys = [m.key for m in r.methods]
            self.assertEqual(sorted(keys[:2]),
                             ['strength_cape', 'varrock_tablet'])
            self.assertEqual(sorted(keys[2:]),
                             ['games_necklace_wintertodt',
                              'ring_of_dueling_castle_wars'])

    def test_fallback_must_be_usable(self):
        with self.assertRaises(ValueError):
            BankTrip(self.app, [], om=mock.MagicMock(), cm=open_field(),
                     fallback=['construction_cape_house'])
