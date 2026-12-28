"""Shop window: found by its anchor, stock read per slot; ShopBuy's checks.
NPC id labels found on screen."""
import logging
from unittest import TestCase, mock

import numpy

from wizard_eyes import shop
from wizard_eyes.game_objects.bank import quantity
from wizard_eyes.navigation import labelled_npc

from tests.unit.test_bank_quantity import FONT, YELLOW

RNG = numpy.random.default_rng(3)
ANCHOR = RNG.integers(0, 255, (23, 79, 3), dtype=numpy.uint8)


def canvas(h=700, w=1100):
    img = numpy.empty((h, w, 4), dtype=numpy.uint8)
    img[:] = (50, 61, 69, 255)
    return img


def draw_digits(img, text, x, y):
    for ch in text:
        g = FONT[ch]
        img[y:y + g.shape[0], x:x + g.shape[1], :3][g] = YELLOW
        x += g.shape[1] + 2


class FakeScreen:
    def __init__(self):
        self.mouse_xy = (0, 0)
        self.clicks = []

    def click_aoi(self, x1, y1, x2, y2, click=True, **kw):
        self.mouse_xy = ((x1 + x2) // 2, (y1 + y2) // 2)
        if click:
            self.clicks.append(self.mouse_xy)


class FakeClient:
    def __init__(self, img):
        self.original_img = img
        self.img = img
        self.screen = FakeScreen()
        self.mouse_options = mock.Mock(state='')
        self.logger = logging.getLogger('test')

    def globalise(self, *box):
        return box


def open_shop(stocks, at=(300, 500)):
    img = canvas()
    x, y = at
    img[y:y + ANCHOR.shape[0], x:x + ANCHOR.shape[1], :3] = ANCHOR
    for i, n in enumerate(stocks):
        sx = x + shop.FIRST_SLOT[0] + shop.PITCH * i
        sy = y + shop.FIRST_SLOT[1]
        draw_digits(img, n, sx + 1, sy)
    return img


class ShopTest(TestCase):
    def setUp(self):
        p = mock.patch.object(shop, 'template', return_value=ANCHOR)
        p.start()
        self.addCleanup(p.stop)
        q = mock.patch.dict(quantity._digits, FONT, clear=True)
        q.start()
        self.addCleanup(q.stop)

    def test_found_and_stock_read(self):
        client = FakeClient(open_shop(['800', '750', '3']))
        s = shop.Shop(client)
        self.assertTrue(s.update())
        self.assertEqual(s.origin, (300, 500))
        self.assertEqual([s.stock(i) for i in range(3)], [800, 750, 3])
        self.assertIsNone(s.stock(3))

    def test_not_open(self):
        s = shop.Shop(FakeClient(canvas()))
        self.assertFalse(s.update())
        self.assertIsNone(s.stock(0))

    def test_moved_window_found_again(self):
        client = FakeClient(open_shop(['800']))
        s = shop.Shop(client)
        s.update()
        client.original_img = client.img = open_shop(['800'], at=(200, 450))
        self.assertTrue(s.update())
        self.assertEqual(s.origin, (200, 450))

    def test_second_row_unknown(self):
        s = shop.Shop(FakeClient(open_shop([])))
        s.update()
        with self.assertRaises(ValueError):
            s.icon_box(shop.COLUMNS)

    def test_buy_text(self):
        names = ['Water-filled vial pack']
        self.assertTrue(shop.buy_text(
            'Buy 50 | Water-filled vial pack / 5 more options', names))
        self.assertFalse(shop.buy_text('Buy 50 | Vial of water', names))
        self.assertFalse(shop.buy_text('Value | Water-filled vial pack',
                                       names))
        # name unread (live, the mixer's colours): the buy still counts
        self.assertTrue(shop.buy_text('Buy50 3moreoptions |  |  |  | ',
                                      names))
        self.assertFalse(shop.buy_text('Value |  | ', names))


class ShopBuyTest(TestCase):
    names = ['Water-filled vial pack']

    def setUp(self):
        for p in (mock.patch.object(shop, 'template', return_value=ANCHOR),
                  mock.patch.dict(quantity._digits, FONT, clear=True)):
            p.start()
            self.addCleanup(p.stop)
        self.now = [1000.0]
        t = mock.patch.object(shop.time, 'time', lambda: self.now[0])
        t.start()
        self.addCleanup(t.stop)
        self.client = FakeClient(open_shop(['800', '750']))
        self.app = mock.Mock(client=self.client)
        self.shop = shop.Shop(self.client)
        self.shop.update()

    def run_steps(self, buy, n, dt=0.3):
        for _ in range(n):
            r = buy.step()
            if r is not None:
                return r
            self.now[0] += dt
        return None

    def test_buys_when_text_names_item_and_stock_drops(self):
        buy = shop.ShopBuy(self.app, self.shop, 1, self.names)
        self.client.mouse_options.state = 'Buy 50 | Water-filled vial pack'
        self.assertIsNone(self.run_steps(buy, 3))
        self.assertEqual(len(self.client.screen.clicks), 1)
        self.client.original_img = self.client.img = open_shop(['800', '723'])
        self.assertTrue(self.run_steps(buy, 3))
        self.assertEqual((buy.before, buy.after), (750, 723))

    def test_wrong_text_never_clicks(self):
        buy = shop.ShopBuy(self.app, self.shop, 1, self.names)
        self.client.mouse_options.state = 'Buy 50 | Vial'
        self.assertFalse(self.run_steps(buy, 20))
        self.assertEqual(self.client.screen.clicks, [])

    def test_stock_unchanged_fails_after_two_clicks(self):
        buy = shop.ShopBuy(self.app, self.shop, 1, self.names)
        self.client.mouse_options.state = 'Buy 50 | Water-filled vial pack'
        self.assertFalse(self.run_steps(buy, 60))
        self.assertEqual(len(self.client.screen.clicks), 2)
        self.assertIn('stayed at 750', buy.failed)


class LabelTest(TestCase):
    def test_label_found_among_white_noise(self):
        label = numpy.zeros((10, 28), dtype=numpy.uint8)
        label[RNG.random((10, 28)) > .6] = 255
        img = canvas()
        img[100:110, 400:428, :3][label > 0] = 255
        # other white writing
        img[300:310, 50:78, :3][RNG.random((10, 28)) > .6] = 255
        self.assertEqual(labelled_npc.find_label(img, label), (400, 100))
        self.assertIsNone(labelled_npc.find_label(canvas(), label))


class OptionOnTest(TestCase):
    def test_garbled_option_still_read(self):
        from wizard_eyes.inventory_use import option_on
        names = ['Water-filled vial pack']
        # read live on vm10 2026-12-28
        self.assertTrue(option_on(
            'Opentionseopl43mo |  | Water-filledvialpack', 'Open', names))
        self.assertFalse(option_on(
            'Use 2moreoptions |  | Coins', 'Open', names))
        self.assertFalse(option_on(
            'Use 2moreoptions |  | Vialofwater', 'Open', names))
        self.assertTrue(option_on('Open 3moreoptions |  |  | ', 'Open',
                                  names))


class HopNowTest(TestCase):
    def test_done_when_the_hop_count_moves(self):
        from wizard_eyes.world_hop import HopNow
        hops = mock.Mock(on=True, hops=3, failures=0)
        hop = HopNow(hops)
        hops.schedule.assert_called_once_with(0)
        self.assertIsNone(hop.step())
        hops.hops = 4
        self.assertTrue(hop.step())

    def test_gave_up(self):
        from wizard_eyes.world_hop import HopNow
        hops = mock.Mock(on=True, hops=3, failures=1)
        hop = HopNow(hops)
        hops.failures = 2
        self.assertFalse(hop.step())
        self.assertIn('gave up', hop.failed)
