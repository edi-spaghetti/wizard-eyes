"""Test a shop: find the shopkeeper by NPC id label, open the shop, buy from
one slot (left click: Buy 50 by the naughty profile), close it, then use
"Open" on every item pack bought. Stand near the shopkeeper first::

    venv\\Scripts\\python scripts\\shop_test.py --npc 8532 --name Jatix \\
        --slot 3 --item "Water-filled vial pack" --rounds 1

``--open ''`` skips opening. Reads only: ``--look`` opens the shop, logs
every slot's stock and stops.
"""
import random
import time

from wizard_eyes.application import Application
from wizard_eyes.inventory_use import UseEach
from wizard_eyes.navigation.labelled_npc import OpenShop
from wizard_eyes.shop import COLUMNS, Shop, ShopBuy


class Failed(Exception):
    pass


class ShopTest(Application):

    def create_parser(self):
        parser = super().create_parser()
        parser.add_argument('--npc', type=int, required=True,
                            help='NPC id (its RuneLite id label).')
        parser.add_argument('--name', required=True,
                            help="The shopkeeper's name (mouse text).")
        parser.add_argument('--slot', type=int, default=0)
        parser.add_argument('--item', default='',
                            help='Name of the item in --slot.')
        parser.add_argument('--rounds', type=int, default=1)
        parser.add_argument('--open', default='Open',
                            help="Option used on each item bought after "
                                 "closing the shop ('' for none).")
        parser.add_argument('--look', action='store_true')
        parser.add_argument('--only-open', action='store_true',
                            help='Skip the shop: just use --open on each '
                                 '--item in the inventory.')
        return parser

    def setup(self):
        self.args = getattr(self, 'args', None) or self.parse_args()
        self.client.tabs.inventory.auto_locate = True
        # 28 slots, item0..item27 (no templates: read by mouse text)
        self.client.tabs.inventory.interface \
            .create_template_groups_from_alpha_mapping([])
        # white option, yellow NPC name, orange item name
        self.client.mouse_options.add_colours('white', 'yellow', 'orange')
        self.shop = Shop(self.client)
        self.gen = self._run()

    @property
    def log(self):
        return self.client.logger

    def update(self):
        self.client.gauges.update()
        self.client.game_screen.update()
        self.client.mouse_options.update()
        self.client.tabs.update()

    def _wait(self, low, high=None):
        end = time.time() + (random.uniform(low, high) if high else low)
        while time.time() < end:
            yield

    def _do(self, part, what):
        while True:
            result = part.step()
            if result is False:
                raise Failed(f'{what}: {part.failed}')
            if result:
                return
            yield

    def _until(self, condition, seconds, what):
        end = time.time() + seconds
        while not condition():
            if time.time() > end:
                raise Failed(f'expected {what}')
            yield

    def _run(self):
        a = self.args
        for n in range(a.rounds):
            if a.only_open:
                yield from self._open_each(n)
                continue
            t0 = time.time()
            yield from self._do(OpenShop(self, self.shop, a.npc, [a.name]),
                                'opening the shop')
            self.log.info(f'SHOP TEST: open after {time.time() - t0:.1f} s '
                          f'at {self.shop.origin}')
            yield from self._wait(.6, 1.0)
            self.shop.update()
            stock = [self.shop.stock(i) for i in range(COLUMNS)]
            self.log.info(f'SHOP TEST: stock {stock}')
            if a.look:
                return
            buy = ShopBuy(self, self.shop, a.slot, [a.item])

            def bought():
                self.shop.update()
                return buy.step()
            yield from self._do(_Fn(bought, buy), 'buying')
            yield from self._wait(.5, 1.0)
            self.shop.close()
            yield from self._until(lambda: not self.shop.update(), 4,
                                   'the shop to close')
            if a.open:
                yield from self._open_each(n)

    def _open_each(self, n):
        a = self.args
        inv = self.client.tabs.inventory

        def inventory_open():
            if (inv.state or '').endswith('selected'):
                return inv.interface.located
            if inv.located and not inv.clicked:
                self._click_tab(inv)
            return False
        yield from self._until(inventory_open, 8, 'the inventory')
        yield from self._wait(.4, .8)
        use = UseEach(self, a.open, [a.item], keep=1)
        yield from self._do(use, f'{a.open} each')
        self.log.info(f'SHOP TEST: round {n + 1} done, {use.used} used')
        yield from self._wait(.8, 1.5)

    def action(self):
        try:
            next(self.gen)
        except StopIteration:
            self.log.info('SHOP TEST: ok')
            self.stop()
        except Failed as e:
            self.log.error(f'SHOP TEST: FAILED {e}')
            self.stop()


class _Fn:
    def __init__(self, fn, owner):
        self.fn, self.owner = fn, owner

    @property
    def failed(self):
        return self.owner.failed

    def step(self):
        return self.fn()


def main():
    app = ShopTest()
    app.setup()
    app.run()


if __name__ == '__main__':
    main()
