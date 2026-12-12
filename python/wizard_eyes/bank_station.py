"""Working at a bank: what every bot that stands at a bank needs.

Finds the nearest bank (or travels to one with :class:`BankTrip`), opens it
with an expectation, enters the Bank PIN, switches the withdraw mode,
deposits, closes it, and collects Grand Exchange purchases from it. Bots
keep only their own business: what to withdraw, and what to do with it.

    station = BankStation(app, teleports=args.teleports)

    # update(), after the gauges, game screen, mouse text and bank:
    if not station.update():
        return                      # no bank yet (travelling, GPS, ...)

    # action():
    if station.busy():              # travelling, PIN, collecting
        return
    if station.closing():           # bank still drawn just after closing
        return
    if not client.bank.open and want_bank:
        station.open_step()
    ...
    station.close()

Expectations: the bank opens within ``open_seconds`` of the first try
(else the bot stops and says what the mouse showed); the collection box
opens within a few seconds of "Collect" and empties after "Bank" (else
that collect is given up until the next one is due); a PIN that doesn't
work stops the bot (never retried).
"""
from random import random
from typing import Optional, Sequence

from .bank_pin import BankPinEntry
from .game_entities.entity import GameEntity
from .interactions import UseOption
from .navigation.banks import BankTrip, nearest_bank
from .navigation.map_labels import is_wall

BANK_RADIUS = 12
"""Banks further than this aren't on screen."""
OPEN_SECONDS = 10.0
"""From the first try at opening the bank to it being open; past that,
stop and say what's in the way (e.g. the Bank PIN prompt)."""
SLOW_OPEN_SECONDS = 60.0
"""The same on a slow client (one frame there can take 20 s+)."""
OPEN_FRAMES = 5
"""...and at least this many frames since the first try, so a single slow
frame (moving the mouse onto the booth) can't use up the budget."""
CLOSE_SECONDS = 1.2
"""Just after closing, the bank is still drawn: anything clicked lands on
the ground behind it."""

BANK_NAMES = ['Bank booth', 'Bank chest', 'Banker', 'Bank table',
              'Open chest', 'Bank counter']
"""What the mouse text may call a bank (for "Collect")."""
COLLECT_OPEN_SECONDS = 5.0
COLLECT_EMPTY_SECONDS = 3.0


class BankStation:
    """A bot's bank: see the module's docstring.

    :param teleports: what a :class:`BankTrip` may use when no bank is near.
    :param walls: counters too (Grand Exchange): clicked on their edge.
    :param slow: a slow client (longer open budget).
    :param collect_every: minutes between Grand Exchange collects (0:
        never)."""

    def __init__(self, app, teleports: Sequence[str] = (),
                 walls: bool = False, slow: bool = False,
                 collect_every: float = 0.0, radius: int = BANK_RADIUS):
        self.app = app
        self.client = app.client
        self.teleports = tuple(teleports)
        self.walls = walls
        self.open_seconds = SLOW_OPEN_SECONDS if slow else OPEN_SECONDS
        self.collect_every = collect_every
        self.radius = radius
        self.next_collect_at = 0.0
        self.on_collected = None
        """Called with the collection box once it's been read (a bot's own
        bookkeeping of its offers)."""
        self.reset()

    def reset(self):
        """Forget the bank and anything half done (after a login, a meeting
        or a move: we may be somewhere else)."""
        self.entity: Optional[GameEntity] = None
        self.thing = None
        """The map object or banker (its name, for the log)."""
        self.wall: Optional[int] = None
        """The side of its tile the bank is on, if it's a wall (counter)."""
        self.route: Optional[BankTrip] = None
        self.walk_seconds = 0.0
        """Extra time to allow for the game to walk us to the bank."""
        self.opening_since: Optional[float] = None
        self.opening_frame = 0
        self.pin_entry: Optional[BankPinEntry] = None
        self.pin_checked = False
        self.collect: Optional[dict] = None
        self.last_closed_at = -float('inf')

    # ------------------------------------------------------------ finding
    def update(self) -> bool:
        """Per frame, after the gauges, game screen and bank: find the bank
        or keep travelling to one. True once the bank's entity is known (and
        updated)."""
        if self.entity is None:
            gps = self.client.gauges.minimap.gps
            pos = tuple(gps.get_coordinates())
            if pos == (-1, -1, -1):
                self.app.msg.append('GPS not available')
                return False
            if self.route is not None:
                self.route.update()
                return False
            found = nearest_bank(self.app, pos, self.radius,
                                 walls=self.walls)
            if found is None:
                self.client.logger.info(f'No bank near {pos}')
                self.route = BankTrip(self.app, self.teleports,
                                      walls=self.walls)
                return False
            self.thing, self.entity = found
            self.wall = self.thing.orientation if is_wall(self.thing) \
                else None
            self.client.logger.info(f'Found bank: {self.thing}')
        self.app._update_game_entities(self.entity)
        return True

    def move(self):
        """Go to ANOTHER bank (a teleport, see :class:`BankTrip` ``move``)."""
        self.client.logger.info('Moving to another bank')
        self.reset()
        self.route = BankTrip(self.app, self.teleports, walls=self.walls,
                              move=True)

    def route_step(self) -> Optional[bool]:
        """Travelling to a bank, one step per frame: None on the way, True
        there, False if it failed (the bot is stopped, with why)."""
        result = self.route.step()
        if result is None:
            self.app.msg.append('going to a bank')
            return None
        if result:
            self.entity = self.route.entity
            self.thing = self.route.obj
            self.walk_seconds = self.route.seconds_left
            self.wall = self.route.wall
            self.client.logger.info(f'At bank {self.route.obj}')
        else:
            self.client.logger.error(
                f'Could not get to a bank: {self.route.failed}; stopping')
            self.app.continue_ = False
        self.route = None
        return result

    def run_seconds(self) -> float:
        """Time to run to the bank (0 next to it)."""
        mm = self.client.gauges.minimap
        dist = mm.distance_between(
            mm.gps.get_coordinates(), self.entity.get_global_coordinates())
        return max(0, dist - 2) * .3

    def bbox(self):
        """Where to click the bank: for a wall, a strip along its edge of
        the tile (the rest of the tile is floor)."""
        x1, y1, x2, y2 = self.entity.get_bbox()
        if self.wall is None:
            return x1, y1, x2, y2
        dx, dy = (x2 - x1) // 5, (y2 - y1) // 5
        return {
            0: (x1 - dx, y1 + dy, x1 + dx, y2 - dy),  # west
            1: (x1 + dx, y1 - dy, x2 - dx, y1 + dy),  # north
            2: (x2 - dx, y1 + dy, x2 + dx, y2 - dy),  # east
            3: (x1 + dx, y2 - dy, x2 - dx, y2 + dy),  # south
        }[self.wall]

    # --------------------------------------------------------------- busy
    def busy(self) -> bool:
        """One step of whatever is under way (travelling, the PIN, a
        collect): True if the frame was used."""
        if self.route is not None:
            self.route_step()
            return True
        if not self.pin_checked:
            # a PIN prompt left open from before would cover the bank
            self.pin_checked = True
            if self.check_pin():
                return True
        if self.pin_step():
            return True
        if self.collect is not None:
            self.opening_since = None
            self.collect_step()
            return True
        return False

    def closing(self) -> bool:
        """The bank was closed a moment ago but is still drawn."""
        if self.client.bank.open and \
                self.client.time - self.last_closed_at < CLOSE_SECONDS:
            self.app.msg.append('waiting for bank to close')
            return True
        return False

    def since_closed(self) -> float:
        return self.client.time - self.last_closed_at

    # -------------------------------------------------------------- the PIN
    def check_pin(self) -> bool:
        """If the Bank PIN prompt is showing, start entering the stored PIN
        (see :mod:`wizard_eyes.bank_pin`). True if it is."""
        if self.pin_entry is None and self.client.bank.pin_requested():
            self.pin_entry = BankPinEntry(self.client)
        return self.pin_entry is not None

    def pin_step(self) -> bool:
        """Entering the PIN: True while busy (the frame is used)."""
        if self.pin_entry is None:
            return False
        result = self.pin_entry.step()
        if result is None:
            self.app.msg.append('entering Bank PIN')
            return True
        self.pin_entry = None
        if result is False:
            # no PIN stored, or it didn't work: never retry by itself
            self.collect = None
            self.app.continue_ = False
            return True
        # PIN in: whatever we were opening opens now, give it a moment
        self.opening_since = None
        return True

    # ------------------------------------------------------------ opening
    def not_opening(self) -> bool:
        """Expectation: the bank opens within ``open_seconds`` (and
        :data:`OPEN_FRAMES` frames) of the first try. If not, stop and say
        why (no endless hovering). True if the frame was used."""
        now = self.client.time
        if self.opening_since is None:
            # (0 next to it)
            self.opening_since = now + max(self.walk_seconds,
                                           self.run_seconds() * 2)
            self.walk_seconds = 0.0
            self.opening_frame = self.app.frame_number
            return False
        if self.check_pin():
            return True
        frames = self.app.frame_number - self.opening_frame
        if now - self.opening_since < self.open_seconds or \
                frames < OPEN_FRAMES:
            return False
        self.client.logger.error(
            f'Bank not open after {now - self.opening_since:.0f}s '
            f'({frames} frames) of trying '
            f'(mouse text {self.client.mouse_options.state!r}); stopping')
        self.app.continue_ = False
        return True

    def open_step(self):
        """Open the bank: one step per frame. Collects from the Grand
        Exchange first when that's due, and deals with a collection box
        left open over the booth."""
        if self.collect_due() and not self.entity.clicked:
            self.collect_step()
            return
        if self.collection_box_open():
            self.collect_step()
            return
        if self.not_opening():
            return
        if self.entity.clicked:
            self.app.msg.append('waiting bank open')
            return
        if self.app._click_entity(self.entity, .6, 1.2, '[Bb]ank|[Uu]se',
                                  method=self.bbox):
            self.entity.add_timeout(.7 + random() * .6 + self.run_seconds())
        self.app.msg.append('opening bank')

    def opened(self):
        """Call every frame the bank is open (the open expectation is
        met)."""
        self.opening_since = None

    def stop_opening(self):
        """Doing something else for now: the open budget starts again at the
        next try."""
        self.opening_since = None

    # ------------------------------------------------------- with it open
    def close(self):
        self.client.bank.close()
        self.last_closed_at = self.client.time

    def select_mode(self, button) -> bool:
        """Make sure a withdraw-mode button (``bank.withdraw_x`` /
        ``bank.withdraw_all``) is selected, one step per frame: True once
        it is."""
        if button.state.endswith('selected'):
            return True
        if button.clicked:
            self.app.msg.append(f'waiting select {button.name}')
        else:
            button.click(pause_before_click=True)
            self.client.screen.mouse_away_object(button)  # no hover state
            button.add_timeout(.8 + random() * .6)
            self.app.msg.append(f'clicking {button.name}')
        return False

    def deposit_inventory(self):
        """Click "Deposit inventory" (once; it's in hand until it clears)."""
        button = self.client.bank.button('deposit_inventory')
        if not button.clicked:
            button.click(tmin=1.5, tmax=2.2, pause_before_click=True)
        self.app.msg.append('depositing everything')

    # ---------------------------------------------------------- collecting
    def collect_due(self) -> bool:
        return bool(self.collect_every) and \
            self.client.time >= self.next_collect_at

    def collect_soon(self):
        """Collect at the next bank visit (offers may have been placed)."""
        self.next_collect_at = 0.0

    def collection_box_open(self) -> bool:
        """The collection box is open (it covers the bank booth): deal with
        it first (collect anything waiting, close it)."""
        cb = self.client.collection_box
        cb.update()
        return cb.open

    def collect_step(self) -> bool:
        """Collect Grand Exchange purchases and money to the bank via the
        bank's "Collect" option. One step per frame; True while busy.

        Expectations: the collection box opens within a few seconds of
        using Collect, and after clicking "Bank" the collect boxes are
        empty within a few seconds. Any mismatch is logged, the box closed
        and the next attempt left to the next interval (no blind
        retries)."""
        cb = self.client.collection_box
        c = self.collect
        now = self.client.time

        def finish(message, ok=True, none_left=False):
            log = self.client.logger.info if ok else \
                self.client.logger.warning
            log(f'Collect: {message}')
            if cb.open:
                self.client.screen.press_key('esc')
            self.collect = None
            # no offers at all: nothing can come until the next GE visit
            self.next_collect_at = float('inf') if none_left else \
                now + self.collect_every * 60
            self.last_closed_at = now
            return True

        def seen():
            if self.on_collected is not None:
                self.on_collected(cb)

        if c is None:
            self.collect = c = dict(
                step='use', started=now,
                use=UseOption(self.app, self.entity, 'Collect', BANK_NAMES))
            # already open (e.g. it opened once a PIN was entered, or was
            # left open): no need to use the booth
            cb.update()
            if cb.open:
                c['step'], c['at'] = 'open', now

        if c['step'] == 'use':
            result = c['use'].step()
            if result is None:
                self.app.msg.append('collect: using Collect on the bank')
                return True
            if result is False:
                return finish("couldn't use Collect on the bank", ok=False)
            # from a distance, it opens once we've walked there
            c['step'], c['at'] = 'open', now + self.walk_seconds
            self.walk_seconds = 0.0
            return True

        cb.update()
        if c['step'] == 'open':
            if not cb.open:
                if self.check_pin():
                    c['at'] = now  # the box opens once the PIN is in
                    return True
                if now - c['at'] > COLLECT_OPEN_SECONDS:
                    return finish('collection box did not open', ok=False)
                self.app.msg.append('collect: waiting for the collection box')
                return True
            self.client.logger.info(f'Collect: {cb}')
            seen()
            if not cb.collectable:
                return finish('nothing to collect', none_left=all(
                    s.status == 'empty' for s in cb.slots))
            x1, y1, x2, y2 = cb.bank_button
            self.client.screen.click_aoi(x1 + 4, y1 + 3, x2 - 4, y2 - 3,
                                         pause_before_click=True)
            c['step'], c['at'] = 'collected', now
            return True

        if c['step'] == 'collected':
            if cb.open and not cb.collectable:
                seen()
                return finish('collected to the bank', none_left=all(
                    s.status == 'empty' for s in cb.slots))
            if now - c['at'] > COLLECT_EMPTY_SECONDS:
                return finish(f'items still there after clicking Bank '
                              f'({cb}); bank full?', ok=False)
            self.app.msg.append('collect: waiting for items to go')
            return True
        return False
