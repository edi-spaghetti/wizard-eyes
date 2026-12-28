"""World hops for any bot: every 1-3 hours (an account is logged out after
6 hours on one world), by one of two methods:

* ``command``: RuneLite's World Hopper chat command ``::hop N`` (handled by
  RuneLite itself, never sent to the game) to a world picked from the
  account's allowed list: plain worlds of its kind (members or free), in
  the UK or Germany, no activity worlds, never :data:`worlds.AVOID`; the
  quietest few, from Jagex's world list now when it can be read.
* ``switcher``: the game's World Switcher (logout tab), a random world star
  from its list.

Which method a bot uses is drawn at random once per account (user,
2026-12-12) and kept, like the allowed list, in the start-up check cache
(``config/checks.local.json``): set up once, not at every login. The list
is refreshed after :data:`LIST_DAYS`. ``--hop-method`` overrides the draw.

    hops = WorldHops(app)              # in setup(); args from add_args()
    hops.setup()
    # action(), when nothing is half done:
    if hops.step():                    # True while hopping (frame used)
        return
    # on_relogin():
    hops.reset()

Expectations: within :data:`LEAVE_SECONDS` of a ``::hop`` the game shows
its "Please wait..." box over the mouse options (then briefly "Loading -
please wait."; about 6 s in all, vm10 2026-12-13; the tabs and inventory
stay as they were), and once the box has gone and the game screen is back
the hop is done. The client dropping to the login screen = the hop failed
(the bot's own login check logs back in). No box in LEAVE_SECONDS: the
connection decides (:func:`worlds.game_server`, the game's own connection
read from the client process, compared with the world list's address for
the asked-for world): on that server = done, else RuneLite didn't take the
command. The connection is also read once at the end, for the log. A
switcher hop shows the clicked world selected. A hop not done in
:data:`HOP_SECONDS` is given up and tried again in 10-20 minutes.
"""
import logging
import random
import time
from argparse import BooleanOptionalAction
from typing import Callable, List, Optional

from . import login, startup_checks, worlds
from . import desktop
from .desktop import keyboard
from .game_objects.template import Template

logger = logging.getLogger('wizard_eyes.world_hop')

COMMAND, SWITCHER = 'command', 'switcher'
METHODS = (COMMAND, SWITCHER)

HOP_EVERY = (3600.0, 3 * 3600.0)
HOP_RETRY = (600.0, 1200.0)
HOP_SECONDS = 90.0
"""A hop that takes longer is given up: carry on working and try again
within HOP_RETRY (never 6 hours on one world)."""
LEAVE_SECONDS = 15.0
"""After ``::hop``: the game's "Please wait..." box has shown within this
long, or RuneLite didn't take the command."""
LOOK_SECONDS = 0.5
"""How often the screen is read while a ``::hop`` is under way (the box
shows for about 6 s)."""
FAILED_STATES = frozenset({'login', 'lobby', 'dialog', 'client_updated',
                           'gone', 'banned', 'members_world', 'eula'})
"""Login states (:func:`login.classify`) that mean a hop failed: the client
was put out of the game."""
KEY_DELAY = (0.08, 0.2)
"""Seconds between the command's keys: one key a frame at most, never a
sleep in the frame (the loop keeps going)."""

HOP_LOCATIONS = frozenset({1, 7})
"""The world list's location codes hopped to: UK, Germany (user,
2026-12-12: near, normal worlds)."""
LIST_DAYS = 1.0
CACHE_KEY = 'world_hops'

REGION_FILTER = '["UNITED_KINGDOM","GERMANY"]'
"""RuneLite World Hopper's region filter to match :data:`HOP_LOCATIONS`
(its sidebar and quick-hop; ``::hop`` and the game's switcher ignore it)."""


def add_args(parser):
    parser.add_argument(
        '--world-hops', action=BooleanOptionalAction, default=True,
        help='World hop every 1-3 hours (accounts are logged out after '
             '6 hours on one world).')
    parser.add_argument(
        '--first-hop', type=float, metavar='SECONDS',
        help='First world hop this long after starting (to test hops).')
    parser.add_argument(
        '--hop-every', type=float, metavar='SECONDS',
        help='Hop this often instead of every 1-3 hours (to test hops).')
    parser.add_argument(
        '--hop-method', choices=METHODS,
        help='How to hop: "command" (::hop to a chosen quiet world) or '
             '"switcher" (the game\'s World Switcher). Default: drawn at '
             'random once per account and kept.')


def allowed_worlds(members: bool, all_worlds: List[worlds.World],
                   locations=HOP_LOCATIONS) -> List[int]:
    """The worlds this account may hop to (any player count)."""
    return sorted(w.id for w in all_worlds
                  if w.plain(members) and w.id not in worlds.AVOID
                  and w.location in set(locations))


def account_setup(username: str, members: bool, method: Optional[str] = None,
                  locations=HOP_LOCATIONS, now: Optional[float] = None,
                  fetch: Callable = worlds.fetch,
                  rng: Optional[random.Random] = None) -> dict:
    """The account's hop set-up, from the cache or made now (and cached):
    ``{"method", "worlds", "at", "members", "locations"}``. ``worlds`` may
    be empty when the list couldn't be read (then only the switcher is
    used, and the list is tried again next start)."""
    now = time.time() if now is None else now
    rng = rng or random.Random()
    cache = startup_checks.load_cache()
    entries = cache.setdefault(CACHE_KEY, {})
    key = (username or '').lower()
    entry = dict(entries.get(key) or {})
    if entry.get('method') not in METHODS:
        entry['method'] = rng.choice(METHODS)
        logger.info(f'World hops: this account hops by '
                    f'{entry["method"]} (drawn, kept)')
    if method in METHODS:
        entry['method'] = method
    stale = (not entry.get('worlds')
             or now - entry.get('at', 0) > LIST_DAYS * 86400
             or entry.get('members') != members
             or sorted(entry.get('locations') or []) != sorted(locations))
    if stale:
        try:
            entry['worlds'] = allowed_worlds(members, fetch(), locations)
            entry.update(at=now, members=members,
                         locations=sorted(locations))
            logger.info(f'World hops: {len(entry["worlds"])} allowed worlds')
        except (OSError, ValueError) as e:
            logger.warning(f'World hops: world list not read ({e}); '
                           f'{len(entry.get("worlds") or [])} known')
            entry.setdefault('worlds', [])
    entries[key] = entry
    startup_checks.save_cache(cache)
    return entry


def pick_world(allowed: List[int], members: bool, avoid=(),
               fetch: Callable = worlds.fetch,
               rng: Optional[random.Random] = None) -> Optional[int]:
    """A quiet allowed world (one of the quietest few, by the list now), or
    any allowed one when the list can't be read; never one in ``avoid``."""
    rng = rng or random.Random()
    allowed_set = set(allowed) - set(avoid)
    try:
        now = [w for w in worlds.quiet_worlds(fetch(), members, avoid,
                                              HOP_LOCATIONS)
               if w.id in allowed_set]
        if now:
            return rng.choice(now[:worlds.QUIET_CHOICES]).id
    except (OSError, ValueError) as e:
        logger.info(f'World list not read ({e}): any allowed world')
    return rng.choice(sorted(allowed_set)) if allowed_set else None


def set_sidebar_filters(profile_path: str, members: bool) -> List[str]:
    """RuneLite World Hopper filters in a profile (RuneLite closed): the
    sidebar and quick-hop list match what the bots hop to."""
    from .runelite_profile import set_values
    return set_values(profile_path, {
        'worldhopper.subscriptionFilter': 'MEMBERS' if members else 'FREE',
        'worldhopper.regionFilter': REGION_FILTER,
    })


class WorldHops:
    """When and how a bot hops; see the module's docstring.

    Hooks (optional): ``can_hop()`` nothing half done (default: the bank
    is closed); ``open_tab(tab)`` how to open the logout tab (default a
    click); ``before_switch()`` before clicking World Switcher;
    ``slow_down(base, spread)`` extra waits on a slow client."""

    def __init__(self, app, can_hop: Optional[Callable[[], bool]] = None,
                 open_tab: Optional[Callable] = None,
                 before_switch: Optional[Callable] = None,
                 slow_down: Optional[Callable] = None):
        self.app = app
        self.client = app.client
        self.args = app.args
        self.can_hop = can_hop or (
            lambda: not self.client.bank.tabINF.state)
        self.open_tab = open_tab or app._click_tab
        self.before_switch = before_switch or (lambda: None)
        self.slow_down = slow_down or (lambda base=.2, spread=1.: None)
        self.loading_box: Callable[[], Optional[str]] = \
            lambda: self.client.mouse_options.system_message()
        """The game's loading box showing ('waiting' / 'loading') or None."""
        self.on = bool(getattr(self.args, 'world_hops', True))
        self.method = SWITCHER
        self.allowed: List[int] = []
        self.members = login.members()
        self.next_at = float('inf')
        self.current: Optional[int] = None
        self.hops = 0
        """Hops done this run (see :class:`HopNow`)."""
        self.failures = 0
        self._clear()

    def _clear(self):
        self.since: Optional[float] = None
        self.target = None              # switcher: the world star clicked
        self.world: Optional[int] = None    # command: the world asked for
        self.typing = ''
        self.key_at = 0.0
        self.sent_at: Optional[float] = None
        self.left = False
        self.looked_at = 0.0
        self.to_ip: Optional[str] = None    # the asked-for world's server

    def server(self) -> Optional[str]:
        """The game server the client is connected to now, or None."""
        try:
            pid = desktop.window_pid(self.client._win_handle)
        except Exception as e:     # window gone / platform call failed
            logger.debug(f'client pid not read: {e}')
            return None
        return worlds.game_server(pid) if pid else None

    # ------------------------------------------------------------ set-up
    def setup(self):
        """Once, in the bot's setup: the account's method and allowed list
        (cached), the logout tab's templates, the first hop's time."""
        if not self.on:
            return
        username = getattr(self.args, 'username', None) or ''
        entry = account_setup(username, self.members,
                              getattr(self.args, 'hop_method', None))
        self.method = entry['method']
        self.allowed = list(entry.get('worlds') or [])
        if self.method == COMMAND and not self.allowed:
            logger.warning('World hops: no allowed worlds known; using the '
                           'World Switcher this run')
            self.method = SWITCHER
        self.client.logger.info(f'World hops by {self.method}')
        log = self.client.tabs.logout
        log.auto_locate = True
        interface = log.interface
        for name, colour in (('logout', (255, 0, 0, 255)),
                             ('switch', (0, 255, 0, 255))):
            group = interface.create_template_group(name, colour, 1)
            interface.add_template_to_group(group, Template(name=name))
        self.schedule(getattr(self.args, 'first_hop', None))

    def schedule(self, wait: Optional[float] = None):
        if wait is None:
            wait = getattr(self.args, 'hop_every', None) or \
                random.uniform(*HOP_EVERY)
        self._clear()
        if not self.on:
            return
        self.next_at = time.time() + wait
        self.client.logger.info(f'Next world hop in {wait / 3600:.2f} hours')

    def reset(self):
        """After a login (the 6-hour count starts again)."""
        self.schedule()

    @property
    def hopping(self) -> bool:
        return self.since is not None

    def status(self) -> str:
        return f'world hop in: {(self.next_at - time.time()) / 3600:.1f} hours'

    # --------------------------------------------------------------- hops
    def step(self) -> bool:
        """One step of a world hop, if it's time for one: True while busy
        (the frame is used)."""
        now = time.time()
        if not self.on or now <= self.next_at or \
                (not self.hopping and not self.can_hop()):
            return False
        if self.since is None:
            self.since = now
        elif now - self.since > HOP_SECONDS:
            self.give_up('not done')
            return False
        if self.method == COMMAND:
            return self._command_step(now)
        return self._switcher_step()

    def give_up(self, why: str):
        self.failures += 1
        self.client.logger.warning(
            f'World hop ({self.method}, world {self.world or self.target}) '
            f'{why} after {time.time() - (self.since or time.time()):.0f}s; '
            f'trying again later')
        self.schedule(random.uniform(*HOP_RETRY))

    def _command_step(self, now: float) -> bool:
        msg = self.app.msg
        if self.world is None:
            self.world = pick_world(self.allowed, self.members,
                                    avoid=[w for w in (self.current, )
                                           if w])
            if self.world is None:
                self.give_up('found no world to hop to')
                return False
            try:
                self.to_ip = worlds.world_ip(self.world, worlds.fetch())
            except (OSError, ValueError):
                self.to_ip = None
            self.typing = f'::hop {self.world}'
            # Enter first: with Key Remapping the chat must be opened (else
            # the digits are F-key tab hotkeys); without it, an empty line
            self.client.screen.press_key('enter')
            self.key_at = now + random.uniform(*KEY_DELAY)
            msg.append(f'hopping to world {self.world}')
            return True
        if self.sent_at is None:
            if now >= self.key_at:
                if self.typing:
                    keyboard.write(self.typing[0])
                    self.typing = self.typing[1:]
                else:
                    self.client.screen.press_key('enter')
                    self.sent_at = now
                self.key_at = now + random.uniform(*KEY_DELAY)
            msg.append(f'typing ::hop {self.world}')
            return True
        if now - self.looked_at < LOOK_SECONDS:
            msg.append(f'waiting for world {self.world}')
            return True
        self.looked_at = now
        state = self.app.login_state()
        if state in FAILED_STATES:
            self.give_up(f'failed: the client went to the {state} screen')
            return False
        box = self.loading_box() if state == 'in_game' else None
        if box or state != 'in_game':
            self.left = True
            msg.append(f'hopping to world {self.world} ({box or state})')
            return True
        if self.left:
            self.done(f'World hop complete: world {self.world}'
                      f'{self._server_note()}')
            return True
        if now - self.sent_at <= LEAVE_SECONDS:
            msg.append(f'waiting for world {self.world}')
            return True
        # no loading box seen: the connection decides
        ip = self.server()
        if ip and self.to_ip and ip == self.to_ip:
            self.done(f'World hop complete: world {self.world} (connected '
                      f'to its server; the loading box not seen)')
            return True
        self.give_up(f'not taken: no loading box, server {ip or "unknown"}'
                     f' (world {self.world} is {self.to_ip or "unknown"})')
        return False

    def _server_note(self) -> str:
        """For the log: whether the client's connection is now the asked-for
        world's server (read once)."""
        ip = self.server()
        if not ip or not self.to_ip:
            return ''
        if ip == self.to_ip:
            return ' (connected to its server)'
        return f' (on server {ip}; the world list has {self.to_ip})'

    def done(self, line: str):
        self.client.logger.info(line)
        self.hops += 1
        self.current = self.world
        self.schedule()

    def _switcher_step(self) -> bool:
        msg = self.app.msg
        logout = self.client.tabs.logout
        ui = logout.interface
        if not logout.state:
            # can't be seen (e.g. loading): nothing to click
            msg.append('logout tab not visible')
            return True
        if not logout.state.endswith('selected'):
            self.open_tab(logout)
            self.slow_down()
            return True

        if ui.logout.state == 'logout' or ui.switch.state == 'switch':
            if ui.switch.clicked:
                msg.append('waiting for world switcher to open')
            else:
                self.before_switch()
                ui.switch.click(pause_before_click=True)
                ui.switch.add_timeout(10 + random.random() * 5)
                self.slow_down(5, 0)
                msg.append('opening world switcher')
            return True

        if self.target:
            world = self.target
            if world.state.endswith('selected'):
                self.client.logger.info('World hop complete')
                msg.append('world hop complete')
                self.hops += 1
                self.schedule()
            elif world.clicked:
                msg.append('waiting for world hop...')
            else:
                world.click(pause_before_click=True)
                world.add_timeout(10 + random.random() * 5)
                msg.append(f'clicking target world: {world.name}')
            self.slow_down()
            return True

        stars = [i for i in ui.icons.values() if i.state.startswith('world')
                 and not i.state.endswith('selected')]
        if stars:
            self.target = random.choice(stars)
            self.target.click(pause_before_click=True)
            self.target.add_timeout(3 + random.random() * 2)
            msg.append(f'clicking target world: {self.target.name}')
        else:
            msg.append('no worlds to hop to seen')
        self.slow_down()
        return True


class HopNow:
    """Hop worlds now, the bot's usual way (its :class:`WorldHops`), e.g.
    when a shop's stock is low. Call :meth:`step` every frame: None while
    hopping, True once hopped, False if the hop gave up (``failed``). The
    regular hops' timetable starts over afterwards, as after any hop."""

    def __init__(self, hops: WorldHops):
        self.hops = hops
        self.done_before = hops.hops
        self.failed_before = hops.failures
        self.failed: Optional[str] = None
        hops.schedule(0)

    def step(self) -> Optional[bool]:
        if not self.hops.on:
            self.failed = 'world hops are off'
            return False
        self.hops.step()
        if self.hops.hops > self.done_before:
            return True
        if self.hops.failures > self.failed_before:
            self.failed = 'the world hop gave up'
            return False
        return None
