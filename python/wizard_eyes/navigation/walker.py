"""Walking to a tile with the cache-built collision map.

    walker = Walker(app, [tile, ...])
    ...  # every frame, after updating gauges, game_screen, mouse_options
    walker.update()
    result = walker.step()   # None: walking, True: there, False: gave up

By default it stops on exactly that tile. To use something in the game that
isn't needed: pass ``done`` (e.g. :func:`in_view` of its entity), and walking
ends, still moving, as soon as that's true; clicking the entity makes the
game walk the rest. ``spread`` varies which tile is clicked at the end.

No two walks are the same: each Walker picks its own path (a random
``seed`` for ``CollisionMap.find_path``: a different lane, now and then a
way up to ``PATH_SLACK`` steps longer), clicks on the way land up to
``SPLASH_TILES`` off the path in any direction where that doesn't lead off
our way (:meth:`Walker.splash`), and each click lands anywhere in a 3x3
pixel box (:meth:`Walker.click`).

Doors are walked through like any other obstacle: if it's shut the flag
moves or we stop at it, and only then is it opened. Nothing is looked at
first.

Plans a path with ``CollisionMap.find_path`` and follows it by clicking the
furthest path tile that's safely inside the minimap, re-clicking shortly
before reaching it. Doors on the way are walked straight through (clicking
a few tiles past them): the minimap's red flag shows where the game is
taking us, and if it moves off the clicked tile within a tick or so the
way is blocked, i.e. the door is shut. Then the walker stops (unless the
game is taking us to the door anyway), hovers the door itself (top-down it's
a thin line along the edge between the two tiles, see
:meth:`Walker.door_edge_bbox`), clicks "Open" (the game walks us there), and
a tick after we get there walks through again, the flag checking once more.
The minimap's red door lines don't change when a door opens (Castle Wars,
2026-12-28), so they're no help.

Every click comes with an expectation of what happens next (see
:class:`Expectation`): the player reaches the clicked tile in time, without
straying from a shortest route there. When that fails the walker stops,
re-checks the situation (e.g. opens the door on the way) before doing
anything else, and gives up after a couple of failures instead of retrying blindly.
Stopping short on the route where the map knows no door is first put down to
the click landing short (clicked again from standing); stopping at the same
place again, to a door or gate the map doesn't know about: the edge to the
next path tile is probed for an "Open" like a known door.

Needs the camera north / top-down (start-up checks do this), the grid info
overlay for coordinates and ``mouse_options.add_colours('white', 'cyan')``.
"""
import math
import random
import re
import time
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Tuple

from ..game_entities.entity import GameEntity
from .collision_map import DOOR_COST, CollisionMap

Tile = Tuple[int, int, int]
DoorKey = Tuple[Tile, Tile]


def chebyshev(a: Tile, b: Tile) -> int:
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


VIEW_CORNER = 0.3
"""The corners of the client (this part of its width and height) don't count
as "in view": the chat box, side panel and minimap are there, and not all of
them are always located. The middle of each edge is fine."""


def in_view(client, entity: GameEntity) -> bool:
    """Whether an entity is comfortably on screen, clear of the interface,
    so it can be hovered and clicked."""
    try:
        x1, y1, x2, y2 = entity.get_bbox()
    except (TypeError, ValueError):  # no bounding box: off screen
        return False
    cx1, cy1, cx2, cy2 = client.get_bbox()
    mx, my = (cx2 - cx1) * VIEW_CORNER, (cy2 - cy1) * VIEW_CORNER
    if (x1 < cx1 + mx or x2 > cx2 - mx) and \
            (y1 < cy1 + my or y2 > cy2 - my):
        return False
    return bool(client.game_screen.is_clickable(x1, y1, x2, y2))


class InView:
    """:func:`in_view` of an entity as a ``done`` for :class:`Walker`."""

    def __init__(self, client, entity: GameEntity):
        self.client = client
        self.entity = entity

    def __call__(self) -> bool:
        return in_view(self.client, self.entity)

    def reason(self) -> str:
        try:
            bbox = tuple(int(v) for v in self.entity.get_bbox())
        except TypeError:
            return ': no bounding box'
        return (f': {bbox} in client {tuple(self.client.get_bbox())}, '
                f'clickable {self.client.game_screen.is_clickable(*bbox)}')


@dataclass
class Expectation:
    """What a click should lead to."""
    what: str
    start: Tile
    goal: Tile
    cost: int
    """Planned route cost start -> goal (steps, plus DOOR_COST per door)."""
    deadline: float
    final: bool
    """True if the goal is where we stop (target or door); otherwise the
    next click is made while still walking."""
    door: Optional[DoorKey] = None
    """Door the route goes through, if any: failures are put down to it."""
    door_by: float = 0.0
    """Time by which we should be through ``door``."""
    reached: bool = False
    """Passed over the goal while moving (must stop on it to count)."""
    best_left: Optional[int] = None
    """Least route cost left to the goal so far."""


@dataclass
class FlagWatch:
    """A click whose minimap flag is being watched: the flag goes on the
    clicked tile and, if that can't be reached, moves within a tick or so
    to where the game walks instead."""
    target: Tile
    at: float
    door: Optional[DoorKey]
    """Door the click goes through, if any: the likely cause of a move."""
    last: Optional[Tuple[Tuple[float, float], float]] = None
    """The last reading: the flag's offset from us (tiles) and when."""
    misses: int = 0
    """Readings in a row with the flag away from the target."""
    before: Optional[Tile] = None
    """The click before's tile: its flag stays up until the game takes
    the new click."""


@dataclass
class Opening:
    """Clicked "Open" on a door: the game walks us to it and opens it."""
    key: DoorKey
    clicked_at: float
    band: Tuple[float, float] = (0.04, 0.20)
    """The hover strip the click was in (see ``Walker.DOOR_EDGE_BANDS``)."""
    rel: Tuple[float, float] = (0.5, 0.5)
    """Where in that strip: checking the door afterwards looks there."""
    clicks: int = 1
    mark: Optional[str] = None
    """The click's mark, once seen: 'red' (an action: "Open") or 'yellow'
    (a walk: the click missed the door). None: not seen (yet)."""
    hovered_at: Optional[float] = None
    """When the mouse was put back on the door to check it (None: not)."""


def door_action(text: str) -> Optional[str]:
    """What the mouse text over a door says, allowing for OCR slips:
    'open', 'close', 'walk', 'door' (a door or gate, action unreadable) or
    None (something else, e.g. "Attack Guard").

    Live reads (2026-12-27): 'Opeh/2moreoptions | DNoor',
    '2moreoptionsSEEEEE_BES | Door', 'Walkhere | '."""
    from difflib import SequenceMatcher
    head, _, tail = (text or '').partition('|')
    head = re.sub(r'/?\s*\d*\s*moreoptions?.*$', '', head.strip())
    head = re.sub(r'\s', '', head).lower()
    tail = re.sub(r'\s', '', tail).lower()

    def like(word, n):
        return SequenceMatcher(None, head[:n], word).ratio() >= 0.6
    if head.startswith('walk') or like('walkhere', 8):
        return 'walk'
    if re.match('[o0][pb]', head) or 'pen' in head[:5] or like('open', 4):
        return 'open'
    if re.match('c[l1i]', head) or 'lose' in head[:6] or like('close', 5):
        return 'close'
    if re.search('door|gate|[dn]oor$|gat', tail):
        return 'door'
    return None


@dataclass
class ScreenWalk:
    """A short walk clicked on the game screen once the mouse text over
    the tile says "Walk here" (not "Close" on an open door, an NPC...)."""
    start: Tile
    goal: Tile
    cost: int
    final: bool
    door: Optional[DoorKey]
    entity: GameEntity
    door_steps: int = 0
    frames: int = 0
    moved_at: float = 0.0


class Walker:

    RECLICK_DISTANCE = 4
    """Click the next waypoint once this close (tiles) to the current one."""

    MOVING_SECONDS = 1.0
    """Counted as stopped once the position hasn't changed for this long
    (a moving player changes tile every game tick, 0.6s)."""

    START_SECONDS = 1.8
    """Standing still, a click this old that hasn't moved us has failed."""


    SECONDS_PER_TILE = 0.7
    """Walking pace allowance (walking is 0.6s per tile, running 0.3s)."""

    MAX_CORRECTIONS = 3
    """Off course with no door known (a click landed across a wall or in a
    wood: the game walks to the nearest tile it can stand on, maybe the
    wrong side): clicked again at once from where we are, without stopping,
    this many times before it counts as a failure. Reset by progress."""

    SAFE_RADIUS_RUNNING = 2
    SAFE_RADIUS_STANDING = 1
    """A click on the way goes to a tile whose surroundings (this far) are
    all walkable the short way from it (:meth:`safe_click`): a click
    landing a tile or two off (render lag while running) doesn't end up
    across a wall or by a tree the game walks round the long way (live
    2026-12-29 south of Falador)."""
    SAFE_LOOK_BACK = 6
    """Path tiles looked back from the furthest in reach for a safe one."""

    FLAG_WRONG_WAY = 6
    """A flag that moved (no door known) to a tile this far off our way:
    the click landed wrong; corrected at once."""

    REJOIN_TILES = 8
    """Off the planned path up to this far: a short way back to it (see
    :meth:`follow`), not a whole new plan."""

    MAX_DETOUR = 2
    """A position further than this (route cost) from any shortest route
    to the clicked tile means we're not going where we expected."""

    OFF_ROUTE_SECONDS = 0.6
    """Off route on one tile this long (a game tick) counts as off route,
    though no second tile has been read yet."""

    MAX_FAILURES = 2
    """Failed expectations without getting closer before giving up."""

    MAX_OVERSHOOTS = 2
    """Clicks that carry us past the clicked tile before giving up (the
    minimap scale is wrong, e.g. it's been zoomed with the mouse wheel)."""

    OBSTACLE_SECONDS = 3.0
    """Time allowed to get past a door once we start walking through it;
    after that we stop and check the door again (never retry blindly)."""

    MAX_NO_PROGRESS = 3
    """Expectations (met or not) in a row that don't bring us closer to
    the target before giving up (e.g. walking back and forth)."""

    MAX_DOOR_FAILURES = 2
    """Failures at one door (didn't open, or couldn't get through) before
    giving up."""

    DOOR_HOVERS = 4
    """Hovers over a door's edge without finding it before giving up on it
    (a shut door showed "Open" within 3 hovers in every live test,
    2026-12-27, 20 doors)."""

    PAST_DOOR_TILES = 3
    """A click through a door goes at least this far past it when it can:
    then the flag moving back to the door (it's shut) is a clear move."""

    FLAG_SECONDS = 1.5
    """How long after a click the minimap flag is watched: it moved off a
    blocked target within 0.4s live (2026-12-28)."""

    FLAG_OLD_SECONDS = 0.6
    """How long the last click's flag may still show after a new click."""

    RUN_TILES_PER_SECOND = 3.4
    """Running: 2 tiles a game tick (0.6s)."""

    FLAG_OFF_TILES = 2
    FLAG_SHUT_TILES = 4
    """For a click through a door: the flag this far from the clicked tile
    means the door is shut. Readings while running are up to 3 tiles out
    (the render lag is only roughly known; Taverley gate 2026-12-28: an
    open gate read 2 off, a shut one 2 off the other way), so a click
    through a door goes where a shut door would move the flag further (see
    ``CLEAR_TILES``)."""

    CLEAR_TILES = 5
    """A click through a door goes to a tile at least this far from any we
    could reach with the door shut (:meth:`clearance`); with none in reach
    we walk up to the door and look at it instead."""

    NEAR_RADIUS = 22
    """How far round (tiles) :meth:`near_side` looks."""

    FLAG_READINGS = 2
    """Readings in a row the flag must be off target to count as moved."""
    """The flag this far (tiles) from the clicked tile means the game can't
    get there: it walks somewhere else."""

    STILL_SECONDS = 0.7
    """Standing still this long before clicking a door (the screen moves
    while we walk)."""

    SCREEN_CLICK_TILES = 2
    """Clicks this close (tiles) go on the game screen, not the minimap:
    a minimap tile is 4 pixels, and live (2026-12-27) one-tile minimap
    clicks north or east often landed on our own tile, so the player didn't
    move (stopped short at doors, "can't get through" open doors)."""

    SCREEN_CLICK_FRAMES = 8
    """Frames spent finding "Walk here" on a tile before clicking the
    minimap instead."""

    DOOR_OPEN_SECONDS = 0.9
    """After clicking "Open": time at the door (and since the click) before
    looking whether it opened (:meth:`door_seen`): the click is taken at
    the next game tick and the door swings in the one after."""

    DOOR_RECLICK_SECONDS = 2.4
    """A door still saying "Open" this long after the click: click again."""

    MARK_SECONDS = 0.8
    """No red click mark this long after clicking "Open": it missed (the
    engine's click checker looks for one tick)."""

    MAX_DOOR_MISCLICKS = 3
    """Clicks on a door that walk instead of opening before it's trouble."""

    DOOR_CLICKS = 2
    """Clicks on "Open" before the door counts as one that won't open."""

    DOOR_EDGE_BANDS = ((0.04, 0.20), (-0.05, 0.05), (-0.20, -0.04))
    """Where door hovers are aimed, in turn: strips along the edge between
    the two tiles, in tiles across it from the edge (+ toward the far tile,
    - toward ours). Top-down a door is a thin line just beyond that edge:
    the Taverley gate 0.09-0.14 of a tile, the Castle Wars large door
    0.04-0.22 (2026-12-21); hovering the tiles beside them said "Walk here".
    Some doors are drawn right on the edge (Falador houses 2026-12-28: the
    other strips all said "Walk here"), hence the middle strip.
    Our side only every third try: there the Castle Wars door said "Open"
    but clicks didn't open it. Falador house doors are the other way round
    (2026-12-28: "Open" from 0.04 beyond the edge to 0.2 on our side, and
    clicks just beyond it said "Open" but walked instead). So every click is
    checked by its click mark (:attr:`Opening.mark`), and a missed one tries
    the next strip."""

    DOOR_EDGE_ENDS = 0.15
    """Part of the edge's length left out at each end (posts, walls)."""

    DOOR_HOVER_SETTLE = 0.3
    """Seconds after moving the mouse before its text is believed (the
    frame must be grabbed after the game updated it)."""

    SCREEN_SETTLE_SECONDS = 0.3
    SCREEN_SETTLE_PIXELS = 3
    """A door is hovered only once our tile's box on screen has stayed
    within this many pixels for this long: after we stop, the camera still
    pans for a moment to catch up with us (it follows the player as drawn,
    which trails the true tile), and a door read while it moves is clicked
    where it no longer is (Taverley gate 2026-12-28: "Open" read, the click
    then a walk)."""

    TILE_BOX_PART = 0.8
    """A tile's box on screen is the inside of its grid cell (Castle Wars
    2026-12-21: box 911-977 in cell 903-985)."""

    MAX_LAG_TILES = 5
    """More render lag than this isn't believed."""

    MINIMAP_MARGIN = 8
    """Pixels kept clear of the minimap's safe radius."""

    PATH_SLACK = 3
    """A walk's path may be up to this many steps longer than the shortest
    (picked by its seed, see :meth:`CollisionMap.find_path`)."""
    SPLASH_TILES = 2
    """Clicks on the way (not the last, not through a door) land up to this
    many tiles off the path in any direction, at random."""
    SPLASH_FROM = 5
    """Only clicks at least this many path tiles away are splashed."""
    SPLASH_AHEAD = 6
    """A splashed tile must lead on: going there, then to the path tile
    this many further on, costs at most ``SPLASH_SLACK`` more than the
    path. Off route across a wall or fence (the far side of a building's
    wall, a field behind a fence) costs far more and isn't clicked."""
    SPLASH_SLACK = 2
    SPLASH_TRIES = 4

    DONE_STEPS = 15
    """With ``done``: the route left can't be longer than this (nor go
    through a closed door): something on screen can be a long way round."""

    MAX_BLIND_SECONDS = 20.0
    """Time without a position (e.g. the overlay is hidden) before giving
    up."""

    def __init__(self, app, goals: Iterable[Tile],
                 cm: Optional[CollisionMap] = None, doors: bool = True,
                 done: Optional[Callable[[], bool]] = None, spread: int = 0):
        """
        :param goals: where to go: whichever is closest to walk to.
        :param done: close enough once this is true (the exact tile is then
            only the fallback).
        :param spread: click up to this many tiles before the last one.
        """
        self.done = done
        self.spread = spread
        self.seed = random.getrandbits(31)
        """This walk's path noise: one of the shortest ways, picked anew
        for every walk (see :meth:`CollisionMap.find_path`)."""
        self.app = app
        self.client = app.client
        self.goals = list(goals)
        self.doors = doors
        self.cm = cm or CollisionMap()
        self.target: Optional[Tile] = None
        self.path: List[Tile] = []
        self.clicks = 0
        self.clicked_at = 0.0
        self.last_pos: Optional[Tile] = None
        self.last_moved = 0.0
        self.started = time.time()
        self.blind_since: Optional[float] = None
        self.arrived = False
        self._not_done_at: Optional[Tile] = None
        self.settling = False
        """Told to stop after a failure, not stopped yet."""
        self.failed: Optional[str] = None
        """Why we gave up."""
        # expectations
        self.expect: Optional[Expectation] = None
        self.failures = 0
        self.overshoots = 0
        self.best_remaining: Optional[int] = None
        self.no_progress = 0
        self.corrections = 0
        self.detour_cache: Dict[Tile, int] = {}
        self.off_route: Optional[Tuple[Tile, float]] = None
        """First reading off route (tile, when), not yet confirmed."""
        self.obstacle: Optional[DoorKey] = None
        """Door we're currently trying to get through."""
        self.crossed_cache: Dict[Tile, bool] = {}
        # doors
        self.door: Optional[GameEntity] = None
        self.door_key: Optional[DoorKey] = None
        self.door_hovers = 0
        self.door_shut: Optional[DoorKey] = None
        """Door the flag showed shut (or a walk through it failed): open it
        before walking through."""
        self.opening: Optional[Opening] = None
        self.flag_watch: Optional[FlagWatch] = None
        self.last_goal: Optional[Tile] = None
        self.door_misclicks: Dict[DoorKey, int] = {}
        self.door_doubts: Dict[DoorKey, int] = {}
        """Doors thought shut that turned out open (see :meth:`open_door`)."""
        self.door_band_start = 0
        """Hover strip to start from: moves on after a missed click."""
        self.door_checked: Optional[DoorKey] = None
        """A door looked at from beside it and not seen shut."""
        self.door_click: Tuple[Tuple[float, float], Tuple[float, float]] = \
            ((0.04, 0.20), (0.5, 0.5))
        self.lag: Tuple[float, float] = (0.0, 0.0)
        """See :meth:`render_lag`."""
        self.rest_xy: Optional[Tuple[float, float]] = None
        self.box_xy: Optional[Tuple[float, float]] = None
        """Our tile box's centre on screen last frame (None: unknown)."""
        self.box_moved_at = 0.0
        self.door_failures: Dict[DoorKey, int] = {}
        self.door_opened: Dict[DoorKey, int] = {}
        """Times we've clicked "Open" on a door and waited for it."""
        self.door_moved_at = 0.0
        self.door_logged = False
        self.door_far: Optional[GameEntity] = None
        self.probe: Optional[DoorKey] = None
        """Edge to look for an unknown door / gate on: we stopped short
        there with no door known on the way."""
        self.probe_pending = False
        self.short_stop: Optional[Tile] = None
        """Where we last stopped short with nothing known in the way: a
        second stop there is looked into (:attr:`probe`)."""
        self.screen_walk: Optional[ScreenWalk] = None
        """Short walk waiting for "Walk here" on its tile on screen."""

    @property
    def log(self):
        return self.client.logger

    # helpers

    def give_up(self, reason: str):
        """Stop walking for good; :meth:`step` returns False from now on."""
        self.log.warning(f'Walk: giving up: {reason} '
                         f'(after {time.time() - self.started:.0f}s, '
                         f'{self.clicks} clicks)')
        self.failed = reason

    def position(self) -> Optional[Tile]:
        gps = self.client.gauges.minimap.gps
        x, y, z = gps.get_coordinates()
        if x == -1:
            return None
        if getattr(gps, 'confidence', 100) == 0:
            # not read this frame: the last reading stands
            try:
                state = self.client.gauges.grid_info.tile.state
            except AttributeError:
                state = None
            self.app.msg.append(f'position not read ({state!r})')
        return int(x), int(y), int(z)

    def route_cost(self, a: Tile, b: Tile) -> Optional[int]:
        path = self.cm.find_path(a, b, doors=self.doors,
                                 max_nodes=20_000)
        if path is None:
            return None
        return len(path) - 1 + DOOR_COST * len(self.cm.doors_on_path(path))

    def _done_logged(self, pos: Tile) -> bool:
        done = self.done()
        if not done and chebyshev(pos, self.target) <= 6 and \
                pos != self._not_done_at:
            self._not_done_at = pos
            self.log.info(f'Walk: {chebyshev(pos, self.target)} tiles from '
                          f'{self.target} and not in view yet'
                          f'{getattr(self.done, "reason", lambda: "")()}')
        return done

    def close_enough(self, pos: Tile) -> bool:
        if self.done is None or self.target is None or \
                chebyshev(pos, self.target) > self.DONE_STEPS or \
                not self._done_logged(pos):
            return False
        path = self.cm.find_path(pos, self.target, doors=False,
                                 max_nodes=5_000)
        return path is not None and len(path) - 1 <= self.DONE_STEPS

    FOLLOW_TILES = 2
    """Within this many tiles of the planned path, it's followed on from
    there (a short join to it) instead of planned again."""

    def follow(self, pos: Tile) -> Optional[List[Tile]]:
        """The planned path on from ``pos``, joined to it if we're a tile
        or two off (a splashed click, the game's own way to the clicked
        tile), or None: plan again. Planning a long walk again at every
        click took ~1 s a click on a VM; the path, chosen once per walk,
        also stays the same walk."""
        path = self.path
        if not path or self.target is None or path[-1] != self.target:
            return None
        j = min(range(len(path)), key=lambda i: (chebyshev(pos, path[i]), -i))
        d = chebyshev(pos, path[j])
        if d == 0:
            return path[j:]
        if d > self.REJOIN_TILES or pos[2] != path[j][2]:
            return None
        near = d <= self.FOLLOW_TILES
        # further off: join it well ahead, so the way back cuts across
        # rather than returning to where we left it
        k = min(j + (2 if near else 10), len(path) - 1)
        join = self.cm.find_path(pos, path[k], doors=self.doors,
                                 max_nodes=2_000 if near else 20_000)
        if join is None or self.cm.doors_on_path(join) or \
                len(join) - 1 > chebyshev(pos, path[k]) + (1 if near else 6):
            return None
        return join + path[k + 1:]

    def plan(self, pos: Tile) -> bool:
        followed = self.follow(pos)
        if followed is not None:
            self.path = followed
            return True
        t = time.perf_counter()
        # several goals: the closest to walk to, then stick to it
        path = self.cm.find_path(pos, self.target or self.goals,
                                 doors=self.doors, seed=self.seed,
                                 slack=self.PATH_SLACK)
        ms = (time.perf_counter() - t) * 1000
        if path is None:
            self.log.warning(f'Walk: no path {pos} -> '
                             f'{self.target or self.goals}')
            return False
        self.target = path[-1]
        doors = [path[i] for i in self.cm.doors_on_path(path)]
        self.log.info(f'Walk: path {pos} -> {self.target}: '
                      f'{len(path) - 1} steps, doors at {doors}, '
                      f'planned in {ms:.0f}ms')
        self.path = path
        if self.best_remaining is None:
            # so a first click that gets us nowhere isn't "progress"
            self.best_remaining = len(path) - 1 + DOOR_COST * len(doors)
        return True

    def max_click_tiles(self) -> float:
        mm = self.client.gauges.minimap
        return (mm.safe_radius - self.MINIMAP_MARGIN) / mm.tile_size

    def minimap_xy(self, pos: Tile, tile: Tile) -> Tuple[int, int]:
        """Screen point of a tile's centre on the minimap.

        The minimap is drawn around the player as rendered, which trails
        our true tile (``pos``) by up to 4 tiles while running (live
        2026-12-28: clicks landed that far short): see :meth:`render_lag`.
        """
        mm = self.client.gauges.minimap
        x1, y1, _, _ = mm.get_bbox()
        ox, oy = mm.orb_xy
        lx, ly = self.lag
        dx, dy = tile[0] - pos[0] + lx, tile[1] - pos[1] + ly
        return (int(round(x1 + ox + dx * mm.tile_size)),
                int(round(y1 + oy - dy * mm.tile_size)))

    def render_lag(self, moving: bool) -> Tuple[float, float]:
        """Tiles (east, north) our true tile is ahead of the player as
        drawn: the camera follows the drawn player, so the true tile's box
        on screen (the grid overlay's player tile) moves off its resting
        place by just that. (0, 0) standing still or when unknown."""
        try:
            x1, y1, x2, y2 = self.client.game_screen.player._tile_bbox
            x1, y1, x2, y2 = float(x1), float(y1), float(x2), float(y2)
        except (AttributeError, TypeError, ValueError):
            return 0.0, 0.0
        if x2 - x1 < 10:
            return 0.0, 0.0
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        if not moving:
            self.rest_xy = (cx, cy)
            return 0.0, 0.0
        if self.rest_xy is None:
            return 0.0, 0.0
        cell = (x2 - x1) / self.TILE_BOX_PART
        lx = (cx - self.rest_xy[0]) / cell
        ly = -(cy - self.rest_xy[1]) / cell
        if max(abs(lx), abs(ly)) > self.MAX_LAG_TILES:
            return 0.0, 0.0  # not believable: something else is cyan
        return lx, ly

    def track_screen(self, now: float) -> None:
        """Note when our tile's box last moved on screen (every frame)."""
        try:
            x1, y1, x2, y2 = (float(v) for v in
                              self.client.game_screen.player._tile_bbox)
        except (AttributeError, TypeError, ValueError):
            self.box_xy = None
            return
        if x2 - x1 < 10:
            self.box_xy = None
            return
        c = (x1 + x2) / 2, (y1 + y2) / 2
        if self.box_xy is None or max(
                abs(c[0] - self.box_xy[0]),
                abs(c[1] - self.box_xy[1])) > self.SCREEN_SETTLE_PIXELS:
            self.box_moved_at = now
        self.box_xy = c

    def screen_settled(self) -> bool:
        """True once the screen has stopped moving (see
        ``SCREEN_SETTLE_SECONDS``), or if we can't tell."""
        return self.box_xy is None or \
            time.time() - self.box_moved_at >= self.SCREEN_SETTLE_SECONDS

    def near_side(self, pos: Tile) -> set:
        """Tiles reachable from ``pos`` without going through a door, up
        to ``NEAR_RADIUS`` away: where the game can walk us with a door
        shut."""
        r = self.NEAR_RADIUS
        seen = {pos}
        todo = [pos]
        while todo:
            t = todo.pop()
            for n, _ in self.cm.neighbours(t, doors=False):
                if n not in seen and chebyshev(n, pos) <= r:
                    seen.add(n)
                    todo.append(n)
        return seen

    def clearance(self, tile: Tile, near: set) -> int:
        """Tiles from ``tile`` to the nearest of ``near`` (at most
        ``CLEAR_TILES``): with the door shut, the game walks to the tile
        it can reach nearest the clicked one, so the flag jumps at least
        this far."""
        x, y, z = tile
        for r in range(self.CLEAR_TILES):
            for dx in range(-r, r + 1):
                for dy in range(-r, r + 1):
                    if max(abs(dx), abs(dy)) == r and \
                            (x + dx, y + dy, z) in near:
                        return r
        return self.CLEAR_TILES

    @staticmethod
    def fallback(tile: Tile, near: set) -> Optional[Tile]:
        """Where the game walks us when ``tile`` can't be reached and
        ``near`` can: the tile of ``near`` closest to it (straight line)."""
        return min(near, key=lambda t: (t[0] - tile[0]) ** 2 +
                   (t[1] - tile[1]) ** 2, default=None)

    def splash(self, pos: Tile, path: List[Tile], k: int,
               reach: float) -> Tuple[Tile, int]:
        """A tile up to ``SPLASH_TILES`` off ``path[k]`` to click instead,
        and its route cost from ``pos``: one that doesn't take us off our
        way (see ``SPLASH_AHEAD``), else ``path[k]`` itself."""
        p = path[k]
        j = min(k + self.SPLASH_AHEAD, len(path) - 1)
        ahead = path[j]
        n = self.SPLASH_TILES
        rejected = []
        for _ in range(self.SPLASH_TRIES):
            dx, dy = random.randint(-n, n), random.randint(-n, n)
            t = (p[0] + dx, p[1] + dy, p[2])
            if (dx, dy) == (0, 0) or not self.cm.walkable(*t) or \
                    not self.safe_click(t, self.safe_radius(
                        time.time() - self.last_moved < self.MOVING_SECONDS)) or \
                    math.hypot(t[0] - pos[0] + self.lag[0],
                               t[1] - pos[1] + self.lag[1]) > reach:
                continue
            there = self.route_cost(pos, t)
            on = self.route_cost(t, ahead) if there is not None else None
            if on is None or there + on > j + self.SPLASH_SLACK:
                rejected.append((t[0], t[1]))
                continue
            self.log.info(f'Walk: splash {p} -> {t}'
                          + (f' (off our way: {rejected})' if rejected
                             else ''))
            return t, there
        if rejected:
            self.log.info(f'Walk: no splash for {p}, off our way: '
                          f'{rejected}')
        return p, k

    def click(self, x: int, y: int):
        self.client.screen.click_aoi(x - 1, y - 1, x + 1, y + 1, speed=0.5)
        self.clicked_at = time.time()

    def stop_walking(self, pos: Tile):
        """Click our own tile on the minimap, so the game stops walking us
        somewhere we didn't expect."""
        self.click(*self.minimap_xy(pos, pos))
        self.log.info(f'Walk: stopping at {pos}')
        # its flag goes on our tile: not a reading for an earlier click
        self.flag_watch = None
        self.last_goal = pos

    # expectations

    def walk_to(self, pos: Tile, tile: Tile, cost: int, final: bool,
                door: Optional[DoorKey] = None, door_steps: int = 0,
                flag: bool = True):
        """Click a tile (on the game screen when it's close, else on the
        minimap) and record what should happen.

        :param door: door on the way (``door_steps`` steps from here).
            Through a door it's always the minimap: the far side can be
            under a roof, and a "Walk here" on the roof didn't move us
            (Falador houses, 2026-12-28).
        :param flag: False: a shut door wouldn't move the click's flag
            clearly (nowhere in reach far enough past it), so the flag
            isn't put down to the door; stopping at it still is."""
        if chebyshev(pos, tile) <= self.SCREEN_CLICK_TILES and door is None:
            entity = self._tile_entity(tile)
            if in_view(self.client, entity):
                self.screen_walk = ScreenWalk(pos, tile, cost, final, door,
                                              entity, door_steps)
                return
        self._minimap_walk(pos, tile, cost, final, door, door_steps, flag)

    def _minimap_walk(self, pos: Tile, tile: Tile, cost: int, final: bool,
                      door: Optional[DoorKey], door_steps: int = 0,
                      flag: bool = True):
        self.click(*self.minimap_xy(pos, tile))
        self._expect(pos, tile, cost, final, door, door_steps=door_steps,
                     flag=flag)

    def screen_walk_step(self, pos: Tile) -> None:
        """One frame of a short walk clicked on the game screen: hover the
        middle of the tile, click once the mouse text says "Walk here"."""
        sw = self.screen_walk
        if pos != sw.start:
            self.screen_walk = None  # moved meanwhile: plan again
            return
        now = time.time()
        self.app._update_game_entities(sw.entity)
        try:
            x1, y1, x2, y2 = (int(v) for v in sw.entity.get_bbox())
        except (TypeError, ValueError):
            x1 = None
        if x1 is None or not in_view(self.client, sw.entity) or \
                sw.frames >= self.SCREEN_CLICK_FRAMES:
            self.screen_walk = None
            self.log.info(f'Walk: no "Walk here" on {sw.goal} on screen '
                          f'({self.client.mouse_options.state!r}): '
                          f'minimap instead')
            self._minimap_walk(sw.start, sw.goal, sw.cost, sw.final,
                               sw.door, sw.door_steps)
            return
        # the middle of the tile, away from its edges (doors, walls)
        mx, my = (x2 - x1) // 4, (y2 - y1) // 4
        inner = (x1 + mx, y1 + my, x2 - mx, y2 - my)

        def method():
            return inner
        if not sw.entity.is_inside(*self.client.screen.mouse_xy,
                                   method=method):
            self.client.screen.mouse_to_object(sw.entity, method=method)
            sw.moved_at = now
            sw.frames += 1
            self.app.msg.append(f'hovering {sw.goal}')
            return
        if now - sw.moved_at < self.DOOR_HOVER_SETTLE:
            self.app.msg.append('waiting for the mouse text')
            return
        text = self.client.mouse_options.state or ''
        if re.search('^[Ww]alk', text):
            self.client.screen.click_aoi(*self.client.screen.mouse_xy,
                                         *self.client.screen.mouse_xy,
                                         speed=0.5)
            self.clicked_at = now
            self.screen_walk = None
            self._expect(sw.start, sw.goal, sw.cost, sw.final, sw.door,
                         how='on screen', door_steps=sw.door_steps)
            return
        # something else under the mouse (an open door, an NPC): elsewhere
        sw.frames += 1
        self.client.screen.mouse_to_object(sw.entity, method=method)
        sw.moved_at = now

    def _expect(self, pos: Tile, tile: Tile, cost: int, final: bool,
                door: Optional[DoorKey], how: str = '', door_steps: int = 0,
                flag: bool = True):
        what = f'walk {pos} -> {tile}' + (f' through door {door}'
                                           if door else '')
        lag = (f', render lag ({self.lag[0]:.1f}, {self.lag[1]:.1f})'
               if any(self.lag) else '')
        self.log.info(f'Walk: expect {what} (cost {cost})'
                      + (f', clicked {how}' if how else '') + lag)
        self.clicks += 1
        self.expect = Expectation(
            what, pos, tile, cost,
            # a final click only counts once we've stopped on the tile
            deadline=time.time() + 2 + cost * self.SECONDS_PER_TILE +
            (self.MOVING_SECONDS if final else 0),
            final=final, door=door,
            door_by=time.time() + self.OBSTACLE_SECONDS +
            door_steps * self.SECONDS_PER_TILE, best_left=cost)
        before = self.flag_watch.target if self.flag_watch else \
            self.last_goal
        self.flag_watch = FlagWatch(tile, time.time(),
                                    door if flag else None, before=before)
        self.last_goal = tile
        self.detour_cache = {}
        self.off_route = None
        if door is not None and self.obstacle != door:
            self.obstacle = door
            self.crossed_cache = {}

    def crossed(self, pos: Tile, door: DoorKey) -> bool:
        """True once we're on the far side of a door: the way from here to
        the near side goes through it (or there's none without it)."""
        if pos not in self.crossed_cache:
            near = door[0]
            path = self.cm.find_path(pos, near, doors=False,
                                     max_nodes=5_000)
            self.crossed_cache[pos] = path is None
        return self.crossed_cache[pos]

    def note_progress(self, pos: Tile) -> bool:
        """After each expectation (met or failed): are we closer to the
        target than ever before? Gives up (returns False) after a few
        rounds without getting closer, e.g. walking back and forth."""
        remaining = self.route_cost(pos, self.target)
        if remaining is not None and (self.best_remaining is None or
                                      remaining < self.best_remaining):
            self.best_remaining = remaining
            self.no_progress = 0
            self.corrections = 0
            self.failures = 0
            return True
        self.no_progress += 1
        if self.no_progress >= self.MAX_NO_PROGRESS:
            self.give_up(f'no progress toward {self.target} in '
                         f'{self.no_progress} tries (best remaining '
                         f'{self.best_remaining}, now {remaining} at {pos})')
            return False
        return True

    def detour(self, pos: Tile) -> Optional[int]:
        """How far off a shortest route start -> goal a position is (0 on
        one), or None if the goal can't be reached from it."""
        e = self.expect
        if pos not in self.detour_cache:
            a = self.route_cost(e.start, pos)
            b = self.route_cost(pos, e.goal)
            self.detour_cache[pos] = (None if a is None or b is None
                                      else a + b - e.cost)
        return self.detour_cache[pos]

    def check_expectation(self, pos: Tile, moving: bool) -> Optional[bool]:
        """True if met, False if failed (already handled), None if still in
        progress."""
        e = self.expect
        now = time.time()
        if pos == e.goal and not (e.final and moving):
            return True
        if pos == e.goal:
            # passing over the goal doesn't count: we must stop on it
            e.reached = True
        if not e.final and moving and \
                chebyshev(pos, e.goal) <= self.RECLICK_DISTANCE and \
                (e.door is None or self.crossed(pos, e.door)):
            # near a goal past a door only counts once through it (live
            # 2026-12-29: a click just past the door, 4 from it on the near
            # side, was "met" again and again: no progress, gave up)
            return True
        # standing still when we clicked, the game takes a tick or two to
        # start us off (live 2026-12-28: 1.1s was too soon for one tile)
        started = self.last_moved > self.clicked_at
        stopped = not moving and now - self.clicked_at > (
            self.MOVING_SECONDS if started else self.START_SECONDS)
        if stopped:
            # stopped somewhere else: did the click carry us too far?
            planned = chebyshev(e.start, e.goal)
            travelled = chebyshev(e.start, pos)
            if e.reached or (planned >= 1 and
                             travelled > planned + 1):
                self.overshoots += 1
                self.fail(pos, moving, (
                    f'expected {e.what}, but overshot: clicked {planned} '
                    f'tiles away, travelled {travelled} and stopped at '
                    f'{pos} (overshoot {self.overshoots}/'
                    f'{self.MAX_OVERSHOOTS})'))
                if self.overshoots >= self.MAX_OVERSHOOTS:
                    self.give_up('clicks keep carrying us past the clicked '
                                 'tile (minimap zoom? click offset? the '
                                 'tile itself?)')
                return False
        if e.door is not None and self.obstacle == e.door:
            if self.crossed(pos, e.door):
                self.obstacle = None
            elif now > e.door_by:
                self.fail(pos, moving, (
                    f'expected {e.what}, but not past the door in time, '
                    f'at {pos}'))
                return False
        reason = None
        detour = self.detour(pos)
        if detour is None or detour <= self.MAX_DETOUR:
            self.off_route = None
        if detour is None:
            # standing where the map data says we can't: data mismatch,
            # not evidence we're lost; the other checks still apply
            self.app.msg.append(f'{pos} not walkable in map data')
        if detour is not None and detour > self.MAX_DETOUR and \
                self.closing_in(pos, moving):
            # off the map's shortest routes but still getting closer: the
            # game's way differs from the map's (live 2026-12-28 by the
            # Taverley gate, both ways: the game walks an L along the field
            # south of it, detour 3-5, every time; the map has the field
            # open); the deadline still applies
            if now > e.deadline:
                reason = 'took too long'
        elif detour is not None and detour > self.MAX_DETOUR:
            # believed once a second reading agrees (another tile off
            # route, or the same one a tick later): a single position read
            # can slip
            first = self.off_route
            if first is None:
                self.off_route = (pos, now)
                return None
            if first[0] == pos and now - first[1] < self.OFF_ROUTE_SECONDS:
                return None
            if e.door is None and \
                    self.corrections < self.MAX_CORRECTIONS:
                self.correct(pos, f'off course (detour {detour})')
                return False
            reason = (f'went off route (detour {detour}), e.g. a door or '
                      f'gate on the way is shut')
        elif stopped:
            reason = f'stopped {chebyshev(pos, e.goal)} tiles short'
        elif now > e.deadline:
            reason = 'took too long'
        if reason is None:
            return None
        # stopped on the way with no door known there: most likely a door
        # or gate the map doesn't know about (or one it thinks is open)
        probe = stopped and e.door is None and detour is not None and \
            detour <= self.MAX_DETOUR
        self.fail(pos, moving, f'expected {e.what}, but {reason}, at {pos}',
                  probe=probe)
        return False

    def correct(self, pos: Tile, why: str) -> None:
        """Off course with no door known: drop the click and click again
        from here at once (no stop, no failure counted)."""
        self.corrections += 1
        self.log.info(f'Walk: {why} at {pos}: correcting '
                      f'({self.corrections}/{self.MAX_CORRECTIONS})')
        self.expect = None
        self.flag_watch = None
        self.off_route = None

    def safe_click(self, tile: Tile, r: int) -> bool:
        """Every walkable tile within ``r`` of ``tile`` is reached from it
        the short way (at most a step more than straight): a click landing
        that far off still takes us the same way."""
        x0, y0, z = tile
        dist = {tile: 0}
        todo = [tile]
        lim = r + 1
        while todo:
            t = todo.pop(0)
            d = dist[t]
            if d >= lim + 1:
                continue
            for n, _ in self.cm.neighbours(t, doors=False):
                if n not in dist and max(abs(n[0] - x0),
                                         abs(n[1] - y0)) <= lim:
                    dist[n] = d + 1
                    todo.append(n)
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                n = (x0 + dx, y0 + dy, z)
                if self.cm.walkable(*n) and \
                        dist.get(n, 99) > max(abs(dx), abs(dy)) + 1:
                    return False
        return True

    def safe_radius(self, moving: bool) -> int:
        return self.SAFE_RADIUS_RUNNING if moving else \
            self.SAFE_RADIUS_STANDING

    def closing_in(self, pos: Tile, moving: bool) -> bool:
        """Off route, moving, and no further from the click's goal (route
        cost) than at any reading before in it (along a fence it can stay
        the same for a few tiles). A shut door on the way is still
        caught: the flag, the time to get past it (``door_by``) and
        stopping short don't depend on this."""
        e = self.expect
        if not moving:
            return False
        left = self.route_cost(pos, e.goal)
        if left is None:
            return False
        if e.best_left is not None and left > e.best_left:
            return False
        e.best_left = left
        return True

    def fail(self, pos: Tile, moving: bool, message: str,
             probe: bool = False):
        e = self.expect
        self.expect = None
        self.flag_watch = None
        if probe and (self.short_stop is None or
                      chebyshev(self.short_stop, pos) > 1):
            # the first stop short here with nothing known in the way: most
            # often the click itself landed short (clicked while running,
            # the render lag only roughly known; live 2026-12-29 the flag
            # showed the click 2-3 tiles off). Clicking again from standing
            # is accurate; stopping here again, something is in the way.
            self.short_stop = pos
            self.log.info(f'Walk: {message}: nothing known in the way, '
                          f'clicking again from here before looking for '
                          f'a door')
            self.note_progress(pos)
            return
        self.failures += 1
        if e is not None and e.door is not None and \
                self.crossed(pos, e.door):
            # through it already: whatever went wrong, it wasn't the door
            # (live 2026-12-28: stopped 1 short of the goal past the gate,
            # counted against the gate, gave up)
            e = None
        if e is not None and e.door is not None:
            # the door gets a fresh time budget only after it's been
            # checked again
            self.obstacle = None
        self.log.warning(f'Walk: {message} '
                         f'(failure {self.failures}/{self.MAX_FAILURES})')
        if moving:
            self.stop_walking(pos)
            self.settling = True
        if e is not None and e.door is not None:
            # the door is the likely cause: open it before walking through
            n = self.door_failures.get(e.door, 0) + 1
            self.door_failures[e.door] = n
            self.door_shut = e.door
            if n >= self.MAX_DOOR_FAILURES:
                self.give_up(f"can't get through door {e.door} ({n} "
                             f"failures)")
                return
            self.log.info(f'Walk: re-checking door {e.door}')
        if self.failures >= self.MAX_FAILURES:
            self.give_up(f'{self.failures} failed expectations without '
                         f'getting closer')
            return
        if probe:
            self.probe_pending = True
        self.note_progress(pos)

    # door handling

    def _tile_entity(self, tile: Tile) -> GameEntity:
        entity = self.client.game_screen.create_game_entity(
            'door', 'door', (0, 0), self.client, self.client,
            tile_width=1, tile_height=1,
        )
        entity.set_global_coordinates(*tile)
        self.app._update_game_entities(entity)
        return entity

    def door_entity(self, a: Tile, b: Tile) -> GameEntity:
        """Game entity of our own tile ``a`` next to a door to ``b`` (and
        one of ``b`` in ``door_far``): the door is on the edge between them,
        half way between their centres (see :meth:`door_edge_bbox`)."""
        key = (a, b)
        if self.door is not None and self.door_key == key:
            return self.door
        self.door = self._tile_entity(a)
        self.door_far = self._tile_entity(b)
        self.door_key = key
        self.door_hovers = 0
        self.door_logged = False
        return self.door

    def door_edge_bbox(self, pos: Tile, nxt: Tile,
                       band: Tuple[float, float],
                       ) -> Optional[Tuple[int, int, int, int]]:
        """Screen box of a strip along the edge between our tile and the
        next one, where the door is drawn (see ``DOOR_EDGE_BANDS``), or None
        if our tile isn't on screen. A diagonal step has no edge: our tile.

        The edge is half way between the two tiles' centres, and a tile is
        as big as the step between them: the engine's tile boxes are the
        insides of the grid cells, ~10 % short of the edges each side
        (Castle Wars 2026-12-21: box 911-977, cell 903-985)."""
        try:
            x1, y1, x2, y2 = self.door.get_bbox()
        except (TypeError, ValueError):  # off screen
            return None
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        try:
            fx1, fy1, fx2, fy2 = self.door_far.get_bbox()
            fx, fy = (fx1 + fx2) / 2, (fy1 + fy2) / 2
        except (AttributeError, TypeError, ValueError):
            fx = fy = None
        dx, dy = nxt[0] - pos[0], nxt[1] - pos[1]
        near, far = band
        if dx and not dy:
            sign = 1 if dx > 0 else -1  # east is screen right
            if fx is not None and (fx - cx) * sign > (x2 - x1) / 2:
                edge, tile = (cx + fx) / 2, abs(fx - cx)
            else:
                edge, tile = (x2 if dx > 0 else x1), x2 - x1
            a, b = sorted((edge + sign * near * tile, edge + sign * far * tile))
            inset = (y2 - y1) * self.DOOR_EDGE_ENDS
            return int(a), int(y1 + inset), int(math.ceil(b)), \
                int(y2 - inset)
        if dy and not dx:
            sign = -1 if dy > 0 else 1  # north is screen up
            if fy is not None and (fy - cy) * sign > (y2 - y1) / 2:
                edge, tile = (cy + fy) / 2, abs(fy - cy)
            else:
                edge, tile = (y1 if dy > 0 else y2), y2 - y1
            a, b = sorted((edge + sign * near * tile, edge + sign * far * tile))
            inset = (x2 - x1) * self.DOOR_EDGE_ENDS
            return int(x1 + inset), int(a), int(x2 - inset), \
                int(math.ceil(b))
        return int(x1), int(y1), int(x2), int(y2)

    def probe_edge(self, pos: Tile, nxt: Tile) -> Optional[Tile]:
        """Tile across the edge to look for an unknown door on, stopped at
        ``pos`` with ``nxt`` next on the path: ``nxt`` itself, or for a
        diagonal step the side step the map allows (east / west first)."""
        dx, dy = nxt[0] - pos[0], nxt[1] - pos[1]
        if max(abs(dx), abs(dy)) != 1 or self.cm.is_door_step(pos, nxt):
            return None
        if not (dx and dy):
            return nxt
        for sx, sy in ((dx, 0), (0, dy)):
            if self.cm.can_step(*pos, sx, sy):
                return pos[0] + sx, pos[1] + sy, pos[2]
        return None

    def click_door(self, key: DoorKey,
                   hovers: Optional[int] = None) -> Optional[str]:
        """One frame of finding a door on screen and clicking "Open" on it:
        hovers strips along the edge between its two tiles (the door itself,
        see :meth:`door_edge_bbox`) and clicks where the mouse text says
        "Open" (or names a door / gate, its action garbled).

        Returns None while hovering, 'clicked', 'close' (the door says
        "Close": it's open), 'missing' (not found in ``DOOR_HOVERS`` hovers)
        or 'offscreen'."""
        near, far = self.door_edge(key)
        door = self.door_entity(near, far)
        now = time.time()
        band = self.door_band()
        edge = self.door_edge_bbox(near, far, band)
        if edge is None:
            return 'offscreen'
        if not self.door_logged:
            self.door_logged = True
            far_box = None
            try:
                far_box = tuple(int(v) for v in self.door_far.get_bbox())
            except (AttributeError, TypeError, ValueError):
                pass
            self.log.info(f'Walk: door {key}: tiles on screen at '
                          f'{tuple(int(v) for v in door.get_bbox())} and '
                          f'{far_box}, hovering strips like {edge}')

        if not self.screen_settled():
            self.app.msg.append('waiting for the screen to settle')
            return None

        def method():
            return edge
        if not door.is_inside(*self.client.screen.mouse_xy, method=method):
            self.client.screen.mouse_to_object(door, method=method)
            self.door_moved_at = now
            self.app.msg.append(f'hovering door {key} edge')
            return None
        if now - self.door_moved_at < self.DOOR_HOVER_SETTLE:
            self.app.msg.append('waiting for the mouse text')
            return None
        text = self.client.mouse_options.state or ''
        action = door_action(text)
        if action in ('open', 'door'):
            mx, my = self.client.screen.mouse_xy
            band = self.door_band()
            x1, y1, x2, y2 = self.door_edge_bbox(near, far, band) or edge
            self.door_click = (band, (
                (mx - x1) / max(1, x2 - x1), (my - y1) / max(1, y2 - y1)))
            self.client.screen.click_aoi(mx, my, mx, my, speed=0.5)
            self.clicked_at = self.door_moved_at = time.time()
            self.clicks += 1
            self.door_hovers = 0
            self.log.info(f'Walk: clicked {text!r} on door {key} at '
                          f'{(mx, my)}')
            return 'clicked'
        if action == 'close':
            self.log.info(f'Walk: door {key} says {text!r}: open')
            self.door_hovers = 0
            return 'close'
        # not on this part of the edge (a door is thin): the next strip
        self.door_hovers += 1
        hovers = hovers or self.DOOR_HOVERS
        if self.door_hovers >= hovers:
            self.door_hovers = 0
            self.log.info(f'Walk: door {key} not found in '
                          f'{hovers} hovers (mouse text {text!r})')
            return 'missing'
        self.client.screen.mouse_to_object(door, method=lambda: (
            self.door_edge_bbox(near, far, self.door_band()) or edge))
        self.door_moved_at = now
        return None

    def door_band(self) -> Tuple[float, float]:
        """The hover strip for this hover (see ``DOOR_EDGE_BANDS``)."""
        bands = self.DOOR_EDGE_BANDS
        return bands[(self.door_band_start + self.door_hovers) % len(bands)]

    def watch_click(self, op: 'Opening', x: int, y: int) -> None:
        """Have the engine's click checker look for the click's mark: red
        for an action (our "Open"), yellow for a walk (missed the door)."""
        def hit():
            op.mark = 'red'
            self.app.click_checker.reset()

        def miss():
            op.mark = 'yellow'
            self.app.click_checker.reset()
        try:
            self.app.click_checker.reset()
            self.app.click_checker.start(x, y, red=True, on_success=hit,
                                         on_failure=miss)
        except AttributeError:
            pass

    def door_edge(self, key: DoorKey) -> DoorKey:
        """The straight step of a door step: a diagonal one (the map has
        some, e.g. the Castle Wars lobby doors) is drawn on the edge of one
        of the two straight steps that make it up."""
        (x, y, z), far = key
        dx, dy = far[0] - x, far[1] - y
        if not (dx and dy):
            return key
        for a, b in (((x, y, z), (x + dx, y, z)), ((x, y, z), (x, y + dy, z)),
                     ((x + dx, y, z), far), ((x, y + dy, z), far)):
            if self.cm.is_door_step(a, b):
                return a, b
        return key

    def door_trouble(self, key: DoorKey, why: str) -> bool:
        """Count a failure at a door; True (after giving up) once it's had
        too many."""
        n = self.door_failures.get(key, 0) + 1
        self.door_failures[key] = n
        self.log.warning(f'Walk: door {key}: {why} (failure {n}/'
                         f'{self.MAX_DOOR_FAILURES})')
        if n >= self.MAX_DOOR_FAILURES:
            self.give_up(f"can't get through door {key}: {why}")
            return True
        return False

    def start_opening(self, key: DoorKey) -> None:
        """Just clicked "Open" on a door: wait for it (:meth:`opening_step`)
        and check the click took (its mark)."""
        band, rel = self.door_click
        self.opening = Opening(key, time.time(), band, rel)
        self.watch_click(self.opening, *self.client.screen.mouse_xy)

    def open_door(self, pos: Tile, key: DoorKey) -> None:
        """Standing still with a shut door ahead (in view): click "Open" on
        it; the game walks us there and opens it (:meth:`opening_step`)."""
        result = self.click_door(key)
        if result == 'clicked':
            self.start_opening(key)
        elif result in ('close', 'missing'):
            # open after all (someone opened it, a click with no mark did
            # open it, or the walk fell short for another reason): walk on,
            # once; again and it's trouble
            self.door_shut = None
            why = ('thought shut, but it says "Close"' if result == 'close'
                   else 'not found on screen')
            n = self.door_doubts.get(key, 0) + 1
            self.door_doubts[key] = n
            if n > 1:
                self.door_trouble(key, why)
            else:
                self.log.info(f'Walk: door {key}: {why}: taken as open')
                self.door_checked = key
        elif result == 'offscreen':
            self.app.msg.append(f'door {key} not on screen')

    def door_seen(self, pos: Tile, op: Opening) -> Optional[str]:
        """After clicking "Open", standing by the door: hover where we
        clicked (as the door's edge is now on screen) and read the mouse
        text. 'open' once it no longer offers "Open" (the door swung away:
        "Walk here", or "Close" on the leaf), 'shut' while it does, None
        while the mouse moves / settles. The game takes "Open" a tick or two
        after the click, and sometimes not at all (live 2026-12-28: three
        Falador house doors stayed shut), so it's checked, not timed."""
        near, far = self.door_edge(op.key)
        edge = self.door_edge_bbox(near, far, op.band)
        if edge is None:
            return 'open'  # can't check: try walking through
        x1, y1, x2, y2 = edge
        x = int(round(x1 + op.rel[0] * (x2 - x1)))
        y = int(round(y1 + op.rel[1] * (y2 - y1)))
        now = time.time()
        mx, my = self.client.screen.mouse_xy
        if abs(mx - x) > 3 or abs(my - y) > 3:
            self.client.screen.mouse_to(x, y)
            op.hovered_at = now
            return None
        if op.hovered_at is None:
            op.hovered_at = op.clicked_at
        if now - op.hovered_at < self.DOOR_HOVER_SETTLE:
            return None
        text = self.client.mouse_options.state or ''
        if door_action(text) in ('open', 'door'):
            return 'shut'
        self.log.info(f'Walk: door {op.key} now says {text!r}')
        return 'open'

    def opening_step(self, pos: Tile, moving: bool) -> bool:
        """After clicking "Open": True once the door has had time to open
        (we're at it, a tick has passed), so walking through can be tried
        (the flag tells if it's still shut). False while waiting."""
        op = self.opening
        now = time.time()
        still = now - self.last_moved
        no_mark = op.mark is None and \
            now - op.clicked_at > self.MARK_SECONDS
        if op.mark == 'yellow' or no_mark:
            # walked instead of opening (or no sign it took: every click
            # like that failed live 2026-12-28, every red one opened): try
            # again from the next strip
            self.opening = None
            n = self.door_misclicks.get(op.key, 0) + 1
            self.door_misclicks[op.key] = n
            self.door_band_start += 1
            self.log.info(f'Walk: "Open" click on door {op.key} missed ('
                          + ('a walk' if op.mark else 'no click mark')
                          + f', miss {n}/{self.MAX_DOOR_MISCLICKS})')
            if n >= self.MAX_DOOR_MISCLICKS:
                self.door_trouble(op.key, f'{n} clicks on it missed')
            else:
                self.door_shut = op.key
            return False
        if pos == op.key[0] or (chebyshev(pos, op.key[0]) <= 1 and
                                self.last_moved > op.clicked_at):
            # at the door (or walked to beside it: a large door is two
            # tiles wide, opened from either, live 2026-12-28): a tick
            # after we stopped there. Beside it without having moved, the
            # game may not have started walking us there yet (clicking on
            # would cancel it: Falador Party Room 2026-12-28).
            ready = now - max(op.clicked_at, self.last_moved) >= \
                self.DOOR_OPEN_SECONDS
        else:
            # opened from another tile (diagonal, the far side): once
            # we've stopped well after the click
            ready = now - op.clicked_at > 1.5 and \
                still >= self.STILL_SECONDS
        if ready:
            seen = self.door_seen(pos, op)
            if seen is None:
                self.app.msg.append(f'checking door {op.key}')
                return False
            if seen == 'open':
                self.log.info(f'Walk: door {op.key} is open (mark {op.mark}) '
                              f'({now - op.clicked_at:.1f}s after clicking, '
                              f'at {pos})')
                self.opening = None
                self.door_shut = None
                self.door_opened[op.key] = \
                    self.door_opened.get(op.key, 0) + 1
                return True
            # still says "Open"
            if now - op.clicked_at < self.DOOR_RECLICK_SECONDS:
                return False
            if op.clicks >= self.DOOR_CLICKS:
                # seen shut after every click: no point coming back to it
                self.opening = None
                self.door_failures[op.key] = self.MAX_DOOR_FAILURES - 1
                self.door_trouble(op.key, f'still says "Open" after '
                                  f'{op.clicks} clicks')
                return False
            mx, my = self.client.screen.mouse_xy
            self.client.screen.click_aoi(mx, my, mx, my, speed=0.5)
            self.clicks += 1
            op.clicks += 1
            op.clicked_at = self.clicked_at = time.time()
            op.hovered_at = None
            self.log.info(f'Walk: door {op.key} still shut '
                          f'{now - op.clicked_at:.1f}s after "Open": '
                          f'clicked it again at {(mx, my)}')
            return False
        limit = 3 + chebyshev(pos, op.key[0]) * self.SECONDS_PER_TILE
        if now - op.clicked_at > limit + self.MOVING_SECONDS and \
                still >= self.STILL_SECONDS:
            self.opening = None
            self.door_trouble(op.key, f'clicked "Open" but never got to it '
                              f'(at {pos})')
        self.app.msg.append(f'opening door {op.key}')
        return False

    def watch_flag(self, pos: Tile) -> None:
        """While a click's flag is watched: if the flag moves well away from
        the clicked tile the game can't get there (a shut door): stop and
        open the door, rather than walk to wherever the game goes instead.

        The minimap is drawn around the player as rendered, which trails our
        tile while running (:meth:`render_lag`): the flag's tile is worked
        out from there. Readings are a tile or so out now and then (the
        lag's only roughly known), so a move must show in two readings in a
        row; the last click's flag, still up for a moment, doesn't count."""
        fw = self.flag_watch
        now = time.time()
        if now - fw.at > self.FLAG_SECONDS:
            self.flag_watch = None
            return
        off = self.client.gauges.minimap.flag_offset()
        if off is None:
            return
        est = (pos[0] - self.lag[0] + off[0], pos[1] - self.lag[1] + off[1])
        flag = (int(round(est[0])), int(round(est[1])), pos[2])

        def away(tile):
            return max(abs(est[0] - tile[0]), abs(est[1] - tile[1]))

        d = away(fw.target)
        if fw.before is not None and now - fw.at < self.FLAG_OLD_SECONDS \
                and away(fw.before) < d:
            return  # the last click's flag, still up
        off_tiles = self.FLAG_SHUT_TILES if fw.door else self.FLAG_OFF_TILES
        fw.misses = fw.misses + 1 if d >= off_tiles else 0
        fw.last = (off, now)
        if fw.misses < self.FLAG_READINGS:
            return
        self.flag_watch = None
        self.log.info(f'Walk: flag moved from {fw.target} to {flag} '
                      f'{now - fw.at:.1f}s after clicking: '
                      + (f'door {fw.door} is shut' if fw.door else
                         "can't get there, nothing known in the way"))
        if fw.door is None:
            # the click landed somewhere the game can't stand (a tree, a
            # wall's far side): it walks to the nearest tile it can. Off
            # our way: correct now, not after walking there
            e = self.expect
            if e is not None and not e.final and \
                    self.corrections < self.MAX_CORRECTIONS:
                a = self.route_cost(e.start, flag)
                b = self.route_cost(flag, e.goal)
                off = None if a is None or b is None else a + b - e.cost
                if off is None or off >= self.FLAG_WRONG_WAY:
                    self.correct(pos, f'flag went to {flag}, off our way '
                                      f'({off})')
            return  # the expectation catches stopping short, then probes
        self.expect = None
        self.obstacle = None
        if self.door_opened.get(fw.door) and self.door_trouble(
                fw.door, 'still shut after opening it'):
            return
        self.door_shut = fw.door
        near = fw.door[0]
        if chebyshev(flag, near) > 1 and chebyshev(pos, near) > 0:
            # the game's taking us somewhere else: stop here
            self.stop_walking(pos)
            self.settling = True

    # main loop

    def update(self):
        """Keep the door's place on screen up to date (every frame)."""
        if self.door is not None:
            self.app._update_game_entities(self.door)
        if self.door_far is not None:
            self.app._update_game_entities(self.door_far)

    def step(self) -> Optional[bool]:
        """One frame: None while walking, True once stopped on the target,
        False if we gave up (see ``failed``)."""
        if not self.arrived and self.failed is None:
            self._step()
        if self.failed is not None:
            return False
        return True if self.arrived else None

    def _step(self) -> None:
        now = time.time()
        pos = self.position()
        if pos is None:
            self.app.msg.append('no position')
            if self.blind_since is None:
                self.blind_since = now
            elif now - self.blind_since > self.MAX_BLIND_SECONDS:
                self.give_up(f'no position for {now - self.blind_since:.0f}s')
            return
        self.blind_since = None

        if pos != self.last_pos:
            # the first reading isn't a move: taken as standing, so the
            # resting place of our tile on screen is known before the first
            # click (live 2026-12-29: a fresh walker never saw us stand, so
            # clicks while running left out ~3 tiles of render lag and
            # landed that far short)
            if self.last_pos is not None:
                self.last_moved = now
            self.last_pos = pos
        moving = now - self.last_moved < self.MOVING_SECONDS
        self.lag = self.render_lag(moving)
        self.track_screen(now)

        if self.target is None and not self.plan(pos):
            self.give_up('no path')
            return
        if self.close_enough(pos):
            self.log.info(f'Walk: close enough to {self.target} at {pos} in '
                          f'{now - self.started:.0f}s, {self.clicks} clicks')
            self.arrived = True
            return

        if self.screen_walk is not None:
            self.screen_walk_step(pos)
            return

        if pos == self.target and not moving and self.opening is None:
            # stopped on it, whatever the last click was meant to do (live
            # 2026-12-28: gave up there, the click's own goal missed)
            self.expect = None
            self.log.info(f'Walk: arrived at {pos} in '
                          f'{now - self.started:.0f}s, {self.clicks} clicks')
            self.arrived = True
            return

        if self.flag_watch is not None:
            self.watch_flag(pos)
            if self.failed is not None:
                return

        # check the last click did what we expected before anything else
        if self.expect is not None:
            met = self.check_expectation(pos, moving)
            if met is None:
                self.app.msg.append(f'at {pos}: {chebyshev(pos, self.expect.goal)}'
                                    f' left of {self.expect.what}')
                return
            if not met:
                return
            self.log.info(f'Walk: done: {self.expect.what}')
            self.expect = None
            # a met expectation only counts if it got us closer
            if not self.note_progress(pos):
                return

        if self.settling:
            # a click while still running back would be measured from a
            # position we've already left
            if moving or now - self.clicked_at < self.MOVING_SECONDS:
                self.app.msg.append('waiting to stop')
                return
            self.settling = False

        if self.opening is not None:
            if not self.opening_step(pos, moving):
                return

        if pos == self.target:
            if moving:
                self.app.msg.append('waiting to stop at the target')
                return
            self.log.info(f'Walk: arrived at {pos} in '
                          f'{now - self.started:.0f}s, {self.clicks} clicks')
            self.arrived = True
            return

        if not self.plan(pos):
            self.give_up('no path')
            return
        if pos == self.target:
            return  # already there: next frame
        remaining = self.path
        if self.probe_pending:
            # stopped short with no door known: look for one on the edge
            # to the next tile of the way on
            self.probe_pending = False
            nxt = self.probe_edge(pos, remaining[1])
            if nxt is not None:
                self.probe = (pos, nxt)
                self.log.info(f'Walk: stopped short with no door known: '
                              f'looking for one between {pos} and {nxt}')
        if self.probe is not None:
            key = self.probe
            if key[0] != pos:
                self.probe = None  # moved on (e.g. someone opened it)
            else:
                result = self.click_door(key)
                if result == 'clicked':
                    self.start_opening(key)
                if result is not None:
                    self.probe = None
                    if result != 'clicked':
                        self.log.info(f'Walk: no door to open between '
                                      f'{key[0]} and {key[1]} ({result})')
                return

        doors = self.cm.doors_on_path(remaining)
        through: Optional[DoorKey] = None
        door_steps = 0
        flag = True
        if doors:
            d0 = doors[0]
            key = (remaining[d0], remaining[d0 + 1])
            if key == self.door_shut:
                # known shut: open it from where we are once it's on
                # screen and we've stopped (the screen moves as we walk)
                in_sight = d0 == 0 or in_view(
                    self.client, self.door_entity(*key))
                if in_sight:
                    if now - self.last_moved < self.STILL_SECONDS:
                        self.app.msg.append('waiting to stop to open door')
                        return
                    self.open_door(pos, key)
                    return
                limit = d0  # walk up to it
            else:
                # walk straight through: the flag shows if it's shut
                through, door_steps = key, d0
                limit = doors[1] if len(doors) > 1 else len(remaining) - 1
        else:
            limit = len(remaining) - 1

        # furthest tile we can click on the minimap (up to the next door)
        reach = self.max_click_tiles()
        best = 0
        for k in range(1, limit + 1):
            t = remaining[k]
            # from the player as drawn (the minimap's centre): running,
            # a far click with the lag left out fell off the minimap
            # (live 2026-12-28: "stopped 8 tiles short")
            if math.hypot(t[0] - pos[0] + self.lag[0],
                          t[1] - pos[1] + self.lag[1]) > reach:
                break
            best = k
        if best == 0:
            self.app.msg.append('nothing in reach')
            return
        if through is not None:
            d0 = door_steps
            if best <= d0:
                through = None  # the door's beyond this click
            elif through == self.door_checked:
                pass  # just looked at it: not shut, straight through
            elif best < min(d0 + 1 + self.PAST_DOOR_TILES, limit) and d0 > 0:
                # only just past it: the flag can't show it's shut. Walk
                # toward it first; the next click goes further past.
                best, through = d0, None
            else:
                # where a shut door would move the flag clearly: past the
                # door, far from anywhere we can reach with it shut
                near = self.near_side(pos)
                k = next((k for k in range(best, d0, -1) if self.clearance(
                    remaining[k], near) >= self.CLEAR_TILES), None)
                if k is None:
                    # nowhere (e.g. into a small house): walk through
                    # anyway, as with any obstacle; if it's shut we stop
                    # at it and that's when it's opened. No look first
                    # (live 2026-12-28: 3 blank hovers, ~2 s, at every
                    # open door we started beside). Click where a shut
                    # door leaves us AT it, not somewhere along the wall
                    # (live 2026-12-29 Castle Wars: a click 6 west of the
                    # door's line took us 6 west, then back)
                    flag = False
                    door_tile = remaining[d0]
                    best = next((k for k in range(best, d0 + 1, -1)
                                 if chebyshev(self.fallback(
                                     remaining[k], near) or door_tile,
                                     door_tile) <= 1), d0 + 1)
                    self.log.info(f'Walk: no tile in reach past door '
                                  f'{through} where its flag would tell: '
                                  f'through anyway, a stop at it says '
                                  f'it\'s shut')
                else:
                    best = k
        final = best == limit
        if final and not doors and self.spread:
            best = random.randint(max(1, best - self.spread), best)
        if not final and through is None and \
                not (doors and best >= doors[0]):
            # a tile a misplaced click can't turn into the long way round
            # (not a walk up to a door: that's aimed at the door)
            r = self.safe_radius(moving)
            lo = max(1, best - self.SAFE_LOOK_BACK)
            k = next((k for k in range(best, lo - 1, -1)
                      if self.safe_click(remaining[k], r)), None)
            if k is None and r > 1:
                k = next((k for k in range(best, lo - 1, -1)
                          if self.safe_click(remaining[k], 1)), None)
            if k is not None and k != best:
                self.log.info(f'Walk: {remaining[best]} too near '
                              f'obstacles: clicking {remaining[k]}')
                best = k
        cost = best + (DOOR_COST if through else 0)
        tile = remaining[best]
        if not final and through is None and best >= self.SPLASH_FROM:
            tile, cost = self.splash(pos, remaining, best, reach)
        self.walk_to(pos, tile, cost, final=final,
                     door=through, door_steps=door_steps, flag=flag)
