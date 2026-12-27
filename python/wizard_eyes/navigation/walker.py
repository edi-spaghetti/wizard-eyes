"""Walking to a tile with the cache-built collision map.

    walker = Walker(app, [tile, ...])
    ...  # every frame, after updating gauges, game_screen, mouse_options
    walker.update()
    result = walker.step()   # None: walking, True: there, False: gave up

By default it stops on exactly that tile. To use something in the game that
isn't needed: pass ``done`` (e.g. :func:`in_view` of its entity), and walking
ends, still moving, as soon as that's true; clicking the entity makes the
game walk the rest. ``spread`` varies which tile is clicked at the end.

Plans a path with ``CollisionMap.find_path`` and follows it by clicking the
furthest path tile that's safely inside the minimap, re-clicking shortly
before reaching it. At a closed door it stops on the tile before, hovers the
door itself (top-down it's a thin line along the edge between the two tiles,
see :meth:`Walker.door_edge_bbox`) and clicks only if the mouse text says
"Open"; it walks on once the door shows "Close" (open), or, when the
"Open" has gone from the edge after a few hovers (a gate swings out of the
way), walks through as a check: a missing "Open" alone is no proof.

Every click comes with an expectation of what happens next (see
:class:`Expectation`): the player reaches the clicked tile in time, without
straying from a shortest route there. When that fails the walker stops,
re-checks the situation (e.g. hovers the door again) before doing anything
else, and gives up after a couple of failures instead of retrying blindly.
Stopping short on the route where the map knows no door is put down to a door
or gate the map doesn't know about: the edge to the next path tile is probed
for an "Open" like a known door before anything else.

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
    reached: bool = False
    """Passed over the goal while moving (must stop on it to count)."""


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
    frames: int = 0
    moved_at: float = 0.0


class Walker:

    RECLICK_DISTANCE = 4
    """Click the next waypoint once this close (tiles) to the current one."""

    MOVING_SECONDS = 1.5
    """Counted as stopped once the position hasn't changed for this long."""

    SECONDS_PER_TILE = 0.7
    """Walking pace allowance (walking is 0.6s per tile, running 0.3s)."""

    MAX_DETOUR = 2
    """A position further than this (route cost) from any shortest route
    to the clicked tile means we're not going where we expected."""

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
    """Hovers over a door's tiles without finding Open / Close before
    trying (once) to walk through. An open door has swung off its edge, so
    nothing shows there; a shut one showed "Open" within 3 hovers in every
    live test (2026-12-27, 20 doors)."""

    SCREEN_CLICK_TILES = 2
    """Clicks this close (tiles) go on the game screen, not the minimap:
    a minimap tile is 4 pixels, and live (2026-12-27) one-tile minimap
    clicks north or east often landed on our own tile, so the player didn't
    move (stopped short at doors, "can't get through" open doors)."""

    SCREEN_CLICK_FRAMES = 8
    """Frames spent finding "Walk here" on a tile before clicking the
    minimap instead."""

    DOOR_OPEN_SECONDS = 2.0
    """Wait after clicking "Open" before checking the door again (the
    player may have to step next to it, then it takes a tick to swing)."""

    DOOR_GONE_HOVERS = 3
    """After clicking "Open": hovers on the door's edge showing neither
    "Open" nor "Close" before taking it as probably open (a gate swings
    out of the way) and walking through to check."""

    DOOR_EDGE_BANDS = ((0.04, 0.20), (0.04, 0.20), (-0.20, -0.04))
    """Where door hovers are aimed, in turn: strips along the edge between
    the two tiles, in tiles across it from the edge (+ toward the far tile,
    - toward ours). Top-down a door is a thin line just beyond that edge:
    the Taverley gate 0.09-0.14 of a tile, the Castle Wars large door
    0.04-0.22 (2026-12-21); hovering the tiles beside them said "Walk here".
    Our side only every third try: there the Castle Wars door said "Open"
    but clicks didn't open it."""

    DOOR_EDGE_ENDS = 0.15
    """Part of the edge's length left out at each end (posts, walls)."""

    DOOR_HOVER_SETTLE = 0.3
    """Seconds after moving the mouse before its text is believed (the
    frame must be grabbed after the game updated it)."""

    MINIMAP_MARGIN = 8
    """Pixels kept clear of the minimap's safe radius."""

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
        self.detour_cache: Dict[Tile, int] = {}
        self.obstacle: Optional[DoorKey] = None
        """Door we're currently trying to get through."""
        self.obstacle_since = 0.0
        self.crossed_cache: Dict[Tile, bool] = {}
        # doors
        self.door: Optional[GameEntity] = None
        self.door_key: Optional[DoorKey] = None
        self.door_hovers = 0
        self.door_clicked_at = 0.0
        self.door_open: Optional[DoorKey] = None
        """Door seen open (mouse text "Close"): we may walk through it."""
        self.door_blind: Optional[DoorKey] = None
        """Door we couldn't find on screen and are trying to walk through
        anyway (once)."""
        self.door_failures: Dict[DoorKey, int] = {}
        self.door_moved_at = 0.0
        self.door_logged = False
        self.door_far: Optional[GameEntity] = None
        self.probe: Optional[DoorKey] = None
        """Edge to look for an unknown door / gate on: we stopped short
        there with no door known on the way."""
        self.probe_pending = False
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
        x, y, z = self.client.gauges.minimap.gps.get_coordinates()
        if x == -1:
            return None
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

    def plan(self, pos: Tile) -> bool:
        t = time.perf_counter()
        # several goals: the closest to walk to, then stick to it
        path = self.cm.find_path(pos, self.target or self.goals,
                                 doors=self.doors)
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
        """Screen point of a tile's centre on the minimap."""
        mm = self.client.gauges.minimap
        x1, y1, _, _ = mm.get_bbox()
        ox, oy = mm.orb_xy
        dx, dy = tile[0] - pos[0], tile[1] - pos[1]
        return (x1 + ox + dx * mm.tile_size,
                y1 + oy - dy * mm.tile_size)

    def click(self, x: int, y: int):
        self.client.screen.click_aoi(x - 1, y - 1, x + 1, y + 1, speed=0.5)
        self.clicked_at = time.time()

    def stop_walking(self, pos: Tile):
        """Click our own tile on the minimap, so the game stops walking us
        somewhere we didn't expect."""
        self.click(*self.minimap_xy(pos, pos))
        self.log.info(f'Walk: stopping at {pos}')

    # expectations

    def walk_to(self, pos: Tile, tile: Tile, cost: int, final: bool,
                door: Optional[DoorKey] = None):
        """Click a tile (on the game screen when it's close, else on the
        minimap) and record what should happen."""
        if chebyshev(pos, tile) <= self.SCREEN_CLICK_TILES:
            entity = self._tile_entity(tile)
            if in_view(self.client, entity):
                self.screen_walk = ScreenWalk(pos, tile, cost, final, door,
                                              entity)
                return
        self._minimap_walk(pos, tile, cost, final, door)

    def _minimap_walk(self, pos: Tile, tile: Tile, cost: int, final: bool,
                      door: Optional[DoorKey]):
        self.click(*self.minimap_xy(pos, tile))
        self._expect(pos, tile, cost, final, door)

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
                               sw.door)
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
                         how='on screen')
            return
        # something else under the mouse (an open door, an NPC): elsewhere
        sw.frames += 1
        self.client.screen.mouse_to_object(sw.entity, method=method)
        sw.moved_at = now

    def _expect(self, pos: Tile, tile: Tile, cost: int, final: bool,
                door: Optional[DoorKey], how: str = ''):
        what = f'walk {pos} -> {tile}' + (f' through door {door}'
                                           if door else '')
        self.log.info(f'Walk: expect {what} (cost {cost})'
                      + (f', clicked {how}' if how else ''))
        self.clicks += 1
        self.expect = Expectation(
            what, pos, tile, cost,
            # a final click only counts once we've stopped on the tile
            deadline=time.time() + 2 + cost * self.SECONDS_PER_TILE +
            (self.MOVING_SECONDS if final else 0),
            final=final, door=door)
        self.detour_cache = {}
        if door is not None and self.obstacle != door:
            self.obstacle = door
            self.obstacle_since = time.time()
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
                chebyshev(pos, e.goal) <= self.RECLICK_DISTANCE:
            return True
        stopped = not moving and now - self.clicked_at > self.MOVING_SECONDS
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
            elif now - self.obstacle_since > self.OBSTACLE_SECONDS:
                self.fail(pos, moving, (
                    f'expected {e.what}, but not past the door after '
                    f'{now - self.obstacle_since:.1f}s, at {pos}'))
                return False
        reason = None
        detour = self.detour(pos)
        if detour is None:
            # standing where the map data says we can't: data mismatch,
            # not evidence we're lost; the other checks still apply
            self.app.msg.append(f'{pos} not walkable in map data')
        elif detour > self.MAX_DETOUR:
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

    def fail(self, pos: Tile, moving: bool, message: str,
             probe: bool = False):
        e = self.expect
        self.expect = None
        self.failures += 1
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
            # the door is the likely cause: look at it again before
            # trusting it's open
            n = self.door_failures.get(e.door, 0) + 1
            self.door_failures[e.door] = n
            if self.door_open == e.door:
                self.door_open = None
            if self.door_blind == e.door:
                self.door_blind = None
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
        self.door_clicked_at = 0.0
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

    def check_door(self, pos: Tile, nxt: Tile, probe: bool = False) -> None:
        """Standing next to a door: find out whether it's open (mouse text
        "Close ...") and open it if it's shut ("Open ..."), hovering the door
        itself on the edge between the tiles. Sets ``door_open`` once it's
        seen open, or ``door_blind`` when it's probably open (its "Open"
        gone after clicking) or can't be found: walking through checks.

        :param probe: no door is known here (we stopped short): nothing
            found ends the probe instead of trying to walk through."""
        door = self.door_entity(pos, nxt)
        key = self.door_key
        now = time.time()
        if now - self.door_clicked_at < self.DOOR_OPEN_SECONDS:
            self.app.msg.append('waiting for door to open')
            return
        band = self.DOOR_EDGE_BANDS[self.door_hovers %
                                    len(self.DOOR_EDGE_BANDS)]
        edge = self.door_edge_bbox(pos, nxt, band)
        if edge is not None and not self.door_logged:
            self.door_logged = True
            far = None
            try:
                far = tuple(int(v) for v in self.door_far.get_bbox())
            except (AttributeError, TypeError, ValueError):
                pass
            self.log.info(f'Walk: door {key}: tiles on screen at '
                          f'{tuple(int(v) for v in door.get_bbox())} and '
                          f'{far}, hovering strips like {edge}')
        if edge is not None:
            def method():
                return edge
            if not door.is_inside(*self.client.screen.mouse_xy,
                                  method=method):
                self.client.screen.mouse_to_object(door, method=method)
                self.door_moved_at = now
                self.app.msg.append(f'hovering door {key} edge')
                return
            if now - self.door_moved_at < self.DOOR_HOVER_SETTLE:
                self.app.msg.append('waiting for the mouse text')
                return
            text = self.client.mouse_options.state or ''
            if re.search('^[Cc]lose', text):
                self.log.info(f'Walk: door {key} is open ({text!r})')
                self.door_open = key
                self.door_clicked_at = 0.0
                return
            if re.search('^[Oo]pen', text):
                if self.door_clicked_at:
                    # clicked "Open" earlier and it still says "Open"
                    n = self.door_failures.get(key, 0) + 1
                    self.door_failures[key] = n
                    self.door_clicked_at = 0.0
                    self.log.warning(f'Walk: door {key} still shut after '
                                     f'clicking Open ({text!r}), failure '
                                     f'{n}/{self.MAX_DOOR_FAILURES}')
                    if n >= self.MAX_DOOR_FAILURES:
                        self.give_up(f"door {key} won't open")
                    return
                if self.app._click_entity(door, 1.2, 1.8, '^[Oo]pen',
                                          method=method):
                    self.log.info(f'Walk: clicked {text!r} on door {key} '
                                  f'at {self.client.screen.mouse_xy}')
                    self.door_clicked_at = time.time()
                    self.door_hovers = 0
                return
        else:
            text = None
            self.app.msg.append(f'door {key} not on screen')
        # neither "Open" nor "Close" on this part of the edge: try the
        # next (a door is thin), a few times
        self.door_hovers += 1
        if self.door_clicked_at:
            if self.door_hovers >= self.DOOR_GONE_HOVERS:
                # its "Open" has gone from the edge: a gate swings out of the
                # way (its "Close" is elsewhere). Not proof: walk through
                # with the usual expectation, a failure brings us back here.
                self.log.info(f'Walk: door {key}: no "Open" on its edge in '
                              f'{self.door_hovers} hovers after clicking it '
                              f'(mouse text {text!r}): probably open, '
                              f'walking through to check')
                self.door_blind = key
                self.door_clicked_at = 0.0
                self.door_hovers = 0
            return
        if self.door_hovers >= self.DOOR_HOVERS:
            self.door_hovers = 0
            if probe:
                self.log.info(f'Walk: no door found on {key} after '
                              f'{self.DOOR_HOVERS} hovers (mouse text '
                              f'{text!r})')
                self.probe = None
                return
            # no "Open" / "Close" on the door's edge: maybe someone opened
            # it and it swung out of the way. Walk through once, with the
            # usual expectation; a failure brings us back here.
            if self.door_failures.get(key, 0):
                self.give_up(f"can't find door {key} on screen (mouse "
                             f"text {text!r}) and walking through failed")
                return
            self.log.info(f'Walk: door {key} not found after '
                          f'{self.DOOR_HOVERS} hovers (mouse text '
                          f'{text!r}), trying to walk through once')
            self.door_blind = key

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
            self.last_pos = pos
            self.last_moved = now
        moving = now - self.last_moved < self.MOVING_SECONDS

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

        # check the last click did what we expected before anything else
        if self.expect is not None:
            met = self.check_expectation(pos, moving)
            if met is None:
                self.app.msg.append(f'{self.expect.what}: '
                                f'{chebyshev(pos, self.expect.goal)} left')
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
            elif self.door_open == key or self.door_blind == key:
                # opened it (or its "Open" is gone): walk on, the next
                # expectation checks
                self.log.info(f'Walk: unknown door at {key} dealt with')
                self.probe = None
                self.door_open = self.door_blind = None
            else:
                self.check_door(pos, key[1], probe=True)
                return
        doors = self.cm.doors_on_path(remaining)
        through: Optional[DoorKey] = None
        if doors and doors[0] == 0:
            key = (remaining[0], remaining[1])
            if self.door_open == key or self.door_blind == key:
                through = key
                doors = doors[1:]
            elif moving:
                self.app.msg.append('waiting to stop at door')
                return
            else:
                self.check_door(pos, remaining[1])
                return

        # furthest tile we can click on the minimap without passing a
        # (closed) door
        limit = doors[0] if doors else len(remaining) - 1
        reach = self.max_click_tiles()
        best = 0
        for k in range(1, limit + 1):
            t = remaining[k]
            if math.hypot(t[0] - pos[0], t[1] - pos[1]) > reach:
                break
            best = k
        if best == 0:
            self.app.msg.append('nothing in reach')
            return
        final = best == limit
        if final and not doors and self.spread:
            best = random.randint(max(1, best - self.spread), best)
        cost = best + (DOOR_COST if through else 0)
        self.walk_to(pos, remaining[best], cost, final=final,
                     door=through)
        if through:
            # past this door (or failed at it): look again next time
            self.door_open = self.door_blind = None
