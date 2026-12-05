"""Routes taken by a hand-played account: recording and analysis.

The route recorder (experiments ``bots/route/route_recorder.py``) reads the player's tile from RuneLite's World
Location overlay (grid info, see ``game_objects/gauges/grid_info.py``) and
writes a JSON-lines file; ``utility/route_report.py`` splits it into legs
(walking between stops), stops and transports, and compares every leg with
the shortest walk the collision map knows.

File format, one JSON object per line:

- ``{"t": 1733241600.5, "tile": [3222, 3218, 0]}``: the player was first
  seen on this tile at time ``t`` (only changes are written)
- ``{"t": ..., "event": "start" | "stop" | "lost" | "found" | "state" |
  "pause" | "resume" | "skills", ...}``: recorder start/stop, coordinates
  unreadable / readable again, login state while unreadable
  (``"state": "login"`` etc.), paused by hand, skill levels read from the
  Skills tab (``"levels": {"attack": 1, ..., "total": 32}``)
"""

import json
import math
from dataclasses import dataclass, field
from typing import Callable, Iterable, List, Optional, Tuple, Union

Tile = Tuple[int, int, int]

FORMAT_VERSION = 1

TICK = 0.6
MAX_STEP_PER_TICK = 2
"""Running moves 2 tiles a tick."""
TRANSPORT_TILES = 12
"""A jump farther than this between two readings is a transport (ladder,
teleport, boat), not walking."""
DWELL_SECONDS = 8.0
"""Standing still at least this long is a stop (talking, skilling, fighting,
banking) and ends a leg."""
LUMBRIDGE_SPAWN = (3222, 3218, 0)
TRIP_TILES = 10

RUN_SPEED = MAX_STEP_PER_TICK / TICK
WALK_SPEED = 1 / TICK


def cheb(a: Tile, b: Tile) -> int:
    """Tiles between two tiles the way the game walks (diagonals count 1)."""
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


def plausible(tile: Tile) -> bool:
    x, y, z = tile
    return 1000 <= x <= 4500 and 1000 <= y <= 13000 and 0 <= z <= 3


class TileFilter:
    """Turns raw overlay readings into trusted tile changes.

    One misread frame must not become a teleport: a reading that is a
    walking step away from the last trusted tile is taken at once; anything
    farther (or on another plane) only when the next reading agrees.
    """

    def __init__(self):
        self.tile: Optional[Tile] = None
        self.time: float = 0.0
        self._pending: Optional[Tile] = None

    def feed(self, t: float, tile: Optional[Tile]) -> Optional[Tile]:
        """Returns the new tile when the player has moved, else None."""
        if tile is None or not plausible(tile):
            return None
        if tile == self.tile:
            self._pending = None
            self.time = t
            return None
        if self.tile is not None and tile[2] == self.tile[2]:
            ticks = max(1, math.ceil((t - self.time) / TICK))
            if cheb(tile, self.tile) <= ticks * MAX_STEP_PER_TICK + 1:
                return self._accept(t, tile)
        if tile == self._pending:
            return self._accept(t, tile)
        self._pending = tile
        return None

    def _accept(self, t: float, tile: Tile) -> Tile:
        self.tile, self.time, self._pending = tile, t, None
        return tile


@dataclass
class Sample:
    t: float
    tile: Tile


@dataclass
class Stop:
    start: float
    end: float
    tile: Tile

    @property
    def seconds(self) -> float:
        return self.end - self.start


@dataclass
class Transport:
    t: float
    origin: Tile
    dest: Tile

    @property
    def kind(self) -> str:
        if self.origin[2] != self.dest[2] and cheb(self.origin,
                                                    self.dest) <= 4:
            return 'stairs / ladder'
        if self.dest[2] == 0 and cheb(self.dest, LUMBRIDGE_SPAWN) <= 4:
            return 'to Lumbridge (Home Teleport or death)'
        if abs(self.origin[1] - self.dest[1]) in range(6390, 6411):
            return 'underground entrance / exit'
        return 'teleport / boat / other'


@dataclass
class Leg:
    samples: List[Sample] = field(default_factory=list)
    shortest: Optional[int] = None
    """Tiles on the shortest known walk (None: not worked out / no path)."""

    @property
    def start(self) -> Sample:
        return self.samples[0]

    @property
    def end(self) -> Sample:
        return self.samples[-1]

    @property
    def seconds(self) -> float:
        return self.end.t - self.start.t

    @property
    def walked(self) -> int:
        return sum(cheb(a.tile, b.tile)
                   for a, b in zip(self.samples, self.samples[1:]))

    @property
    def speed(self) -> float:
        return self.walked / self.seconds if self.seconds > 0 else 0.0

    @property
    def extra(self) -> Optional[int]:
        return None if self.shortest is None else self.walked - self.shortest

    @property
    def is_trip(self) -> bool:
        """Going somewhere (its end at least TRIP_TILES from its start), not
        moving about in one place (a puzzle room, a fight, skilling): only
        trips are judged for detours and pace."""
        return cheb(self.start.tile, self.end.tile) >= TRIP_TILES

    @property
    def slack_seconds(self) -> float:
        """Time a run straight along the shortest walk would have saved
        (trips only)."""
        if not self.is_trip:
            return 0.0
        best = (self.shortest if self.shortest is not None
                else self.walked) / RUN_SPEED
        return max(0.0, self.seconds - best)

    def flags(self, min_tiles: int = 10) -> List[str]:
        out: List[str] = []
        if self.walked < min_tiles or not self.is_trip:
            return out
        if self.extra is not None and self.extra >= 8 \
                and self.walked > 1.2 * self.shortest:
            out.append(f'detour +{self.extra} tiles')
        if self.walked >= 20 and self.speed < 0.75 * RUN_SPEED:
            out.append('walking, not running' if self.speed < 1.15 *
                       WALK_SPEED else 'slow')
        return out


Item = Union[Leg, Stop, Transport]


@dataclass
class Gap:
    """Coordinates unreadable (logged out, overlay hidden, a menu over it)."""
    start: float
    end: float
    reason: str = ''


def load(lines: Iterable[str]) -> Tuple[List[Sample], List[Gap], dict]:
    """Samples, unreadable gaps and the start event from a recording."""
    samples: List[Sample] = []
    gaps: List[Gap] = []
    header: dict = {}
    lost_at: Optional[float] = None
    reason = ''
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        t = float(rec.get('t', 0))
        if 'tile' in rec:
            samples.append(Sample(t, tuple(int(v) for v in rec['tile'])))
            continue
        event = rec.get('event')
        if event == 'start' and not header:
            header = rec
        elif event == 'lost' and lost_at is None:
            lost_at, reason = t, ''
        elif event == 'pause':
            if lost_at is None:
                lost_at = t
            reason = 'paused'
        elif event == 'state' and lost_at is not None and \
                reason != 'paused':
            reason = rec.get('state', '')
        elif event in ('found', 'resume', 'stop') and lost_at is not None:
            gaps.append(Gap(lost_at, t, reason))
            lost_at = None
    return samples, gaps, header


def split(samples: List[Sample], gaps: Iterable[Gap] = (),
          dwell: float = DWELL_SECONDS) -> List[Item]:
    """Legs, stops and transports, in time order.

    A recording holds only tile changes, so standing still shows as a long
    time between two samples; an unreadable gap ends a leg without
    counting as a stop.
    """
    gaps = list(gaps)

    def gap_between(a: float, b: float) -> bool:
        return any(a <= g.start and g.end <= b for g in gaps)

    items: List[Item] = []
    leg = Leg()

    def close_leg():
        nonlocal leg
        if len(leg.samples) > 1:
            items.append(leg)
        leg = Leg()

    for i, s in enumerate(samples):
        if not leg.samples:
            leg.samples.append(s)
        else:
            prev = leg.samples[-1]
            far = s.tile[2] != prev.tile[2] or \
                cheb(s.tile, prev.tile) > TRANSPORT_TILES
            if far:
                close_leg()
                items.append(Transport(s.t, prev.tile, s.tile))
            leg.samples.append(s)
        nxt = samples[i + 1] if i + 1 < len(samples) else None
        if nxt is None:
            break
        if gap_between(s.t, nxt.t):
            close_leg()
        elif nxt.t - s.t >= dwell:
            close_leg()
            items.append(Stop(s.t, nxt.t, s.tile))
            leg.samples.append(s)
    close_leg()
    return items


def add_shortest(items: Iterable[Item],
                 find_path: Callable[[Tile, Tile], Optional[list]]):
    """Fill in each leg's shortest walk with ``find_path(start, end)``
    (e.g. ``CollisionMap.find_path``)."""
    for item in items:
        if isinstance(item, Leg) and item.start.tile[2] == item.end.tile[2]:
            try:
                path = find_path(item.start.tile, item.end.tile)
            except Exception:
                path = None
            item.shortest = None if path is None else len(path) - 1
