"""Per-tile movement data built from the game cache (see
``utility/map_data.py``), and a pathfinder over it.

The data file holds, per 64x64 region, a ``uint8 [plane, x, y]`` movement
mask keyed ``m<region id>`` (bits: directions the player can step from the
tile) and, for regions with doors, a mask keyed ``d<region id>`` of steps
blocked only by a door that can be opened. Bits match
``wizard_eyes.cache.collision.MOVE_*``.
"""

import heapq
import json
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple, Union

import numpy

from ..file_path_utils import ensure_local, get_root

REGION_SIZE = 64

MOVE_N = 0x1
MOVE_E = 0x2
MOVE_S = 0x4
MOVE_W = 0x8
MOVE_NE = 0x10
MOVE_SE = 0x20
MOVE_SW = 0x40
MOVE_NW = 0x80

# same order the game client tries neighbours in
STEPS = (
    (MOVE_W, -1, 0),
    (MOVE_E, 1, 0),
    (MOVE_S, 0, -1),
    (MOVE_N, 0, 1),
    (MOVE_SW, -1, -1),
    (MOVE_SE, 1, -1),
    (MOVE_NW, -1, 1),
    (MOVE_NE, 1, 1),
)
_STEP_BITS = {(dx, dy): bit for bit, dx, dy in STEPS}

Tile = Tuple[int, int, int]

DEFAULT_PATH = 'data/maps/collision/movement.npz'

DOOR_COST = 5
"""Extra steps a door costs (stop, click it, wait for it to open)."""

# find_path costs: steps first (scaled so nothing below can outweigh one
# step), then how far it is on the ground, then the wander noise
_STEP_SCALE = 1 << 32
_STRAIGHT = 1000
_DIAGONAL = 1414

WANDER_BLOCK = 4
"""Wander noise comes in blocks of this many tiles a side, so a seeded path
picks a lane (e.g. one side of a road) rather than zigzagging."""
WANDER_BLOCK_COST = 1200
"""Most noise a block adds per step taken in it: a little under three
diagonals' worth of extra ground (0.414 each), so a seeded path swings a
tile or few to one side, never further than the step count allows."""
WANDER_TILE_COST = 300
"""Most noise one tile adds."""

# find_path with slack: a second search where noise can outweigh steps
_LOOSE_STEP = 1000
_LOOSE_DIAGONAL = 60
LOOSE_BLOCK = 5
LOOSE_BLOCK_COST = 900
"""Most noise a block adds per step in it, against 1000 a step: a few
blocks of high noise on the shortest way make a way a step or few longer
worth taking (capped by ``slack``)."""
LOOSE_TILE_COST = 150
LOOSE_H_NOISE = 300
CORRIDOR = 6
"""Seeded paths keep within this many tiles of the plain shortest one."""
"""Noise per step the loose search's heuristic expects (see find_path)."""


def read_meta(path: Union[str, Path]) -> dict:
    with numpy.load(path) as npz:
        return json.loads(str(npz['meta']))


def region_of(x: int, y: int) -> int:
    return ((x >> 6) << 8) | (y >> 6)


class CollisionMap:
    """Read-only per-tile movement masks for the whole world."""

    def __init__(self, path: Union[str, Path, None] = None):
        if path is None:
            path = Path(get_root()) / DEFAULT_PATH
            ensure_local(str(path))
        self.path = Path(path)
        self._npz = numpy.load(self.path)
        self._keys = set(self._npz.files)
        self._cache: Dict[str, Optional[numpy.ndarray]] = {}

    @property
    def meta(self) -> dict:
        return json.loads(str(self._npz['meta']))

    def _grid(self, key: str) -> Optional[numpy.ndarray]:
        try:
            return self._cache[key]
        except KeyError:
            grid = self._npz[key] if key in self._keys else None
            self._cache[key] = grid
            return grid

    def _lookup(self, prefix: str, x: int, y: int, z: int) -> int:
        grid = self._grid(f'{prefix}{region_of(x, y)}')
        if grid is None or not 0 <= z < grid.shape[0]:
            return 0
        return int(grid[z, x & 63, y & 63])

    def mask(self, x: int, y: int, z: int) -> int:
        """Directions the player can step from a tile (0 if unknown)."""
        return self._lookup('m', x, y, z)

    def door_mask(self, x: int, y: int, z: int) -> int:
        """Directions blocked from a tile only by a door."""
        return self._lookup('d', x, y, z)

    def walkable(self, x: int, y: int, z: int) -> bool:
        return self.mask(x, y, z) != 0

    def can_step(self, x: int, y: int, z: int, dx: int, dy: int,
                 doors: bool = False) -> bool:
        bit = _STEP_BITS[(dx, dy)]
        m = self.mask(x, y, z)
        if doors:
            m |= self.door_mask(x, y, z)
        return bool(m & bit)

    def is_door_step(self, a: Tile, b: Tile) -> bool:
        """True if stepping from a to b goes through a (closed) door."""
        bit = _STEP_BITS.get((b[0] - a[0], b[1] - a[1]))
        return bool(bit and self.door_mask(*a) & bit)

    def neighbours(self, tile: Tile, doors: bool = True):
        """(next tile, cost) for every possible step."""
        x, y, z = tile
        m = self.mask(x, y, z)
        d = self.door_mask(x, y, z) if doors else 0
        for bit, dx, dy in STEPS:
            if m & bit:
                yield (x + dx, y + dy, z), 1
            elif d & bit:
                yield (x + dx, y + dy, z), 1 + DOOR_COST

    def find_path(self, start: Tile, end: Union[Tile, Iterable[Tile]],
                  doors: bool = True, max_nodes: int = 500_000,
                  seed: Optional[int] = None, slack: int = 0,
                  ) -> Optional[List[Tile]]:
        """Shortest walking path from start to end, inclusive, or None.

        ``end`` is one tile, or several (e.g. the tiles an object can be
        used from): the path then goes to whichever is closest to walk to.

        Every step costs 1 (diagonals too, like in game); going through a
        closed door costs ``DOOR_COST`` more. Same plane only for now.

        Many paths are equally short in steps (a diagonal costs the same as
        a straight step, so a walk can bulge sideways for free). Among them
        the one closest to a straight line on the ground wins (straight
        steps 1, diagonals 1.414): before 2026-12-29 the tie went to the
        lowest x, so routes bulged west (Grand Exchange -> Varrock West
        bank: 4-6 tiles west and back). With ``seed`` the tie-break also
        gets some noise (see :data:`WANDER_BLOCK`), the same for the same
        seed: a different seed takes a different one of the shortest ways.

        ``slack`` (with ``seed``): a path up to this many steps longer than
        the shortest may be taken instead, when the seed's noise favours it
        (:data:`LOOSE_BLOCK_COST`): now and then the other way round a
        building, a wider line through a field.
        """
        if isinstance(end, tuple) and len(end) == 3 \
                and isinstance(end[0], int):
            ends = [end]
        else:
            ends = list(end)
        # unwalkable goals (e.g. an object's own tile) can never be
        # reached; searching for them would scan everything reachable
        goals = {e for e in ends if e[2] == start[2]
                 and (self.walkable(*e) or self.door_mask(*e))}
        if start in ends:
            return [start]
        if not goals:
            return None
        if seed is None:
            noise = None
        else:
            def noise(t):
                return (hash((seed, t[0] // WANDER_BLOCK,
                              t[1] // WANDER_BLOCK)) % WANDER_BLOCK_COST +
                        hash((seed, t[0], t[1])) % WANDER_TILE_COST)
        path = self._search(start, goals, doors, max_nodes, _STEP_SCALE,
                            _STRAIGHT, _DIAGONAL, None)
        if path is None or seed is None:
            return path
        # the seeded ways stay near the plain one: searching only there
        # costs little more than the plain search (the whole map with
        # noise took 2-5x as long, ~3 s on a VM for 280 steps)
        r = CORRIDOR
        corridor = {(x + dx, y + dy) for x, y, _ in path
                    for dx in range(-r, r + 1) for dy in range(-r, r + 1)}
        path = self._search(start, goals, doors, max_nodes, _STEP_SCALE,
                            _STRAIGHT, _DIAGONAL, noise,
                            allowed=corridor) or path
        if slack <= 0:
            return path

        def loose(t):
            # (ints only: str hashes change from run to run)
            return (hash((seed, 1, t[0] // LOOSE_BLOCK,
                          t[1] // LOOSE_BLOCK)) % LOOSE_BLOCK_COST +
                    hash((seed, 1, t[0], t[1])) % LOOSE_TILE_COST)
        # the heuristic counts some noise per step: not admissible, so
        # not always the best of the noisy ways, but far fewer tiles
        # searched (the noise only has to vary the way, and slack still
        # caps it)
        other = self._search(start, goals, doors, max_nodes, _LOOSE_STEP,
                             0, _LOOSE_DIAGONAL, loose,
                             h_step=_LOOSE_STEP + LOOSE_H_NOISE,
                             allowed=corridor)
        if other is not None and \
                self.path_cost(other) <= self.path_cost(path) + slack:
            return other
        return path

    def path_cost(self, path: List[Tile]) -> int:
        """Steps along a path, plus ``DOOR_COST`` for each door on it."""
        return len(path) - 1 + DOOR_COST * len(self.doors_on_path(path))

    def _search(self, start: Tile, goals: set, doors: bool, max_nodes: int,
                scale: int, straight: int, diagonal: int,
                noise: Optional[Callable[[Tile], int]],
                h_step: Optional[int] = None,
                allowed: Optional[set] = None,
                ) -> Optional[List[Tile]]:
        """A* over steps costing ``scale`` each (a door ``DOOR_COST`` more)
        plus ``straight`` / ``diagonal`` by direction plus ``noise`` of the
        tile stepped onto."""
        if len(goals) <= 64:
            goal_list = list(goals)

            def h(t):
                # steps, and the least ground cost for them
                best = None
                for gx, gy, _ in goal_list:
                    dx, dy = abs(t[0] - gx), abs(t[1] - gy)
                    lo, hi = (dx, dy) if dx < dy else (dy, dx)
                    v = hi * (h_step or scale + straight) + \
                        lo * max(0, diagonal - straight)
                    if best is None or v < best:
                        best = v
                return best
        else:
            def h(_):
                return 0

        parents = {start: None}
        cost = {start: 0}
        heap = [(h(start), 0, start)]
        expanded = 0
        while heap:
            _, g, tile = heapq.heappop(heap)
            if tile in goals:
                path = [tile]
                while parents[path[-1]] is not None:
                    path.append(parents[path[-1]])
                return path[::-1]
            if g > cost[tile]:
                continue
            expanded += 1
            if expanded > max_nodes:
                return None
            x, y = tile[0], tile[1]
            for nxt, step in self.neighbours(tile, doors=doors):
                if allowed is not None and (nxt[0], nxt[1]) not in allowed:
                    continue
                ng = g + step * scale + (
                    straight if nxt[0] == x or nxt[1] == y
                    else diagonal)
                if noise is not None:
                    ng += noise(nxt)
                if ng < cost.get(nxt, 1 << 62):
                    cost[nxt] = ng
                    parents[nxt] = tile
                    heapq.heappush(heap, (ng + h(nxt), ng, nxt))
        return None

    def doors_on_path(self, path: List[Tile]) -> List[int]:
        """Indexes i where the step path[i] -> path[i + 1] is a door."""
        return [i for i in range(len(path) - 1)
                if self.is_door_step(path[i], path[i + 1])]
