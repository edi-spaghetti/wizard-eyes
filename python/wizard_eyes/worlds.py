"""The game's world list (Jagex's, as the client reads it) and picking a
quiet world to log in on.

:func:`fetch` reads ``slr.ws`` (a small binary list: every world with its
type flags, activity and player count). :func:`quiet_world` picks a plain
world with few players, near the farm (:data:`NEAR`): not members-only (for
a free account), no PvP /
skill total / minigame / seasonal flags, no activity ("Trade", "LMS Casual",
"Forestry" ...), and never one of :data:`AVOID` (user, 2026-12-09: 301 is
especially busy).
"""
import logging
import random
import socket
import struct
import time
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional
from urllib.request import Request, urlopen

logger = logging.getLogger(__name__)

URL = 'https://www.runescape.com/g=oldscape/slr.ws?order=LPWM'
FETCH_TIMEOUT = 10
CACHE_SECONDS = 300

MEMBERS = 1 << 0
"""The one flag a plain members' world has; every other flag marks a
special world (PvP, skill total, high risk, LMS, seasonal, beta ...)."""

AVOID = frozenset({301, 308})
"""Never picked (user, 2026-12-09: 301 is especially busy; 308 is the other
long-standing busy free world)."""

NEAR = frozenset({0, 1, 7})
"""World locations picked from (the list's location codes: 0 USA, 1 UK,
7 Germany; 3 Australia and the rest are far from the farm: lag)."""

QUIET_CHOICES = 5
"""Pick at random among this many of the quietest fitting worlds, so a
farm's accounts don't all pile onto the same one."""


@dataclass(frozen=True)
class World:
    id: int
    flags: int
    address: str
    activity: str
    location: int
    players: int

    @property
    def members(self) -> bool:
        return bool(self.flags & MEMBERS)

    @property
    def online(self) -> bool:
        return self.players >= 0

    def plain(self, members: bool) -> bool:
        """An ordinary world of that kind: no special flags, no activity."""
        if self.flags & ~MEMBERS:
            return False
        if self.members != members:
            return False
        return self.activity.strip() in ('', '-')


def parse(data: bytes) -> List[World]:
    """``slr.ws``: u32 size, u16 count, then per world u16 id, i32 flags,
    address and activity (0-terminated), u8 location, i16 players."""
    pos = 4
    (count,) = struct.unpack_from('>H', data, pos)
    pos += 2
    out = []

    def text():
        nonlocal pos
        end = data.index(b'\0', pos)
        s = data[pos:end].decode('cp1252', 'replace')
        pos = end + 1
        return s

    for _ in range(count):
        wid, flags = struct.unpack_from('>Hi', data, pos)
        pos += 6
        address = text()
        activity = text()
        location, players = struct.unpack_from('>Bh', data, pos)
        pos += 3
        out.append(World(wid, flags & 0xFFFFFFFF, address, activity,
                         location, players))
    return out


_cache = {'at': 0.0, 'worlds': None}


def fetch(opener=urlopen) -> List[World]:
    """The world list now (cached for :data:`CACHE_SECONDS`). Raises
    OSError / ValueError when it can't be read."""
    if _cache['worlds'] is not None and \
            time.time() - _cache['at'] < CACHE_SECONDS:
        return _cache['worlds']
    request = Request(URL, headers={'User-Agent': 'Mozilla/5.0'})
    with opener(request, timeout=FETCH_TIMEOUT) as r:
        data = r.read()
    try:
        worlds = parse(data)
    except (struct.error, ValueError, IndexError) as e:
        raise ValueError(f'world list unreadable: {e!r}') from e
    if not worlds:
        raise ValueError('world list is empty')
    _cache.update(at=time.time(), worlds=worlds)
    return worlds


def quiet_worlds(worlds: Iterable[World], members: bool = False,
                 avoid: Iterable[int] = (),
                 locations: Iterable[int] = NEAR) -> List[World]:
    """The fitting worlds, quietest first."""
    skip = AVOID | set(avoid)
    near = set(locations)
    fit = [w for w in worlds
           if w.online and w.plain(members) and w.id not in skip
           and w.location in near]
    return sorted(fit, key=lambda w: (w.players, w.id))


def quiet_world(members: bool = False, avoid: Iterable[int] = (),
                locations: Iterable[int] = NEAR,
                rng: Optional[random.Random] = None,
                worlds: Optional[List[World]] = None) -> Optional[World]:
    """A quiet plain world (one of the :data:`QUIET_CHOICES` quietest), or
    None when the list can't be read or nothing fits."""
    try:
        worlds = worlds if worlds is not None else fetch()
    except (OSError, ValueError) as e:
        logger.warning(f'World list not read: {e}')
        return None
    fit = quiet_worlds(worlds, members, avoid, locations)[:QUIET_CHOICES]
    if not fit:
        return None
    return (rng or random).choice(fit)


GAME_PORT = 43594
"""The port a game client talks to its world's server on."""

_ips: Dict[str, Optional[str]] = {}


def address_ip(address: str) -> Optional[str]:
    """A world server's IP address (looked up once, then remembered), or
    None when it can't be looked up."""
    if address not in _ips:
        try:
            _ips[address] = socket.gethostbyname(address)
        except (OSError, UnicodeError) as e:
            logger.info(f'{address} not looked up: {e}')
            return None
    return _ips[address]


def world_ip(world_id: int, all_worlds: Iterable[World]) -> Optional[str]:
    """The IP address of a world's server, from the world list."""
    for w in all_worlds:
        if w.id == world_id and w.address:
            return address_ip(w.address)
    return None


def game_server(pid: int) -> Optional[str]:
    """The IP address of the world server a client (process ``pid``, or one
    of its children) is connected to now, or None (no connection: logged
    out, between worlds, or the process can't be read)."""
    import psutil
    try:
        proc = psutil.Process(pid)
        procs = [proc] + proc.children(recursive=True)
    except psutil.Error:
        return None
    for p in procs:
        try:
            conns = (getattr(p, 'net_connections', None) or p.connections)(
                kind='tcp')
        except psutil.Error:
            continue
        for c in conns:
            if c.raddr and c.raddr.port == GAME_PORT and \
                    c.status == psutil.CONN_ESTABLISHED:
                ip = c.raddr.ip
                return ip[7:] if ip.startswith('::ffff:') else ip
    return None
