"""A person's computer becomes their home workstation (user, 2026-12-12:
"reduce the back and forth").

1. On their planner page they press "Make this computer my workstation":
   the planner makes a JOIN for them (single use, ``JOIN_HOURS``) and shows
   one Terminal command, ``curl -fsSL <planner>/ws/<join>/join.sh | bash``.
2. That script (``botfarm/host/workstation-join.sh``, filled in by the
   planner) runs as them, without admin: puts this PC's SSH key in their
   ``authorized_keys`` (usable only from this PC's Tailscale address),
   waits for Remote Login, installs Lima, then CHECKS IN with what the
   planner needs (user, Tailscale address, machine).
3. The owner approves it on the setup page (People): the planner tries SSH,
   registers the host (``botfarm\\hosts.ps1 -Add``) and makes it the
   person's workstation. Nothing is a host before that click.

The computer has to reach the planner already (Tailscale: the person's own
account with this PC shared to it, or the farm's network). Joining the
farm's network: with the planner's Tailscale OAuth client (.tailscale_api)
the script gets a single-use auth key tagged ``tag:workstation`` and moves
the computer onto the farm's tailnet (the share alone can't let this PC in).

Kept in ``%LOCALAPPDATA%\\wizard-eyes\\planner-workstations.json``; joins only
as SHA-256 hashes.
"""

import hashlib
import ipaddress
import json
import re
import secrets
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

JOIN_HOURS = 24
HOST_NAME = re.compile(r'^[a-z0-9][a-z0-9-]{1,30}$')
USER = re.compile(r'^[a-z_][a-z0-9_.-]{0,31}$')
TAILNET = ipaddress.ip_network('100.64.0.0/10')


def _hash(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def host_name(raw: str) -> str:
    """A host name for the register from the computer's own name
    ('Rob's MacBook Air' -> 'robs-macbook-air')."""
    n = re.sub(r'[^a-z0-9]+', '-', str(raw or '').lower().replace("'", '')).strip('-')
    n = n[:31].rstrip('-')
    return n if HOST_NAME.match(n) else 'workstation'


def check_info(info: dict) -> dict:
    """What a check-in may say, checked (it comes from the person's computer)."""
    if not isinstance(info, dict):
        raise ValueError('a JSON object')
    user = str(info.get('user') or '')
    if not USER.match(user):
        raise ValueError('bad user name')
    try:
        ip = ipaddress.ip_address(str(info.get('ip') or ''))
    except ValueError:
        raise ValueError('no Tailscale address')
    if ip not in TAILNET:
        raise ValueError('not a Tailscale address')
    arch = str(info.get('arch') or '')
    if arch not in ('arm64', 'x86_64'):
        raise ValueError('bad machine type')

    def short(k, n=60):
        return re.sub(r'[^\w .,()\'+-]', '', str(info.get(k) or ''))[:n]
    return {'user': user, 'ip': str(ip), 'arch': arch,
            'computer': short('computer'), 'os': short('os', 20),
            'lima': short('lima', 20), 'ssh': bool(info.get('ssh')),
            'free_gb': int(info['free_gb']) if str(
                info.get('free_gb', '')).isdigit() else None,
            'memory_gb': int(info['memory_gb']) if str(
                info.get('memory_gb', '')).isdigit() else None}


class Workstations:
    """Joins: ``{id, person, join_sha256, made, expires, checked_in}``."""

    def __init__(self, path: Path, clock=time.time):
        self.path = Path(path)
        self.clock = clock
        self._lock = threading.Lock()

    def _read(self) -> List[dict]:
        try:
            d = json.loads(self.path.read_text('utf-8'))
        except (OSError, ValueError):
            return []
        return [j for j in (d.get('joins') or []) if isinstance(j, dict)] \
            if isinstance(d, dict) else []

    def _write(self, joins: List[dict]):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix('.tmp')
        tmp.write_text(json.dumps({'joins': joins}, indent=2), 'utf-8')
        tmp.replace(self.path)

    def _live(self, joins: List[dict]) -> List[dict]:
        """Checked in ones stay until the owner answers; others run out."""
        now = self.clock()
        return [j for j in joins if j.get('checked_in') or j['expires'] > now]

    def start(self, person: str) -> str:
        """A join for ``person`` (their one waiting join: a new one replaces
        it). Returns it (shown to them once, in their command)."""
        token = secrets.token_urlsafe(24)
        now = self.clock()
        with self._lock:
            joins = [j for j in self._live(self._read())
                     if j['person'] != person or j.get('checked_in')]
            joins.append({'id': secrets.token_hex(4), 'person': person,
                          'join_sha256': _hash(token), 'made': now,
                          'expires': now + JOIN_HOURS * 3600,
                          'checked_in': None})
            self._write(joins)
        return token

    def _find(self, joins, token) -> Optional[dict]:
        if not token:
            return None
        h = _hash(token)
        for j in joins:
            if (not j.get('checked_in') and j.get('join_sha256')
                    and j['expires'] > self.clock()
                    and secrets.compare_digest(j['join_sha256'], h)):
                return j
        return None

    def person_of(self, token: str) -> Optional[str]:
        """Whose waiting join this is (the script asks before it starts)."""
        j = self._find(self._read(), token)
        return j['person'] if j else None

    def note_key(self, token: str, key_id: str) -> Optional[str]:
        """The Tailscale auth key made for this join's script (its id); returns
        the one made for an earlier fetch of it, to delete."""
        with self._lock:
            joins = self._live(self._read())
            j = self._find(joins, token)
            if not j:
                raise ValueError('this join has been used or has run out')
            old, j['key_id'] = j.get('key_id'), key_id
            self._write(joins)
            return old

    def check_in(self, token: str, info: dict) -> dict:
        """The script's report: the join is used up, waiting for the owner."""
        info = check_info(info)
        with self._lock:
            joins = self._live(self._read())
            j = self._find(joins, token)
            if not j:
                raise ValueError('this join has been used or has run out: '
                                 'press the button on your planner page again')
            j['checked_in'] = {**info, 'at': self.clock()}
            j['join_sha256'] = None
            j['name'] = host_name(info['computer'])
            key_id = j.pop('key_id', None)
            self._write(joins)
            return {**self._view(j), 'key_id': key_id}

    @staticmethod
    def _view(j: dict) -> dict:
        return {k: j.get(k) for k in ('id', 'person', 'made', 'expires',
                                      'checked_in', 'name')}

    def list(self) -> List[dict]:
        return [self._view(j) for j in self._live(self._read())]

    def waiting_for(self, person: str) -> Optional[dict]:
        """Their latest join, for their page (waiting / checked in)."""
        mine = [j for j in self.list() if j['person'] == person]
        return mine[-1] if mine else None

    def take(self, jid: str) -> dict:
        """A checked-in join, removed (approved or turned down)."""
        with self._lock:
            joins = self._live(self._read())
            for j in joins:
                if j['id'] == jid:
                    joins.remove(j)
                    self._write(joins)
                    return self._view(j)
        raise KeyError(f'no workstation waiting as {jid}')

    def get(self, jid: str) -> dict:
        for j in self.list():
            if j['id'] == jid:
                return j
        raise KeyError(f'no workstation waiting as {jid}')


def approve_checks(j: dict, name: str, hosts: Dict) -> str:
    """The host name to register, or ValueError."""
    if not j.get('checked_in'):
        raise ValueError('it has not checked in yet')
    name = (name or j.get('name') or '').lower()
    if not HOST_NAME.match(name):
        raise ValueError('host names: lower-case letters, digits and -')
    if name in hosts:
        raise ValueError(f'{name} is a host already: pick another name')
    return name
