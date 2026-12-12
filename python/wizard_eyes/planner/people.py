"""People other than the farm's owner who use the planner (user, 2026-12-11).

Each person is locked to the VMs given to them: they see only the bots living
there, may start / stop them, use their strip buttons, and play by hand the
ones on their own home workstation. Nothing else: no other bots, groups,
setup, credentials or code. The owner's page key is unchanged.

Getting in (user, 2026-12-12: little back and forth, nothing public): the
owner makes an INVITE (setup page, People): a link / QR code that works ONCE,
within ``INVITE_HOURS``. Opened on a device, it asks for a tap (so a chat
app's link preview can't use it up), then gives THAT device its own key
(kept in its browser). Each device is listed and can be removed on its own;
a new invite for someone who lost theirs leaves their other devices alone.
The first device's Tailscale login (the ``Tailscale-User-Login`` header that
``tailscale serve`` puts on each request) is remembered for the person: a key
used from another Tailscale account is refused.

Kept in ``%LOCALAPPDATA%\\wizard-eyes\\planner-people.json``, keys and
invites only as SHA-256 hashes.
"""

import hashlib
import json
import re
import secrets
import threading
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

NAME = re.compile(r'^[A-Za-z][A-Za-z0-9 ._-]{0,31}$')
INVITE_HOURS = 24
MAX_DEVICES = 8


def _hash(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def device_label(user_agent: str) -> str:
    """'Pixel 10a (browser)', 'Mac (browser)', 'Android (the app)'..."""
    ua = user_agent or ''
    m = re.search(r'Android [\d.]+; ([^;)]+)', ua)
    device = (m.group(1).strip() if m else
              'iPhone' if 'iPhone' in ua else 'iPad' if 'iPad' in ua else
              'Android' if 'Android' in ua else
              'Mac' if 'Macintosh' in ua else
              'Windows PC' if 'Windows' in ua else
              'Linux PC' if 'Linux' in ua else 'a device')
    if device == 'K':           # (Chrome's reduced user agent)
        device = 'Android'
    via = 'the app' if ('; wv)' in ua or 'Dalvik' in ua) else 'browser'
    return f'{device} ({via})'[:60]


class People:
    """The planner's guests."""

    def __init__(self, path: Path, clock=time.time):
        self.path = Path(path)
        self.clock = clock
        self._lock = threading.Lock()
        self._noted: Dict[str, float] = {}

    # ------------------------------------------------------------ the file
    def _file(self) -> dict:
        try:
            d = json.loads(self.path.read_text('utf-8'))
        except (OSError, ValueError):
            return {}
        return d if isinstance(d, dict) else {}

    def _read(self) -> List[dict]:
        out = []
        for p in self._file().get('people') or []:
            if not isinstance(p, dict) or not p.get('name'):
                continue
            # (one key per person, before devices: that key is their first)
            if p.get('key_sha256') and not p.get('devices'):
                p['devices'] = [{'id': 'd1', 'key_sha256': p['key_sha256'],
                                 'label': 'first link', 'made': p.get('made'),
                                 'seen': (p.get('seen') or {}).get('at')}]
            p.pop('key_sha256', None)
            p.setdefault('devices', [])
            p.setdefault('invites', [])
            out.append(p)
        return out

    def _write(self, people: List[dict], owner: Optional[dict] = None):
        d = self._file()
        d['people'] = people
        if owner is not None:
            d['owner'] = owner
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix('.tmp')
        tmp.write_text(json.dumps(d, indent=2), 'utf-8')
        tmp.replace(self.path)

    def _view(self, p: dict) -> dict:
        """A person as the pages show them (never a key's or invite's hash)."""
        now = self.clock()
        live = [i for i in p.get('invites') or [] if i['expires'] > now]
        return {'name': p['name'], 'vms': list(p.get('vms') or []),
                'workstation': p.get('workstation'),
                'tailscale': p.get('tailscale'),
                'made': p.get('made'), 'seen': p.get('seen'),
                'devices': [{k: d.get(k) for k in
                             ('id', 'label', 'made', 'seen', 'login')}
                            for d in p.get('devices') or []],
                'invite': {'expires': max(i['expires'] for i in live)}
                if live else None}

    # ------------------------------------------------- home workstations
    # (user, 2026-12-12: each person sets the computer they sit at; Play by
    # hand opens the VM's screen there. A guest plays only VMs on their own
    # workstation; the owner plays anywhere, from theirs.)
    def owner_workstation(self) -> Optional[str]:
        return (self._file().get('owner') or {}).get('workstation')

    def set_owner_workstation(self, host: Optional[str]):
        host = self._check_host(host)
        with self._lock:
            self._write(self._read(), {'workstation': host})

    @staticmethod
    def _check_host(host) -> Optional[str]:
        if host in (None, ''):
            return None
        if not isinstance(host, str) or not re.match(r'^[\w.-]{1,64}$', host):
            raise ValueError('bad workstation name')
        return host.lower()

    def set_workstation(self, name: str, host: Optional[str]) -> dict:
        host = self._check_host(host)
        return self._edit(name, lambda p: (p.__setitem__('workstation', host),
                                           self._view(p))[1])

    # ------------------------------------------------------------- reading
    def list(self) -> List[dict]:
        return [self._view(p) for p in self._read()]

    def who(self, key: str, login: Optional[str] = None) -> Optional[dict]:
        """The person whose device key this is (their view, plus
        ``device``: its id), or None. ``login``: the request's Tailscale
        login, if it came through ``tailscale serve``; a person bound to
        another login is refused. Read fresh each time: a removal or a change
        of VMs counts at once."""
        if not key:
            return None
        h = _hash(key)
        for p in self._read():
            for d in p['devices']:
                if secrets.compare_digest(d['key_sha256'], h):
                    if login and p.get('tailscale') and \
                            login.lower() != p['tailscale'].lower():
                        return None
                    return {**self._view(p), 'device': d['id']}
        return None

    # ------------------------------------------------------------- editing
    def _check(self, name: str, vms: Iterable[str]) -> List[str]:
        if not isinstance(name, str) or not NAME.match(name):
            raise ValueError('a name: letters, digits, space . _ -, '
                             'starting with a letter, at most 32')
        vms = [str(v) for v in vms or []]
        if any(not re.match(r'^[\w.-]{1,64}$', v) for v in vms):
            raise ValueError('bad VM name')
        return sorted(set(vms))

    def add(self, name: str, vms: Iterable[str],
            workstation: Optional[str] = None) -> str:
        """A new person; returns their first invite (shown once)."""
        vms = self._check(name, vms)
        workstation = self._check_host(workstation)
        with self._lock:
            people = self._read()
            if any(p['name'].lower() == name.lower() for p in people):
                raise ValueError(f'{name} is already a person here')
            people.append({'name': name, 'vms': vms,
                           'workstation': workstation, 'tailscale': None,
                           'made': self.clock(), 'seen': None,
                           'devices': [], 'invites': []})
            self._write(people)
        return self.invite(name)

    def _edit(self, name: str, fn):
        with self._lock:
            people = self._read()
            for p in people:
                if p['name'].lower() == str(name).lower():
                    out = fn(p)
                    self._write(people)
                    return out
        raise KeyError(f'no person {name}')

    def set_vms(self, name: str, vms: Iterable[str]) -> dict:
        vms = self._check(name, vms)
        return self._edit(name, lambda p: (p.__setitem__('vms', vms),
                                           self._view(p))[1])

    def invite(self, name: str, hours: float = INVITE_HOURS,
               share: Optional[str] = None) -> str:
        """A new invite for them (the one before it stops working; their
        devices carry on). Returns it (shown once). ``share``: the id of the
        Tailscale share invite made with it (see :meth:`share_ids`)."""
        token = secrets.token_urlsafe(32)
        self._edit(name, lambda p: p.__setitem__('invites', [
            {'token_sha256': _hash(token), 'made': self.clock(),
             'expires': self.clock() + hours * 3600,
             **({'share': share} if share else {})}]))
        return token

    def share_ids(self, name: str) -> List[str]:
        """The Tailscale share invites made with their open invite(s) (to
        drop, unaccepted, when a new invite replaces it or they go)."""
        for p in self._read():
            if p['name'].lower() == str(name).lower():
                return [i['share'] for i in p['invites'] if i.get('share')]
        return []

    def invite_for(self, token: str) -> Optional[str]:
        """Whose live invite this is (the name), without using it up."""
        if not token:
            return None
        h, now = _hash(token), self.clock()
        for p in self._read():
            for i in p['invites']:
                if i['expires'] > now and secrets.compare_digest(
                        i['token_sha256'], h):
                    return p['name']
        return None

    def redeem(self, token: str, label: str = '',
               login: Optional[str] = None) -> Tuple[dict, str]:
        """Use an invite up: a new device for its person. Returns (their
        view, the device's key). ValueError: no such invite (used, run out,
        never made) or another Tailscale account than theirs."""
        if not token:
            raise ValueError('no invite')
        h, now = _hash(token), self.clock()
        key = secrets.token_urlsafe(32)
        with self._lock:
            people = self._read()
            for p in people:
                hit = [i for i in p['invites'] if i['expires'] > now
                       and secrets.compare_digest(i['token_sha256'], h)]
                if not hit:
                    continue
                if login and p.get('tailscale') and \
                        login.lower() != p['tailscale'].lower():
                    raise ValueError('this invite is for another Tailscale '
                                     'account')
                if len(p['devices']) >= MAX_DEVICES:
                    raise ValueError(f'{p["name"]} has {MAX_DEVICES} devices '
                                     'already: remove one first')
                p['invites'] = []
                if login and not p.get('tailscale'):
                    p['tailscale'] = login
                n = 1 + max([int(d['id'][1:]) for d in p['devices']
                             if str(d.get('id', '')).startswith('d')
                             and d['id'][1:].isdigit()] or [0])
                p['devices'].append({'id': f'd{n}', 'key_sha256': _hash(key),
                                     'label': label[:60] or 'a device',
                                     'made': now, 'seen': now,
                                     'login': login})
                self._write(people)
                return self._view(p), key
        raise ValueError('this invite has been used or has run out: ask for a '
                         'new one')

    def remove_device(self, name: str, device: str):
        def go(p):
            kept = [d for d in p['devices'] if d['id'] != device]
            if len(kept) == len(p['devices']):
                raise KeyError(f'{name} has no device {device}')
            p['devices'] = kept
        self._edit(name, go)

    def forget_tailscale(self, name: str):
        """Their next invite binds them to the Tailscale account it is used
        from (an account changed)."""
        self._edit(name, lambda p: p.__setitem__('tailscale', None))

    def remove(self, name: str):
        with self._lock:
            people = self._read()
            kept = [p for p in people if p['name'].lower() != str(name).lower()]
            if len(kept) == len(people):
                raise KeyError(f'no person {name}')
            self._write(kept)

    def saw(self, name: str, device: Optional[str] = None,
            user_agent: str = ''):
        """Note when a person (and which device) last came, at most once a
        minute."""
        now = self.clock()
        k = f'{name}/{device}'
        if now - self._noted.get(k, 0) < 60:
            return
        self._noted[k] = now

        def go(p):
            p['seen'] = {'at': now, 'device': device_label(user_agent)}
            for d in p['devices']:
                if d['id'] == device:
                    d['seen'] = now
        try:
            self._edit(name, go)
        except (KeyError, OSError):
            pass
