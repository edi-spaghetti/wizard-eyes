"""People other than the farm's owner who use the planner (user, 2026-12-11).

Each person gets their OWN key (an invite link / QR code, made on the setup
page on the farm PC) and is locked to the VMs given to them: they see only the
bots living there and may start / stop them and use their strip buttons
(Pause / Resume and the plugin's own). Nothing else: no other bots, groups,
setup, credentials or code. The owner's page key is unchanged.

Kept in ``%LOCALAPPDATA%\\wizard-eyes\\planner-people.json``, keys only as
SHA-256 hashes: a key is shown once, when it's made; a lost one is replaced
with a new link (the old one stops working).
"""

import hashlib
import json
import re
import secrets
import threading
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional

NAME = re.compile(r'^[A-Za-z][A-Za-z0-9 ._-]{0,31}$')


def _hash(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


class People:
    """The planner's guests: ``{name, vms, key_sha256, made, seen}``."""

    def __init__(self, path: Path):
        self.path = Path(path)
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
        people = self._file().get('people')
        return [p for p in people or [] if isinstance(p, dict)
                and p.get('name') and p.get('key_sha256')]

    def _write(self, people: List[dict], owner: Optional[dict] = None):
        d = self._file()
        d['people'] = people
        if owner is not None:
            d['owner'] = owner
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix('.tmp')
        tmp.write_text(json.dumps(d, indent=2), 'utf-8')
        tmp.replace(self.path)

    @staticmethod
    def _view(p: dict) -> dict:
        """A person as the setup page shows them (never the key's hash)."""
        return {'name': p['name'], 'vms': list(p.get('vms') or []),
                'workstation': p.get('workstation'),
                'made': p.get('made'), 'seen': p.get('seen')}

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

    def who(self, key: str) -> Optional[dict]:
        """The person whose key this is, or None (read fresh each time: a
        revoke or a change of VMs counts at once)."""
        if not key:
            return None
        h = _hash(key)
        for p in self._read():
            if secrets.compare_digest(p['key_sha256'], h):
                return self._view(p)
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
        """A new person; returns their key (shown once)."""
        vms = self._check(name, vms)
        workstation = self._check_host(workstation)
        key = secrets.token_urlsafe(24)
        with self._lock:
            people = self._read()
            if any(p['name'].lower() == name.lower() for p in people):
                raise ValueError(f'{name} is already a person here')
            people.append({'name': name, 'vms': vms,
                           'workstation': workstation,
                           'key_sha256': _hash(key), 'made': time.time(),
                           'seen': None})
            self._write(people)
        return key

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

    def new_key(self, name: str) -> str:
        """A new link for them: the old key stops working."""
        key = secrets.token_urlsafe(24)
        self._edit(name, lambda p: p.update(key_sha256=_hash(key),
                                            made=time.time()))
        return key

    def remove(self, name: str):
        with self._lock:
            people = self._read()
            kept = [p for p in people if p['name'].lower() != str(name).lower()]
            if len(kept) == len(people):
                raise KeyError(f'no person {name}')
            self._write(kept)

    def saw(self, name: str, device: str = ''):
        """Note when a person last came (at most once a minute)."""
        now = time.time()
        if now - self._noted.get(name, 0) < 60:
            return
        self._noted[name] = now
        try:
            self._edit(name, lambda p: p.update(
                seen={'at': now, 'device': device[:60]}))
        except (KeyError, OSError):
            pass
