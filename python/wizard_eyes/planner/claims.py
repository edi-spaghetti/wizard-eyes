"""One planner acts on a farm (user, 2026-12-02: the planner is the central
hub). Several planners may run on a PC (a test planner on a work branch,
a new one watching beside the old setup), but only one may ACT on a real
farm: run its group loop in act mode, or have a host agent take its jobs.
Two acting on the same bots would start and stop them twice and could put
one account in two places.

Each planner keeps its claim in ``%LOCALAPPDATA%\\wizard-eyes\\planners.json``::

    {"planners": {"<id>": {"port": 18766, "updated": ...,
        "farms": {"Herbitrage": {"acting": true, "test": false,
                                 "vms": ["wizard-eyes-vm8"]}}}}}

``<id>``: the planner's own (from its database file, so a restart is the
same planner). Rules, checked when a planner starts, when a farm is
switched to act, and when an agent first polls:

* a real farm (farm.json without ``"test": true``) is acted on by one
  planner; another one serving it only watches;
* a VM is acted on by one planner, whatever the farm (test farms too);
* a farm whose old watchdog still answers (a farm.json service run with
  ``--watchdog``) isn't acted on by a planner: stop the old one first.

A claim whose planner doesn't answer on its port (with its id) is stale:
it's dropped.
"""
import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Dict, List, Optional

from ..coordination import CoordinationError

FILE = 'planners.json'
_lock = threading.Lock()


class ClaimRefused(CoordinationError):
    """(answered 409)"""


def planner_id(db: str) -> str:
    return hashlib.sha1(str(Path(db).resolve()).lower().encode()
                        ).hexdigest()[:8]


def answers(port: int, pid: str, timeout: float = 2.0) -> bool:
    """The planner ``pid`` is up on ``port``."""
    try:
        with urllib.request.urlopen(
                f'http://127.0.0.1:{port}/api/agent/hello',
                timeout=timeout) as r:
            return json.load(r).get('planner') == pid
    except Exception:
        return False


def watchdog_answers(definition: dict, timeout: float = 2.0) -> Optional[str]:
    """The farm's old watchdog service, if it's up (its name)."""
    for s in definition.get('services') or []:
        if '--watchdog' not in [str(a) for a in s.get('args') or []]:
            continue
        url = s.get('check')
        if not url:
            continue
        try:
            with urllib.request.urlopen(url, timeout=timeout):
                return s.get('task') or s.get('name') or url
        except urllib.error.HTTPError:
            return s.get('task') or s.get('name') or url    # (it answered)
        except Exception:
            continue
    return None


class Claims:
    def __init__(self, me: str, port: int, path: Optional[Path] = None,
                 alive: Callable[[int, str], bool] = answers,
                 watchdog: Callable[[dict], Optional[str]] = watchdog_answers):
        from .watch import settings_dir
        self.me = me
        self.port = port
        self.path = Path(path) if path else settings_dir() / FILE
        self.alive = alive
        self.watchdog = watchdog
        self.farms: Dict[str, dict] = {}        # name -> claim
        self.definitions: Dict[str, dict] = {}

    # ------------------------------------------------------------- file
    def _read(self) -> dict:
        try:
            d = json.loads(self.path.read_text('utf-8'))
            return d if isinstance(d.get('planners'), dict) else \
                {'planners': {}}
        except (OSError, ValueError, AttributeError):
            return {'planners': {}}

    def _write(self, d: dict):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(f'.{os.getpid()}.tmp')
        tmp.write_text(json.dumps(d, indent=2), 'utf-8')
        os.replace(tmp, self.path)

    def others(self) -> Dict[str, dict]:
        """The other planners' claims (stale ones dropped)."""
        d = self._read()
        out = {}
        for pid, p in d['planners'].items():
            if pid == self.me:
                continue
            if self.alive(int(p.get('port') or 0), pid):
                out[pid] = p
        return out

    def save(self):
        with _lock:
            d = self._read()
            live = self.others()
            d['planners'] = {**live, self.me: {
                'port': self.port, 'updated': time.time(),
                'farms': self.farms}}
            self._write(d)

    def release(self):
        with _lock:
            d = self._read()
            d['planners'].pop(self.me, None)
            try:
                self._write(d)
            except OSError:
                pass

    # ------------------------------------------------------------ rules
    def register(self, name: str, definition: dict, vms: List[str]):
        """A farm this planner serves (watching until :meth:`act`)."""
        self.definitions[name] = definition
        self.farms[name] = {'acting': False,
                            'test': bool(definition.get('test')),
                            'vms': sorted(vms)}

    def conflicts(self, name: str) -> List[str]:
        """Why this planner may not act on farm ``name`` (empty: it may)."""
        mine = self.farms[name]
        why = []
        for pid, p in self.others().items():
            for other, c in (p.get('farms') or {}).items():
                if not c.get('acting'):
                    continue
                shared = sorted(set(c.get('vms') or []) & set(mine['vms']))
                if other == name and not mine['test']:
                    why.append(f"the planner on port {p.get('port')} "
                               f'already acts on {name}')
                elif shared:
                    why.append(f"the planner on port {p.get('port')} acts "
                               f"on {', '.join(shared)} (farm {other})")
        if not mine['test']:
            old = self.watchdog(self.definitions.get(name) or {})
            if old:
                why.append(f'the old watchdog ({old}) still acts on {name}: '
                           'stop it first')
        return sorted(set(why))

    def act(self, name: str, acting: bool = True):
        """Claim (or let go of) acting on farm ``name``; raises
        :class:`ClaimRefused` with the reasons."""
        if acting and not self.acting(name):
            why = self.conflicts(name)
            if why:
                raise ClaimRefused('; '.join(why))
        if not acting and self.agent:
            return                  # (its agent still takes the jobs)
        if self.farms[name]['acting'] != acting:
            self.farms[name]['acting'] = acting
            self.save()

    def acting(self, name: str) -> bool:
        return bool(self.farms.get(name, {}).get('acting'))

    def hands(self):
        """A host agent takes this planner's jobs: it acts on all its farms
        (raises :class:`ClaimRefused` if it may not on one)."""
        why = {n: self.conflicts(n) for n in self.farms
               if not self.acting(n)}
        why = {n: w for n, w in why.items() if w}
        if why:
            raise ClaimRefused('; '.join(f'{n}: {"; ".join(w)}'
                                         for n, w in why.items()))
        for n in self.farms:
            self.farms[n]['acting'] = True
        self.agent = True
        self.save()

    agent = False
    """A host agent has polled: it stays acting until the planner stops."""
