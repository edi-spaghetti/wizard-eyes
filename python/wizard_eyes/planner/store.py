"""The planner's state, in one SQLite file.

:class:`PlannerStore` is a :class:`wizard_eyes.coordination.Store` (bots'
statuses, heartbeats, steps, commands, shared values, meetings: the same
rules, kept in SQLite instead of a JSON file) plus the planner's own model:

=============  ==============================================================
table          what
=============  ==============================================================
farms          each imported farm.json (name, folder, the definition)
groups         roles that only make sense together, and their rules
roles          a script + an account; its group, preferred VM, rests
hosts          machines that run VMs (only this PC so far)
vms            VirtualBox VMs: host, computer name, Windows user, state
placements     which VM a role is on (``observed``: seen in its heartbeat)
account_locks  an account is on at most one VM at a time
blackouts      times no bot may run (game updates; by hand or watched)
shifts         the schedule: a role on a VM from / to (later)
jobs           long actions on host agents (step 3)
events         what changed, when (bot states, VMs, locks, blackouts)
=============  ==============================================================

JSON columns hold the parts whose shape is the farm's (role definitions,
group rules, numbers). Thread safe: one connection, one lock.
"""
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

from ..coordination import CoordinationError, Store

COORD_KINDS = ('bots', 'shared', 'meetings', 'commands')
EVENTS_KEPT = 30 * 24 * 3600

SCHEMA = """
create table if not exists meta(key text primary key, value text);
create table if not exists coord(
    kind text not null, key text not null, data text not null,
    primary key (kind, key));
create table if not exists farms(
    name text primary key, folder text, state_dir text, imported real,
    definition text);
create table if not exists groups(
    name text primary key, farm text, module text, rules text);
create table if not exists roles(
    name text primary key, farm text, grp text, account text, vm text,
    script text, args text, rests text, definition text);
create table if not exists hosts(
    name text primary key, kind text, info text, seen real);
create table if not exists vms(
    name text primary key, host text, computer_name text, windows_user text,
    template integer default 0, state text, seen real, info text);
create table if not exists placements(
    role text primary key, vm text, since real, observed integer default 0);
create table if not exists account_locks(
    account text primary key, vm text, role text, since real,
    observed integer default 0);
create table if not exists blackouts(
    id integer primary key autoincrement, starts real, ends real, reason text,
    source text, confirmed integer default 1);
create table if not exists shifts(
    id integer primary key autoincrement, role text, vm text, starts real,
    ends real, kind text);
create table if not exists jobs(
    id text primary key, host text, kind text, args text, state text,
    created real, updated real, progress text);
create table if not exists events(
    id integer primary key autoincrement, at real, kind text, subject text,
    text text, data text);
create index if not exists events_at on events(at);
"""

JSON_COLUMNS = {'definition', 'rules', 'args', 'rests', 'info', 'data',
                'progress'}


class LockConflict(CoordinationError):
    """An account is already placed on another VM."""


class PlannerStore(Store):
    """:param path: the SQLite file (``None`` or ``':memory:'``: memory)"""

    def __init__(self, path: Optional[str] = None,
                 clock: Callable[[], float] = time.time):
        super().__init__(None, clock)
        self.db_path = str(path) if path else ':memory:'
        if self.db_path != ':memory:':
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.db_path, check_same_thread=False,
                                  isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.dblock = threading.RLock()
        with self.dblock:
            if self.db_path != ':memory:':
                self.db.execute('pragma journal_mode=wal')
            self.db.executescript(SCHEMA)
        self._saved: Dict[tuple, str] = {}
        self._load_coord()

    # ----------------------------------------------------- sqlite helpers
    def _q(self, sql: str, args: Iterable = ()) -> List[dict]:
        with self.dblock:
            rows = self.db.execute(sql, tuple(args)).fetchall()
        return [self._row(r) for r in rows]

    def _x(self, sql: str, args: Iterable = ()) -> sqlite3.Cursor:
        with self.dblock:
            return self.db.execute(sql, tuple(args))

    @staticmethod
    def _row(r: sqlite3.Row) -> dict:
        d = dict(r)
        for k in JSON_COLUMNS & d.keys():
            if isinstance(d[k], str):
                d[k] = json.loads(d[k])
        return d

    @staticmethod
    def _j(value: Any) -> Optional[str]:
        return None if value is None else json.dumps(value)

    # -------------------------------------- coordination data, persisted
    def _load_coord(self):
        for r in self.db.execute('select kind, key, data from coord'):
            if r['kind'] in COORD_KINDS:
                self.data[r['kind']][r['key']] = json.loads(r['data'])
                self._saved[(r['kind'], r['key'])] = r['data']

    def _save(self):
        """(called by Store, under its lock, after every change): write the
        entries that changed, drop the ones that went."""
        now = {}
        for kind in COORD_KINDS:
            for key, value in self.data[kind].items():
                now[(kind, key)] = json.dumps(value)
        with self.dblock:
            self.db.execute('begin')
            try:
                for k, raw in now.items():
                    if self._saved.get(k) != raw:
                        self.db.execute(
                            'insert or replace into coord values (?, ?, ?)',
                            (k[0], k[1], raw))
                for k in self._saved.keys() - now.keys():
                    self.db.execute(
                        'delete from coord where kind = ? and key = ?', k)
                self.db.execute('commit')
            except BaseException:
                self.db.execute('rollback')
                raise
        self._saved = now

    def import_coordination(self, path: str) -> bool:
        """Take over a coordination service's JSON state (shared values,
        meetings, commands, bots), once: only into an empty store."""
        if any(self.data[k] for k in COORD_KINDS):
            return False
        loaded = json.loads(Path(path).read_text())
        with self.lock:
            for k in COORD_KINDS:
                self.data[k] = loaded.get(k, {})
            self._save()
        self.event('planner', 'coordination',
                   f'imported the coordination state from {path}')
        return True

    def set_state(self, bot: str, state: Dict[str, Any]) -> dict:
        old = ((self.data['bots'].get(bot) or {}).get('state') or {}).get(
            'state')
        entry = super().set_state(bot, state)
        new = entry['state']['state']
        if new != old:
            reason = entry['state']['reason']
            self.event('state', bot, f"{old or '-'} -> {new}"
                       + (f': {reason}' if reason else ''))
        return entry

    # ---------------------------------------------------------- events
    def event(self, kind: str, subject: str, text: str,
              data: Optional[dict] = None):
        now = self.clock()
        self._x('insert into events(at, kind, subject, text, data) '
                'values (?, ?, ?, ?, ?)',
                (now, kind, subject, text, self._j(data)))
        self._x('delete from events where at < ?', (now - EVENTS_KEPT,))

    def events(self, since: float = 0, limit: int = 200,
               subject: Optional[str] = None) -> List[dict]:
        sql = 'select * from events where at > ?'
        args: list = [since]
        if subject:
            sql += ' and subject = ?'
            args.append(subject)
        rows = self._q(sql + ' order by id desc limit ?', args + [limit])
        return rows[::-1]

    # ----------------------------------------------------- farms / roles
    def save_farm(self, name: str, folder: str, state_dir: str,
                  definition: dict, roles: Dict[str, dict],
                  groups: Dict[str, dict]):
        """One farm's roles and groups, replacing what it had. A role name
        must be unique across farms (bots report by role name)."""
        clash = [r['name'] for r in self._q(
            'select name from roles where farm != ?', (name,))
            if r['name'] in roles]
        if clash:
            raise CoordinationError(
                f"role(s) {', '.join(clash)} already belong to another farm")
        with self.dblock:
            self.db.execute('begin')
            try:
                self.db.execute(
                    'insert or replace into farms values (?, ?, ?, ?, ?)',
                    (name, folder, state_dir, self.clock(),
                     self._j(definition)))
                self.db.execute('delete from roles where farm = ?', (name,))
                self.db.execute('delete from groups where farm = ?', (name,))
                for g, gd in groups.items():
                    self.db.execute(
                        'insert or replace into groups values (?, ?, ?, ?)',
                        (g, name, gd.get('module'), self._j(gd)))
                for r, rd in roles.items():
                    self.db.execute(
                        'insert into roles values (?,?,?,?,?,?,?,?,?)',
                        (r, name, rd.get('group'), rd.get('account'),
                         rd.get('vm'), rd.get('script'),
                         self._j(rd.get('args') or []),
                         self._j(rd.get('rests') or []),
                         self._j(rd.get('definition') or {})))
                self.db.execute('commit')
            except BaseException:
                self.db.execute('rollback')
                raise

    def farms(self) -> List[dict]:
        return self._q('select * from farms order by name')

    def roles(self) -> List[dict]:
        return self._q('select * from roles order by farm, name')

    def role(self, name: str) -> Optional[dict]:
        rows = self._q('select * from roles where name = ?', (name,))
        return rows[0] if rows else None

    def groups(self) -> List[dict]:
        return self._q('select * from groups order by farm, name')

    # ------------------------------------------------------ hosts / VMs
    def save_host(self, name: str, kind: str, info: dict):
        self._x('insert or replace into hosts values (?, ?, ?, ?)',
                (name, kind, self._j(info), self.clock()))

    def hosts(self) -> List[dict]:
        return self._q('select * from hosts order by name')

    def save_vm(self, name: str, **fields) -> Optional[str]:
        """Update a VM's row (only the fields given). Returns its old state
        when ``state`` changed (None for a new VM or no change)."""
        old = self._q('select * from vms where name = ?', (name,))
        cols = ('host', 'computer_name', 'windows_user', 'template', 'state',
                'info')
        row = dict(old[0]) if old else {c: None for c in cols}
        changed = (old and 'state' in fields
                   and fields['state'] != row.get('state'))
        row.update({k: v for k, v in fields.items() if k in cols})
        self._x('insert or replace into vms values (?,?,?,?,?,?,?,?)',
                (name, row['host'], row['computer_name'],
                 row['windows_user'], int(bool(row['template'])),
                 row['state'], self.clock(), self._j(row['info'])))
        return old[0]['state'] if changed else None

    def vms(self) -> List[dict]:
        return self._q('select * from vms order by name')

    def vm(self, name: str) -> Optional[dict]:
        rows = self._q('select * from vms where name = ?', (name,))
        return rows[0] if rows else None

    # --------------------------------------------- placements and locks
    def place(self, role: str, vm: Optional[str], observed: bool):
        """Where a role is (``observed``: from its heartbeat; else its
        preferred VM). An observed placement isn't overwritten by a
        preferred one."""
        old = self._q('select * from placements where role = ?', (role,))
        if old and old[0]['vm'] == vm and \
                (old[0]['observed'] or not observed):
            if observed and not old[0]['observed']:
                self._x('update placements set observed = 1 where role = ?',
                        (role,))
            return
        if old and old[0]['observed'] and not observed:
            return
        self._x('insert or replace into placements values (?, ?, ?, ?)',
                (role, vm, self.clock(), int(observed)))
        if old and old[0]['vm'] != vm:
            self.event('placement', role,
                       f"{old[0]['vm']} -> {vm}"
                       + (' (seen)' if observed else ''))

    def placements(self) -> List[dict]:
        return self._q('select * from placements order by role')

    def lock_account(self, account: str, vm: str, role: str,
                     observed: bool = False) -> dict:
        """Take the account's lock for ``vm`` (again: refreshes it). Raises
        :class:`LockConflict` if it's held for another VM."""
        with self.dblock:
            old = self._q('select * from account_locks where account = ?',
                          (account,))
            if old and old[0]['vm'] != vm:
                raise LockConflict(
                    f"account {account} is locked to {old[0]['vm']} "
                    f"(role {old[0]['role']})")
            if not old:
                self._x('insert into account_locks values (?, ?, ?, ?, ?)',
                        (account, vm, role, self.clock(), int(observed)))
                self.event('lock', account, f'locked to {vm} ({role})')
            return self._q('select * from account_locks where account = ?',
                           (account,))[0]

    def release_account(self, account: str, why: str = ''):
        cur = self._x('delete from account_locks where account = ?',
                      (account,))
        if cur.rowcount:
            self.event('lock', account, 'released' + (f': {why}' if why
                                                      else ''))

    def locks(self) -> List[dict]:
        return self._q('select * from account_locks order by account')

    # -------------------------------------------------------- blackouts
    def add_blackout(self, start: float, end: Optional[float], reason: str,
                     source: str = 'hand', confirmed: bool = True) -> dict:
        if end is not None and end <= start:
            raise CoordinationError('a blackout must end after it starts')
        cur = self._x('insert into blackouts(starts, ends, reason, source, '
                      'confirmed) values (?, ?, ?, ?, ?)',
                      (start, end, reason, source, int(confirmed)))
        self.event('blackout', source, f'added: {reason}')
        return self._q('select * from blackouts where id = ?',
                       (cur.lastrowid,))[0]

    def end_blackout(self, blackout_id: int, end: Optional[float] = None):
        self._x('update blackouts set ends = ? where id = ?',
                (self.clock() if end is None else end, blackout_id))
        self.event('blackout', str(blackout_id), 'ended')

    def delete_blackout(self, blackout_id: int) -> bool:
        cur = self._x('delete from blackouts where id = ?', (blackout_id,))
        return bool(cur.rowcount)

    def open_blackouts(self, source: Optional[str] = None) -> List[dict]:
        sql = 'select * from blackouts where ends is null'
        return self._q(sql + (' and source = ?' if source else ''),
                       (source,) if source else ())

    def blackouts(self, since: float = 0) -> List[dict]:
        return self._q('select * from blackouts where ends is null or ends > ? '
                       'order by starts', (since,))

    def in_blackout(self, at: Optional[float] = None) -> List[dict]:
        at = self.clock() if at is None else at
        return self._q('select * from blackouts where confirmed = 1 and '
                       'starts <= ? and (ends is null or ends > ?)', (at, at))

    # ------------------------------------------------- schedule / jobs
    def shifts(self) -> List[dict]:
        return self._q('select * from shifts order by starts')

    def jobs(self) -> List[dict]:
        return self._q('select * from jobs order by created desc')

    def close(self):
        with self.dblock:
            self.db.close()
