"""The planner's state, in one SQLite file.

:class:`PlannerStore` is a :class:`wizard_eyes.coordination.Store` (bots'
statuses, heartbeats, steps, commands, shared values, meetings: the same
rules, kept in SQLite instead of a JSON file) plus the planner's own model:

=============  ==============================================================
table          what
=============  ==============================================================
farms          each imported farm.json (name, folder, the definition)
groups         bots that only make sense together, and their rules
roles          a script + an account; its group, its VM, rests
homes          the bots: one per VM, the VM its home for good (account,
               phase: new / hand / bot / retired / banned, group)
hosts          machines that run VMs (only this PC so far)
vms            VirtualBox VMs: host, computer name, Windows user, state
placements     which VM a role is on (``observed``: seen in its heartbeat)
account_locks  an account is on at most one VM at a time
blackouts      times no bot may run (game updates; by hand or watched)
shifts         the schedule: a role on a VM from / to (later)
jobs           long actions run by host agents, + job_lines (their output)
agent_tokens   each host agent's token (only its hash)
events         what changed, when (bot states, VMs, locks, blackouts)
=============  ==============================================================

JSON columns hold the parts whose shape is the farm's (role definitions,
group rules, numbers). Thread safe: one connection, one lock.
"""
import hashlib
import json
import secrets
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

from ..coordination import CoordinationError, Store

COORD_KINDS = ('bots', 'shared', 'meetings', 'commands')
EVENTS_KEPT = 30 * 24 * 3600
PAUSE_WAIT = 180.0
"""Seconds a hand play waits for the bots there to say they're paused
(their ``pause`` commands expire then too)."""
HAND = 'by hand'
"""The account lock's role while a person plays in the bot's VM."""

SCHEMA = """
create table if not exists meta(key text primary key, value text);
create table if not exists coord(
    kind text not null, key text not null, data text not null,
    primary key (kind, key));
create table if not exists farms(
    name text primary key, folder text, state_dir text, imported real,
    definition text, problems text);
create table if not exists groups(
    name text primary key, farm text, module text, rules text, source text);
create table if not exists homes(
    vm text primary key, farm text, account text, phase text,
    hand_until text, grp text, notes text, roles text, source text,
    edited text);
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
    id text primary key, host text, kind text, args text, vm text, role text,
    by text, state text, created real, started real, updated real,
    ended real, result text, last text);
create table if not exists job_lines(
    job text not null, n integer not null, at real, text text,
    primary key (job, n));
create table if not exists agent_tokens(
    host text primary key, hash text not null, created real);
create table if not exists events(
    id integer primary key autoincrement, at real, kind text, subject text,
    text text, data text);
create index if not exists events_at on events(at);
"""

JSON_COLUMNS = {'definition', 'rules', 'args', 'rests', 'info', 'data',
                'result', 'problems', 'roles', 'edited', 'schedule'}
ADDED_COLUMNS = {'farms': {'problems': 'text'}, 'groups': {'source': 'text'},
                 'homes': {'vm_type': 'text', 'host': 'text', 'role': 'text',
                           'schedule': 'text', 'schedule_source': 'text'},
                 'roles': {'kind': 'text'}}
"""columns added since a table was first made (added to old files)"""
JOB_STATES = ('queued', 'running', 'cancelling', 'done', 'failed',
              'cancelled', 'lost')
JOB_OPEN = ('queued', 'running', 'cancelling')
JOB_LINES_KEPT = 5000
JOBS_KEPT = 30 * 24 * 3600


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
            cols = [r[1] for r in self.db.execute('pragma table_info(jobs)')]
            if cols and 'vm' not in cols:
                # (step 2's placeholder table, never written to)
                self.db.execute('drop table jobs')
            self.db.executescript(SCHEMA)
            for table, added in ADDED_COLUMNS.items():
                have = {r[1] for r in self.db.execute(
                    f'pragma table_info({table})')}
                for col, kind in added.items():
                    if col not in have:
                        self.db.execute(
                            f'alter table {table} add column {col} {kind}')
        self._saved: Dict[tuple, str] = {}
        self.failed_waiting: List[str] = []
        """jobs take_jobs failed because the job they waited for did
        (:meth:`.jobs.Jobs.take` records what that undoes)"""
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

    def mirror_bots(self, entries: Dict[str, dict]):
        """Bots as another coordination service has them (``serve
        --mirror``: a planner watching a farm whose bots still report
        elsewhere); their state changes become events, as here."""
        with self.lock:
            olds = {k: ((self.data['bots'].get(k) or {}).get('state')
                        or {}).get('state') for k in entries}
            for k, v in entries.items():
                if isinstance(v, dict):
                    self.data['bots'][k] = v
            self._save()
        for k, v in entries.items():
            new = ((v or {}).get('state') or {}).get('state')
            if new != olds.get(k) and new:
                self.event('state', k, f"{olds.get(k) or '-'} -> {new}")

    def meta_get(self, key: str) -> Optional[str]:
        rows = self._q('select value from meta where key = ?', (key,))
        return rows[0]['value'] if rows else None

    def meta_set(self, key: str, value: Optional[str]):
        if value is None:
            self._x('delete from meta where key = ?', (key,))
        else:
            self._x('insert or replace into meta values (?, ?)', (key, value))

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
                  groups: Dict[str, dict],
                  bots: Optional[Dict[str, dict]] = None):
        """One farm's roles, groups and bots, replacing what it had. A role
        name must be unique across farms (bots report by role name), and a
        VM is home to one bot, in one farm."""
        bots = bots or {}
        clash = [r['name'] for r in self._q(
            'select name from roles where farm != ?', (name,))
            if r['name'] in roles]
        if clash:
            raise CoordinationError(
                f"role(s) {', '.join(clash)} already belong to another farm")
        clash = [h['vm'] for h in self._q(
            'select vm from homes where farm != ?', (name,))
            if h['vm'] in bots]
        if clash:
            raise CoordinationError(
                f"VM(s) {', '.join(clash)} already home to another farm's "
                'bot')
        with self.dblock:
            self.db.execute('begin')
            try:
                self.db.execute(
                    'insert into farms(name, folder, state_dir, imported, '
                    'definition) values (?, ?, ?, ?, ?) on conflict(name) '
                    'do update set folder = excluded.folder, state_dir = '
                    'excluded.state_dir, imported = excluded.imported, '
                    'definition = excluded.definition',
                    (name, folder, state_dir, self.clock(),
                     self._j(definition)))
                self.db.execute('delete from roles where farm = ?', (name,))
                self.db.execute('delete from groups where farm = ?', (name,))
                self.db.execute('delete from homes where farm = ?', (name,))
                for g, gd in groups.items():
                    self.db.execute(
                        'insert or replace into groups values (?,?,?,?,?)',
                        (g, name, gd.get('module'), self._j(gd),
                         gd.get('source') or 'farm'))
                for vm, b in bots.items():
                    self.db.execute(
                        'insert into homes(vm, farm, account, phase, '
                        'hand_until, grp, notes, roles, source, edited, '
                        'vm_type, host, role, schedule, schedule_source) '
                        'values (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                        (vm, name, b.get('account'), b.get('phase'),
                         b.get('hand_until'), b.get('group'), b.get('notes'),
                         self._j(b.get('roles') or []),
                         b.get('source') or 'farm',
                         self._j(b.get('edited') or []),
                         b.get('vm_type') or 'windows', b.get('host'),
                         b.get('role'),
                         None if b.get('schedule') is None
                         else self._j(b['schedule']),
                         b.get('schedule_source')))
                for r, rd in roles.items():
                    self.db.execute(
                        'insert into roles(name, farm, grp, account, vm, '
                        'script, args, rests, definition, kind) values '
                        '(?,?,?,?,?,?,?,?,?,?)',
                        (r, name, rd.get('group'), rd.get('account'),
                         rd.get('vm'), rd.get('script'),
                         self._j(rd.get('args') or []),
                         self._j(rd.get('rests') or []),
                         self._j(rd.get('definition') or {}),
                         rd.get('kind') or r))
                self.db.execute('commit')
            except BaseException:
                self.db.execute('rollback')
                raise

    def remove_farm(self, name: str):
        """A group taken out of the farm: its roles, sets and bots too."""
        with self.dblock:
            self.db.execute('begin')
            try:
                self.db.execute('delete from placements where role in '
                                '(select name from roles where farm = ?)',
                                (name,))
                for t in ('roles', 'groups', 'homes'):
                    self.db.execute(f'delete from {t} where farm = ?', (name,))
                self.db.execute('delete from farms where name = ?', (name,))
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

    def set_farm_problems(self, name: str, problems: List[str]):
        self._x('update farms set problems = ? where name = ?',
                (self._j(problems), name))

    # ------------------------------------------------------------- bots
    def homes(self) -> List[dict]:
        """The bots, one per VM (their home)."""
        return self._q('select * from homes order by farm, vm')

    def home(self, vm: Optional[str]) -> Optional[dict]:
        rows = self._q('select * from homes where vm = ?', (vm,))
        return rows[0] if rows else None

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

    def set_vm_code(self, name: str, code: dict):
        """What code a VM has now (a deploy / provisioning said)."""
        v = self.vm(name) or {}
        info = dict(v.get('info') or {})
        info['code'] = code
        self.save_vm(name, info=info)

    def vm(self, name: str) -> Optional[dict]:
        rows = self._q('select * from vms where name = ?', (name,))
        return rows[0] if rows else None

    # --------------------------------------------- placements and locks
    def place(self, role: str, vm: Optional[str], observed: bool,
              planned: bool = False):
        """Where a role is (``observed``: from its heartbeat; else its
        preferred VM). An observed placement isn't overwritten by a
        preferred one, only by a ``planned`` one (the planner is putting
        the bot there)."""
        old = self._q('select * from placements where role = ?', (role,))
        if old and old[0]['vm'] == vm and \
                (old[0]['observed'] or not observed):
            if observed and not old[0]['observed']:
                self._x('update placements set observed = 1 where role = ?',
                        (role,))
            return
        if old and old[0]['observed'] and not observed and not planned:
            return
        self._x('insert or replace into placements values (?, ?, ?, ?)',
                (role, vm, self.clock(), int(observed)))
        if old and old[0]['vm'] != vm:
            self.event('placement', role,
                       f"{old[0]['vm']} -> {vm}"
                       + (' (seen)' if observed else ''))

    def unplace(self, role: str, vm: str):
        """``role`` isn't in ``vm`` any more (the VM is gone for good)."""
        self._x('delete from placements where role = ? and vm = ?',
                (role, vm))

    def placements(self) -> List[dict]:
        return self._q('select * from placements order by role')

    def lock_account(self, account: str, vm: str, role: str,
                     observed: bool = False) -> dict:
        """Take the account's lock for ``vm`` (again: refreshes it). Raises
        :class:`LockConflict` if it's held for another VM, or ``vm`` holds
        another account (one bot per VM)."""
        with self.dblock:
            old = self._q('select * from account_locks where account = ?',
                          (account,))
            if old and old[0]['vm'] != vm:
                raise LockConflict(
                    f"account {account} is locked to {old[0]['vm']} "
                    f"(role {old[0]['role']})")
            other = self._q('select * from account_locks where vm = ? and '
                            'account != ?', (vm, account))
            if other:
                raise LockConflict(
                    f"{vm} has account {other[0]['account']} on it "
                    f"(role {other[0]['role']}): one bot per VM")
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

    # --------------------------------------------------------- schedule
    def shifts(self) -> List[dict]:
        return self._q('select * from shifts order by starts')

    # ------------------------------------------------------------- jobs
    def add_job(self, kind: str, args: dict, host: str, by: str = '') -> dict:
        """A job for ``host``'s agent, queued (:mod:`.jobs` says what the
        kinds are and checks them; this only stores it)."""
        now = self.clock()
        job_id = uuid.uuid4().hex[:12]
        self._x('insert into jobs(id, host, kind, args, vm, role, by, state, '
                'created, updated) values (?,?,?,?,?,?,?,?,?,?)',
                (job_id, host, kind, self._j(args), args.get('vm'),
                 args.get('role'), by, 'queued', now, now))
        self.event('job', job_id, f'queued: {kind} '
                   + ' '.join(f'{k}={v}' for k, v in args.items()
                              if k != 'farm') + f' on {host}')
        return self.job(job_id)

    def job(self, job_id: str) -> Optional[dict]:
        rows = self._q('select * from jobs where id = ?', (job_id,))
        return rows[0] if rows else None

    def jobs(self, limit: int = 100, open_only: bool = False,
             vm: Optional[str] = None) -> List[dict]:
        sql = 'select * from jobs where 1 = 1'
        args: list = []
        if open_only:
            sql += f" and state in ({','.join('?' * len(JOB_OPEN))})"
            args += JOB_OPEN
        if vm:
            sql += ' and vm = ?'
            args.append(vm)
        return self._q(sql + ' order by created desc limit ?', args + [limit])

    def last_job(self, vm: str, kinds: Iterable[str]) -> Optional[dict]:
        """``vm``'s newest job of one of ``kinds``, if any."""
        kinds = list(kinds)
        rows = self._q(f"select * from jobs where vm = ? and kind in "
                       f"({','.join('?' * len(kinds))}) order by created "
                       'desc limit 1', [vm] + kinds)
        return rows[0] if rows else None

    def _command_states(self) -> Dict[str, str]:
        """Every bot command's state, by its id."""
        return {c['id']: c['state'] for cs in self.commands().values()
                for c in cs}

    def take_jobs(self, host: str, slots: int) -> List[dict]:
        """Up to ``slots`` queued jobs of ``host``, oldest first, now
        running; never two at once on the same VM (a later job for a VM
        waits for the earlier one)."""
        out = []
        # (command states, read before the db lock: the coordination lock
        # is taken first elsewhere)
        cmds = self._command_states()
        with self.dblock:
            busy = {r['vm'] for r in self._q(
                "select vm from jobs where host = ? and vm is not null and "
                "state in ('running', 'cancelling')", (host,))}
            for j in self._q("select * from jobs where host = ? and "
                             "state = 'queued' order by created", (host,)):
                if len(out) >= slots:
                    break
                if j['vm'] and j['vm'] in busy:
                    continue
                after = (j['args'] or {}).get('after')
                if after:
                    first = self.job(after)
                    if first and first['state'] in JOB_OPEN:
                        if j['vm']:
                            busy.add(j['vm'])
                        continue
                    if not first or first['state'] != 'done':
                        self.failed_waiting.append(j['id'])
                        self.finish_job(j['id'], 'failed', {
                            'error': f'needs job {after}, which '
                                     f"{first['state'] if first else 'is gone'}"})
                        continue
                paused = (j['args'] or {}).get('paused')
                if paused:
                    # (hand play over a bot: once every bot there says it's
                    # paused; one that won't, and the person doesn't play)
                    states = {p['role']: cmds.get(p['command'])
                              for p in paused}
                    waiting = [r for r, s in states.items()
                               if s in ('pending', 'sent')]
                    bad = [f'{r} ({s or "gone"})' for r, s in states.items()
                           if s not in ('pending', 'sent', 'done')]
                    late = self.clock() - j['created'] > PAUSE_WAIT
                    if bad or (waiting and late):
                        self.failed_waiting.append(j['id'])
                        self.finish_job(j['id'], 'failed', {
                            'error': "the bot didn't pause: " + ', '.join(
                                bad or [f'{r} (no answer in '
                                        f'{PAUSE_WAIT:.0f} s)'
                                        for r in waiting])})
                        continue
                    if waiting:
                        if j['vm']:
                            busy.add(j['vm'])
                        continue
                if j['vm']:
                    busy.add(j['vm'])
                now = self.clock()
                self._x("update jobs set state = 'running', started = ?, "
                        "updated = ? where id = ?", (now, now, j['id']))
                self.event('job', j['id'], f"started: {j['kind']}")
                out.append(self.job(j['id']))
        return out

    def job_lines(self, job_id: str, after: int = 0,
                  limit: int = 2000) -> List[dict]:
        return self._q('select n, at, text from job_lines where job = ? and '
                       'n > ? order by n limit ?', (job_id, after, limit))

    def add_job_lines(self, job_id: str, lines: List[str]) -> dict:
        """Output lines from the agent; returns the job (its state says
        whether it's being cancelled)."""
        job = self.job(job_id)
        if not job:
            raise CoordinationError(f'no job {job_id}')
        lines = [str(x)[:2000] for x in lines if str(x).strip()]
        if lines and job['state'] in JOB_OPEN:
            now = self.clock()
            with self.dblock:
                n = self.db.execute('select coalesce(max(n), 0) from '
                                    'job_lines where job = ?',
                                    (job_id,)).fetchone()[0]
                self.db.execute('begin')
                try:
                    self.db.executemany(
                        'insert into job_lines values (?, ?, ?, ?)',
                        [(job_id, n + i + 1, now, t)
                         for i, t in enumerate(lines)])
                    self.db.execute('delete from job_lines where job = ? and '
                                    'n <= ?', (job_id, n + len(lines)
                                               - JOB_LINES_KEPT))
                    self.db.execute('update jobs set last = ?, updated = ? '
                                    'where id = ?', (lines[-1], now, job_id))
                    self.db.execute('commit')
                except BaseException:
                    self.db.execute('rollback')
                    raise
            job = self.job(job_id)
        return job

    def finish_job(self, job_id: str, state: str,
                   result: Any = None) -> dict:
        """Close a job: done / failed / cancelled / lost. A job already
        closed stays as it was."""
        if state not in JOB_STATES or state in JOB_OPEN:
            raise CoordinationError(f'not an end state: {state}')
        job = self.job(job_id)
        if not job:
            raise CoordinationError(f'no job {job_id}')
        if job['state'] not in JOB_OPEN:
            return job
        if job['state'] == 'cancelling' and state == 'failed':
            state = 'cancelled'
        now = self.clock()
        self._x('update jobs set state = ?, result = ?, ended = ?, '
                'updated = ? where id = ?',
                (state, self._j(result), now, now, job_id))
        why = result.get('error') if isinstance(result, dict) else None
        self.event('job', job_id, f"{state}: {job['kind']}"
                   + (f' ({why})' if why else ''))
        self._x('delete from job_lines where job in (select id from jobs '
                'where ended < ?)', (now - JOBS_KEPT,))
        self._x('delete from jobs where ended < ?', (now - JOBS_KEPT,))
        return self.job(job_id)

    def cancel_job(self, job_id: str) -> dict:
        """Queued: cancelled now. Running: cancelling (the agent stops it
        at its next poll and reports it cancelled)."""
        job = self.job(job_id)
        if not job:
            raise CoordinationError(f'no job {job_id}')
        if job['state'] == 'queued':
            return self.finish_job(job_id, 'cancelled', {'error': 'cancelled'})
        if job['state'] == 'running':
            self._x("update jobs set state = 'cancelling', updated = ? "
                    "where id = ?", (self.clock(), job_id))
            self.event('job', job_id, 'cancelling')
        return self.job(job_id)

    def lose_jobs(self, host: str, running: Iterable[str]) -> List[dict]:
        """Jobs the planner thinks ``host``'s agent runs but it doesn't
        (it restarted, or never got them): lost."""
        running = set(running)
        out = []
        for j in self._q("select * from jobs where host = ? and state in "
                         "('running', 'cancelling')", (host,)):
            if j['id'] not in running:
                out.append(self.finish_job(
                    j['id'], 'lost', {'error': 'the agent is not running it'}))
        return out

    # ------------------------------------------------------ agent tokens
    @staticmethod
    def _hash(token: str) -> str:
        return hashlib.sha256(token.encode()).hexdigest()

    def new_agent_token(self, host: str) -> str:
        """A new token for ``host``'s agent (replacing any old one). Only its
        hash is kept: show the token once, or store it straight away."""
        token = secrets.token_urlsafe(32)
        self._x('insert or replace into agent_tokens values (?, ?, ?)',
                (host, self._hash(token), self.clock()))
        self.event('agent', host, 'new agent token')
        return token

    def agent_of(self, token: Optional[str]) -> Optional[str]:
        """The host a token belongs to, or None."""
        if not token:
            return None
        rows = self._q('select host from agent_tokens where hash = ?',
                       (self._hash(token),))
        return rows[0]['host'] if rows else None

    def revoke_agent(self, host: str) -> bool:
        cur = self._x('delete from agent_tokens where host = ?', (host,))
        if cur.rowcount:
            self.event('agent', host, 'agent token revoked')
        return bool(cur.rowcount)

    def close(self):
        with self.dblock:
            self.db.close()
