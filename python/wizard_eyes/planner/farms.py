"""Importing a farm's ``farm.json`` (+ its git-ignored ``farm.local.json``)
into the planner, and the planner's own edits to it. farm.json stays how a
farm is described in git; the planner reads it at every start.

What it takes from a role: script, args, its VM, its account
(``farm.local.json`` ``accounts.<role>``), its group, and its rest windows
(``--sleep HH:MM-HH:MM`` in its args). Groups come from an optional
top-level ``groups``::

    "groups": {"herbs": {"roles": ["cleaner", "mixer"],
                         "module": "herbitrage.coordinator",
                         "start": "together", "if_one_stops": "pause_partners",
                         "rests": "staggered"}}

or a role's own ``"group"``.

**Bots and their homes** (user, 2026-12-02): one bot per VM, and the VM is
that bot's home for good. A bot is one game account; everything it ever
does, from its first by-hand login through the hand-played start to the
bot scripts, happens in its home VM. So a bot is keyed by its VM (known
before the account even exists), and a farm's roles are what can run
there. Every VM a role names is a bot's home; several roles on one VM are
different jobs of the same bot (VMTest: tester, tutorial, check on vm5), so
they must share one account. A bot's **phase**:

=========  ===================================================================
new        its VM is being set up, or its account isn't made yet
hand       played by hand (Tutorial Island, the first while: user,
           2026-12-02, after a bot-made crossing was banned); the planner
           starts no script on it
bot        its roles' scripts may run
retired    no longer played
banned     banned; kept so its VM isn't given to a new account by mistake
=========  ===================================================================

The planner's edits (the page: bots, groups) go into ``farm.local.json``,
next to the account names, so the PowerShell side (bot-control, setup)
sees the same farm::

    "bots":   {"wizard-eyes-vm9": {"phase": "hand", "hand_until": "2026-12-20",
                                    "group": "herbs", "notes": "..."}},
    "groups": {"herbs": {"rests": "together"}, "alts": {"start": "any"}}

A ``bots`` entry for a VM no role names is a bot with no scripts yet (made
on the page); a ``groups`` entry overrides a farm.json group's rules, or
is a group of its own.

**Roles a bot can be given** (user, 2026-12-02): every farm.json role is
also a job description others may take: its script, args and
``requires``::

    "roles": {"mixer": {"script": "...", "args": [...],
                        "requires": {"members": true, "vm_types": ["windows"]}}}

A bot made on the page gets one (``bots.<vm>.role``; picked by hand on the
page, changed only while it isn't running). Two bots may have the same
role: the one a page bot runs is named after its VM (heartbeats, logs,
account locks: ``wizard-eyes-vm9``), its ``kind`` the catalog role
(shown as ``mixer@wizard-eyes-vm9``). In its args ``{account}`` and
``{account:<its kind>}`` are its own account, and ``{account:<other
role>}`` the account of the bot in its group with that role (the
PowerShell side expands them). A farm.json role that names a VM is that
VM's bot's own, as before.
"""
import json
import os
import re
import threading
from pathlib import Path
from typing import Dict, List, Optional, Union

from ..coordination import CoordinationError
from ..file_path_utils import get_root
from . import schedule as schedule_mod
from .store import PlannerStore

GROUP_DEFAULTS = {'start': 'any', 'if_one_stops': 'carry_on', 'rests': 'own',
                  'module': None}
RULES = {'start': ('any', 'together'),
         'if_one_stops': ('carry_on', 'pause_partners', 'stop_all'),
         'rests': ('own', 'staggered', 'together')}
"""A group's rules and their values (enforced by the reconcile loop, later:
``start`` together = all members or none; ``if_one_stops``: what the others
do; ``rests``: own windows, staggered so one always plays, or together)."""
PHASES = ('new', 'hand', 'bot', 'retired', 'banned')
GONE_PHASES = ('retired', 'banned')


def is_diagnostic(role: dict) -> bool:
    """A diagnostic role (farm.json ``"diagnostic": true``, or its plugin's):
    it only watches and reports (no game input, no login), so it may run
    beside a person playing by hand, in any phase but retired / banned, and
    takes no account lock; the group loop never starts it (user,
    2026-12-03). ``role``: a store role row or a farm.json role."""
    d = role.get('definition') if 'definition' in role else role
    return bool((d or {}).get('diagnostic'))
VM_TYPES = ('windows', 'linux')
"""What a bot's VM is (user, 2026-12-02): Windows as today, or Linux
(Debian + Xfce, cloned from a Linux template: Proton through wg-quick with
an nftables lock, the Bolt launcher instead of the Jagex Launcher). Bot
scripts run on both since the engine's Linux port (2026-12-02: X11 through
wizard_eyes.desktop; RuneLite from Bolt)."""
DEFAULT_VM_TYPE = 'windows'
BUILT_VM_TYPES = ('windows', 'linux')
SCRIPT_VM_TYPES = ('windows', 'linux')
FARM_PHASE = 'bot'
"""A bot farm.json gives roles to, with no phase set: already a bot (as
every farm was before phases)."""
NEW_PHASE = 'new'
SLEEP = re.compile(r'^(\d{1,2}):(\d{2})-(\d{1,2}):(\d{2})$')
NAME = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$')
DATE = re.compile(r'^\d{4}-\d{2}-\d{2}$')
ACCOUNT = re.compile(r'^[\w -]{1,12}$')
_local_lock = threading.Lock()


class FarmEditRefused(CoordinationError):
    """An edit the planner won't make (answered 409)."""


def _read(path: Path) -> dict:
    return json.loads(path.read_text('utf-8-sig')) if path.is_file() else {}


def rests(args: List[str]) -> List[dict]:
    """The rest windows in a role's args (``--sleep 23:00-07:00``)."""
    out = []
    for i, a in enumerate(args[:-1]):
        if a == '--sleep':
            m = SLEEP.match(args[i + 1])
            if m:
                out.append({'kind': 'sleep', 'daily': True,
                            'from': f'{int(m[1]):02d}:{m[2]}',
                            'to': f'{int(m[3]):02d}:{m[4]}'})
    return out


def requires(definition: dict) -> dict:
    """What a catalog role asks of the bot that takes it: ``members`` (its
    account has membership) and ``vm_types`` (its VM is one of)."""
    req = definition.get('requires') or {}
    out = {}
    if req.get('members'):
        out['members'] = True
    if req.get('vm_types'):
        out['vm_types'] = [str(t) for t in req['vm_types']]
    return out


def is_member(definition: dict, account: Optional[str]) -> Optional[bool]:
    """farm.json ``accounts.<name>.members`` (not said: a member; no
    account yet: not known)."""
    if not account:
        return None
    a = (definition.get('accounts') or {}).get(account) or {}
    return True if a.get('members') is None else bool(a['members'])


def unfit(definition: dict, role: str, bot: dict) -> List[str]:
    """Why ``bot`` can't take catalog role ``role`` (empty: it can)."""
    rd = (definition.get('roles') or {}).get(role)
    if rd is None:
        return [f'no role {role}']
    req = requires(rd)
    why = []
    vm_type = bot.get('vm_type') or DEFAULT_VM_TYPE
    if req.get('vm_types') and vm_type not in req['vm_types']:
        why.append(f"{role} runs on {' / '.join(req['vm_types'])} VMs, "
                   f"not {vm_type}")
    if req.get('members') and is_member(definition, bot.get('account')) \
            is False:
        why.append(f"{role} needs membership: {bot.get('account')} is a "
                   'free account')
    return why


def gone_vms(local: dict) -> set:
    """VMs decommissioned for good (farm.local.json ``decommissioned``) and
    not given to a new bot since: no bot lives there any more, and the
    farm.json roles that name one have no VM (the PowerShell side's
    Get-Farm goes by the same rule)."""
    bots = local.get('bots') or {}
    return {d['vm'] for d in local.get('decommissioned') or []
            if d.get('vm') and (bots.get(d['vm']) or {}).get(
                'phase', GONE_PHASES[0]) in GONE_PHASES}


def load(folder: Union[str, Path], engine: Optional[Path] = None) -> dict:
    """A farm as the planner keeps it: name, folder, state_dir, definition,
    roles, groups, bots, and ``problems`` (what breaks the one bot per VM
    rule: shown on the page, and the jobs refuse what would make it
    worse)."""
    folder = Path(folder).resolve()
    d = _read(folder / 'farm.json')
    if not d:
        raise FileNotFoundError(f'no farm.json in {folder}')
    local = _read(folder / 'farm.local.json')
    accounts = local.get('accounts') or {}
    gone = gone_vms(local)
    local_bots = {vm: b for vm, b in (local.get('bots') or {}).items()
                  if vm not in gone}
    local_groups = local.get('groups') or {}
    engine = Path(engine or get_root())
    problems: List[str] = []

    groups: Dict[str, dict] = {}
    for g, gd in (d.get('groups') or {}).items():
        groups[g] = {**GROUP_DEFAULTS, **gd,
                     'roles': list(gd.get('roles') or []), 'source': 'farm'}
    for g, gd in local_groups.items():
        base = groups.get(g) or {**GROUP_DEFAULTS, 'roles': [],
                                 'source': 'local'}
        groups[g] = {**base, **{k: v for k, v in (gd or {}).items()
                                if k in RULES or k == 'module'},
                     'edited': sorted(k for k in (gd or {})
                                      if k in RULES or k == 'module')}

    roles: Dict[str, dict] = {}
    for name, r in (d.get('roles') or {}).items():
        group = r.get('group') or next(
            (g for g, gd in groups.items() if name in gd['roles']), None)
        if group and group not in groups:
            groups[group] = dict(GROUP_DEFAULTS, roles=[], source='farm')
        args = [str(a) for a in r.get('args') or []]
        left = r.get('vm') in gone
        roles[name] = {'vm': None if left else r.get('vm'),
                       'script': r.get('script'), 'args': args,
                       'account': None if left else accounts.get(name),
                       'group': group, 'rests': rests(args),
                       'definition': r, 'kind': name}
    catalog = {name: {'name': name, 'script': r['script'],
                      'requires': requires(r['definition']),
                      'home': r['vm']} for name, r in roles.items()}

    # a page bot's role (bots.<vm>.role): run under its VM's name
    farm_homes = {r['vm'] for r in roles.values() if r['vm']}
    for vm, lb in local_bots.items():
        kind = (lb or {}).get('role')
        if not kind:
            continue
        if vm in farm_homes:
            problems.append(f"{vm}'s bot has roles in farm.json: its role "
                            f'{kind} on the page is left out')
        elif kind not in catalog:
            problems.append(f"{vm}'s role {kind} isn't in farm.json")
        elif vm in roles:
            problems.append(f'{vm} is also a role name in farm.json')
        else:
            c = roles[kind]
            roles[vm] = {'vm': vm, 'script': c['script'],
                         'args': list(c['args']),
                         'account': accounts.get(vm) or lb.get('account'),
                         'group': None, 'rests': rests(c['args']),
                         'definition': c['definition'], 'kind': kind}

    # the bots: one per VM a role names, + the page's own
    bots: Dict[str, dict] = {}
    for name, r in roles.items():
        if not r['vm']:
            continue
        b = bots.setdefault(r['vm'], {'vm': r['vm'], 'roles': [],
                                      'accounts': [], 'groups': [],
                                      'source': 'local' if r['kind'] != name
                                      else 'farm'})
        b['roles'].append(name)
        for k, v in (('accounts', r['account']), ('groups', r['group'])):
            if v and v not in b[k]:
                b[k].append(v)
    for vm, lb in local_bots.items():
        lb = lb or {}
        b = bots.setdefault(vm, {'vm': vm, 'roles': [], 'accounts': [],
                                 'groups': [], 'source': 'local'})
        b['edited'] = sorted(lb)
        b['local'] = lb
    seen_accounts: Dict[str, str] = {}
    for vm, b in bots.items():
        lb = b.pop('local', {})
        accs = b.pop('accounts')
        if not accs and (accounts.get(vm) or lb.get('account')):
            # (a bot with no farm.json role: its account is kept under its
            # VM's name, as setup keeps a role's)
            accs = [accounts.get(vm) or lb['account']]
        if len(accs) > 1:
            problems.append(f"{vm} has {len(accs)} accounts "
                            f"({', '.join(accs)}): one bot per VM")
        b['account'] = accs[0] if accs else None
        for a in accs:
            if a in seen_accounts:
                problems.append(f'account {a} is on {seen_accounts[a]} and '
                                f'{vm}: a bot lives in one VM')
            seen_accounts.setdefault(a, vm)
        grps = b.pop('groups')
        b['group'] = (lb['group'] or None) if 'group' in lb else (
            grps[0] if grps else None)
        if 'group' not in lb and len(grps) > 1:
            problems.append(f"{vm}'s roles are in groups "
                            f"{', '.join(grps)}: a bot is in one")
        b['phase'] = lb.get('phase') or (
            (d.get('roles') or {}).get(b['roles'][0], {}).get('phase')
            if b['roles'] else None) or (
            FARM_PHASE if b['source'] == 'farm' else NEW_PHASE)
        b['vm_type'] = lb.get('vm_type') or DEFAULT_VM_TYPE
        b['host'] = lb.get('host') or None
        b['hand_until'] = lb.get('hand_until')
        b['notes'] = lb.get('notes')
        b['role'] = roles[vm]['kind'] if vm in roles and \
            roles[vm]['kind'] != vm else None
        # its play hours: the page's, else what its roles' --sleep leaves
        b['schedule'], b['schedule_source'] = None, None
        if lb.get('schedule') is not None:
            try:
                b['schedule'] = schedule_mod.check(lb['schedule'])
                b['schedule_source'] = 'page'
            except schedule_mod.BadSchedule as e:
                problems.append(f"{vm}'s schedule: {e}")
        if b['schedule'] is None:
            rs = [x for n in b['roles'] for x in roles[n]['rests']]
            if rs:
                b['schedule'] = schedule_mod.from_rests(rs)
                b['schedule_source'] = 'sleep'
        if b['role']:
            for why in unfit(d, b['role'], b):
                problems.append(f'{vm}: {why}')
        b.setdefault('edited', [])
        if b['group'] and b['group'] not in groups:
            problems.append(f"{vm}'s group {b['group']} doesn't exist")
            b['group'] = None
    for name, r in roles.items():
        b = bots.get(r['vm']) if r['vm'] else None
        if b:
            r['group'] = b['group']
            r['account'] = r['account'] or b['account']
    for g, gd in groups.items():
        gd['members'] = sorted(vm for vm, b in bots.items()
                               if b['group'] == g)
    # (a group versioned by tags, user 2026-12-14: what it runs, for the page;
    # kept with its definition, as the store keeps that whole)
    from . import versions as versions_mod
    vstate = versions_mod.state(folder, local)
    if vstate:
        d = {**d, '_version': vstate}
        if vstate.get('error'):
            problems.append(f"version: {vstate['error']}")
    return {'name': d.get('name') or folder.name, 'folder': str(folder),
            'state_dir': str(engine / d.get('state_dir', 'data/botfarm')),
            'definition': d, 'roles': roles, 'groups': groups, 'bots': bots,
            'catalog': catalog, 'problems': problems,
            'loop': {'act': bool((local.get('loop') or {}).get('act'))}}


def import_farm(store: PlannerStore, folder: Union[str, Path],
                engine: Optional[Path] = None,
                state_dir: Optional[str] = None) -> dict:
    """Load a farm into the store; its roles' VMs (their bots' homes)
    become their placements until a heartbeat says otherwise."""
    sig = _signature(folder)
    farm = load(folder, engine)
    _imported[str(Path(folder).resolve())] = sig
    if state_dir:
        farm['state_dir'] = state_dir
    old = {f['name']: f for f in store.farms()}.get(farm['name'])
    store.save_farm(farm['name'], farm['folder'], farm['state_dir'],
                    farm['definition'], farm['roles'], farm['groups'],
                    farm['bots'])
    for name, r in farm['roles'].items():
        if r['vm']:
            store.save_vm(r['vm'])
            store.place(name, r['vm'], observed=False)
        elif r['definition'].get('vm'):         # (its VM is decommissioned)
            store.unplace(name, r['definition']['vm'])
    for vm in farm['bots']:
        if not store.vm(vm):
            store.save_vm(vm)
    old_problems = set((old or {}).get('problems') or [])
    for p in farm['problems']:
        if p not in old_problems:
            store.event('alarm', farm['name'], p)
    store.set_farm_problems(farm['name'], farm['problems'])
    if not old:
        store.event('farm', farm['name'],
                    f"imported: {len(farm['roles'])} roles, "
                    f"{len(farm['bots'])} bots, "
                    f"{len(farm['groups'])} groups")
    return farm


# what each farm's files were when last imported (:func:`fresh`)
_imported: Dict[str, tuple] = {}


def _signature(folder: Union[str, Path]) -> tuple:
    """farm.json + farm.local.json as they are now (modified times, sizes)
    and the checkout's HEAD file: changed when either is edited, pulled or
    moved to another version."""
    out = []
    for name in ('farm.json', 'farm.local.json'):
        try:
            st = (Path(folder) / name).stat()
            out.append((st.st_mtime_ns, st.st_size))
        except OSError:
            out.append(None)
    return tuple(out)


def fresh(store: PlannerStore, f: dict) -> dict:
    """The farm as its files say NOW (user, 2026-12-13, from herbs: a `git
    pull` of a new code pin wasn't seen until the planner's restart, so a
    restart deployed the old pin): re-imported when farm.json or
    farm.local.json changed since the last import. Before every deploy /
    bot start and in GET /api/code."""
    key = str(Path(f['folder']).resolve())
    if key in _imported and _imported[key] == _signature(f['folder']):
        return f
    try:
        new = import_farm(store, f['folder'], state_dir=f['state_dir'])
    except (OSError, ValueError, CoordinationError):
        return f            # (the import's own problem: the old one stands)
    store.event('farm', f['name'], 'its files changed: read again')
    return next((x for x in store.farms() if x['name'] == new['name']), f)


def wanted(state_dir: Union[str, Path], role: str) -> Optional[str]:
    """What bot-control last asked of a role (``run`` / ``stop``; None:
    never)."""
    try:
        return (Path(state_dir) / f'wanted-{role}.local').read_text(
            'utf-8-sig').strip() or None
    except OSError:
        return None


# ----------------------------------------------------- the planner's edits
def _edit_local(folder: Union[str, Path], change) -> dict:
    """Read farm.local.json, ``change(local)``, write it back (a temp file,
    then a replace: never half written)."""
    path = Path(folder) / 'farm.local.json'
    with _local_lock:
        local = _read(path)
        change(local)
        tmp = path.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(local, indent=2), 'utf-8')
        os.replace(tmp, path)
    return local


def _farm_row(store: PlannerStore, farm: Optional[str]) -> dict:
    farms = store.farms()
    if farm:
        for f in farms:
            if f['name'] == farm:
                return f
        raise FarmEditRefused(f'no farm {farm}')
    if len(farms) > 1:
        # (No group isn't one to guess: .nogroup)
        real = [f for f in farms
                if not (f.get('definition') or {}).get('holding')]
        if len(real) == 1:
            return real[0]
    if len(farms) != 1:
        raise FarmEditRefused('say which farm: '
                              + ', '.join(f['name'] for f in farms))
    return farms[0]


def _reload(store: PlannerStore, f: dict) -> dict:
    return import_farm(store, f['folder'], state_dir=f['state_dir'])


def running(store: PlannerStore, vm: str) -> bool:
    """A page bot's script (named after its VM) heard from lately."""
    from .watch import GONE_STATES, SILENT_AFTER
    entry = store.bots().get(vm) or {}
    seen = max(float(entry.get('alive') or 0),
               float(entry.get('updated') or 0))
    state = (entry.get('state') or {}).get('state')
    return bool(seen) and store.clock() - seen <= SILENT_AFTER and \
        state not in GONE_STATES


def _check_bot_fields(fields: dict, farm: dict, vm: str):
    """(empty values: cleared, nothing to check)"""
    unknown = set(fields) - {'phase', 'hand_until', 'group', 'account',
                             'notes', 'vm_type', 'host', 'role'}
    if unknown:
        raise FarmEditRefused(f"can't set {', '.join(sorted(unknown))} on a "
                              'bot')
    fields = {k: v for k, v in fields.items() if v not in (None, '')}
    if fields.get('vm_type') and fields['vm_type'] not in VM_TYPES:
        raise FarmEditRefused(f"a VM is one of {', '.join(VM_TYPES)}")
    if fields.get('host') and not NAME.match(str(fields['host'])):
        raise FarmEditRefused(f"bad host name: {fields['host']!r}")
    if 'phase' in fields and fields['phase'] not in PHASES:
        raise FarmEditRefused(f"phase is one of {', '.join(PHASES)}")
    if fields.get('hand_until') and not DATE.match(str(fields['hand_until'])):
        raise FarmEditRefused('hand_until is a date: YYYY-MM-DD')
    if fields.get('group') and fields['group'] not in farm['groups']:
        raise FarmEditRefused(f"no group {fields['group']} in "
                              f"{farm['name']}")
    if fields.get('notes') and len(str(fields['notes'])) > 300:
        raise FarmEditRefused('notes: 300 characters at most')
    account = fields.get('account')
    if account:
        if not ACCOUNT.match(account):
            raise FarmEditRefused('an account (display name) is 1-12 '
                                  'letters, digits, spaces, - or _')
        for other, b in farm['bots'].items():
            if other != vm and b['account'] == account:
                raise FarmEditRefused(f'account {account} already lives in '
                                      f'{other}: one VM per bot')
    cur = farm['bots'].get(vm) or {}
    role = fields['role'] if 'role' in fields else cur.get('role')
    if role:
        if 'role' in fields and cur.get('source') == 'farm':
            raise FarmEditRefused(
                f"{vm}'s bot has its roles in farm.json "
                f"({', '.join(cur.get('roles') or [])}): change them there")
        if role not in farm['catalog']:
            raise FarmEditRefused(f"no role {role} in {farm['name']} (has: "
                                  f"{', '.join(sorted(farm['catalog']))})")
        bot = {'vm_type': fields.get('vm_type') or cur.get('vm_type'),
               'account': account or cur.get('account')}
        why = unfit(farm['definition'], role, bot)
        if why:
            raise FarmEditRefused(f"{vm} can't take it: {'; '.join(why)}")


def add_bot(store: PlannerStore, vm: str, farm: Optional[str] = None,
            **fields) -> dict:
    """A new bot, at home in ``vm`` (a VM to make, or one no bot has):
    phase ``new`` unless given."""
    if not vm or not NAME.match(vm):
        raise FarmEditRefused(f'bad VM name: {vm!r}')
    f = _farm_row(store, farm)
    cur = load(f['folder'])
    if vm in cur['bots']:
        raise FarmEditRefused(f'{vm} is already a bot\'s home: one bot per '
                              'VM')
    for other in store.farms():
        if other['name'] != f['name'] and vm in {
                b['vm'] for b in store.homes() if b['farm'] == other['name']}:
            raise FarmEditRefused(f"{vm} is a bot's home in group "
                                  f"{other['name']}"
                                  + (': Move to group takes it over (its '
                                     'account goes with it)'
                                     if (other.get('definition') or {})
                                     .get('holding') else ''))
    v = store.vm(vm)
    if v and v['template']:
        raise FarmEditRefused(f'{vm} is a template: never a bot\'s home')
    _check_bot_fields(fields, cur, vm)
    fields = {k: v for k, v in fields.items() if v not in (None, '')}
    fields.setdefault('phase', NEW_PHASE)
    account = fields.pop('account', None)

    def change(local):
        if vm in gone_vms(local):
            # a new bot in a decommissioned VM's name: farm.json roles that
            # name it are its own now, not with the old bot's account
            for name, r in (cur['definition'].get('roles') or {}).items():
                if r.get('vm') == vm:
                    (local.get('emails') or {}).pop(name, None)
                    (local.get('accounts') or {}).pop(name, None)
                    if account:
                        local.setdefault('accounts', {})[name] = account
        local.setdefault('bots', {})[vm] = fields
        if account:
            local.setdefault('accounts', {})[vm] = account
    _edit_local(f['folder'], change)
    store.event('bot', vm, f"new bot ({fields['phase']})")
    return _reload(store, f)['bots'][vm]


def set_bot(store: PlannerStore, vm: str, farm: Optional[str] = None,
            **fields) -> dict:
    """Change a bot: phase, hand_until, group, account, notes (``None`` or
    ``''`` clears hand_until / notes; group ``''``: in none). The account of
    a bot farm.json gives roles to is kept per role (``accounts``), as
    setup does."""
    f = _farm_row(store, farm)
    cur = load(f['folder'])
    b = cur['bots'].get(vm)
    if not b:
        raise FarmEditRefused(f'no bot lives in {vm}')
    _check_bot_fields(fields, cur, vm)
    v = store.vm(vm)
    for k in ('vm_type', 'host'):
        if k in fields and fields[k] != b.get(k) and v and \
                v['state'] in ('running', 'off', 'saved'):
            raise FarmEditRefused(f"{vm} is built: its VM type and host "
                                  'stay as they are')
    if 'role' in fields and (fields['role'] or None) != b.get('role') \
            and running(store, vm):
        raise FarmEditRefused(f"{vm}'s bot is running {b.get('role')}: "
                              'stop it before giving it another role')

    def change(local):
        entry = local.setdefault('bots', {}).setdefault(vm, {})
        for k, v in fields.items():
            if k == 'account':
                accs = local.setdefault('accounts', {})
                for role in b['roles'] or [vm]:
                    if v:
                        accs[role] = v
                    else:
                        accs.pop(role, None)
                continue
            if k == 'group':
                entry[k] = v or ''
            elif v in (None, ''):
                entry.pop(k, None)
            else:
                entry[k] = v
    _edit_local(f['folder'], change)
    said = ', '.join(f'{k} {v or "-"}' for k, v in fields.items()
                     if k != 'notes')
    if said:
        store.event('bot', vm, said)
    return _reload(store, f)['bots'][vm]


def set_schedule(store: PlannerStore, vm: str, blocks,
                 farm: Optional[str] = None) -> dict:
    """A bot's play hours (:mod:`.schedule`); ``None``: back to none (or
    what its roles' --sleep leaves)."""
    f = _farm_row(store, farm)
    b = load(f['folder'])['bots'].get(vm)
    if not b:
        raise FarmEditRefused(f'no bot lives in {vm}')
    try:
        blocks = None if blocks is None else schedule_mod.check(blocks)
    except schedule_mod.BadSchedule as e:
        raise FarmEditRefused(str(e))

    def change(local):
        entry = local.setdefault('bots', {}).setdefault(vm, {})
        if blocks is None:
            entry.pop('schedule', None)
        else:
            entry['schedule'] = blocks
    _edit_local(f['folder'], change)
    store.event('bot', vm, 'play hours: ' + (
        schedule_mod.describe(blocks) if blocks is not None else 'reset'))
    return _reload(store, f)['bots'][vm]


def set_loop(store: PlannerStore, act: bool,
             farm: Optional[str] = None) -> dict:
    """The group loop only watches (``act`` False) or acts on the farm."""
    f = _farm_row(store, farm)
    _edit_local(f['folder'], lambda local: local.setdefault(
        'loop', {}).update(act=bool(act)))
    store.event('loop', f['name'], 'acts' if act else 'only watches')
    return {'farm': f['name'], 'act': bool(act)}


def remove_bot(store: PlannerStore, vm: str,
               farm: Optional[str] = None) -> dict:
    """Forget a bot made on the page (one farm.json gives roles to stays:
    take its roles out of farm.json for that). Its VM is left alone."""
    f = _farm_row(store, farm)
    b = load(f['folder'])['bots'].get(vm)
    if not b:
        raise FarmEditRefused(f'no bot lives in {vm}')
    if b['source'] == 'farm':
        raise FarmEditRefused(f"{vm}'s bot has roles in farm.json "
                              f"({', '.join(b['roles'])}): take them out "
                              'there (or set its phase to retired)')
    if running(store, vm):
        raise FarmEditRefused(f"{vm}'s bot is running: stop it first")

    def change(local):
        (local.get('bots') or {}).pop(vm, None)
        (local.get('accounts') or {}).pop(vm, None)
        (local.get('emails') or {}).pop(vm, None)
    _edit_local(f['folder'], change)
    store.event('bot', vm, 'removed')
    return _reload(store, f)


CARRIED = ('phase', 'hand_until', 'notes', 'vm_type', 'host', 'schedule')
"""What a bot takes to another group (its role and set are the old group's:
they stay behind)."""


def move_bot(store: PlannerStore, vm: str, to: str,
             farm: Optional[str] = None, claims=None) -> dict:
    """Move a page bot (one no farm.json role names) to another group of the
    farm (user, 2026-12-04: a VM made and played by hand in "No group" joins
    a group once one is picked): its entry, account and email go with it;
    its role and set (the old group's) don't. Not while its script runs."""
    h = store.home(vm)
    src = _farm_row(store, farm or (h or {}).get('farm'))
    dst = _farm_row(store, to)
    if src['name'] == dst['name']:
        raise FarmEditRefused(f'{vm} is in {dst["name"]} already')
    b = load(src['folder'])['bots'].get(vm)
    if not b:
        raise FarmEditRefused(f'no bot lives in {vm} (group {src["name"]})')
    if b['source'] == 'farm':
        raise FarmEditRefused(f"{vm}'s bot has roles in {src['name']}'s "
                              f"farm.json ({', '.join(b['roles'])}): it stays "
                              'there')
    if running(store, vm):
        raise FarmEditRefused(f"{vm}'s bot is running: stop it first")
    cur = load(dst['folder'])
    if vm in cur['bots']:
        raise FarmEditRefused(f"{vm} is a bot's home in {dst['name']} "
                              'already')
    if b.get('account'):
        _check_bot_fields({'account': b['account']}, cur, vm)
    entry = {k: v for k, v in (_read(Path(src['folder']) / 'farm.local.json')
                               .get('bots') or {}).get(vm, {}).items()
             if k in CARRIED}
    entry.setdefault('phase', b['phase'])
    email = (_read(Path(src['folder']) / 'farm.local.json').get('emails')
             or {}).get(vm)

    def add(local):
        local.setdefault('bots', {})[vm] = entry
        if b.get('account'):
            local.setdefault('accounts', {})[vm] = b['account']
        if email:
            local.setdefault('emails', {})[vm] = email

    def drop(local):
        (local.get('bots') or {}).pop(vm, None)
        (local.get('accounts') or {}).pop(vm, None)
        (local.get('emails') or {}).pop(vm, None)
    _edit_local(dst['folder'], add)
    try:
        _edit_local(src['folder'], drop)
    except Exception:
        _edit_local(dst['folder'], drop)
        raise
    old = _reload(store, src)
    new = _reload(store, dst)
    if claims is not None:
        for f in (old, new):
            if f['name'] in claims.farms:
                was = claims.acting(f['name'])
                claims.register(f['name'], f['definition'], list(f['bots']))
                claims.farms[f['name']]['acting'] = was
        claims.save()
    store.event('bot', vm, f"moved from {src['name']} to {dst['name']}")
    return new['bots'][vm]


DECOMMISSION_REASONS = ('banned', 'retired')


def decommissioned(store: PlannerStore, vm: str, reason: str,
                   farm: Optional[str] = None) -> dict:
    """Its VM is gone for good (decommissioned): the bot and its account are
    written down in farm.local.json ``decommissioned`` (vm, account, email,
    reason, date) and the bot is gone from the planner. Roles farm.json
    gives it stay there with no VM (:func:`gone_vms`); its farm.local.json
    entry is kept at phase ``reason`` for them."""
    import datetime
    f = _farm_row(store, farm)
    b = load(f['folder'])['bots'].get(vm)
    if not b:
        raise FarmEditRefused(f'no bot lives in {vm}')

    def change(local):
        emails = local.get('emails') or {}
        local.setdefault('decommissioned', []).append({
            'vm': vm, 'account': b.get('account'),
            'email': emails.get(vm) or next(
                (emails[r] for r in b['roles'] if emails.get(r)), None),
            'reason': reason, 'roles': list(b['roles']),
            'date': datetime.date.today().isoformat()})
        if b['source'] == 'local':
            (local.get('bots') or {}).pop(vm, None)
            (local.get('accounts') or {}).pop(vm, None)
            emails.pop(vm, None)
        else:
            local.setdefault('bots', {}).setdefault(vm, {})['phase'] = reason
    _edit_local(f['folder'], change)
    store.event('bot', vm, f"decommissioned ({reason}"
                + (f", account {b['account']}" if b.get('account') else '')
                + ')' + ('' if b['source'] == 'local'
                         else ": its roles have no VM now"))
    return _reload(store, f)


def _check_rules(rules: dict):
    for k, v in rules.items():
        if k == 'module':
            if v is not None and not re.match(r'^[A-Za-z_][\w.]*$', str(v)):
                raise FarmEditRefused(f'bad module: {v!r}')
        elif k not in RULES:
            raise FarmEditRefused(f"a group's rules are "
                                  f"{', '.join(RULES)}, module")
        elif v not in RULES[k]:
            raise FarmEditRefused(f"{k} is one of {', '.join(RULES[k])}")


def set_group(store: PlannerStore, name: str, farm: Optional[str] = None,
              create: bool = False, **rules) -> dict:
    """A new group (``create``), or a group's rules changed."""
    if not name or not NAME.match(name):
        raise FarmEditRefused(f'bad group name: {name!r}')
    _check_rules(rules)
    f = _farm_row(store, farm)
    cur = load(f['folder'])
    if create and name in cur['groups']:
        raise FarmEditRefused(f'group {name} exists')
    if not create and name not in cur['groups']:
        raise FarmEditRefused(f'no group {name}')
    if create and name in {g['name'] for g in store.groups()}:
        raise FarmEditRefused(f'a group {name} exists in another farm')

    def change(local):
        entry = local.setdefault('groups', {}).setdefault(name, {})
        entry.update(rules)
    _edit_local(f['folder'], change)
    store.event('group', name, ('new: ' if create else '')
                + ', '.join(f'{k} {v}' for k, v in rules.items()))
    return _reload(store, f)['groups'][name]


def remove_group(store: PlannerStore, name: str,
                 farm: Optional[str] = None) -> dict:
    """Remove a group made on the page; its bots are in none after. A
    farm.json group stays (its rules' changes are undone)."""
    f = _farm_row(store, farm)
    cur = load(f['folder'])
    g = cur['groups'].get(name)
    if not g:
        raise FarmEditRefused(f'no group {name}')

    def change(local):
        (local.get('groups') or {}).pop(name, None)
        if g['source'] == 'local':
            for entry in (local.get('bots') or {}).values():
                if entry.get('group') == name:
                    entry['group'] = ''
    _edit_local(f['folder'], change)
    store.event('group', name, 'removed' if g['source'] == 'local'
                else "the page's changes undone")
    return _reload(store, f)
