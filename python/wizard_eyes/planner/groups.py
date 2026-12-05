"""New groups, made on the planner's main page from the plugin catalog
(restructure step 3; user, 2026-12-03: "provision a new group and then
configure it with the bot or bots that we want to be running in that group,
picking from a list of supported plugins").

A group made here is a folder of the farm's own (not in a repo)::

    %LOCALAPPDATA%\\wizard-eyes\\groups\\<name>\\farm.json        (made here)
                                               farm.local.json  (accounts,
                                                                  bots, loop)

so everything that already works on a group folder (the planner's import,
bot-control, setup, deploys) works on it. Its farm.json names the repo its
plugins come from (``"repo"``) and keeps each bot's plugin and settings
(``"plugins"``); its roles are generated from them. Each member is a bot:
a VM (one with no bot yet, or a new one to build) and a game account (one no
other group has: an account belongs to one group at a time; empty: made
later). Role names are ``<group>-<slot>`` (bots report by role name, unique
in the farm). The group's loop starts switched off (watching only).
"""
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..botfarm.farm import farm_config, machine_file
from . import farms as farms_mod
from . import nogroup
from . import plugins as plugins_mod
from .farms import FarmEditRefused

NAME = re.compile(r'^[A-Za-z][A-Za-z0-9 _-]{0,31}$')
VM = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$')
ACCOUNT = farms_mod.ACCOUNT
TELEPORT = re.compile(r'^[a-z0-9_]{1,64}$')
GUEST_HOST = '10.0.2.2'
"""The host as a VM sees it (VirtualBox NAT)."""


def groups_dir() -> Path:
    """The farm config's ``groups_dir`` (e.g. the experiments repo's
    ``groups``: their farm.json then under version control, the
    farm.local.json git-ignored), else %LOCALAPPDATA%\\wizard-eyes\\groups."""
    configured = farm_config().get('groups_dir')
    if configured:
        return Path(configured)
    return Path(os.environ.get('LOCALAPPDATA') or Path.home()) / \
        'wizard-eyes' / 'groups'


def slug(name: str) -> str:
    return re.sub(r'[^a-z0-9]+', '-', name.lower()).strip('-')


def _ungrouped(store) -> Dict[str, dict]:
    """The bots in No group (.nogroup), by VM: free to join a new group."""
    holding = {f['name'] for f in store.farms() if nogroup.is_holding(f)}
    return {h['vm']: h for h in store.homes() if h['farm'] in holding
            and h['source'] == 'local'}


def _taken(store) -> Dict[str, Dict[str, str]]:
    """What the farm's groups already have: VMs (home to a bot) and accounts
    -> the group (No group's bots aren't taken: :func:`_ungrouped`)."""
    vms, accounts = {}, {}
    free = _ungrouped(store)
    for h in store.homes():
        if h['vm'] in free and h['farm'] == free[h['vm']]['farm']:
            continue
        vms[h['vm']] = h['farm']
        if h.get('account'):
            accounts[h['account'].lower()] = h['farm']
    for r in store.roles():
        if r.get('account'):
            accounts.setdefault(r['account'].lower(), r['farm'])
        if r.get('vm'):
            vms.setdefault(r['vm'], r['farm'])
    return {'vms': vms, 'accounts': accounts}


def plan(store, body: dict, catalog: Dict[str, dict], port: int) -> dict:
    """Check a new group (``body``: name, rules, members) and work out its
    farm.json / farm.local.json; :class:`FarmEditRefused` says what's
    wrong."""
    name = str(body.get('name') or '').strip()
    if not NAME.match(name):
        raise FarmEditRefused('group name: a letter, then letters, digits, '
                              'spaces, - or _ (32 at most)')
    if any(f['name'].lower() == name.lower() for f in store.farms()):
        raise FarmEditRefused(f'there is a group {name} already')
    folder = groups_dir() / slug(name)
    if folder.exists():
        raise FarmEditRefused(f'{folder} exists already')
    rules = {}
    for k, choices in farms_mod.RULES.items():
        v = (body.get('rules') or {}).get(k) or farms_mod.GROUP_DEFAULTS[k]
        if v not in choices:
            raise FarmEditRefused(f'{k}: one of {", ".join(choices)}')
        rules[k] = v
    members = body.get('members') or []
    if not isinstance(members, list) or not members:
        raise FarmEditRefused('a group needs at least one bot')
    taken = _taken(store)
    free = _ungrouped(store)
    vms_now = {v['name']: v for v in store.vms() if v['state'] != 'missing'}
    slots: Dict[str, dict] = {}
    used_vms, used_accounts = set(), set()
    for i, m in enumerate(members):
        if not isinstance(m, dict):
            raise FarmEditRefused(f'bot {i + 1}: not an object')
        p = catalog.get(m.get('plugin'))
        if not p:
            raise FarmEditRefused(f"bot {i + 1}: no plugin {m.get('plugin')!r}")
        slot = p['name']
        n = 2
        while slot in slots:
            slot, n = f"{p['name']}-{n}", n + 1
        who = f"bot {i + 1} ({p['title']})"
        vm = str(m.get('vm') or '').strip()
        if not VM.match(vm):
            raise FarmEditRefused(f'{who}: its VM, e.g. wizard-eyes-vm10')
        if vm in used_vms:
            raise FarmEditRefused(f'{who}: {vm} is another bot\'s VM: one bot '
                                  'per VM')
        if vm in taken['vms']:
            raise FarmEditRefused(f"{who}: {vm} is home to a bot of group "
                                  f"{taken['vms'][vm]}")
        existing = vms_now.get(vm)
        if existing and existing.get('template'):
            raise FarmEditRefused(f'{who}: {vm} is a template (clone source)')
        carry = free.get(vm)
        # (a bot from No group: its VM type is what it was built as)
        vm_type = (carry or {}).get('vm_type') or m.get('vm_type') or \
            farms_mod.DEFAULT_VM_TYPE
        if vm_type not in p['needs']['vm_types']:
            raise FarmEditRefused(f"{who}: runs on {' / '.join(p['needs']['vm_types'])} "
                                  f'VMs, not {vm_type}')
        if vm_type not in farms_mod.BUILT_VM_TYPES:
            raise FarmEditRefused(f"{who}: {vm_type} VMs can't be built yet")
        used_vms.add(vm)
        account = str(m.get('account') or '').strip() or \
            (carry or {}).get('account') or None
        if account:
            if not ACCOUNT.match(account):
                raise FarmEditRefused(f'{who}: account {account!r}: the '
                                      'display name, 12 characters at most')
            elsewhere = next((o for o, h in free.items() if o != vm and
                              (h.get('account') or '').lower()
                              == account.lower()), None)
            if elsewhere:
                raise FarmEditRefused(f'{who}: account {account} lives in '
                                      f'{elsewhere} (No group): one VM per '
                                      'bot')
            if account.lower() in taken['accounts']:
                raise FarmEditRefused(
                    f"{who}: account {account} is in group "
                    f"{taken['accounts'][account.lower()]} (an account is in "
                    'one group at a time)')
            if account.lower() in used_accounts:
                raise FarmEditRefused(f'{who}: account {account} twice')
            used_accounts.add(account.lower())
        teleports = m.get('teleports') or []
        if isinstance(teleports, str):
            teleports = [t for t in re.split(r'[\s,]+', teleports) if t]
        if not isinstance(teleports, list) or not all(
                isinstance(t, str) and TELEPORT.match(t) for t in teleports):
            raise FarmEditRefused(f'{who}: teleports: names like '
                                  'minigame_soul_wars')
        if teleports and not account:
            raise FarmEditRefused(f"{who}: teleports belong to an account: "
                                  'give its name too')
        settings = m.get('settings') or {}
        if not isinstance(settings, dict):
            raise FarmEditRefused(f'{who}: settings: not an object')
        known = {s['name']: s for s in p['settings']}
        values = {}
        for k, v in settings.items():
            if k not in known:
                raise FarmEditRefused(f'{who}: no setting {k}')
            try:
                values[k] = plugins_mod.check_value(known[k], v)
            except plugins_mod.BadPlugin as e:
                raise FarmEditRefused(f'{who}: {e}')
        slots[slot] = {'plugin': p, 'vm': vm, 'vm_type': vm_type,
                       'account': account, 'teleports': teleports,
                       'settings': values, 'built': bool(existing),
                       'carry': carry}
    # partners: a slot's partner = the first other bot running that plugin
    gslug = slug(name)
    role = {s: f'{gslug}-{s}' for s in slots}
    for s, m in slots.items():
        m['partners'] = {}
        for ps, want in m['plugin']['partners'].items():
            other = next((o for o, om in slots.items() if o != s
                          and om['plugin']['name'] == want['plugin']), None)
            if other:
                m['partners'][ps] = other
            elif not want.get('optional'):
                raise FarmEditRefused(
                    f"{m['plugin']['title']} needs a "
                    f"{catalog.get(want['plugin'], {}).get('title', want['plugin'])} "
                    'in the group')
    for r in role.values():
        if store.role(r):
            raise FarmEditRefused(f'there is a role {r} already')
    repos = {m['plugin']['repo'] for m in slots.values()}
    if len(repos) > 1:
        raise FarmEditRefused('its plugins come from different repos: one '
                              'repo per group for now')
    template = next((v['name'] for v in store.vms() if v.get('template')
                     and v['state'] != 'missing'
                     and 'ltpl' not in v['name']), None)
    planner = f'http://{GUEST_HOST}:{port}'
    roles, accounts_def, checklist, plugins_def = {}, {}, {}, {}
    for s, m in slots.items():
        p = m['plugin']
        args = plugins_mod.command_args(p, m['settings'], {
            # (bot-control fills these in from the account; no teleports
            # given: the option is left out, the bot walks)
            'account': '{account}',
            'teleports': ['{teleports}'] if m['teleports'] else [],
            'planner': planner,
            'partners': {ps: '{account:%s}' % role[o]
                         for ps, o in m['partners'].items()}})
        roles[role[s]] = {
            'vm': m['vm'], 'script': p['script'], 'args': args,
            'requires': {'members': True} if p['needs']['members'] else {},
            'plugin': p['name']}
        if p.get('vpn'):
            roles[role[s]]['vpn'] = {'provider': p['vpn']}
        if p.get('diagnostic'):
            roles[role[s]]['diagnostic'] = True
        if p['chores']:
            roles[role[s]]['chores'] = p['chores']
        if p['checklist']:
            checklist[role[s]] = p['checklist']
        if m['account'] and m['teleports']:
            accounts_def[m['account']] = {'teleports': m['teleports']}
        plugins_def[role[s]] = {'plugin': p['name'], 'settings': m['settings'],
                                'partners': {ps: role[o] for ps, o
                                             in m['partners'].items()}}
    definition = {
        'name': name,
        'description': str(body.get('description') or
                           f"made on the planner page: "
                           f"{', '.join(m['plugin']['title'] for m in slots.values())}"),
        'made_by': 'planner page',
        'state_dir': f'data/groups/{gslug}',
        'coordination': f'http://127.0.0.1:{port}',
        'page': f'http://127.0.0.1:{port}',
        'planner': {'args': []},
        'deploy_paths': ['bots'],
        'vm_defaults': {'memory_mb': 4096, 'cpus': 6, 'disk_gb': 64,
                        'width': 1920, 'height': 1200},
        'accounts': accounts_def,
        'plugins': plugins_def,
        'roles': roles,
        'groups': {name: {'roles': list(roles), **rules}},
        'alerts': {'telegram': 'wizard_eyes.botfarm.alerts'},
        'checklist': checklist,
    }
    if template:
        definition['template'] = template
    # (a groups folder in a repo: that repo is the group's; elsewhere farm.json
    # names its plugins' repo, a path on this PC)
    home_repo = plugins_mod.repo_root(groups_dir())
    plugin_repo = next(iter(repos))
    if home_repo is None:
        definition['repo'] = plugin_repo
    elif Path(home_repo).resolve() != Path(plugin_repo).resolve():
        raise FarmEditRefused(f'its plugins are in {plugin_repo}, the groups '
                              f'folder is in {home_repo}: one repo for now')
    local = {
        'accounts': {role[s]: m['account'] for s, m in slots.items()
                     if m['account']},
        'bots': {m['vm']: {'phase': 'bot' if (m['built'] and m['account'])
                           else 'new', 'vm_type': m['vm_type'],
                           'group': name}
                 for m in slots.values()},
        'loop': {'act': False},
    }
    # bots from No group bring what they had: phase (a bot played by hand
    # stays 'hand' until it's set to 'bot'), notes, play hours, its email
    moved = {}
    for s, m in slots.items():
        c = m['carry']
        if not c:
            continue
        src = next(f for f in store.farms() if f['name'] == c['farm'])
        had = farms_mod._read(Path(src['folder']) / 'farm.local.json')
        entry = (had.get('bots') or {}).get(m['vm']) or {}
        local['bots'][m['vm']].update(
            {k: v for k, v in entry.items()
             if k in farms_mod.CARRIED and k != 'vm_type'
             and not (k == 'phase' and v == farms_mod.NEW_PHASE)})
        email = (had.get('emails') or {}).get(m['vm'])
        if email:
            local.setdefault('emails', {})[role[s]] = email
        moved[m['vm']] = src['folder']
    return {'name': name, 'folder': str(folder), 'definition': definition,
            'local': local, 'moved': moved,
            'to_build': [m['vm'] for m in slots.values() if not m['built']]}


def _add_to_farm(folder: str):
    path = machine_file()
    try:
        d = json.loads(path.read_text('utf-8-sig'))
        if not isinstance(d, dict):
            d = {}
    except (OSError, ValueError):
        d = {}
    groups = [g for g in d.get('groups') or [] if g]
    if folder not in groups:
        groups.append(folder)
    d['groups'] = groups
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(d, indent=4), 'utf-8')
    os.replace(tmp, path)


def _remove_from_farm(folder: str):
    path = machine_file()
    try:
        d = json.loads(path.read_text('utf-8-sig'))
    except (OSError, ValueError):
        return
    if not isinstance(d, dict):
        return
    keep = [g for g in d.get('groups') or []
            if g and Path(g).resolve() != Path(folder).resolve()]
    d['groups'] = keep
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(d, indent=4), 'utf-8')
    os.replace(tmp, path)


def create(store, body: dict, catalog: Dict[str, dict], port: int,
           claims=None) -> dict:
    """Make the group: its folder, the farm's list of groups, the planner's
    store. Returns the plan (``to_build``: VMs still to make)."""
    p = plan(store, body, catalog, port)
    folder = Path(p['folder'])
    # No group's bots it takes: out of there first (a VM is one farm's), put
    # back if the group can't be made
    rows = {f['folder']: f for f in store.farms()}
    taken_from = {}
    for src in sorted(set(p['moved'].values())):
        vms = [vm for vm, f in p['moved'].items() if f == src]
        had = farms_mod._read(Path(src) / 'farm.local.json')
        taken_from[src] = {k: {vm: (had.get(k) or {})[vm] for vm in vms
                               if vm in (had.get(k) or {})}
                           for k in ('bots', 'accounts', 'emails')}

        def drop(local, vms=vms):
            for k in ('bots', 'accounts', 'emails'):
                for vm in vms:
                    (local.get(k) or {}).pop(vm, None)
        farms_mod._edit_local(src, drop)
        farms_mod._reload(store, rows[src])

    def put_back():
        for src, kept in taken_from.items():
            def back(local, kept=kept):
                for k, entries in kept.items():
                    if entries:
                        local.setdefault(k, {}).update(entries)
            farms_mod._edit_local(src, back)
            farms_mod._reload(store, rows[src])
    folder.mkdir(parents=True)
    try:
        (folder / 'farm.json').write_text(
            json.dumps(p['definition'], indent=2), 'utf-8')
        (folder / 'farm.local.json').write_text(
            json.dumps(p['local'], indent=2), 'utf-8')
        farm = farms_mod.import_farm(store, folder)
    except Exception:
        shutil.rmtree(folder, ignore_errors=True)
        put_back()
        raise
    _add_to_farm(str(folder))
    for src in taken_from:
        old = next(f for f in store.farms() if f['folder'] == src)
        if claims is not None and old['name'] in claims.farms:
            was = claims.acting(old['name'])
            claims.register(old['name'], old['definition'],
                            [h['vm'] for h in store.homes()
                             if h['farm'] == old['name']])
            claims.farms[old['name']]['acting'] = was
    if claims is not None:
        claims.register(farm['name'], farm['definition'], list(farm['bots']))
        claims.save()
    store.event('farm', p['name'], 'group made on the page: ' + ', '.join(
        f"{r['plugin']} in {r['vm']}" for r in p['definition']['roles']
        .values()))
    return p


def remove(store, name: str, running) -> dict:
    """Take a group made on the page out of the farm (none of its bots may
    be running). Its folder is kept, renamed ``<folder>.removed-<n>``."""
    f = next((x for x in store.farms() if x['name'] == name), None)
    if not f:
        raise FarmEditRefused(f'no group {name}')
    if nogroup.is_holding(f):
        raise FarmEditRefused(f'{name} is where bots in no group live: it '
                              'stays')
    if (f.get('definition') or {}).get('made_by') != 'planner page':
        raise FarmEditRefused(f'{name} was not made on the page (its folder '
                              'is in a repo): not removed here')
    busy = [h['vm'] for h in store.homes()
            if h['farm'] == name and running(store, h['vm'])]
    if busy:
        raise FarmEditRefused(f"its bots in {', '.join(busy)} are running: "
                              'stop them first')
    store.remove_farm(name)
    _remove_from_farm(f['folder'])
    folder = Path(f['folder'])
    if folder.exists():
        n = 1
        while folder.with_name(f'{folder.name}.removed-{n}').exists():
            n += 1
        folder.rename(folder.with_name(f'{folder.name}.removed-{n}'))
    store.event('farm', name, 'group removed on the page')
    return {'ok': True}


def _set_machine(change):
    path = machine_file()
    try:
        d = json.loads(path.read_text('utf-8-sig'))
        if not isinstance(d, dict):
            d = {}
    except (OSError, ValueError):
        d = {}
    change(d)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(d, indent=4), 'utf-8')
    os.replace(tmp, path)


def adopt(store, name: str, catalog: Dict[str, dict], claims=None) -> dict:
    """Move a group whose folder is in a repo (Herbitrage's
    ``botfarm/herbitrage``) over to the planner (restructure step 4): its
    folder copied to the farm's own groups folder, as it is (same name,
    roles, args, state folder, accounts, play hours, loop), marked as the
    planner's, each role tied to its plugin (by script; its settings read
    back from its args, for the page). The farm then runs it from there;
    nothing about its bots changes, none is restarted. The repo's folder is
    left as it was (no longer read)."""
    f = next((x for x in store.farms() if x['name'] == name), None)
    if not f:
        raise FarmEditRefused(f'no group {name}')
    if nogroup.is_holding(f):
        raise FarmEditRefused(f'{name} is the planner\'s already')
    src = Path(f['folder'])
    d = farms_mod._read(src / 'farm.json')
    if not d:
        raise FarmEditRefused(f'no farm.json in {src}')
    if d.get('made_by') == 'planner page':
        raise FarmEditRefused(f'{name} is the planner\'s already')
    repo = plugins_mod.repo_root(src)
    if not repo:
        raise FarmEditRefused(f'{src} is not in a repo')
    dst = groups_dir() / slug(name)
    if dst.exists():
        raise FarmEditRefused(f'{dst} exists already')
    by_script = {p['script'].replace('/', '\\').lower(): p
                 for p in catalog.values()}
    plugins_def, untied = {}, []
    for role, r in (d.get('roles') or {}).items():
        p = by_script.get(str(r.get('script') or '').replace('/', '\\')
                          .lower())
        if not p:
            untied.append(role)
            continue
        r['plugin'] = p['name']
        plugins_def[role] = {
            'plugin': p['name'],
            'settings': plugins_mod.settings_from_args(p, r.get('args') or []),
            'partners': {}}
    d['made_by'] = 'planner page'
    d.pop('repo', None)
    d.pop('moved_from', None)
    home_repo = plugins_mod.repo_root(groups_dir())
    if home_repo is None:
        d['repo'] = str(repo)
        d['moved_from'] = str(src)
    d['plugins'] = plugins_def
    dst.mkdir(parents=True)
    try:
        for item in src.iterdir():
            if item.is_file() and item.name != 'farm.json':
                shutil.copy2(item, dst / item.name)
        (dst / 'farm.json').write_text(json.dumps(d, indent=2), 'utf-8')
        farm = farms_mod.import_farm(store, dst, state_dir=f['state_dir'])
    except Exception:
        shutil.rmtree(dst, ignore_errors=True)
        try:
            farms_mod.import_farm(store, src, state_dir=f['state_dir'])
        except Exception:
            pass
        raise

    def change(m):
        groups = [g for g in m.get('groups') or [] if g]
        same = [i for i, g in enumerate(groups)
                if Path(g).resolve() == src.resolve()]
        if same:
            groups[same[0]] = str(dst)
        elif str(dst) not in groups:
            groups.append(str(dst))
        m['groups'] = groups
        if m.get('default') and Path(m['default']).resolve() == src.resolve():
            m['default'] = str(dst)
    _set_machine(change)
    if claims is not None:
        claims.register(farm['name'], farm['definition'], list(farm['bots']))
        claims.save()
    store.event('farm', name, f'moved over to the planner: {dst} (was {src})'
                + (f"; roles with no plugin: {', '.join(untied)}"
                   if untied else ''))
    return {'group': name, 'folder': str(dst), 'was': str(src),
            'plugins': {r: v['plugin'] for r, v in plugins_def.items()},
            'untied': untied}


def free_vms(store) -> List[dict]:
    """VMs a new group's bot can live in: built, not a template, home to no
    bot; and No group's bots (built or not: ``no_group``, with their
    account)."""
    taken = _taken(store)['vms']
    free = _ungrouped(store)
    out = [{'name': v['name'], 'state': v['state']} for v in store.vms()
           if v['state'] != 'missing' and not v.get('template')
           and v['name'] not in taken and v['name'] not in free]
    for vm, h in sorted(free.items()):
        v = store.vm(vm) or {}
        out.append({'name': vm, 'state': v.get('state') if v.get('state')
                    not in (None, 'missing') else 'not built',
                    'no_group': True, 'account': h.get('account'),
                    'vm_type': h.get('vm_type')})
    return out
