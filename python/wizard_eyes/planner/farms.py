"""Importing a farm's ``farm.json`` (+ its git-ignored ``farm.local.json``)
into the planner. farm.json stays how a farm is described in git; the
planner reads it at every start.

What it takes from a role: script, args, its preferred VM, its account
(``farm.local.json`` ``accounts.<role>``), its group, and its rest windows
(``--sleep HH:MM-HH:MM`` in its args). Groups come from an optional
top-level ``groups``::

    "groups": {"herbs": {"roles": ["cleaner", "mixer"],
                         "module": "herbitrage.coordinator",
                         "start": "together", "if_one_stops": "pause_partners",
                         "rests": "staggered"}}

or a role's own ``"group"``.
"""
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Union

from ..file_path_utils import get_root
from .store import PlannerStore

GROUP_DEFAULTS = {'start': 'any', 'if_one_stops': 'carry_on', 'rests': 'own',
                  'module': None}
SLEEP = re.compile(r'^(\d{1,2}):(\d{2})-(\d{1,2}):(\d{2})$')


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


def load(folder: Union[str, Path], engine: Optional[Path] = None) -> dict:
    """A farm as the planner keeps it: name, folder, state_dir, definition,
    roles, groups."""
    folder = Path(folder).resolve()
    d = _read(folder / 'farm.json')
    if not d:
        raise FileNotFoundError(f'no farm.json in {folder}')
    local = _read(folder / 'farm.local.json')
    accounts = local.get('accounts') or {}
    engine = Path(engine or get_root())
    groups: Dict[str, dict] = {}
    for g, gd in (d.get('groups') or {}).items():
        groups[g] = {**GROUP_DEFAULTS, **gd,
                     'roles': list(gd.get('roles') or [])}
    roles: Dict[str, dict] = {}
    for name, r in (d.get('roles') or {}).items():
        group = r.get('group') or next(
            (g for g, gd in groups.items() if name in gd['roles']), None)
        if group and group not in groups:
            groups[group] = dict(GROUP_DEFAULTS, roles=[])
        if group and name not in groups[group]['roles']:
            groups[group]['roles'].append(name)
        args = [str(a) for a in r.get('args') or []]
        roles[name] = {'vm': r.get('vm'), 'script': r.get('script'),
                       'args': args, 'account': accounts.get(name),
                       'group': group, 'rests': rests(args),
                       'definition': r}
    return {'name': d.get('name') or folder.name, 'folder': str(folder),
            'state_dir': str(engine / d.get('state_dir', 'data/botfarm')),
            'definition': d, 'roles': roles, 'groups': groups}


def import_farm(store: PlannerStore, folder: Union[str, Path],
                engine: Optional[Path] = None) -> dict:
    """Load a farm into the store; its roles' preferred VMs become their
    placements until a heartbeat says otherwise."""
    farm = load(folder, engine)
    store.save_farm(farm['name'], farm['folder'], farm['state_dir'],
                    farm['definition'], farm['roles'], farm['groups'])
    for name, r in farm['roles'].items():
        if r['vm']:
            store.save_vm(r['vm'])
            store.place(name, r['vm'], observed=False)
    store.event('farm', farm['name'],
                f"imported: {len(farm['roles'])} roles, "
                f"{len(farm['groups'])} groups")
    return farm


def wanted(state_dir: Union[str, Path], role: str) -> Optional[str]:
    """What bot-control last asked of a role (``run`` / ``stop``; None:
    never)."""
    try:
        return (Path(state_dir) / f'wanted-{role}.local').read_text(
            'utf-8-sig').strip() or None
    except OSError:
        return None
