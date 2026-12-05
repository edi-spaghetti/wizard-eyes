"""VMs in no group yet (user, 2026-12-04: "if I wanted to create a VM to hand
play for a while before I settle on a bot group, I have no way of doing
this").

Everything that builds and runs a VM works on a group folder (setup.ps1,
bot-control, hand-play.ps1 all take ``-Farm <folder>``), so a bot with no
group lives in a group folder of the farm's own that runs nothing: its
farm.json (made here, by the planner, at every start) has no roles and
``"holding": true``::

    %LOCALAPPDATA%\\wizard-eyes\\no-group\\farm.json         (the planner's)
                                          farm.local.json   (bots, accounts,
                                                             emails)

The page shows it as "No group". Its bots are built (VM, VPN, the account
made by hand) and played by hand like any page bot; the group loop leaves
it alone. Later a bot joins a real group: "Move to group" on the page
(:func:`.farms.move_bot`), or picked as a VM in "New group"
(:func:`.groups.plan`), its account, phase and notes going with it.
"""
import json
import os
from pathlib import Path
from typing import Iterable, Optional, Union

NAME = 'No group'
SLUG = 'no-group'


def folder() -> Path:
    return Path(os.environ.get('LOCALAPPDATA') or Path.home()) / \
        'wizard-eyes' / SLUG


def is_holding(farm: Optional[dict]) -> bool:
    """``farm``: a store farm row (or its definition)."""
    if not farm:
        return False
    d = farm.get('definition') if 'definition' in farm else farm
    return bool((d or {}).get('holding'))


def _repo(groups: Iterable[Union[str, Path]]) -> Optional[str]:
    """The repo its bots' code comes from (setup deploys it to their VMs):
    the farm's groups folder's, else the first group's."""
    from .groups import groups_dir
    from .plugins import repo_root
    for f in [groups_dir(), *[Path(g) for g in groups]]:
        r = repo_root(Path(f))
        if r:
            return str(r)
        try:
            d = json.loads((Path(f) / 'farm.json').read_text('utf-8-sig'))
            if d.get('repo'):
                return str(d['repo'])
        except (OSError, ValueError):
            pass
    return None


def definition(port: int, repo: Optional[str],
               template: Optional[str]) -> dict:
    d = {
        'name': NAME,
        'description': 'VMs in no group yet: built and played by hand until '
                       'they join one (Move to group, or New group)',
        'made_by': 'planner',
        'holding': True,
        'state_dir': f'data/groups/{SLUG}',
        'coordination': f'http://127.0.0.1:{port}',
        'page': f'http://127.0.0.1:{port}',
        'planner': {'args': []},
        'deploy_paths': ['bots'],
        'vm_defaults': {'memory_mb': 4096, 'cpus': 6, 'disk_gb': 64,
                        'width': 1920, 'height': 1200},
        'roles': {},
        'groups': {},
        # (the farm's Telegram, as every group has: setup asks for the same
        # credentials here as in any group, user 2026-12-04)
        'alerts': {'telegram': 'wizard_eyes.botfarm.alerts'},
    }
    if repo:
        d['repo'] = repo
    if template:
        d['template'] = template
    return d


def windows_template(store) -> Optional[str]:
    """The farm's Windows clone source (as a New group's)."""
    if store is None:
        return None
    return next((v['name'] for v in store.vms() if v.get('template')
                 and v['state'] != 'missing' and 'ltpl' not in v['name']),
                None)


def ensure(port: int, groups: Iterable[Union[str, Path]] = (),
           store=None, where: Optional[Path] = None) -> Path:
    """Write its farm.json (again, if what it should say changed: it is the
    planner's, never edited by hand); returns the folder."""
    where = Path(where or folder())
    path = where / 'farm.json'
    try:
        old = json.loads(path.read_text('utf-8-sig'))
    except (OSError, ValueError):
        old = None
    template = windows_template(store) or (old or {}).get('template')
    d = definition(port, _repo(groups) or (old or {}).get('repo'), template)
    if d != old:
        where.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(d, indent=2), 'utf-8')
        os.replace(tmp, path)
    return where.resolve()
