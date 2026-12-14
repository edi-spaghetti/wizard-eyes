"""Which code a VM runs (user, 2026-11-28): a known commit of each repo, not
"the latest of a branch".

A farm says what it wants in farm.json, per repo, as a commit, a tag (a
semantic version, ``v0.2.0``) or a branch::

    "code": {"engine": "v0.2.0", "farm": "3bf18f5"}

Nothing pinned: whatever this PC's checkout has (HEAD), as before. The
planner resolves a ref to its commit with git (the repos are on this PC),
deploys put that commit in, the VM records it (``code.local.json`` in each
repo), the bots' heartbeat reports what they run, and the planner shows
all three: wanted, on the VM, running.

Repos are named by their role in a farm: ``engine`` (this engine) and
``farm`` (the repo the farm's folder is in). Smaller per-script repos would
be more names here.
"""
import re
import subprocess
from pathlib import Path
from typing import Dict, Optional

from ..file_path_utils import get_root

REF = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._/^~-]{0,99}$')
REPOS = ('engine', 'farm')


class CodeError(ValueError):
    pass


def check_ref(ref: Optional[str]) -> Optional[str]:
    if ref is None or ref == '':
        return None
    if not REF.match(str(ref)) or '..' in str(ref):
        raise CodeError(f'bad code ref: {ref!r}')
    return str(ref)


def _git(repo: Path, *args: str) -> str:
    r = subprocess.run(['git', '-C', str(repo), *args], capture_output=True,
                       text=True, timeout=20,
                       creationflags=getattr(subprocess, 'CREATE_NO_WINDOW',
                                             0))
    if r.returncode:
        raise CodeError(r.stderr.strip() or f'git {args[0]} failed')
    return r.stdout.strip()


def repo_of(folder: Path) -> Path:
    return Path(_git(Path(folder), 'rev-parse', '--show-toplevel'))


def resolve(repo: Path, ref: Optional[str]) -> dict:
    """``{repo, ref, commit, short, version}`` for a ref (default HEAD), as
    the botfarm scripts' Resolve-CodeRef gives it."""
    ref = check_ref(ref) or 'HEAD'
    try:
        commit = _git(repo, 'rev-parse', '--verify', '-q', f'{ref}^{{commit}}')
    except CodeError:
        raise CodeError(f'no commit {ref!r} in {Path(repo).name}')
    from .versions import label as version_label
    return {'repo': Path(repo).name, 'ref': ref, 'commit': commit,
            'short': commit[:7], 'version': version_label(repo, commit)}


def repos(farm_folder: str, engine: Optional[Path] = None,
          repo: Optional[str] = None) -> Dict[str, Path]:
    """``repo``: farm.json "repo" (a group made on the planner page lives
    outside the repos and names its plugins' repo)."""
    return {'engine': Path(engine or get_root()),
            'farm': Path(repo) if repo else repo_of(Path(farm_folder))}


def wanted(farm: dict, refs: Optional[dict] = None,
           engine: Optional[Path] = None) -> Dict[str, dict]:
    """What a farm's VMs should get: ``refs`` (asked for now), else the
    farm's ``code`` pin, else HEAD; resolved."""
    refs = dict(refs or {})
    pin = (farm.get('definition') or {}).get('code') or {}
    where = repos(farm['folder'], engine,
                  (farm.get('definition') or {}).get('repo'))
    return {name: resolve(where[name], refs.get(name) or pin.get(name))
            for name in REPOS}


def pinned(farm: dict) -> bool:
    pin = (farm.get('definition') or {}).get('code') or {}
    return any(pin.get(n) for n in REPOS)


def same(a: Optional[dict], b: Optional[dict]) -> bool:
    """Same commits for every repo in ``b``."""
    if not isinstance(a, dict) or not isinstance(b, dict) or not a or not b:
        return False
    # (old VMs' code.json held PowerShell's "@{repo=...}" strings: unknown)
    commit = lambda c: c.get('commit') if isinstance(c, dict) else None
    return all(commit(a.get(n)) is not None
               and commit(a.get(n)) == commit(b.get(n)) for n in b)


def pretty(version: Optional[str], short: Optional[str] = None) -> str:
    """A version as the page shows it (user, 2026-12-14: versions, not
    hashes): ``v1.2.0``; ``git describe``'s ``v1.2.0-3-gabc1234`` (what a VM
    records) as ``v1.2.0+3 (abc1234)``; a bare hash as it is."""
    v = str(version or '')
    m = re.match(r'^(v\d+\.\d+\.\d+)-(\d+)-g([0-9a-f]{4,})$', v)
    if m:
        return m[1] if m[2] == '0' else f'{m[1]}+{m[2]} ({m[3][:7]})'
    return v or (short or '?')


def label(code: Optional[dict]) -> str:
    """``engine v1.2.0 · farm v1.0.0+1 (d76a865)`` (short hashes where
    nothing is tagged)."""
    if not isinstance(code, dict) or not code:
        return ''
    out = []
    for n, c in code.items():
        if not isinstance(c, dict):     # (old "@{...short=abc1234; ...}")
            m = re.search(r'short=(\w+)', str(c))
            c = {'short': m[1] if m else '?'}
        out.append(f"{n} {pretty(c.get('version'), c.get('short'))}")
    return ' · '.join(out)
