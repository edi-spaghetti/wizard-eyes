"""Groups versioned by tags (user, 2026-12-14).

Each group is a repo of its own (for now: Herbitrage = the experiments repo)
with semantic version tags, ``v1.0.0``. A tag is one whole version of the
group: its farm.json (which pins the engine version it needs, ``"code":
{"engine": "v1.2.0"}``) and its bots' code. The group's folder is a checkout
of that repo, kept at the version the group runs (a detached HEAD at the
tag), so the planner and the botfarm scripts read the same farm.json, and a
deploy puts that commit in.

A group follows tags when its ``farm.local.json`` says so::

    "version": {"follow": "tags", "locked": null}

At the planner's start (and the page's Check now), :func:`update` fetches
the repo's tags and moves the checkout to the newest version, unless the
page has locked it to one (``"locked": "v1.1.0"``, until it is switched back
to latest). A checkout with changes of its own isn't moved (a problem shown
on the page instead).

The engine is versioned the same way; :func:`label` turns a commit into
what the page shows: ``v1.2.0``, or ``v1.2.0+3 (abc1234)`` for a commit 3
past a tag.
"""
import re
import subprocess
from pathlib import Path
from typing import List, Optional, Tuple, Union

SEMVER = re.compile(r'^v(\d+)\.(\d+)\.(\d+)$')
FETCH_TIMEOUT = 30


class VersionError(ValueError):
    pass


def _git(repo: Union[str, Path], *args: str, timeout: int = 20) -> str:
    r = subprocess.run(['git', '-C', str(repo), *args], capture_output=True,
                       text=True, timeout=timeout,
                       creationflags=getattr(subprocess, 'CREATE_NO_WINDOW',
                                             0))
    if r.returncode:
        raise VersionError(r.stderr.strip() or f'git {args[0]} failed')
    return r.stdout.strip()


def key(tag: str) -> Optional[Tuple[int, int, int]]:
    m = SEMVER.match(tag or '')
    return tuple(int(x) for x in m.groups()) if m else None


def tags(repo: Union[str, Path]) -> List[str]:
    """The repo's version tags, newest first."""
    found = [t for t in _git(repo, 'tag', '--list', 'v*').splitlines()
             if key(t.strip())]
    return sorted((t.strip() for t in found), key=key, reverse=True)


def fetch(repo: Union[str, Path]) -> Optional[str]:
    """New tags from the repo's remote; the error, or None. (No network:
    the tags already here do.)"""
    try:
        _git(repo, 'fetch', '-q', '--tags', 'origin', timeout=FETCH_TIMEOUT)
        return None
    except (VersionError, subprocess.TimeoutExpired, OSError) as e:
        return f'fetching tags failed: {e}'[:300]


def label(repo: Union[str, Path], commit: str) -> str:
    """``v1.2.0`` (a tagged commit), ``v1.2.0+3 (abc1234)``, or the short
    hash when no version tag comes before it."""
    try:
        d = _git(repo, 'describe', '--tags', '--match', 'v*', '--long',
                 commit)
    except VersionError:
        return commit[:7]
    m = re.match(r'^(v\d+\.\d+\.\d+)-(\d+)-g([0-9a-f]+)$', d)
    if not m or not key(m[1]):
        return commit[:7]
    return m[1] if m[2] == '0' else f'{m[1]}+{m[2]} ({commit[:7]})'


def settings(local: dict) -> Optional[dict]:
    """A group's ``version`` settings (its farm.local.json), or None when it
    doesn't follow tags."""
    v = (local or {}).get('version')
    if not isinstance(v, dict) or v.get('follow') != 'tags':
        return None
    locked = v.get('locked')
    return {'follow': 'tags', 'locked': locked if key(locked or '') else None}


def state(folder: Union[str, Path], local: dict) -> Optional[dict]:
    """What the page shows of a group's version (no fetch): ``{follow,
    locked, current, latest, versions, commit}``; None when not following
    tags."""
    s = settings(local)
    if not s:
        return None
    try:
        repo = _git(folder, 'rev-parse', '--show-toplevel')
        head = _git(repo, 'rev-parse', 'HEAD')
        found = tags(repo)
        current = label(repo, head)
    except (VersionError, OSError) as e:
        return {**s, 'error': str(e)[:300], 'versions': []}
    return {**s, 'current': current, 'commit': head,
            'latest': found[0] if found else None, 'versions': found[:30]}


def update(folder: Union[str, Path], local: dict,
           do_fetch: bool = True) -> Optional[dict]:
    """Move a tag-following group's checkout to the version it should run:
    its locked one, else the newest tag (fetched first). Returns ``{moved,
    from, to, error}``, or None when the group doesn't follow tags."""
    s = settings(local)
    if not s:
        return None
    out = {'moved': False, 'from': None, 'to': None, 'error': None}
    try:
        repo = _git(folder, 'rev-parse', '--show-toplevel')
        err = fetch(repo) if do_fetch else None
        found = tags(repo)
        target = s['locked'] or (found[0] if found else None)
        if not target:
            out['error'] = err or 'no version tags (vX.Y.Z) in its repo'
            return out
        if target not in found:
            out['error'] = f'no version {target} in its repo'
            return out
        head = _git(repo, 'rev-parse', 'HEAD')
        want = _git(repo, 'rev-parse', f'{target}^{{commit}}')
        out['from'], out['to'] = label(repo, head), target
        if head != want:
            if _git(repo, 'status', '--porcelain', '--untracked-files=no'):
                out['error'] = (f'its checkout has changes of its own: not '
                                f'moved to {target}')
                return out
            _git(repo, 'checkout', '-q', '--detach', want)
            out['moved'] = True
        out['error'] = err
    except (VersionError, subprocess.TimeoutExpired, OSError) as e:
        out['error'] = str(e)[:300]
    return out
