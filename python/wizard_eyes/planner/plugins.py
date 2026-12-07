"""The plugin catalog: the bot scripts a group can be made of (user,
2026-12-03: "picking from a list of supported plugins").

A plugin is a bot script plus a manifest beside it, ``<script>.plugin.json``
(e.g. ``bots/herblore/potion-mixer.plugin.json``), found under ``bots/`` of
the farm's repos::

    {"plugin": 1,                        # manifest format
     "name": "potion-mixer",             # unique in the farm
     "title": "Potion mixer",
     "description": "Makes unfinished potions at a bank...",
     "script": "potion-mixer.py",        # beside the manifest
     "needs": {"members": true,          # the account must be a member
               "vm_types": ["windows", "linux"],
               "teleports": true},       # the account's teleports (bank items)
     "vpn": "proton",
     "partners": {"cleaner": {"plugin": "herb-cleaner", "optional": true,
                              "arg": "--partner"}},
     "settings": {"herbs": {"label": "Herbs", "type": "choices",
                            "multiple": true, "choices": [...],
                            "default": [...], "arg": "--herbs"},
                  "log_overlay": {"label": "...", "type": "flag",
                                  "default": true, "arg": "--log-overlay"}},
     "args": ["--username", "{account}", "--teleports", "{teleports}",
              "--coordinator", "{planner}"],   # always given
     "chores": {"bank_move": {"every": [4, 8], "label": "..."}},
     "checklist": ["what a person does once in the VM", ...],
     "controls": [{"command": "sync_levels", "label": "Sync levels",
                   "when": ["working"]}]}     # VM window strip buttons

Setting types: ``flag`` (``arg`` when on, ``off_arg`` when off), ``choices``
(one of ``choices``, or several with ``multiple``), ``text``, ``number``
(``min`` / ``max``). A group (step 3 of the restructure) keeps each of its
bots' setting values; :func:`command_args` turns them into the script's
command line. Placeholders: ``{account}``, ``{teleports}`` (the account's,
from the group), ``{planner}`` (the planner as the VM sees it),
``{partner:<slot>}`` (that partner's account).
"""
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

FORMAT = 1
SUFFIX = '.plugin.json'
NAME = re.compile(r'^[a-z0-9][a-z0-9-]{0,47}$')
TYPES = ('flag', 'choices', 'text', 'number')
VM_TYPES = ('windows', 'linux')
SKIP_DIRS = {'.git', 'venv', '__pycache__', 'node_modules', '.venv'}
COMMAND = re.compile(r'^[a-z][a-z0-9_]{0,31}$')
PLACEHOLDER = re.compile(r'\{(account|teleports|planner|partner:[a-z0-9_-]+)\}')


class BadPlugin(ValueError):
    pass


def repo_root(folder: Path) -> Optional[Path]:
    """The git repo a group folder is in (its plugins are under its
    ``bots/``)."""
    for p in [folder, *folder.parents]:
        if (p / '.git').exists():
            return p
    return None


def _manifests(root: Path) -> Iterable[Path]:
    bots = root / 'bots'
    if not bots.is_dir():
        return
    stack = [bots]
    while stack:
        d = stack.pop()
        try:
            entries = sorted(d.iterdir())
        except OSError:
            continue
        for e in entries:
            if e.is_dir():
                if e.name not in SKIP_DIRS and not e.name.startswith('.'):
                    stack.append(e)
            elif e.name.endswith(SUFFIX):
                yield e


def _setting(name: str, s: Any) -> dict:
    if not isinstance(s, dict):
        raise BadPlugin(f'setting {name}: not an object')
    t = s.get('type')
    if t not in TYPES:
        raise BadPlugin(f'setting {name}: type {t!r} (one of {", ".join(TYPES)})')
    out = {'name': name, 'type': t, 'label': str(s.get('label') or name),
           'help': str(s.get('help') or ''), 'arg': s.get('arg'),
           'default': s.get('default')}
    if out['arg'] is not None and not str(out['arg']).startswith('-'):
        raise BadPlugin(f'setting {name}: arg {out["arg"]!r} is not an option')
    if t == 'flag':
        out['off_arg'] = s.get('off_arg')
        out['default'] = bool(out['default'])
    elif t == 'choices':
        choices = s.get('choices')
        if not isinstance(choices, list) or not choices or \
                not all(isinstance(c, str) for c in choices):
            raise BadPlugin(f'setting {name}: choices must be a list of names')
        out['choices'] = choices
        out['multiple'] = bool(s.get('multiple'))
    elif t == 'number':
        out['min'], out['max'] = s.get('min'), s.get('max')
    out['default'] = check_value(out, out['default'], default=True)
    return out


def check_value(setting: dict, value: Any, default: bool = False) -> Any:
    """``value`` for ``setting``, tidied; :class:`BadPlugin` if it won't
    do."""
    name, t = setting['name'], setting['type']
    if value is None:
        if default:
            return [] if t == 'choices' and setting.get('multiple') else None
        value = setting['default']
        if value is None:
            return None
    if t == 'flag':
        if not isinstance(value, bool):
            raise BadPlugin(f'{name}: on or off')
        return value
    if t == 'choices':
        vals = value if setting['multiple'] else [value]
        if not isinstance(vals, list) or not all(
                isinstance(v, str) for v in vals):
            raise BadPlugin(f'{name}: ' + ('a list of names' if setting[
                'multiple'] else 'one name'))
        bad = [v for v in vals if v not in setting['choices']]
        if bad:
            raise BadPlugin(f'{name}: {", ".join(bad)} not among the choices')
        if setting['multiple']:
            return list(dict.fromkeys(vals))
        return vals[0]
    if t == 'number':
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise BadPlugin(f'{name}: a number')
        lo, hi = setting.get('min'), setting.get('max')
        if (lo is not None and value < lo) or (hi is not None and value > hi):
            raise BadPlugin(f'{name}: {lo}..{hi}')
        return value
    return str(value)


def load(path: Path, root: Optional[Path] = None) -> dict:
    """One manifest, checked; :class:`BadPlugin` says what's wrong."""
    try:
        d = json.loads(path.read_text('utf-8-sig'))
    except (OSError, ValueError) as e:
        raise BadPlugin(f'not readable JSON: {e}')
    if not isinstance(d, dict):
        raise BadPlugin('not a JSON object')
    if d.get('plugin') != FORMAT:
        raise BadPlugin(f'"plugin": {FORMAT} missing (the manifest format)')
    name = d.get('name')
    if not isinstance(name, str) or not NAME.match(name):
        raise BadPlugin(f'name {name!r}: lower case letters, digits and -')
    script = path.parent / str(d.get('script') or '')
    if not d.get('script') or not script.is_file():
        raise BadPlugin(f'script {d.get("script")!r} not found beside it')
    needs = d.get('needs') or {}
    if not isinstance(needs, dict):
        raise BadPlugin('needs: not an object')
    vm_types = needs.get('vm_types') or list(VM_TYPES)
    if not isinstance(vm_types, list) or any(t not in VM_TYPES
                                             for t in vm_types):
        raise BadPlugin(f'needs.vm_types: some of {", ".join(VM_TYPES)}')
    settings = d.get('settings') or {}
    if not isinstance(settings, dict):
        raise BadPlugin('settings: not an object')
    args = d.get('args') or []
    if not isinstance(args, list) or not all(isinstance(a, str)
                                             for a in args):
        raise BadPlugin('args: a list of strings')
    partners = d.get('partners') or {}
    if not isinstance(partners, dict) or not all(
            isinstance(p, dict) and isinstance(p.get('plugin'), str)
            for p in partners.values()):
        raise BadPlugin('partners: {slot: {"plugin": name, ...}}')
    for a in args:
        for m in re.finditer(r'\{([^}]*)\}', a):
            if not PLACEHOLDER.fullmatch(m.group(0)):
                raise BadPlugin(f'args: unknown placeholder {m.group(0)}')
            if m.group(1).startswith('partner:') and \
                    m.group(1)[8:] not in partners:
                raise BadPlugin(f'args: {m.group(0)}: no such partner')
    chores = d.get('chores') or {}
    if not isinstance(chores, dict):
        raise BadPlugin('chores: not an object')
    for c, v in chores.items():
        e = (v or {}).get('every') if isinstance(v, dict) else None
        if not (isinstance(e, list) and len(e) == 2 and all(
                isinstance(x, (int, float)) for x in e) and 0 < e[0] <= e[1]):
            raise BadPlugin(f'chore {c}: "every": [min, max] hours')
    checklist = d.get('checklist') or []
    if not isinstance(checklist, list) or not all(
            isinstance(c, str) for c in checklist):
        raise BadPlugin('checklist: a list of sentences')
    controls = d.get('controls') or []
    if not isinstance(controls, list):
        raise BadPlugin('controls: a list of {"command", "label", "when"?}')
    tidy = []
    for c in controls:
        if not isinstance(c, dict) or not isinstance(c.get('command'), str) \
                or not COMMAND.match(c['command']):
            raise BadPlugin('controls: each a {"command": name (a-z, _), '
                            '"label": text, "when": [states]?}')
        if c['command'] in ('pause', 'resume', 'stop'):
            raise BadPlugin(f"controls: {c['command']} is every bot's already")
        when = c.get('when') or []
        when = [when] if isinstance(when, str) else when
        if not isinstance(when, list) or not all(isinstance(w, str)
                                                 for w in when):
            raise BadPlugin(f"controls: {c['command']}: when = bot states")
        tidy.append({'command': c['command'],
                     'label': str(c.get('label') or c['command']),
                     'when': when})
    script_rel = str(script.relative_to(root)) if root else str(script)
    return {
        'name': name, 'title': str(d.get('title') or name),
        'description': str(d.get('description') or ''),
        'script': script_rel.replace('/', '\\'),
        'manifest': str(path),
        'needs': {'members': bool(needs.get('members')),
                  'vm_types': vm_types,
                  'teleports': bool(needs.get('teleports'))},
        'vpn': d.get('vpn'),
        # only watches and reports (no game input, no login): may run beside
        # a person playing by hand (farms.is_diagnostic)
        'diagnostic': bool(d.get('diagnostic')),
        'partners': partners,
        'settings': [_setting(n, s) for n, s in settings.items()],
        'args': args,
        'chores': chores,
        'checklist': checklist,
        # buttons on the VM window's strip besides every bot's Pause /
        # Resume, each sending the bot a planner command (user, 2026-12-07)
        'controls': tidy,
    }


def discover(roots: Iterable[Path]) -> Tuple[Dict[str, dict], List[dict]]:
    """Every plugin under the repos' ``bots/``: ({name: plugin}, problems).
    A broken manifest is a problem, never the end of the catalog."""
    found: Dict[str, dict] = {}
    problems: List[dict] = []
    seen = set()
    for root in roots:
        root = Path(root).resolve()
        if root in seen:
            continue
        seen.add(root)
        for m in _manifests(root):
            try:
                p = load(m, root)
            except BadPlugin as e:
                problems.append({'manifest': str(m), 'problem': str(e)})
                continue
            p['repo'] = str(root)
            if p['name'] in found:
                problems.append({'manifest': str(m), 'problem':
                                 f"name {p['name']} also in "
                                 f"{found[p['name']]['manifest']}"})
                continue
            found[p['name']] = p
    for p in found.values():
        for slot, want in p['partners'].items():
            if want['plugin'] not in found:
                problems.append({'manifest': p['manifest'], 'problem':
                                 f"partner {slot}: no plugin "
                                 f"{want['plugin']}"})
    return found, problems


def settings_from_args(plugin: dict, args: List[str]) -> Dict[str, Any]:
    """A command line read back into the plugin's setting values (what it
    sets; the rest left out): for a group whose roles were written by hand
    (Herbitrage's farm.json) moved over to the planner."""
    out: Dict[str, Any] = {}
    args = [str(a) for a in args]
    for s in plugin['settings']:
        arg = s.get('arg')
        if s['type'] == 'flag':
            if arg and arg in args:
                out[s['name']] = True
            elif s.get('off_arg') and s['off_arg'] in args:
                out[s['name']] = False
            continue
        if not arg or arg not in args:
            continue
        i = args.index(arg) + 1
        vals = []
        while i < len(args) and not args[i].startswith('-'):
            vals.append(args[i])
            i += 1
        try:
            if s['type'] == 'choices' and s['multiple']:
                out[s['name']] = check_value(s, vals)
            elif vals:
                v: Any = vals[0]
                if s['type'] == 'number':
                    v = float(v) if '.' in v else int(v)
                out[s['name']] = check_value(s, v)
        except (BadPlugin, ValueError):
            pass            # (not one the manifest knows: left as written)
    return out


def command_args(plugin: dict, values: Dict[str, Any],
                 context: Dict[str, Any]) -> List[str]:
    """The script's command line for a bot with these setting ``values``
    (missing: the defaults). ``context``: account, teleports (list),
    planner (url), partners ({slot: account})."""
    out: List[str] = []
    for s in plugin['settings']:
        v = check_value(s, values.get(s['name']))
        if v is None or not s.get('arg'):
            continue
        if s['type'] == 'flag':
            if v:
                out.append(s['arg'])
            elif s.get('off_arg'):
                out.append(s['off_arg'])
        elif s['type'] == 'choices' and s['multiple']:
            if v:
                out += [s['arg'], *v]
        else:
            out += [s['arg'], str(v)]
    partners = context.get('partners') or {}

    def expand(a: str) -> List[str]:
        if a == '{teleports}':
            return [str(t) for t in context.get('teleports') or []]

        def sub(m):
            k = m.group(1)
            if k.startswith('partner:'):
                return str(partners.get(k[8:]) or '')
            return str(context.get(k) or '')
        v = PLACEHOLDER.sub(sub, a)
        return [v] if v else []

    args = plugin['args']
    i = 0
    while i < len(args):
        a = args[i]
        nxt = args[i + 1] if i + 1 < len(args) else None
        if a.startswith('-') and nxt is not None and PLACEHOLDER.search(nxt):
            vals = expand(nxt)
            if vals:                    # (no value: the option is left out)
                out += [a, *vals]
            i += 2
            continue
        out += expand(a)
        i += 1
    for slot, want in plugin['partners'].items():
        if want.get('arg') and partners.get(slot):
            out += [want['arg'], partners[slot]]
    return out
