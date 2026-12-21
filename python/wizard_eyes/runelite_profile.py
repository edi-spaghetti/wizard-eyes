"""Check the active RuneLite profile has the settings the engine relies on.

RuneLite keeps profiles in ``~/.runelite/profiles2``: ``profiles.json`` lists
them (the active one has ``"active": true``) and each profile's settings live
in ``<name>-<id>.properties``.

The settings the engine cares about are listed in
``config/runelite_required.json``. Only those keys are compared, so the rest of
your profile (bank tags, menu swaps, other plugins) can be whatever you like.
"""
import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .file_path_utils import get_root

logger = logging.getLogger('wizard_eyes.runelite_profile')

REQUIRED = 'required'
RECOMMENDED = 'recommended'


BOLT_RUNELITE_DIR = os.path.join(
    '~', '.var', 'app', 'com.adamcake.Bolt', 'data', 'bolt-launcher',
    '.runelite')
"""Where RuneLite started from the Bolt launcher (Linux, a flatpak) keeps
its files: Bolt gives it its own home."""


def default_runelite_dir() -> str:
    """RuneLite's folder: $WIZARD_RUNELITE_DIR, else Bolt's (Linux, when
    Bolt is installed: also before its first game start, so a profile can
    be put in place first), else ~/.runelite."""
    if os.environ.get('WIZARD_RUNELITE_DIR'):
        return os.environ['WIZARD_RUNELITE_DIR']
    if not sys.platform.startswith('win'):
        bolt = os.path.expanduser(BOLT_RUNELITE_DIR)
        if os.path.isdir(bolt) or any(os.path.isdir(os.path.join(
                d, 'app', 'com.adamcake.Bolt')) for d in (
                '/var/lib/flatpak',
                os.path.expanduser('~/.local/share/flatpak'))):
            return bolt
    return os.path.join(os.path.expanduser('~'), '.runelite')


def default_rules_path() -> str:
    return os.path.join(get_root(), 'config', 'runelite_required.json')


# --------------------------------------------------------------------------
# .properties parsing
# --------------------------------------------------------------------------

def _unescape(s: str) -> str:
    out = []
    i = 0
    while i < len(s):
        c = s[i]
        if c != '\\' or i == len(s) - 1:
            out.append(c)
            i += 1
            continue
        n = s[i + 1]
        if n == 'u' and i + 5 < len(s):
            try:
                out.append(chr(int(s[i + 2:i + 6], 16)))
                i += 6
                continue
            except ValueError:
                pass
        out.append({'n': '\n', 't': '\t', 'r': '\r', 'f': '\f'}.get(n, n))
        i += 2
    return ''.join(out)


def _split_key(line: str):
    """Split a logical properties line at the first unescaped = or :."""
    i = 0
    while i < len(line):
        c = line[i]
        if c == '\\':
            i += 2
            continue
        if c in '=:':
            return line[:i], line[i + 1:]
        i += 1
    return line, ''


def parse_properties(text: str) -> Dict[str, str]:
    """Parse a Java .properties file (enough of the format for RuneLite)."""
    result = {}
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].lstrip()
        i += 1
        if not line or line[0] in '#!':
            continue
        # join continuation lines (odd number of trailing backslashes)
        while (len(line) - len(line.rstrip('\\'))) % 2 == 1 and i < len(lines):
            line = line[:-1] + lines[i].lstrip()
            i += 1
        key, value = _split_key(line)
        result[_unescape(key.strip())] = _unescape(value.strip())
    return result


def load_properties(path: str) -> Dict[str, str]:
    with open(path, 'r', encoding='latin-1') as f:
        return parse_properties(f.read())


# --------------------------------------------------------------------------
# finding the active profile
# --------------------------------------------------------------------------

@dataclass
class Profile:
    name: str
    id: int
    path: str


def active_profile(runelite_dir: Optional[str] = None) -> Optional[Profile]:
    """Return the profile RuneLite has marked active, or None."""
    runelite_dir = runelite_dir or default_runelite_dir()
    profiles_dir = os.path.join(runelite_dir, 'profiles2')
    index = os.path.join(profiles_dir, 'profiles.json')
    if not os.path.isfile(index):
        return None
    with open(index, 'r', encoding='utf-8') as f:
        data = json.load(f)
    for p in data.get('profiles', []):
        if p.get('active'):
            path = os.path.join(profiles_dir, f"{p['name']}-{p['id']}.properties")
            return Profile(name=p['name'], id=p['id'], path=path)
    return None


# --------------------------------------------------------------------------
# importing a profile (part of setting a machine up)
# --------------------------------------------------------------------------

class RuneLiteRunning(RuntimeError):
    """RuneLite rewrites its profile files when it closes: not while it runs."""


def runelite_running() -> bool:
    """Is a RuneLite client (RuneLite.exe) running on this machine?"""
    if not sys.platform.startswith('win'):
        from . import desktop
        return any(desktop.process_exe(int(p)) == 'runelite.exe'
                   for p in os.listdir('/proc') if p.isdigit())
    try:
        out = subprocess.run(['tasklist', '/FO', 'CSV', '/NH'],
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                             timeout=30).stdout.decode('utf-8', 'replace')
    except (OSError, subprocess.SubprocessError):
        return False
    return any(line.lower().startswith('"runelite.exe"')
               for line in out.splitlines())


def import_profile(properties_path: str, name: str = 'naughty',
                   runelite_dir: Optional[str] = None, activate: bool = True,
                   force: bool = False) -> Profile:
    """Make ``properties_path`` the RuneLite profile ``name`` (replacing one
    of that name) and, by default, the active one. Same files as the
    client's own "Import" button: ``profiles2/<name>-<id>.properties`` and its
    entry in ``profiles.json``.

    :param force: go ahead although RuneLite is running (it would overwrite
        the files when it closes).
    """
    if not os.path.isfile(properties_path):
        raise FileNotFoundError(properties_path)
    if not force and runelite_running():
        raise RuneLiteRunning('RuneLite is running: close it first')
    runelite_dir = runelite_dir or default_runelite_dir()
    profiles_dir = os.path.join(runelite_dir, 'profiles2')
    os.makedirs(profiles_dir, exist_ok=True)
    index = os.path.join(profiles_dir, 'profiles.json')
    data = {'profiles': []}
    if os.path.isfile(index):
        with open(index, 'r', encoding='utf-8') as f:
            data = json.load(f)
    profiles = data.setdefault('profiles', [])
    entry = next((p for p in profiles if p.get('name') == name), None)
    if entry is None:
        entry = {'id': int(time.time() * 1000), 'name': name, 'sync': False,
                 'active': False, 'rev': -1}
        profiles.append(entry)
    path = os.path.join(profiles_dir, f"{name}-{entry['id']}.properties")
    if os.path.isfile(path) and _sha256(path) != _sha256(properties_path):
        # keep what was there (e.g. settings changed by hand in this VM)
        stamp = time.strftime('%Y%m%d-%H%M%S')
        shutil.copyfile(path, f'{path}.bak-{stamp}')
    shutil.copyfile(properties_path, path)
    if activate:
        for p in profiles:
            p['active'] = p is entry
    tmp = index + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(data, f, separators=(',', ':'))
    os.replace(tmp, index)
    _write_reference_marker(profiles_dir, name, _sha256(properties_path))
    logger.info(f'RuneLite profile "{name}" imported'
                f'{" and activated" if activate else ""}')
    return Profile(name=name, id=entry['id'], path=path)


def activate_profile(name: str, runelite_dir: Optional[str] = None,
                     force: bool = False) -> Optional[str]:
    """Make the existing profile ``name`` the active one (what RuneLite
    starts with next), e.g. a bot's profile before a bot plays an account a
    person plays by hand with their own profile, and the person's back
    after. Returns the name that was active before (None: none was).

    :raises KeyError: no profile of that name.
    :raises RuneLiteRunning: RuneLite is running (it keeps its own idea of
        the active profile and writes it back); ``force`` to go ahead.
    """
    if not force and runelite_running():
        raise RuneLiteRunning('RuneLite is running: close it first')
    runelite_dir = runelite_dir or default_runelite_dir()
    index = os.path.join(runelite_dir, 'profiles2', 'profiles.json')
    with open(index, 'r', encoding='utf-8') as f:
        data = json.load(f)
    profiles = data.get('profiles', [])
    entry = next((p for p in profiles if p.get('name') == name), None)
    if entry is None:
        raise KeyError(f'no RuneLite profile named {name!r}')
    before = next((p.get('name') for p in profiles if p.get('active')), None)
    if before == name:
        return before
    for p in profiles:
        p['active'] = p is entry
    tmp = index + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(data, f, separators=(',', ':'))
    os.replace(tmp, index)
    logger.info(f'RuneLite profile "{name}" activated (was "{before}")')
    return before


BOT_PROFILE = 'naughty'
"""The profile a bot plays with (the reference: data/runelite/naughty.properties)."""
HAND_PROFILE = 'good'
"""The profile a person plays with by hand (user, 2026-12-04: theirs, made in
vm9, every VM gets it; data/runelite/good.properties). Bot starts switch to
:data:`BOT_PROFILE`, hand play to this one (when RuneLite is closed)."""


STRETCHED_KEY = 'runelite.stretchedmodeplugin'
"""The setting that scales the whole interface (RuneLite's Stretched Mode):
on in the "good" profile, off in "naughty"."""


def is_stretched(profile: Optional[Profile] = None, name: Optional[str] = None,
                 runelite_dir: Optional[str] = None) -> bool:
    """Whether a profile draws the interface stretched (the engine's 1:1
    templates don't fit it). From the profile's own settings when its file
    is there, else from its name (:data:`HAND_PROFILE` is stretched)."""
    if profile is None and name is None:
        profile = active_profile(runelite_dir)
    if profile is not None and os.path.isfile(profile.path):
        return load_properties(profile.path).get(STRETCHED_KEY, 'false').lower() == 'true'
    return (name or (profile.name if profile else '')) == HAND_PROFILE


SCALE_KEY = 'stretchedmode.scalingFactor'
"""Stretched Mode's "Resizable scaling" (percent): the interface is drawn
1 + it/100 times its size (50 by default; "good" has 100: twice, vm12)."""


def stretch_scale(profile: Optional[Profile] = None, name: Optional[str] = None,
                  runelite_dir: Optional[str] = None) -> float:
    """How many times its size a profile draws the interface: 1.0 when not
    stretched. From the profile's file when it's there, else by name (the
    hand profile's 2.0)."""
    if not is_stretched(profile, name, runelite_dir):
        return 1.0
    if profile is None and name is None:
        profile = active_profile(runelite_dir)
    if profile is not None and os.path.isfile(profile.path):
        try:
            factor = float(load_properties(profile.path).get(SCALE_KEY, '50'))
        except ValueError:
            factor = 50.0
        return 1.0 + factor / 100.0
    return 2.0


def place_profile(properties_path: str, name: str,
                  runelite_dir: Optional[str] = None) -> str:
    """Put a second profile in place without making it the active one:
    ``'imported'`` (new, or a changed reference), ``'current'`` (already
    imported from this same file) or ``'kept'`` (a profile of that name made
    by hand in this VM, never imported by us: left alone).

    :raises RuneLiteRunning: RuneLite is running (it rewrites profiles.json
        when it closes, and would drop the new entry).
    """
    runelite_dir = runelite_dir or default_runelite_dir()
    profiles_dir = os.path.join(runelite_dir, 'profiles2')
    marker = _read_reference_marker(profiles_dir)
    if marker.get(name) == _sha256(properties_path):
        return 'current'
    index = os.path.join(profiles_dir, 'profiles.json')
    if name not in marker and os.path.isfile(index):
        with open(index, 'r', encoding='utf-8') as f:
            if any(p.get('name') == name
                   for p in json.load(f).get('profiles', [])):
                return 'kept'
    import_profile(properties_path, name, runelite_dir, activate=False)
    return 'imported'


def _logical_lines(text: str):
    """(key, raw text) for each logical line of a properties file, the raw
    text with its continuation lines and line ends; key None for blank lines
    and comments."""
    lines = text.splitlines(keepends=True)
    i = 0
    while i < len(lines):
        raw = lines[i]
        line = raw.rstrip('\r\n').lstrip()
        i += 1
        if not line or line[0] in '#!':
            yield None, raw
            continue
        while ((len(line) - len(line.rstrip('\\'))) % 2 == 1
               and i < len(lines)):
            raw += lines[i]
            line = line[:-1] + lines[i].rstrip('\r\n').lstrip()
            i += 1
        yield _unescape(_split_key(line)[0].strip()), raw


def compose_text(base: str, overlays: List[str]) -> str:
    """``base`` with each overlay laid on top, key by key: an overlay's line
    replaces the base's line of that key where it stands, keys new to the
    base are added at the end (in overlay order); a later overlay wins over
    an earlier one. Comments in overlays are left out."""
    lines = []  # [key, raw]
    where = {}
    for key, raw in _logical_lines(base):
        if key is not None:
            if key in where:  # a key twice: the last one counts, as in Java
                lines[where[key]][1] = ''
            where[key] = len(lines)
        lines.append([key, raw])
    for overlay in overlays:
        for key, raw in _logical_lines(overlay):
            if key is None:
                continue
            if not raw.endswith(('\n', '\r')):
                raw += '\n'
            if key in where:
                lines[where[key]][1] = raw
            else:
                where[key] = len(lines)
                lines.append([key, raw])
    return ''.join(raw for _, raw in lines)


def compose_profile(base_path: str, overlay_paths: List[str],
                    out_path: str) -> str:
    """Write ``base_path`` with the overlay files laid on top (compose_text)
    to ``out_path`` and return it; with no overlays, ``base_path`` itself
    (nothing written, so its hash, the reference marker's, is unchanged)."""
    if not overlay_paths:
        return base_path

    def read(path):
        with open(path, 'r', encoding='latin-1', newline='') as f:
            return f.read()
    base = read(base_path)
    if base and not base.endswith(('\n', '\r')):
        base += '\n'
    text = compose_text(base, [read(p) for p in overlay_paths])
    with open(out_path, 'w', encoding='latin-1', newline='') as f:
        f.write(text)
    return out_path


PERSONAL_KEYS = ('webhook',)
"""Keys holding a person's own endpoints (Discord webhooks: a bot account's
loot posted to the person's Discord would tie the accounts together)."""


def strip_personal(text: str):
    """A profile with nothing of one person or account in it, to share
    between VMs: no ``rsprofile.*`` (an account's own), no ``*webhook*``.
    Returns (text, the keys taken out)."""
    out, removed = [], []
    for line in text.splitlines(keepends=True):
        s = line.lstrip()
        if s and s[0] not in '#!':
            key = _unescape(_split_key(s.rstrip('\r\n'))[0].strip())
            if key.startswith('rsprofile.') or any(
                    k in key.lower() for k in PERSONAL_KEYS):
                removed.append(key)
                continue
        out.append(line)
    return ''.join(out), removed


REFERENCE_MARKER = 'wizard-eyes-reference.json'
"""Written next to profiles.json at each import: which reference file (by
hash) each profile name was last imported from, so a changed reference is
imported again and an unchanged one is not."""


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _read_reference_marker(profiles_dir: str) -> Dict[str, str]:
    try:
        with open(os.path.join(profiles_dir, REFERENCE_MARKER), 'r',
                  encoding='utf-8') as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_reference_marker(profiles_dir: str, name: str, sha: str):
    data = _read_reference_marker(profiles_dir)
    data[name] = sha
    with open(os.path.join(profiles_dir, REFERENCE_MARKER), 'w',
              encoding='utf-8') as f:
        json.dump(data, f, indent=1)


def reference_is_current(properties_path: str, name: str = 'naughty',
                         runelite_dir: Optional[str] = None) -> bool:
    """Was profile ``name`` last imported from this very file (same content)?
    Also true when the profile file is byte-identical to it (and then
    recorded, so a later RuneLite rewrite doesn't count as a change)."""
    runelite_dir = runelite_dir or default_runelite_dir()
    profiles_dir = os.path.join(runelite_dir, 'profiles2')
    sha = _sha256(properties_path)
    if _read_reference_marker(profiles_dir).get(name) == sha:
        return True
    current = active_profile(runelite_dir)
    if (current and current.name == name and os.path.isfile(current.path)
            and _sha256(current.path) == sha):
        _write_reference_marker(profiles_dir, name, sha)
        return True
    return False


def fix_profile(path: str, rules: List['Rule']) -> List[str]:
    """Set the keys of a profile file that break an "expected" rule to the
    expected value (rules saying "!value" are left alone). Returns the keys
    changed. Not while RuneLite runs."""
    with open(path, 'r', encoding='utf-8') as f:
        text = f.read()
    props = parse_properties(text)
    newline = '\r\n' if '\r\n' in text else '\n'
    lines = text.split(newline)
    changed = []
    for rule in rules:
        if rule.expected.startswith('!'):
            continue
        actual = props.get(rule.key, rule.default)
        if actual is not None and actual.strip() == rule.expected:
            continue
        for i, line in enumerate(lines):
            if not line.startswith('#') and line.split('=', 1)[0] == rule.key:
                lines[i] = f'{rule.key}={rule.expected}'
                break
        else:
            lines.append(f'{rule.key}={rule.expected}')
        changed.append(rule.key)
    if changed:
        with open(path, 'w', encoding='utf-8', newline='') as f:
            f.write(newline.join(lines))
    return changed


def set_values(path: str, values: Dict[str, str]) -> List[str]:
    """Set keys of a profile file (added if missing). Returns the keys
    changed. Not while RuneLite runs (it writes its settings as it closes)."""
    with open(path, 'r', encoding='utf-8', newline='') as f:
        text = f.read()
    newline = '\r\n' if '\r\n' in text else '\n'
    lines = text.split(newline)
    changed = []
    for key, value in values.items():
        for i, line in enumerate(lines):
            if not line.startswith('#') and line.split('=', 1)[0] == key:
                if line != f'{key}={value}':
                    lines[i] = f'{key}={value}'
                    changed.append(key)
                break
        else:
            if lines and lines[-1] == '':
                lines.insert(len(lines) - 1, f'{key}={value}')
            else:
                lines.append(f'{key}={value}')
            changed.append(key)
    if changed:
        with open(path, 'w', encoding='utf-8', newline='') as f:
            f.write(newline.join(lines))
    return changed


# --------------------------------------------------------------------------
# checking settings
# --------------------------------------------------------------------------

@dataclass
class Rule:
    key: str
    expected: str
    level: str = REQUIRED
    default: Optional[str] = None
    """Value RuneLite uses when the key isn't in the profile, if known."""
    reason: str = ''


@dataclass
class Mismatch:
    rule: Rule
    actual: Optional[str]

    def __str__(self):
        actual = 'not set' if self.actual is None else repr(self.actual)
        if self.rule.expected.startswith('!'):
            text = (f'{self.rule.key}: must not be '
                    f'{self.rule.expected[1:]!r}, got {actual}')
        else:
            text = (f'{self.rule.key}: expected {self.rule.expected!r}, '
                    f'got {actual}')
        if self.rule.reason:
            text += f' ({self.rule.reason})'
        return text


@dataclass
class CheckResult:
    profile: Optional[Profile]
    mismatches: List[Mismatch] = field(default_factory=list)
    checked: int = 0
    error: str = ''

    @property
    def required_failures(self) -> List[Mismatch]:
        return [m for m in self.mismatches if m.rule.level == REQUIRED]

    @property
    def recommended_failures(self) -> List[Mismatch]:
        return [m for m in self.mismatches if m.rule.level != REQUIRED]

    @property
    def ok(self) -> bool:
        return not self.error and not self.required_failures


def load_rules(path: Optional[str] = None) -> List[Rule]:
    path = path or default_rules_path()
    with open(path, 'r', encoding='utf-8') as f:
        raw = json.load(f)
    rules = []
    for level in (REQUIRED, RECOMMENDED):
        for entry in raw.get(level, []):
            rules.append(Rule(
                key=entry['key'],
                expected=str(entry['expected']),
                level=level,
                default=(None if entry.get('default') is None
                         else str(entry['default'])),
                reason=entry.get('reason', ''),
            ))
    return rules


def check_properties(props: Dict[str, str], rules: List[Rule]) -> List[Mismatch]:
    mismatches = []
    for rule in rules:
        actual = props.get(rule.key, rule.default)
        if rule.expected.startswith('!'):
            # "!value" means anything except value (unset is fine)
            bad = actual is not None and actual.strip() == rule.expected[1:]
        else:
            bad = actual is None or actual.strip() != rule.expected
        if bad:
            mismatches.append(Mismatch(rule, props.get(rule.key)))
    return mismatches


def check_active_profile(runelite_dir: Optional[str] = None,
                         rules_path: Optional[str] = None) -> CheckResult:
    """Compare the active RuneLite profile against the engine's rules."""
    try:
        rules = load_rules(rules_path)
    except (OSError, ValueError) as e:
        return CheckResult(None, error=f'Could not load profile rules: {e}')

    try:
        profile = active_profile(runelite_dir)
    except (OSError, ValueError) as e:
        return CheckResult(None, error=f'Could not read RuneLite profiles: {e}')
    if profile is None:
        return CheckResult(None, error='No active RuneLite profile found')

    try:
        props = load_properties(profile.path)
    except OSError as e:
        return CheckResult(profile, error=f'Could not read profile: {e}')

    return CheckResult(profile, check_properties(props, rules), len(rules))


def log_profile_check(log: Optional[logging.Logger] = None) -> CheckResult:
    """Run the check and log the outcome. Never raises."""
    log = log or logger
    try:
        result = check_active_profile()
    except Exception as e:  # never stop a bot over this
        log.warning(f'RuneLite profile check failed: {e}')
        return CheckResult(None, error=str(e))

    if result.error:
        log.warning(f'RuneLite profile check skipped: {result.error}')
        return result

    name = result.profile.name
    for m in result.required_failures:
        log.warning(f'RuneLite profile "{name}" setting mismatch: {m}')
    for m in result.recommended_failures:
        log.info(f'RuneLite profile "{name}" recommended setting: {m}')
    if result.ok:
        log.info(f'RuneLite profile "{name}" OK '
                 f'({result.checked} settings checked)')
    return result
