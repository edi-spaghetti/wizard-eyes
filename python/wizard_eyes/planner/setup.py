"""The planner's setup page (``/setup``): walks a person through setting a
farm up, from the credentials to the bots working.

The planner serves it for its first farm (``python -m wizard_eyes.planner
serve --farm <folder> [--setup-roles check] [--open]``; ``botfarm\\planner.ps1``
starts the planner and opens the page). It is a front for the PowerShell
side, which stays the one place the work is done:

- what is done and what isn't: ``setup.ps1 -Look -Json`` and
  ``secrets.ps1 -Json`` (each step's own check, nothing kept here)
- credentials typed into the page go straight into Windows Credential Manager
  (:mod:`wizard_eyes.wincred`), checked first; they are never shown again,
  logged or written anywhere else. Each kind has an "Open" button for the
  site where it is made (Proton's WireGuard configs, BotFather, ...)
- a WireGuard config downloaded from Proton is picked up from the Downloads
  folder by itself: one click stores it for its VM and deletes the file
- each step (or all of them) runs as ``setup.ps1 -Only <step> -Yes``, its
  output shown live; checklist items (things only a person can do in a VM)
  are ticked off here

Who may use it (:func:`add_setup_routes`):

- the page KEY (:func:`page_key`, kept in Credential Manager so the link
  stays the same across restarts): ``/setup?k=<key>`` once, which sets an
  HttpOnly, SameSite=Lax cookie and drops the key from the address bar;
  or an ``X-Page-Key`` header
- the Host header must be one of the planner's own names (this PC's
  127.0.0.1 / localhost, plus any given, e.g. its Tailscale name later), so
  another web site can't reach it through the browser (DNS rebinding)
- POSTs must be JSON (a page on another site can't send that without the
  browser asking first, and the planner never says yes)
- SENSITIVE calls (credentials, WireGuard configs: user, 2026-12-01) only
  from this PC itself: Host 127.0.0.1 / localhost and no proxy in between
  (``tailscale serve`` adds X-Forwarded-For / Tailscale-User-* headers)
"""
import fnmatch
import html
import json
import os
import re
import secrets as _secrets
import subprocess
import threading
import time
import webbrowser
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple
from urllib.parse import urlencode

from .. import wincred
from . import identity, verify

ENGINE = Path(__file__).resolve().parents[3]
BOTFARM = ENGINE / 'botfarm'
HOST_DATA = Path(os.environ.get('LOCALAPPDATA', str(Path.home()))) / 'wizard-eyes'
CONF_MAX_AGE = 6 * 3600      # Downloads\*.conf newer than this are offered


# --------------------------------------------------------------------------
# checks on what's typed in (the PowerShell side checks the same)
# --------------------------------------------------------------------------

def wireguard_problems(text: str) -> List[str]:
    """Problems in a WireGuard config (empty: fine); as vpn-config.ps1."""
    bad = []
    if not re.search(r'(?m)^\s*\[Interface\]', text):
        bad.append('no [Interface]')
    if not re.search(r'(?m)^\s*PrivateKey\s*=\s*\S{40,}', text):
        bad.append('no PrivateKey')
    if not re.search(r'(?m)^\s*Address\s*=\s*\d+\.\d+\.\d+\.\d+', text):
        bad.append('no IPv4 Address')
    if len(re.findall(r'(?m)^\s*\[Peer\]', text)) != 1:
        bad.append('not exactly one [Peer]')
    if not re.search(r'(?m)^\s*Endpoint\s*=\s*\d+\.\d+\.\d+\.\d+:\d+\s*$',
                     text):
        bad.append('no Endpoint = IPv4:port')
    return bad


def wireguard_endpoint(text: str) -> str:
    m = re.search(r'(?m)^\s*Endpoint\s*=\s*(\S+)', text)
    return m.group(1) if m else '?'


def check_secret(kind: str, user: str, secret: str) -> Optional[str]:
    """Why a typed-in secret can't be right, or None."""
    if not secret.strip():
        return 'empty'
    if kind == 'telegram' and not re.fullmatch(r'\d+:[\w-]{30,}',
                                               secret.strip()):
        return 'not shaped like a bot token (digits:letters)'
    if kind == 'jagex' and '@' not in user:
        return 'the user must be the account\'s email address'
    if kind in ('gmail', 'mail'):
        if '@' not in user:
            return 'the user must be the email address'
        if (verify.mail_host(user) == 'imap.gmail.com'
                and not re.fullmatch(r'[a-z]{16}', re.sub(r'\s', '', secret))):
            return 'a Google app password is 16 letters (Google refuses the normal password)'
    if kind == 'totp':
        key = re.sub(r'[\s-]', '', secret).upper()
        if not re.fullmatch(r'[A-Z2-7]{16,}=*', key):
            return 'an authenticator setup key is base32 (letters A-Z, digits 2-7), 16 or more characters'
    if kind == 'r2':
        parts = user.split('/')
        if len(parts) != 3 or not all(re.fullmatch(r'[\w.-]+', p) for p in parts):
            return 'account ID, bucket and access key ID are all needed (letters, digits, - . _)'
        if not re.fullmatch(r'[0-9a-fA-F]{32}', parts[0]):
            return ('the account ID is 32 hex characters (Cloudflare dashboard > R2 > '
                    'Account details, or the S3 endpoint https://<account ID>.r2.cloudflarestorage.com), '
                    "not the token's name")
        if not re.fullmatch(r'[0-9a-fA-F]{32}', parts[2]):
            return 'the access key ID is 32 hex characters (shown once when the token is made)'
        if not re.fullmatch(r'[0-9a-fA-F]{32,128}', secret.strip()):
            return 'the secret access key is a long hex string (R2 > Manage API tokens)'
    if kind == 'vpn':
        bad = wireguard_problems(secret)
        if bad:
            return 'not a usable WireGuard config: ' + ', '.join(bad)
    return None


# --------------------------------------------------------------------------
# the PowerShell side
# --------------------------------------------------------------------------

def powershell(script: str, *args: str, timeout: float = 600) -> subprocess.CompletedProcess:
    cmd = ['powershell.exe', '-NoProfile', '-NonInteractive',
           '-ExecutionPolicy', 'Bypass', '-File', str(BOTFARM / script),
           *args]
    return subprocess.run(cmd, stdin=subprocess.DEVNULL,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          timeout=timeout, cwd=str(ENGINE),
                          creationflags=getattr(subprocess,
                                                'CREATE_NO_WINDOW', 0))


# About how long a step takes when it has work to do (seconds), for the progress bars
EXPECTED = [('tools', 300), ('engine', 600), ('accounts', 10), ('secrets', 10),
            ('template', 4200), ('vm:*', 1200), ('vpn:*', 120),
            ('checklist:*', 10), ('hypervisor', 60), ('services', 60),
            ('planner-venv', 300), ('planner', 60), ('alerts', 60),
            ('phone', 60), ('start', 300)]
QUIET_WARN = 180    # no output for this long: the page says it may be stuck

MARK = '@@STEP '


def expected_seconds(step: str) -> int:
    return next((s for p, s in EXPECTED if fnmatch.fnmatchcase(step, p)), 120)


class Stage:
    """One setup.ps1 step as a run goes through it, from its output:
    "== name: title", then "OK ..." (done), or "TODO ..." (doing it), then
    "OK ..." / "TODO ..." again (done / still not done)."""

    def __init__(self, name: str, title: str):
        self.name = name
        self.title = title
        self.state = 'checking'     # -> running -> done / failed; skipped
        self.detail = ''
        self.started = time.time()
        self.ended: Optional[float] = None
        self.last_line = ''
        self.expected = expected_seconds(name)

    def view(self) -> Dict:
        end = self.ended or time.time()
        return {'name': self.name, 'title': self.title, 'state': self.state,
                'detail': self.detail, 'started': self.started,
                'ended': self.ended, 'elapsed': round(end - self.started),
                'expected': self.expected, 'last_line': self.last_line}


class Job:
    """One setup.ps1 run, its output kept line by line, and the steps it has
    been through (:class:`Stage`)."""

    def __init__(self, title: str, args: List[str],
                 planned: Optional[List[Dict]] = None):
        self.id = _secrets.token_hex(4)
        self.title = title
        self.args = args
        self.planned = planned or []     # [{name, title, ok}] before it starts
        self.lines: List[str] = []
        self.stages: List[Stage] = []
        self.last_output = time.time()
        self.exit: Optional[int] = None
        self.started = time.time()
        self.ended: Optional[float] = None
        self.proc: Optional[subprocess.Popen] = None

    def feed(self, line: str):
        """Note a line of output. setup.ps1 -Markers says where it is with
        "@@STEP {step, state, detail}" lines (kept out of the log); any other
        line is the current step's latest output."""
        now = time.time()
        self.last_output = now
        if line.startswith(MARK):
            try:
                m = json.loads(line[len(MARK):])
            except ValueError:
                m = None
            if m:
                self._mark(m.get('step', '?'), m.get('state', ''),
                           m.get('detail', ''), now)
                return
        self.lines.append(line)
        text = line.strip()
        if text and self.stages and self.stages[-1].state in ('checking', 'running'):
            self.stages[-1].last_line = text[:300]

    def _mark(self, name: str, state: str, detail: str, now: float):
        st = self.stages[-1] if self.stages and self.stages[-1].name == name else None
        if st is None:
            self._close('done')
            title = next((p.get('title', '') for p in self.planned
                          if p.get('name') == name), '')
            st = Stage(name, title)
            self.stages.append(st)
        if state == 'running':
            st.started = now            # the step's work starts now
        st.state = state
        st.detail = detail or st.detail
        if state in ('done', 'failed', 'skipped', 'waiting'):
            st.ended = now

    def _close(self, state: str):
        if self.stages and self.stages[-1].state in ('checking', 'running'):
            self.stages[-1].state = state
            self.stages[-1].ended = time.time()

    def start(self):
        cmd = ['powershell.exe', '-NoProfile', '-NonInteractive',
               '-ExecutionPolicy', 'Bypass', '-File',
               str(BOTFARM / 'setup.ps1'), *self.args]
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, cwd=str(ENGINE),
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for raw in self.proc.stdout:
            self.feed(raw.decode('utf-8', 'replace').rstrip())
        self.exit = self.proc.wait()
        # a step still open at the end: done if the run ended well
        self._close('done' if self.exit == 0 else 'failed')
        self.ended = time.time()

    @property
    def running(self) -> bool:
        return self.exit is None

    def stop(self):
        if self.proc and self.running:
            subprocess.run(['taskkill', '/T', '/F', '/PID', str(self.proc.pid)],
                           stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL)

    def view(self, since: int = 0) -> Dict:
        return {'id': self.id, 'title': self.title, 'running': self.running,
                'exit': self.exit, 'started': self.started,
                'ended': self.ended, 'lines': self.lines[since:],
                'count': len(self.lines),
                'stages': [s.view() for s in self.stages],
                'quiet': round(time.time() - self.last_output),
                'quiet_warn': QUIET_WARN,
                'planned': self.planned}


class Wizard:

    def __init__(self, farm: str, roles: List[str],
                 planner_port: Optional[int] = None):
        self.farm = str(Path(farm).resolve())
        self.roles = roles
        self.planner_port = planner_port
        self.public_hosts = set()       # names the planner is reached at besides this PC's
        self.phone: Dict = {}
        self.job: Optional[Job] = None
        self.lock = threading.Lock()
        self._steps: List[Dict] = []
        self._secrets: List[Dict] = []
        self._others: List[Dict] = []
        self.checked = 0.0
        self.checking = False
        self.verified = verify.Cache()
        with open(os.path.join(self.farm, 'farm.json'), encoding='utf-8-sig') as f:
            self.definition = json.load(f)

    # ----------------------------------------------------------- the farm
    def farm_args(self) -> List[str]:
        a = ['-Farm', self.farm]
        if self.roles:
            a += ['-Roles', ','.join(self.roles)]
        return a

    def machine_names(self) -> Dict[str, str]:
        try:
            with open(HOST_DATA / 'machine-names.json', encoding='utf-8-sig') as f:
                return json.load(f)
        except (OSError, ValueError):
            return {}

    # ------------------------------------------------------------ checks
    def refresh(self):
        """Ask the PowerShell side what's done (a few seconds)."""
        with self.lock:
            if self.checking:
                return
            self.checking = True
        try:
            out = powershell('setup.ps1', *self.farm_args(), '-Look',
                             '-Json').stdout.decode('utf-8', 'replace')
            steps = [json.loads(line[5:]) for line in out.splitlines()
                     if line.startswith('STEP {')]
            if not steps:
                steps = [{'name': 'setup', 'title': 'setup.ps1', 'ok': False,
                          'detail': out.strip()[-800:]}]
            found = self._look_secrets()
            self._steps, self._secrets = steps, found
            self._others = self.other_runs()
            self.phone_check()
            self.checked = time.time()
        finally:
            self.checking = False

    def _look_secrets(self) -> List[Dict]:
        out = powershell('secrets.ps1', *self.farm_args(),
                         '-Json').stdout.decode('utf-8', 'replace')
        start = out.find('[')
        found = json.loads(out[start:]) if start >= 0 else []
        names = self.machine_names()
        for s in found:
            if s.get('vm'):
                s['machine'] = names.get(s['vm'], '')
        self._mark_bad(found)
        return found

    def after_save(self):
        """After something was stored: the credentials list now (a few
        seconds: the page shows the result), the steps (slow: setup.ps1
        looks at VMs) in the background."""
        try:
            self._secrets = self._look_secrets()
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
        threading.Thread(target=self.refresh, daemon=True).start()

    def local(self) -> Dict:
        try:
            with open(os.path.join(self.farm, 'farm.local.json'),
                      encoding='utf-8-sig') as f:
                return json.load(f)
        except (OSError, ValueError):
            return {}

    def choices(self) -> List[str]:
        """What the setup can be for: the farm.json roles, and the bots
        added on the planner page with no role (named by their VM, as the
        PowerShell side names them). Not those of a decommissioned VM."""
        from .farms import gone_vms
        local = self.local()
        gone = gone_vms(local)
        defs = self.definition.get('roles', {})
        roles = [n for n, r in defs.items() if r.get('vm') not in gone]
        homes = {r.get('vm') for r in defs.values()}
        return roles + [vm for vm in (local.get('bots') or {})
                        if vm not in homes and vm not in defs
                        and vm not in gone]

    def known(self, role: str) -> bool:
        return role in self.choices()

    def groups(self) -> List[Dict]:
        """The farm's groups ({name, folder}) the page can set up."""
        from ..botfarm.farm import farm_config
        from . import nogroup
        out, seen = [], set()
        extra = [str(nogroup.folder())] if \
            (nogroup.folder() / 'farm.json').is_file() else []
        for folder in [self.farm] + farm_config()['groups'] + extra:
            folder = str(Path(folder).resolve())
            if folder in seen:
                continue
            seen.add(folder)
            try:
                with open(os.path.join(folder, 'farm.json'),
                          encoding='utf-8-sig') as f:
                    name = json.load(f).get('name') or Path(folder).name
            except (OSError, ValueError):
                continue
            out.append({'name': name, 'folder': folder})
        return out

    # ------------------------------------------------- the phone, seen
    PHONE_SEEN = HOST_DATA / 'phone-seen.json'

    def phone_seen(self) -> Optional[Dict]:
        """The last time a device came to the planner with its key through
        Tailscale (the phone's browser or the app): the "Your phone" step is
        done once it has."""
        try:
            d = json.loads(self.PHONE_SEEN.read_text('utf-8'))
            return d if isinstance(d, dict) and d.get('at') else None
        except (OSError, ValueError):
            return None

    def saw_phone(self, headers):
        """A keyed request through the proxy: note who, at most once a
        minute."""
        now = time.time()
        if now - getattr(self, '_phone_noted', 0) < 60:
            return
        self._phone_noted = now
        ua = headers.get('user-agent', '')
        m = re.search(r'Android [\d.]+; ([^;)]+)', ua)
        device = (m.group(1).strip() if m else
                  'iPhone' if 'iPhone' in ua else
                  'Android' if 'Android' in ua else (ua[:40] or 'a device'))
        if device == 'K':           # (Chrome's reduced user agent)
            device = 'Android'
        via = 'the app' if ('; wv)' in ua or 'Dalvik' in ua
                            or not ua) else 'its browser'
        seen = {'at': now, 'device': device, 'via': via,
                'who': headers.get('tailscale-user-login', '')}
        try:
            self.PHONE_SEEN.parent.mkdir(parents=True, exist_ok=True)
            self.PHONE_SEEN.write_text(json.dumps(seen), 'utf-8')
        except OSError:
            pass

    def use_group(self, folder: str):
        """Set up another of the farm's groups (its folder)."""
        folder = str(Path(folder).resolve())
        if folder == self.farm:
            return
        if self.job and self.job.running:
            raise ValueError(f'busy with: {self.job.title}')
        with open(os.path.join(folder, 'farm.json'), encoding='utf-8-sig') as f:
            definition = json.load(f)
        self.farm, self.definition, self.roles = folder, definition, []

    def focus(self, roles: List[str], group: Optional[str] = None) -> Dict:
        """Set the page up for these roles / bots only (none: all), e.g. a
        bot just added on the planner page; ``group``: of that group (its
        folder). Checks again in the background."""
        if self.job and self.job.running:
            raise ValueError(f'busy with: {self.job.title}')
        if group:
            # (a group's folder, or its name)
            hit = next((g['folder'] for g in self.groups()
                        if g['name'] == group), group)
            if not os.path.isfile(os.path.join(hit, 'farm.json')):
                raise ValueError(f'no group {group}')
            self.use_group(hit)
        roles = [str(r) for r in roles or []]
        bad = [r for r in roles if not self.known(r)]
        if bad:
            raise ValueError(f"no role or bot {', '.join(bad)}")
        self.roles = roles
        self._steps, self._secrets = [], []
        self.checked = 0.0
        threading.Thread(target=self.refresh, daemon=True).start()
        return {'ok': True, 'roles': roles}

    def state(self) -> Dict:
        from ..botfarm.farm import farm_config
        return {'farm': self.definition.get('name'), 'folder': self.farm,
                'farm_name': farm_config()['name'],
                'roles': self.roles or self.choices(),
                'focused': bool(self.roles), 'choices': self.choices(),
                'groups': self.groups(),
                'phone_seen': self.phone_seen(),
                'steps': self._steps, 'secrets': self._secrets,
                'checked': self.checked, 'checking': self.checking,
                'other_runs': self._others,
                'phone': self.phone,
                'job': self.job.view(len(self.job.lines)) if self.job else None,
                'conf_files': self.conf_files()}

    # ----------------------------------------------------------- secrets
    def _mark_bad(self, found: List[Dict]):
        """Stored credentials that don't work when tried show as 'bad' (with
        the reason), so the page asks for them again."""
        for s in found:
            if s.get('kind') not in verify.LIVE_KINDS or s.get('state') != 'ok':
                continue
            problems = verify.gate([s], self._read_entry, ENGINE, self.verified)
            if problems:
                s['state'] = 'bad'
                s['note'] = problems[0].split(': ', 1)[-1]

    @staticmethod
    def _read_entry(target: str):
        try:
            return wincred.read_entry(target)
        except OSError:
            return None

    def blockers(self) -> List[str]:
        """Why a setup run may not start: needed credentials missing, bad,
        or not working when tried (checked again now, not from the page's
        last look)."""
        return verify.gate(self._secrets, self._read_entry, ENGINE, self.verified)

    def known_secret(self, target: str) -> Optional[Dict]:
        return next((s for s in self._secrets if s['target'] == target), None)

    def store_secret(self, target: str, user: str, secret: str) -> str:
        s = self.known_secret(target)
        if not s or s['kind'] not in ('telegram', 'jagex', 'gmail', 'mail', 'totp', 'vpn', 'r2'):
            raise ValueError(f'not a secret this wizard stores: {target}')
        why = check_secret(s['kind'], user, secret)
        if why:
            raise ValueError(why)
        # tried for real before it's kept: a wrong one never gets in
        why = verify.check_live(s['kind'], 'bot' if s['kind'] == 'telegram' else user, secret)
        if why:
            raise ValueError(f'not stored: {why}')
        if s['kind'] == 'vpn':
            wincred.write(target, secret.strip())
            note = f'stored (server {wireguard_endpoint(secret)})'
        elif s['kind'] == 'r2':
            wincred.write(target, secret.strip(), user=user.strip())
            note = 'R2 read works; stored (the engine step writes config\\assets.local.json from it)'
            if verify.write_engine_r2(ENGINE, *user.strip().split('/'), secret):
                note = 'R2 read works; stored, and config\\assets.local.json updated'
        elif s['kind'] == 'telegram':
            wincred.write(target, secret.strip(), user='bot')
            note = 'stored'
        else:
            if s['kind'] in ('gmail', 'mail'):
                value = re.sub(r'\s', '', secret)
            elif s['kind'] == 'totp':
                value, user = re.sub(r'[\s-]', '', secret).upper(), 'totp'
            else:
                value = secret
            wincred.write(target, value, user=user.strip())
            note = 'stored'
        if not wincred.read(target):
            raise ValueError('stored, but it could not be read back')
        return note

    def set_email(self, role: str, address: str) -> str:
        """The address of the email account a role's Jagex account is made
        with (not secret: farm.local.json "emails")."""
        if not self.known(role):
            raise ValueError(f'no role {role}')
        address = address.strip()
        if not re.fullmatch(r'[^@\s]+@[^@\s]+\.[^@\s]+', address):
            raise ValueError('not an email address')
        path = os.path.join(self.farm, 'farm.local.json')
        local = {}
        if os.path.isfile(path):
            with open(path, encoding='utf-8-sig') as f:
                local = json.load(f)
        local.setdefault('emails', {})[role] = address
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(local, f, indent=2)
        return 'saved'

    def set_account(self, role: str, name: str) -> str:
        if not self.known(role):
            raise ValueError(f'no role {role}')
        name = name.strip()
        if not re.fullmatch(r'[\w -]{1,12}', name):
            raise ValueError('a display name is 1-12 letters, digits, spaces, - or _')
        path = os.path.join(self.farm, 'farm.local.json')
        local = {}
        if os.path.isfile(path):
            with open(path, encoding='utf-8-sig') as f:
                local = json.load(f)
        local.setdefault('accounts', {})[role] = name
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(local, f, indent=2)
        return 'saved'

    # ----------------------------------------- WireGuard files from Proton
    def downloads(self) -> Path:
        return Path.home() / 'Downloads'

    def conf_files(self) -> List[Dict]:
        """WireGuard configs downloaded lately (names + server only)."""
        out = []
        try:
            for p in self.downloads().glob('*.conf'):
                st = p.stat()
                if time.time() - st.st_mtime > CONF_MAX_AGE or st.st_size > 4096:
                    continue
                text = p.read_text(encoding='utf-8', errors='replace')
                out.append({'name': p.name, 'modified': st.st_mtime,
                            'server': wireguard_endpoint(text),
                            'problems': wireguard_problems(text)})
        except OSError:
            pass
        return sorted(out, key=lambda c: -c['modified'])

    def store_conf_file(self, target: str, name: str) -> str:
        p = self.downloads() / name
        if p.name != name or p.suffix.lower() != '.conf' or not p.is_file():
            raise ValueError(f'no file {name} in Downloads')
        note = self.store_secret(target, 'wizard-eyes',
                                 p.read_text(encoding='utf-8', errors='replace'))
        p.unlink()
        return f'{note}; {name} deleted from Downloads'

    # -------------------------------------------------------------- jobs
    def other_runs(self) -> List[Dict]:
        """setup.ps1 runs (not -Look) going on this PC that aren't this
        wizard's own job: e.g. one started before the wizard was restarted,
        or in a terminal. Two at once would fight over the same VM."""
        mine = self.job.proc.pid if self.job and self.job.running and self.job.proc else -1
        cmd = ("Get-CimInstance Win32_Process -Filter \"Name='powershell.exe'\" | "
               "Where-Object { $_.CommandLine -match 'setup\\.ps1' -and $_.CommandLine -notmatch ' -Look' "
               "-and $_.CommandLine -notmatch ' -Tick ' } | "
               "ForEach-Object { '{0} {1}' -f $_.ProcessId, $_.CreationDate.ToString('s') }")
        try:
            out = subprocess.run(['powershell.exe', '-NoProfile', '-NonInteractive', '-Command', cmd],
                                 stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                 stderr=subprocess.DEVNULL, timeout=30,
                                 creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)
                                 ).stdout.decode('utf-8', 'replace')
        except (OSError, subprocess.SubprocessError):
            return []
        runs = []
        for line in out.splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) != mine:
                runs.append({'pid': int(parts[0]), 'started': parts[1]})
        return runs

    def run(self, only: Optional[str], skip: List[str]) -> Dict:
        others = self.other_runs()
        if others:
            raise ValueError('a setup run is already going on this PC (process {}, '
                             'started {}): wait for it to end'.format(
                                 others[0]['pid'], others[0]['started']))
        if only != 'tools':
            blocked = self.blockers()
            if blocked:
                raise ValueError('credentials first (nothing was started): ' + '; '.join(blocked))
        with self.lock:
            if self.job and self.job.running:
                raise ValueError(f'busy with: {self.job.title}')
            args = self.farm_args() + ['-Yes', '-Markers']
            if only:
                if not any(s['name'] == only for s in self._steps):
                    raise ValueError(f'no step {only}')
                args += ['-Only', only]
            skip = [s for s in skip if re.fullmatch(r'[\w:.*-]+', s)]
            if skip:
                args += ['-Skip', ','.join(skip)]
            planned = [{'name': s['name'], 'title': s.get('title', ''),
                        'ok': bool(s.get('ok'))}
                       for s in self._steps if not only or s['name'] == only]
            self.job = Job(only or 'all steps', args, planned)
            self.job.start()
        threading.Thread(target=self._refresh_after, args=(self.job,),
                         daemon=True).start()
        return self.job.view()

    def _refresh_after(self, job: Job):
        while job.running:
            time.sleep(2)
        self.refresh()

    def tick(self, key: str) -> str:
        if not re.fullmatch(r'[\w-]+:\d+', key):
            raise ValueError('bad key')
        r = powershell('setup.ps1', *self.farm_args(), '-Tick', key, timeout=60)
        self.refresh()
        return r.stdout.decode('utf-8', 'replace').strip()

    def show_vm(self, vm: str) -> str:
        if not re.fullmatch(r'[\w.-]+', vm):
            raise ValueError('bad VM name')
        cmd = ("Import-Module '{}' -Force; Show-VmWindow '{}'"
               .format(BOTFARM / 'lib' / 'BotFarm.psm1', vm))
        subprocess.run(['powershell.exe', '-NoProfile', '-NonInteractive',
                        '-Command', cmd], stdin=subprocess.DEVNULL,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       timeout=120)   # (it waits for the window + screen size)
        return f'{vm} window opened'

    # ---------------------------------------------- the phone (Tailscale)
    def phone_check(self) -> Dict:
        """Tailscale on this PC and whether it serves the planner to the
        phone (``https://<this PC>.<tailnet>.ts.net:8443``, tailnet only)."""
        info = tailscale_info()
        url = ''
        if info.get('dns'):
            self.public_hosts.add(info['dns'])
            url = f"https://{info['dns']}:{PHONE_PORT}/"
            served = serving(tailscale_serve_status(), info['dns'],
                             self.planner_port)
        else:
            served = False
        self.phone = {**info, 'served': served, 'url': url,
                      'port': PHONE_PORT, 'app': APP_FILE.is_file(),
                      'links': {'tailscale': TAILSCALE_DOWNLOAD,
                                'android': TAILSCALE_ANDROID}}
        return self.phone

    def phone_serve(self) -> Dict:
        """``tailscale serve`` the planner on port 8443 (leaves 443 alone:
        the live farm's herb page may be there)."""
        exe = tailscale_exe()
        if not exe:
            raise ValueError('Tailscale is not installed on this PC')
        if not self.planner_port:
            raise ValueError('the planner\'s port is not known')
        r = subprocess.run([exe, 'serve', '--bg', f'--https={PHONE_PORT}',
                            f'http://127.0.0.1:{self.planner_port}'],
                           stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, timeout=60,
                           creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        out = r.stdout.decode('utf-8', 'replace').strip()
        state = self.phone_check()
        if not state['served']:
            raise ValueError(f'tailscale serve did not take: {out[-300:]}')
        return {'ok': True, 'note': f"the planner is at {state['url']} (your devices only)"}

    def phone_link(self, key: str, guest: bool = False,
                   share: str = '') -> str:
        """What the QR code opens: the join page (it loads without
        Tailscale, gets the phone onto it, then goes on to the planner),
        with the planner's address, key, Tailscale account and the farm's
        name in the #fragment, which the browser sends to no server."""
        from urllib.parse import urlencode
        from ..botfarm.farm import farm_config
        if not self.phone.get('url'):
            raise ValueError('not served to the phone yet')
        # (guest: someone else's phone, on their own Tailscale account with
        # this PC shared to it: no account named, the join page says so)
        frag = urlencode({'u': self.phone['url'], 'k': key,
                          'a': '' if guest else self.phone.get('login') or '',
                          'n': farm_config()['name'],
                          **({'g': '1'} if guest else {}),
                          # (a guest's single-use Tailscale share of this PC)
                          **({'s': share} if share else {})})
        return f"{join_page()}#{frag}"


# --------------------------------------------------------------------------
# Tailscale
# --------------------------------------------------------------------------

PHONE_PORT = 8443
TAILSCALE_DOWNLOAD = 'https://tailscale.com/download/windows'
TAILSCALE_ANDROID = 'https://play.google.com/store/apps/details?id=com.tailscale.ipn'
APP_FILE = HOST_DATA / 'app' / 'planner.apk'
"""The planner app's APK (built from ``command-center\\planner-app``), served at
/app/planner.apk; kept with this PC's farm files, so a fresh clone serves it too."""


def tailscale_exe() -> Optional[str]:
    import shutil
    found = shutil.which('tailscale')
    if found:
        return found
    p = Path(os.environ.get('PROGRAMFILES', r'C:\Program Files'), 'Tailscale', 'tailscale.exe')
    return str(p) if p.is_file() else None


def _tailscale_json(*args: str) -> Optional[Dict]:
    exe = tailscale_exe()
    if not exe:
        return None
    try:
        r = subprocess.run([exe, *args], stdin=subprocess.DEVNULL,
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                           timeout=20,
                           creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        return json.loads(r.stdout or b'null')
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


PING_PATH = '/api/ping.gif'
"""A 1x1 image anyone who reaches the planner may load (no key: it says only
"the planner is here"): how the join page knows the phone is on Tailscale."""
PING_GIF = (b'GIF89a\x01\x00\x01\x00\x80\x00\x00\x00\x00\x00\xff\xff\xff!'
            b'\xf9\x04\x01\x00\x00\x00\x00,\x00\x00\x00\x00\x01\x00\x01\x00'
            b'\x00\x02\x02D\x01\x00;')
JOIN_PAGE = 'https://edi-spaghetti.github.io/wizard-eyes/join/'
"""The QR code's landing page (botfarm/phone-join, published with GitHub
Pages from the engine repo's gh-pages branch): reachable without Tailscale."""


def join_page() -> str:
    """The farm config's ``join_page``, else :data:`JOIN_PAGE`."""
    try:
        d = json.loads((HOST_DATA / 'botfarm.json').read_text('utf-8-sig'))
        if isinstance(d, dict) and d.get('join_page'):
            return str(d['join_page'])
    except (OSError, ValueError):
        pass
    return JOIN_PAGE


def tailscale_info() -> Dict:
    """{installed, state (Running / NeedsLogin / Stopped ...), dns, auth_url}"""
    if not tailscale_exe():
        return {'installed': False, 'state': 'not installed', 'dns': ''}
    st = _tailscale_json('status', '--json') or {}
    me = str((st.get('Self') or {}).get('UserID') or '')
    login = ((st.get('User') or {}).get(me) or {}).get('LoginName') or ''
    return {'installed': True, 'state': st.get('BackendState') or 'not running',
            'login': login,
            'dns': ((st.get('Self') or {}).get('DNSName') or '').rstrip('.').lower()
            if st.get('BackendState') == 'Running' else '',
            'auth_url': st.get('AuthURL') or ''}


def tailscale_ip4() -> str:
    """This PC's Tailscale IPv4 address ('' when Tailscale is off)."""
    exe = tailscale_exe()
    if not exe:
        return ''
    try:
        r = subprocess.run([exe, 'ip', '-4'], stdin=subprocess.DEVNULL,
                           capture_output=True, text=True, timeout=20,
                           creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        return (r.stdout or '').split()[0] if r.stdout.strip() else ''
    except (OSError, subprocess.SubprocessError):
        return ''


def farm_hosts() -> Dict:
    try:
        d = json.loads((HOST_DATA / 'hosts.json').read_text('utf-8-sig'))
    except (OSError, ValueError):
        return {}
    return d if isinstance(d, dict) else {}


def host_key() -> Path:
    """This PC's SSH key for its hosts (the one hosts.json uses, else made),
    a file in ~/.ssh."""
    names = [h.get('key') for h in farm_hosts().values()
             if isinstance(h, dict) and h.get('key')]
    k = Path(names[0]) if names else Path(HOST_KEY)
    if not k.is_absolute():
        k = Path.home() / '.ssh' / k
    if not k.is_file():
        k.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['ssh-keygen', '-q', '-t', 'ed25519', '-N', '', '-C',
                        'wizard-eyes farm hosts', '-f', str(k)], check=True,
                       stdin=subprocess.DEVNULL, capture_output=True, timeout=30,
                       creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    return k


def tailscale_serve_status() -> Dict:
    return _tailscale_json('serve', 'status', '--json') or {}


def serving(serve: Dict, dns: str, planner_port: Optional[int]) -> bool:
    """Does ``tailscale serve`` send https://<dns>:8443/ to the planner?"""
    if not planner_port:
        return False
    site = ((serve or {}).get('Web') or {}).get(f'{dns}:{PHONE_PORT}') or {}
    proxy = ((site.get('Handlers') or {}).get('/') or {}).get('Proxy', '')
    return proxy.rstrip('/') in (f'http://127.0.0.1:{planner_port}',
                                 f'http://localhost:{planner_port}')


def qr_svg(text: str) -> str:
    import io
    import segno
    buf = io.BytesIO()
    segno.make(text, error='m').save(buf, kind='svg', scale=6, border=2,
                                     xmldecl=False, dark='#000', light='#fff')
    return buf.getvalue().decode()


# --------------------------------------------------------------------------
# who may use the page
# --------------------------------------------------------------------------

PAGE_KEY_TARGET = 'wizard-eyes/planner/page-key'
COOKIE = 'we_page_key'
LOCAL_NAMES = ('127.0.0.1', 'localhost')
PROXY_HEADERS = ('x-forwarded-for', 'x-forwarded-host', 'forwarded',
                 'tailscale-user-login', 'tailscale-user-name')


def page_key() -> str:
    """The key for the planner's pages: kept in Credential Manager so links
    (and later the phone app's QR code) stay the same; made the first time."""
    try:
        key = wincred.read(PAGE_KEY_TARGET)
        if not key:
            key = _secrets.token_urlsafe(24)
            wincred.write(PAGE_KEY_TARGET, key, user='planner')
        return key
    except (OSError, AttributeError, ImportError):     # not Windows
        return _secrets.token_urlsafe(24)


def host_name(host_header: str) -> str:
    h = (host_header or '').strip().lower()
    if h.startswith('['):                       # [::1]:port
        return h[1:h.find(']')] if ']' in h else h
    return h.rsplit(':', 1)[0] if ':' in h else h


def from_this_pc(headers) -> bool:
    """The request came from a browser on this PC, straight (not through a
    proxy such as ``tailscale serve``, which forwards from 127.0.0.1 too)."""
    return (host_name(headers.get('host', '')) in LOCAL_NAMES
            and not any(h in headers for h in PROXY_HEADERS))


def open_page(url: str, user_agent: str = ''):
    """Chrome if it's installed (Windows' default browser may be another),
    else the default browser. ``user_agent``: of the browser that asks, so
    the page opens in that one (the key's cookie is per browser)."""
    exe = (('Microsoft', 'Edge', 'Application', 'msedge.exe')
           if 'Edg/' in user_agent else
           ('Mozilla Firefox', 'firefox.exe') if 'Firefox/' in user_agent
           else ('Google', 'Chrome', 'Application', 'chrome.exe'))
    for base in (os.environ.get('PROGRAMFILES', ''), os.environ.get('PROGRAMFILES(X86)', ''),
                 os.environ.get('LOCALAPPDATA', '')):
        browser = Path(base, *exe)
        if base and browser.is_file():
            subprocess.Popen([str(browser), url])
            return
    webbrowser.open(url)


PAGE = Path(__file__).with_name('setup.html')
SIGNUP_PAGE = Path(__file__).with_name('signup.html')

NO_KEY_PAGE = """<!doctype html><meta charset="utf-8"><title>Farm setup</title>
<body style="font:16px system-ui;margin:3em">
<h1>Farm setup</h1><p>This page needs its key. On the farm PC run
<code>botfarm\\planner.ps1 -Farm &lt;farm folder&gt;</code>: it opens the page
with the key.</p></body>"""

NO_KEY_HERE_PAGE = """<!doctype html><meta charset="utf-8"><title>Farm setup</title>
<body style="font:16px system-ui;margin:3em">
<h1>Farm setup</h1><p>This browser doesn't have the page's key (a new browser,
or its cookies were cleared).</p>
<p><button id="open" style="font:inherit;padding:.5em 1em">Open the setup page</button>
<span id="said"></span></p>
<p style="color:#777">It opens in a new tab on the farm PC, and this browser
then keeps the key.</p>
<script>
document.getElementById('open').onclick = async () => {
  const said = document.getElementById('said');
  said.textContent = 'opening...';
  try {
    const r = await (await fetch('/api/setup-open', {method: 'POST',
      headers: {'Content-Type': 'application/json'}, body: '{}'})).json();
    said.textContent = r.ok ? 'opened in a new tab' : r.error;
  } catch (e) { said.textContent = 'the planner did not answer'; }
};
</script></body>"""
OPEN_EVERY = 3      # seconds between two pages opened by the button


# --------------------------------------------------------------------------
# the page's routes on the planner (FastAPI)
# --------------------------------------------------------------------------

APP_SCHEME = 'wizardeyes'
"""The planner app's link scheme: ``wizardeyes://connect?u=<planner>&k=<key>``."""


PEOPLE_FILE = HOST_DATA / 'planner-people.json'
INVITE_PATH = '/api/invite'
INVITE_MISSES = 20
WORKSTATIONS_FILE = HOST_DATA / 'planner-workstations.json'
JOIN_SCRIPT = BOTFARM / 'host' / 'workstation-join.sh'
HOST_KEY = 'wizard_eyes_hosts_ed25519'      # (a farm whose hosts.json has none)
LIMA = {'version': '2.3.1',                 # (lima-vm/lima releases, SHA256SUMS)
        'arm64': '79d2b6c357cfd1c4a93ead440d7f545c5b5e159d1c2090c4a2b418cfa4198bc1',
        'x86_64': '56a2c9f6a78267d333ebd48da3e254898dc5dce81eb16757e8908404de909baf'}
from .people import INVITE_HOURS  # noqa: E402
INVITE_PAGE = """<!doctype html><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="referrer" content="no-referrer"><title>Your invite</title>
<body style="font:16px/1.45 system-ui;margin:2em auto;max-width:30em;padding:0 1em">
<h1 style="font-size:1.3em">Hello {name}</h1>
<p>This invite opens your bots on the farm's planner, on this device. It works
once: after this, this device keeps its own key.</p>
<p><button id="go" style="font:inherit;padding:.6em 1.2em;border-radius:8px;border:0;background:#2e7d32;color:#fff">
Use it on this device</button></p><p id="said" style="color:#c62828"></p>
<script>
// (a tap, not the page load: a chat app's link preview mustn't use it up)
const invite = new URLSearchParams(location.search).get('k');
history.replaceState(null, '', location.pathname);
document.getElementById('go').onclick = async () => {
  const said = document.getElementById('said');
  said.textContent = '';
  try {
    const r = await fetch('/api/invite', {method: 'POST', credentials: 'same-origin',
      headers: {'Content-Type': 'application/json'}, body: JSON.stringify({invite})});
    const j = await r.json();
    if (!r.ok) throw new Error(j.error || r.status);
    location.replace('/');
  } catch (e) { said.textContent = e.message; }
};
</script></body>"""
INVITE_USED_PAGE = """<!doctype html><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Invite</title>
<body style="font:16px/1.45 system-ui;margin:2em auto;max-width:30em;padding:0 1em">
<h1 style="font-size:1.3em">This invite can't be used</h1>
<p>It has been used already, or it has run out (an invite works once, for a
day). Ask the farm's owner for a new one.</p></body>"""

GUEST_PAGES = {('GET', '/'), ('GET', '/api/guest/me'), ('GET', PING_PATH),
               ('GET', '/app/planner.apk')}
"""What a guest (:mod:`.people`) may ask for, besides their own bots'
calls (``POST /api/guest/vms/<vm>/...``, checked again there)."""


def guest_may(method: str, path: str) -> bool:
    return ((method, path) in GUEST_PAGES
            or (method == 'POST' and path.startswith('/api/guest/vms/'))
            or path == '/api/guest/workstation'
            # (playing in the page: its viewer; the websocket checks itself)
            or (method == 'GET' and path.startswith(('/novnc/', '/play/'))))


def _watch_tailscale_token(app, tsapi, every: float = 6 * 3600):
    """Telegram the owner (the first group with alerts) once a day from
    ``WARN_DAYS`` before the Tailscale API access token runs out (user,
    2026-12-12: "add a reminder to update it")."""
    from .tailscale_api import TailscaleError, expiry_warning
    import logging
    log = logging.getLogger(__name__)

    def run():
        said = ''
        while True:
            try:
                warn = (expiry_warning(tsapi.api_key_expiry(), time.time())
                        if tsapi.can_share() else None)
                day = time.strftime('%Y-%m-%d')
                loop = getattr(app.state, 'loop', None)
                store = getattr(app.state, 'store', None)
                if warn and said != day and loop is not None and store is not None:
                    farm = next((f for f in store.farms() if not (
                        f.get('definition') or {}).get('holding')), None)
                    if farm is not None:
                        loop.alert(farm, warn)
                        said = day
                if warn:
                    log.warning(warn)
            except (TailscaleError, OSError) as e:
                log.warning(f'Tailscale token check: {e}')
            except Exception:                       # (never the planner)
                log.exception('Tailscale token check')
            time.sleep(every)
    threading.Thread(target=run, name='tailscale-token', daemon=True).start()


def add_setup_routes(app, wizard: Wizard, key: str,
                     hosts: Iterable[str] = (), people=None,
                     workstations=None, tailscale=None):
    """``/setup`` and ``/api/setup/...`` on the planner's app, and the page
    key for the whole planner when it's reached through Tailscale.

    *hosts*: names besides this PC's the planner may be reached at (the
    planner's Tailscale name is added by itself once known); sensitive calls
    stay on this PC only."""
    from fastapi import Request
    from fastapi.responses import (FileResponse, HTMLResponse, JSONResponse,
                                   RedirectResponse, Response)
    from starlette.concurrency import run_in_threadpool

    extra = {h.lower() for h in hosts}
    from .people import People, device_label
    from . import workstations as wsmod
    people = people if people is not None else People(PEOPLE_FILE)
    wstore = (workstations if workstations is not None
                else wsmod.Workstations(WORKSTATIONS_FILE))
    app.state.workstations = wstore
    from .tailscale_api import TailscaleApi, TailscaleError
    tsapi = tailscale if tailscale is not None else TailscaleApi()
    app.state.tailscale = tsapi
    if tailscale is None:
        _watch_tailscale_token(app, tsapi)
    app.state.people = people
    app.state.page_key = key

    def public() -> set:
        return extra | wizard.public_hosts

    def has_key(request: Request) -> bool:
        given = (request.headers.get('x-page-key')
                 or request.cookies.get(COOKIE) or '')
        return _secrets.compare_digest(given.encode(), key.encode())

    def headers() -> Dict[str, str]:
        return {'Cache-Control': 'no-store', 'X-Frame-Options': 'DENY',
                'Referrer-Policy': 'no-referrer'}

    def ts_login(request) -> Optional[str]:
        """The Tailscale login ``tailscale serve`` puts on a request that came
        through it (never on this PC's own straight requests)."""
        if from_this_pc(request.headers):
            return None
        return request.headers.get('tailscale-user-login') or None

    def set_key_cookie(r, request, value: str):
        # Lax, not Strict: a link opened from another app (the phone's QR
        # scanner) is a cross-site navigation, and Strict would drop the
        # cookie on the redirect that follows -> "needs its key"
        r.set_cookie(COOKIE, value, httponly=True, samesite='lax',
                     max_age=400 * 86400, path='/',
                     secure=request.url.scheme == 'https'
                     or not from_this_pc(request.headers))
        return r

    failed = {'at': [], 'lock': threading.Lock()}

    def too_many_misses() -> bool:
        """More than ``INVITE_MISSES`` wrong invites in 10 minutes: the invite
        door shuts for a while (keys are long; this stops a flood)."""
        now = time.time()
        with failed['lock']:
            failed['at'] = [t for t in failed['at'] if now - t < 600]
            return len(failed['at']) >= INVITE_MISSES

    def missed():
        with failed['lock']:
            failed['at'].append(time.time())

    @app.middleware('http')
    async def page_key_gate(request: Request, call_next):
        """Through Tailscale (the phone) every page and call needs the key;
        ``?k=<key>`` on any page puts it in the cookie. A person's device key
        (:mod:`.people`) works the same way but opens only their page and
        their bots' calls, from anywhere; ``?k=<invite>`` shows the invite's
        page, whose button gives this device its own key."""
        k = request.query_params.get('k')
        if request.method == 'GET' and k:
            if _secrets.compare_digest(k.encode(), key.encode()):
                if not from_this_pc(request.headers):
                    wizard.saw_phone(request.headers)
                # (the rest of the address stays: /setup/signup?vm=...)
                rest = urlencode([(a, b) for a, b in request.query_params
                                  .multi_items() if a != 'k'])
                return set_key_cookie(RedirectResponse(
                    request.url.path + ('?' + rest if rest else ''), 303,
                    headers=headers()), request, k)
            if await run_in_threadpool(people.who, k, ts_login(request)):
                return set_key_cookie(RedirectResponse(
                    '/', 303, headers=headers()), request, k)
            if too_many_misses():
                return HTMLResponse(NO_KEY_PAGE, 429, headers=headers())
            name = await run_in_threadpool(people.invite_for, k)
            if name:
                return HTMLResponse(INVITE_PAGE.replace(
                    '{name}', html.escape(name)), headers=headers())
            missed()
            return HTMLResponse(INVITE_USED_PAGE, 403, headers=headers())
        if (request.url.path == INVITE_PATH and request.method == 'POST') \
                or request.url.path.startswith('/ws/'):
            if too_many_misses():
                return JSONResponse({'ok': False, 'error': 'too many wrong '
                                     'tries: try again later'}, 429)
            return await call_next(request)     # (they check themselves)
        ok = has_key(request)
        request.state.page_key_ok = ok
        guest = None
        if not ok:
            given = (request.headers.get('x-page-key')
                     or request.cookies.get(COOKIE) or '')
            if given:
                guest = await run_in_threadpool(people.who, given,
                                                ts_login(request))
        request.state.guest = guest
        if guest:
            # (wherever it comes from, this PC included: a guest's key opens
            # their page and their bots' calls, nothing else)
            if not guest_may(request.method, request.url.path):
                if request.method == 'GET' and request.url.path == '/setup':
                    return RedirectResponse('/', 303, headers=headers())
                return JSONResponse({'ok': False, 'error': 'forbidden'},
                                    403, headers=headers())
            people.saw(guest['name'], guest.get('device'),
                       request.headers.get('user-agent', ''))
            return await call_next(request)
        if ok and not from_this_pc(request.headers):
            wizard.saw_phone(request.headers)   # (the "Your phone" step)
        name = host_name(request.headers.get('host', ''))
        if (name in public() and not request.url.path.startswith('/api/agent/')
                and request.url.path != PING_PATH and not ok):
            return HTMLResponse(NO_KEY_PAGE, 403, headers=headers())
        return await call_next(request)

    @app.post(INVITE_PATH)
    async def use_invite(request: Request):
        """The invite page's button: this device gets its own key (in its
        cookie, never in the answer)."""
        if not request.headers.get('content-type', '').startswith(
                'application/json'):
            return JSONResponse({'ok': False, 'error': 'JSON only'}, 415)
        if too_many_misses():
            return JSONResponse({'ok': False, 'error': 'too many wrong '
                                 'invites: try again later'}, 429)
        try:
            b = await body(request)
            person, dkey = await run_in_threadpool(
                people.redeem, str(b.get('invite') or ''),
                device_label(request.headers.get('user-agent', '')),
                ts_login(request))
        except ValueError as e:
            missed()
            return JSONResponse({'ok': False, 'error': str(e)}, 403,
                                headers=headers())
        return set_key_cookie(JSONResponse(
            {'ok': True, 'name': person['name']}, headers=headers()),
            request, dkey)

    # ------------------------- workstations (see .workstations)
    def join_command(token: str) -> str:
        base = (wizard.phone.get('url') or '').rstrip('/')
        return f"curl -fsSL '{base}/ws/{token}/join.sh' | bash"

    def join_auth_key(token: str, ip: str) -> Tuple[str, str]:
        """(a single-use ``tag:workstation`` auth key for this join's
        computer, the farm tailnet's DNS suffix), or ('', '') with no OAuth
        client: the computer then has to be on the farm's tailnet already."""
        if not tsapi.configured():
            return '', ''
        try:
            tailnet = tsapi.dns_suffix(tsapi.device_by_ip(ip))
            made = tsapi.workstation_key(hours=1)
        except TailscaleError:
            return '', ''
        try:
            old = wstore.note_key(token, made['id'])
        except ValueError:
            tsapi.drop_key(made['id'])
            raise
        if old:
            tsapi.drop_key(old)
        return made['key'], tailnet

    @app.get('/ws/{token}/join.sh')
    async def join_script(token: str):
        if not await run_in_threadpool(wstore.person_of, token):
            missed()
            return Response('echo "this join has been used or has run out: '
                            'press the button on your planner page again"; '
                            'exit 1\n', 403, media_type='text/plain')

        def fill():
            ip = tailscale_ip4()
            if not ip:
                raise ValueError('the farm PC is not on Tailscale')
            pub = Path(str(host_key()) + '.pub').read_text().strip()
            auth, tailnet = join_auth_key(token, ip)
            # (bash on the Mac: a checkout's CRLF line ends would break it)
            text = JOIN_SCRIPT.read_text('utf-8').replace('\r\n', '\n')
            for k, v in {'PLANNER': (wizard.phone.get('url') or '').rstrip('/'),
                         'JOIN': token, 'PUBKEY': pub, 'FROM': ip,
                         'LIMA_VERSION': LIMA['version'],
                         'LIMA_SHA_ARM64': LIMA['arm64'],
                         'LIMA_SHA_X86_64': LIMA['x86_64'],
                         'AUTHKEY': auth, 'TAILNET': tailnet}.items():
                if "'" in v:
                    raise ValueError('bad value for the script')
                text = text.replace(f'@@{k}@@', v)
            return text
        try:
            text = await run_in_threadpool(fill)
        except (ValueError, OSError, subprocess.SubprocessError) as e:
            return Response(f'echo "the planner could not make the script: '
                            f'{str(e)[:120]}"; exit 1\n'.replace('`', ''),
                            500, media_type='text/plain')
        return Response(text, media_type='text/plain',
                        headers={'Cache-Control': 'no-store'})

    @app.post('/ws/{token}/checkin')
    async def join_checkin(token: str, request: Request):
        try:
            b = await body(request)
            j = await run_in_threadpool(wstore.check_in, token, b)
        except ValueError as e:
            missed()
            return JSONResponse({'ok': False, 'error': str(e)}, 403)
        if j.get('key_id'):          # (used by now; no need to keep it)
            await run_in_threadpool(tsapi.drop_key, j['key_id'])
        return {'ok': True, 'person': j['person']}

    @app.get('/api/guest/workstation')
    async def guest_workstation(request: Request):
        g = getattr(request.state, 'guest', None)
        if not g:
            return JSONResponse({'ok': False, 'error': 'for guests'}, 403)
        j = wstore.waiting_for(g['name'])
        return {'ok': True, 'workstation': g.get('workstation'),
                'join': {'checked_in': bool(j['checked_in']),
                         'expires': j['expires']} if j else None}

    @app.post('/api/guest/workstation')
    async def guest_workstation_start(request: Request):
        """Their "Make this computer my workstation": the command to run."""
        g = getattr(request.state, 'guest', None)
        if not g:
            return JSONResponse({'ok': False, 'error': 'for guests'}, 403)
        if not wizard.phone.get('url'):
            return JSONResponse({'ok': False, 'error': 'the planner is not '
                                 'on Tailscale yet'}, 400)
        token = await run_in_threadpool(wstore.start, g['name'])
        return {'ok': True, 'command': join_command(token),
                'hours': wsmod.JOIN_HOURS}

    def workstation_approve(b: Dict) -> Dict:
        j = wstore.get(str(b.get('id') or ''))
        name = wsmod.approve_checks(j, str(b.get('name') or ''), farm_hosts())
        ci = j['checked_in']
        key_file = host_key()
        target = f"{ci['user']}@{ci['ip']}"
        r = subprocess.run(
            ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
             '-o', 'StrictHostKeyChecking=accept-new', '-i', str(key_file),
             target, '~/wizard-eyes-host/lima/bin/limactl --version'],
            stdin=subprocess.DEVNULL, capture_output=True, text=True,
            timeout=45, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        if r.returncode != 0 or 'limactl' not in r.stdout:
            raise ValueError(f'SSH to {target} did not work: '
                             f'{(r.stderr or r.stdout).strip()[-200:]}')
        out = powershell('hosts.ps1', '-Add', name, '-Ssh', target,
                         '-Key', key_file.name if key_file.parent ==
                         Path.home() / '.ssh' else str(key_file), timeout=60)
        if out.returncode != 0:
            raise ValueError('hosts.ps1: ' + out.stdout.decode(
                'utf-8', 'replace').strip()[-300:])
        people.set_workstation(j['person'], name)
        wstore.take(j['id'])
        return people_state()

    def refused(request: Request, sensitive: bool = False,
                post: bool = False) -> Optional[Response]:
        if host_name(request.headers.get('host', '')) not in (
                set(LOCAL_NAMES) | public()):
            return JSONResponse({'ok': False, 'error': 'forbidden'}, 403)
        if not has_key(request):
            return JSONResponse({'ok': False, 'error': 'forbidden'}, 403)
        if post and not request.headers.get('content-type', '').startswith(
                'application/json'):
            return JSONResponse({'ok': False, 'error': 'JSON only'}, 415)
        if sensitive and not from_this_pc(request.headers):
            return JSONResponse({'ok': False, 'error': 'credentials are only '
                                 'entered on the farm PC itself'}, 403)
        return None

    @app.get('/setup', response_class=HTMLResponse)
    async def setup_page(request: Request):
        if refused(request):
            return HTMLResponse(NO_KEY_HERE_PAGE
                                if from_this_pc(request.headers)
                                else NO_KEY_PAGE, 403, headers=headers())
        return HTMLResponse(PAGE.read_text('utf-8'), headers=headers())

    # signup details of a new VM's accounts (planner/identity.py): this PC's
    # browser does the email signup with its VPN off, the details are copied
    # from here and typed into the VM
    idents = identity.Identities()

    @app.get('/setup/signup', response_class=HTMLResponse)
    async def signup_page(request: Request):
        if refused(request):
            return HTMLResponse(NO_KEY_HERE_PAGE
                                if from_this_pc(request.headers)
                                else NO_KEY_PAGE, 403, headers=headers())
        return HTMLResponse(SIGNUP_PAGE.read_text('utf-8'), headers=headers())

    @app.get('/api/setup/signup')
    async def signup_state(request: Request, vm: str = ''):
        bad = refused(request)
        if bad:
            return bad
        r = await answer(idents.get, vm)
        return r

    opened = {'at': 0.0}

    @app.post('/api/setup-open')
    async def open_here(request: Request):
        """The no-key page's button: the planner itself opens the page with
        its key in this PC's browser. The key is never in the answer: a VM
        can reach the planner and say it is 127.0.0.1, so whoever asks gets
        nothing but a tab opened in front of the person at the PC."""
        if not from_this_pc(request.headers) or not request.headers.get(
                'content-type', '').startswith('application/json'):
            return JSONResponse({'ok': False, 'error': 'forbidden'}, 403)
        if time.monotonic() - opened['at'] < OPEN_EVERY:
            return JSONResponse({'ok': False, 'error': 'just opened: look for '
                                 'the new tab'}, 429)
        opened['at'] = time.monotonic()
        # (the same name, 127.0.0.1 or localhost: the cookie is per name)
        host = host_name(request.headers['host'])
        port = request.scope['server'][1]
        try:
            await run_in_threadpool(open_page,
                                    f'http://{host}:{port}/setup?k={key}',
                                    request.headers.get('user-agent', ''))
        except OSError as e:
            return JSONResponse({'ok': False, 'error': f'no browser: {e.strerror}'}, 500)
        return JSONResponse({'ok': True}, headers=headers())

    async def answer(fn, *args):
        try:
            return JSONResponse(await run_in_threadpool(fn, *args),
                                headers=headers())
        except (ValueError, KeyError, OSError) as e:
            return JSONResponse({'ok': False, 'error': str(e)}, 400,
                                headers=headers())

    async def body(request: Request) -> Dict:
        raw = await request.body()
        if len(raw) > 16384:
            raise ValueError('too big')
        b = json.loads(raw or b'{}')
        if not isinstance(b, dict):
            raise ValueError('not an object')
        return b

    @app.get('/api/setup/state')
    async def setup_state(request: Request):
        bad = refused(request)
        if bad:
            return bad
        s = await run_in_threadpool(wizard.state)
        # the page shows credential forms (and the phone's QR code) only
        # where they can be used
        s['credentials_here'] = from_this_pc(request.headers)
        return JSONResponse(s, headers=headers())

    @app.get('/api/setup/job')
    async def setup_job(request: Request, since: int = 0):
        bad = refused(request)
        if bad:
            return bad
        job = wizard.job
        return JSONResponse(job.view(since) if job else None,
                            headers=headers())

    @app.get('/api/setup/phone-qr')
    async def phone_qr(request: Request):
        # (it holds the key: shown on this PC only)
        bad = refused(request, sensitive=True)
        if bad:
            return bad
        try:
            svg = qr_svg(wizard.phone_link(key))
        except ValueError as e:
            return JSONResponse({'ok': False, 'error': str(e)}, 400)
        return Response(svg, media_type='image/svg+xml', headers=headers())

    @app.get('/api/setup/app-link')
    async def app_link(request: Request):
        """The link that hands the planner's address + key to the app (for a
        caller that has the key already, e.g. the phone's browser)."""
        bad = refused(request)
        if bad:
            return bad
        from urllib.parse import urlencode
        base = wizard.phone.get('url') or ''
        if not base:
            return JSONResponse({'ok': False, 'error': 'not served to the phone yet'}, 400)
        return JSONResponse({'link': f'{APP_SCHEME}://connect?' + urlencode(
            {'u': base, 'k': key})}, headers=headers())

    @app.get(PING_PATH)
    async def ping_gif():
        return Response(PING_GIF, media_type='image/gif',
                        headers={'Cache-Control': 'no-store'})

    @app.get('/app/planner.apk')
    async def app_file(request: Request):
        bad = None if getattr(request.state, 'guest', None) else refused(request)
        if bad:
            return bad
        if not APP_FILE.is_file():
            return JSONResponse({'ok': False, 'error': 'the app is not built yet'}, 404)
        return FileResponse(str(APP_FILE), media_type='application/vnd.android.package-archive',
                            filename='planner.apk')

    # ---------------------------------- people (guests: see .people)
    def guest_link(invite: str, share: Optional[Dict] = None) -> Dict:
        """A person's invite: the planner's Tailscale address with the invite
        (``?k=``: works once, see :mod:`.people`)."""
        base = (wizard.phone.get('url') or '').rstrip('/')
        if not base:
            raise ValueError('the planner is not served on Tailscale yet '
                             '(step "Your phone": Serve the planner)')
        # the link: for a browser already on Tailscale (his Mac); the QR code:
        # the join page, which walks a phone through Tailscale (and the
        # share of this PC, when the planner made one) first
        url = (share or {}).get('url') or ''
        return {'link': f'{base}/?k={invite}',
                'qr': qr_svg(wizard.phone_link(invite, guest=True, share=url)),
                'share': url, 'hours': INVITE_HOURS}

    def make_share(name: str) -> Tuple[Optional[Dict], str]:
        """A single-use Tailscale share of this PC for ``name``'s invite
        (their earlier unaccepted ones dropped): (``{id, url}`` or None,
        a note for the page)."""
        if not tsapi.can_share():
            return None, ('no Tailscale API access token: share this PC with '
                          'them in the Tailscale admin console yourself')
        for old in people.share_ids(name):
            tsapi.drop_share_invite(old)
        try:
            ip = tailscale_ip4()
            if not ip:
                raise TailscaleError('this PC is not on Tailscale')
            share = tsapi.share_invite(tsapi.device_by_ip(ip)['nodeId'])
        except (TailscaleError, KeyError) as e:
            return None, f'no Tailscale share made ({e}): share this PC by hand'
        return share, 'the QR code includes a single-use Tailscale share of this PC'

    def people_state() -> Dict:
        st = getattr(app.state, 'store', None)
        vms = []
        if st is not None:
            homes = {h['vm']: h for h in st.homes()}
            vms = [{'name': v['name'], 'host': v.get('host'),
                    'account': (homes.get(v['name']) or {}).get('account')}
                   for v in st.vms() if not v.get('template')]
        import socket
        here = socket.gethostname().lower()
        stations = [here] + ([h['name'] for h in st.hosts()
                              if h['kind'] == 'ssh'] if st is not None else [])
        return {'ok': True, 'people': people.list(), 'vms': vms,
                'joins': wstore.list(),
                'workstations': stations, 'this_pc': here,
                'owner_workstation': people.owner_workstation() or here,
                'tailscale_api': tsapi.status()}

    def person_add(b: Dict) -> Dict:
        guest_link('')              # (served? before anything is made)
        people.add(b.get('name'), b.get('vms') or [], b.get('workstation'))
        try:
            return person_invite(b)
        except ValueError as e:
            people.remove(b['name'])
            raise e

    def person_invite(b: Dict) -> Dict:
        guest_link('')              # (served? before the old invite goes)
        if not any(p['name'].lower() == str(b.get('name')).lower()
                   for p in people.list()):
            raise KeyError(f"no person {b.get('name')}")
        share, note = make_share(b['name'])
        k = people.invite(b['name'], share=(share or {}).get('id'))
        return {'ok': True, 'name': b['name'], 'share_note': note,
                **guest_link(k, share)}

    def person_remove(b: Dict) -> Dict:
        if tsapi.can_share():
            for old in people.share_ids(b['name']):
                tsapi.drop_share_invite(old)
        people.remove(b['name'])
        return {'ok': True}

    @app.get('/api/setup/people')
    async def setup_people(request: Request):
        bad = refused(request)
        if bad:
            return bad
        return await answer(people_state)

    # (name, this PC only, what it does with the body)
    calls = {
        'refresh': (False, lambda b: (wizard.refresh(), wizard.state())[1]),
        'secret': (True, lambda b: _stored(wizard, wizard.store_secret(
            b['target'], b.get('user', ''), b.get('secret', '')))),
        'conf': (True, lambda b: _stored(wizard, wizard.store_conf_file(
            b['target'], b['name']))),
        'email': (False, lambda b: _stored(wizard, wizard.set_email(
            b['role'], b['address']))),
        'account': (False, lambda b: _stored(wizard, wizard.set_account(
            b['role'], b['name']))),
        'run': (False, lambda b: wizard.run(b.get('step'),
                                            list(b.get('skip') or []))),
        'stop': (False, lambda b: (wizard.job.stop() if wizard.job else None,
                                   {'ok': True})[1]),
        'tick': (False, lambda b: {'ok': True, 'note': wizard.tick(b['key'])}),
        'show-vm': (False, lambda b: {'ok': True,
                                      'note': wizard.show_vm(b['vm'])}),
        'phone-check': (False, lambda b: wizard.phone_check()),
        'phone-serve': (True, lambda b: wizard.phone_serve()),
        'focus': (False, lambda b: wizard.focus(list(b.get('roles') or []),
                                                b.get('group'))),
        # (a new key is shown: this PC only, like the phone's QR code)
        'person-add': (True, person_add),
        'person-invite': (True, person_invite),
        'workstation-approve': (False, workstation_approve),
        'workstation-reject': (False, lambda b: (wstore.take(
            str(b.get('id') or '')), people_state())[1]),
        'person-device-remove': (False, lambda b: (people.remove_device(
            b['name'], str(b.get('device') or '')), people_state())[1]),
        'person-forget-tailscale': (False, lambda b: (
            people.forget_tailscale(b['name']), people_state())[1]),
        'person-vms': (False, lambda b: {'ok': True, 'person': people.set_vms(
            b['name'], b.get('vms') or [])}),
        'person-remove': (False, person_remove),
        'person-workstation': (False, lambda b: {
            'ok': True, 'person': people.set_workstation(
                b['name'], b.get('workstation'))}),
        'owner-workstation': (False, lambda b: (
            people.set_owner_workstation(b.get('workstation')),
            {'ok': True})[1]),
        # signup details (identity.py): passwords and typing on this PC only
        'signup-new': (False, lambda b: {'ok': True, 'identity': idents.get(
            b['vm'], new=True)}),
        'signup-set': (False, lambda b: {'ok': True, 'identity': idents.set(
            b['vm'], b['field'], b.get('value', ''))}),
        'signup-game-name': (False, lambda b: {'ok': True, 'identity': idents.new_game_name(
            b['vm'])}),
        'signup-password': (True, lambda b: {'ok': True, 'note': idents.set_password(
            b['vm'], b['which'], b.get('secret'))}),
        'signup-copy': (True, lambda b: {'ok': True, 'note': idents.copy_password(
            b['vm'], b['which'])}),
        'signup-type': (True, lambda b: {'ok': True, 'note': idents.type_into_vm(
            b['vm'], b.get('text'), b.get('which'))}),
    }
    app.state.wizard = wizard

    @app.post('/api/setup/{name}')
    async def setup_call(name: str, request: Request):
        if name not in calls:
            return JSONResponse({'ok': False, 'error': 'no such call'}, 404)
        sensitive, fn = calls[name]
        bad = refused(request, sensitive=sensitive, post=True)
        if bad:
            return bad
        try:
            b = await body(request)
        except ValueError as e:
            return JSONResponse({'ok': False, 'error': str(e)}, 400)
        return await answer(fn, b)

    return app


def _stored(wizard: Wizard, note: str) -> Dict:
    wizard.after_save()
    return {'ok': True, 'note': note}
