"""Signup details for a new VM's accounts (user, 2026-12-12): the made-up
person an email account (and then the Jagex account) is signed up as.

One identity per VM, made from the VM's person (``vm-users.json``: the name its
Linux / Windows user already has), kept in
``%LOCALAPPDATA%\\wizard-eyes\\identities.json`` because a provider may ask for
the date of birth or a security answer again at a recovery. No password is
in that file: the two passwords (the mailbox's and the game account's) are in
Credential Manager, ``wizard-eyes/mail-signup/<vm>`` and
``wizard-eyes/jagex-signup/<vm>`` (user = the address). A password is made
here or pasted in (e.g. one made by 1Password); it never goes back to the
browser: "Copy" puts it on this PC's clipboard (cleared again after a while if
nothing else was copied), "Type into VM" types it into the VM's focused
window from the host.

The email signup itself happens on this PC with its VPN off (free providers
turn signups from VPN addresses away); the details go into the VM by typing
(a VirtualBox VM's keyboard, or xdotool in a remote Lima VM over SSH).
"""
import base64
import json
import os
import random
import re
import secrets
import subprocess
import threading
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .. import wincred

ENGINE = Path(__file__).resolve().parents[3]
BOTFARM = ENGINE / 'botfarm'
HOST_DATA = Path(os.environ.get('LOCALAPPDATA', str(Path.home()))) / 'wizard-eyes'
IDENTITIES = HOST_DATA / 'identities.json'
VM_USERS = HOST_DATA / 'vm-users.json'
HOSTS = HOST_DATA / 'hosts.json'
TARGETS = {'mail': 'wizard-eyes/mail-signup/{vm}', 'jagex': 'wizard-eyes/jagex-signup/{vm}'}
CLIPBOARD_CLEAR = 90         # seconds a password stays on the clipboard

# (the same lists as BotFarm.psm1's $PersonFirst / $PersonLast: a VM's person comes from there)
FIRST = ['dave', 'alan', 'rose', 'petunia', 'gordon', 'maureen', 'keith', 'brenda', 'colin', 'sheila',
         'trevor', 'pauline', 'derek', 'janet', 'nigel', 'beryl', 'clive', 'doris', 'graham', 'hazel',
         'barry', 'marion', 'dennis', 'joyce', 'malcolm', 'glenda', 'stanley', 'irene', 'roger', 'valerie']
LAST = ['Hollis', 'Pryce', 'Atkins', 'Marsh', 'Fenwick', 'Doyle', 'Harker', 'Lomax', 'Briggs', 'Cotton',
        'Whitlock', 'Pennington', 'Sutcliffe', 'Rowe', 'Gill', 'Haines', 'Kemp', 'Ashworth', 'Barlow', 'Tate']
FEMALE = {'rose', 'petunia', 'maureen', 'brenda', 'sheila', 'pauline', 'janet', 'beryl', 'doris', 'hazel',
          'marion', 'joyce', 'glenda', 'irene', 'valerie'}
TOWNS = [('Barnsley', 'South Yorkshire'), ('Bolton', 'Greater Manchester'), ('Darlington', 'County Durham'),
         ('Kettering', 'Northamptonshire'), ('Shrewsbury', 'Shropshire'), ('Taunton', 'Somerset'),
         ('Lincoln', 'Lincolnshire'), ('Worcester', 'Worcestershire'), ('Carlisle', 'Cumbria'),
         ('Ipswich', 'Suffolk'), ('Swindon', 'Wiltshire'), ('Hereford', 'Herefordshire'),
         ('Wigan', 'Greater Manchester'), ('Stockport', 'Greater Manchester'), ('Doncaster', 'South Yorkshire'),
         ('Chelmsford', 'Essex'), ('Maidstone', 'Kent'), ('Peterborough', 'Cambridgeshire'),
         ('Stafford', 'Staffordshire'), ('Exeter', 'Devon'), ('Harrogate', 'North Yorkshire'),
         ('Kendal', 'Cumbria'), ('Bedford', 'Bedfordshire'), ('Grimsby', 'Lincolnshire')]
PETS = ['Biscuit', 'Toby', 'Sooty', 'Bramble', 'Patch', 'Smudge', 'Pepper', 'Monty', 'Rusty', 'Bonnie',
        'Tilly', 'Barney', 'Misty', 'Oscar', 'Muffin', 'Shep', 'Ginger', 'Bella', 'Jasper', 'Poppy']
SCHOOLS = ["St Mary's", 'Hillside', 'Park Lane', 'Oakfield', 'Church Road', 'Westgate', 'Moorside',
           'Greenfield', "St John's", 'Brookside', 'Highfield', 'Elmwood']
# the game account's display name (user, 2026-12-13: made and kept here too): words that read like a name a
# person picked, not a farm's pattern; Jagex allows 1-12 letters, digits, spaces, - and _
NAME_A = ['Moss', 'Bram', 'Oak', 'Fern', 'Rook', 'Wren', 'Tide', 'Ash', 'Cob', 'Elm', 'Flint', 'Gorse', 'Heath',
          'Kip', 'Lark', 'Marl', 'Nettle', 'Pike', 'Quill', 'Reed', 'Sloe', 'Thorn', 'Vole', 'Whin', 'Yew', 'Bilge',
          'Crumb', 'Dusk', 'Fudge', 'Grub', 'Hob', 'Jolly', 'Lumpy', 'Mardy', 'Nobby', 'Plum', 'Soggy', 'Tatty',
          'Wonky', 'Grumpy', 'Barmy', 'Chunky', 'Dozy', 'Fizzy', 'Gammy', 'Wee', 'Old', 'Big', 'Lil']
NAME_B = ['badger', 'otter', 'stoat', 'toad', 'newt', 'heron', 'finch', 'gull', 'crab', 'eel', 'mole', 'hare',
          'owl', 'pig', 'goat', 'yak', 'troll', 'gnome', 'goblin', 'wizard', 'knight', 'monk', 'tater', 'pie',
          'scone', 'crumpet', 'kipper', 'sprout', 'turnip', 'leek', 'pudding', 'biscuit', 'bucket', 'kettle',
          'spoon', 'boot', 'sock', 'barrow', 'lantern', 'pebble', 'puddle', 'twig', 'acorn', 'thistle']
GAME_NAME = re.compile(r'[A-Za-z0-9 _-]{1,12}')
# fields the page may change by hand (all plain text, none secret)
EDITABLE = ('first', 'last', 'gender', 'dob', 'town', 'county', 'country', 'email', 'jagex_email',
            'game_name', 'mothers_maiden_name', 'first_pet', 'town_of_birth', 'first_school', 'notes')
VM_NAME = re.compile(r'[\w.-]{1,64}')


def _read(path: Path) -> Dict:
    try:
        with open(path, encoding='utf-8-sig') as f:
            return json.load(f)
    except FileNotFoundError:
        return {}


def _write(path: Path, data: Dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def _check_vm(vm: str) -> str:
    vm = (vm or '').strip()
    if not VM_NAME.fullmatch(vm):
        raise ValueError('bad VM name')
    return vm


def new_password(length: int = 18) -> str:
    """Letters, digits and a few symbols every signup form takes; no
    look-alikes (0/O, 1/l/I); at least one of each kind."""
    kinds = ['abcdefghijkmnpqrstuvwxyz', 'ABCDEFGHJKLMNPQRSTUVWXYZ', '23456789', '!#%+-=?@_']
    chars = [secrets.choice(k) for k in kinds]
    chars += [secrets.choice(''.join(kinds)) for _ in range(length - len(chars))]
    random.SystemRandom().shuffle(chars)
    return ''.join(chars)


def new_game_name(rng: Optional[random.Random] = None) -> str:
    """A display name for the game account: two words in one of a few
    styles a person might type ("MossBadger", "moss badger", "Moss_Badger7",
    "mossbadger92"), never more than 12 characters."""
    rng = rng or random.SystemRandom()
    while True:
        a, b = rng.choice(NAME_A), rng.choice(NAME_B)
        style = rng.randrange(5)
        if style == 0:
            name = a + b.title()
        elif style == 1:
            name = f'{a.lower()} {b}'
        elif style == 2:
            name = f'{a}_{b.title()}'
        elif style == 3:
            name = f'{a}{b}'.lower()
        else:
            name = f'{a} {b.title()}'
        if rng.random() < 0.45:
            name += str(rng.choice([rng.randint(1, 9), rng.randint(10, 99), rng.randint(60, 99)]))
        if GAME_NAME.fullmatch(name):
            return name


def proposed_emails(first: str, last: str, dob: date) -> List[str]:
    """Local parts that look like a person picked them (the same each time
    for the same person); the domain is the provider's."""
    f, l = first.lower(), last.lower()
    yy, n = dob.strftime('%y'), dob.timetuple().tm_yday % 97 + 2
    return [f'{f}.{l}', f'{f}.{l}{yy}', f'{f[0]}{l}{yy}', f'{f}{l}{dob.year}', f'{f}_{l}{n}',
            f'{l}.{f}{n}', f'{f}.{l[0]}{dob.strftime("%d%m")}']


def make(first: str, last: str, rng: Optional[random.Random] = None) -> Dict:
    rng = rng or random.SystemRandom()
    today = date.today()
    # the names are old-fashioned: ages 38-66 suit them
    born = today.replace(year=today.year - rng.randint(38, 66)) - timedelta(days=rng.randint(0, 364))
    town, county = rng.choice(TOWNS)
    return {
        'first': first.title(), 'last': last.title(),
        'gender': 'Female' if first.lower() in FEMALE else 'Male',
        'dob': born.isoformat(), 'town': town, 'county': county, 'country': 'United Kingdom',
        'mothers_maiden_name': rng.choice([n for n in LAST if n != last.title()]),
        'first_pet': rng.choice(PETS), 'town_of_birth': town,
        'first_school': rng.choice(SCHOOLS) + ' Primary',
        'email': '', 'jagex_email': '', 'game_name': '', 'notes': '',
        'made': datetime.now().strftime('%Y-%m-%d %H:%M'),
    }


def _person(vm: str) -> Tuple[str, str]:
    p = _read(VM_USERS).get(vm) or {}
    parts = str(p.get('full') or '').split()
    if len(parts) >= 2:
        return parts[0], parts[-1]
    rng = random.SystemRandom()
    return rng.choice(FIRST), rng.choice(LAST)


def _upgrade(i: Dict) -> Dict:
    """An entry from the first PowerShell version (security answers nested)."""
    sec = i.pop('security', None) or {}
    for k in ('mothers_maiden_name', 'first_pet', 'town_of_birth', 'first_school'):
        i.setdefault(k, sec.get(k, ''))
    for k in ('full', 'dob_uk', 'proposed', 'vm'):
        i.pop(k, None)
    for k in ('email', 'jagex_email', 'game_name', 'notes'):
        i.setdefault(k, '')
    return i


def _target(which: str, vm: str) -> str:
    if which not in TARGETS:
        raise ValueError('which password: mail or jagex')
    return TARGETS[which].format(vm=vm)


def view(vm: str, i: Dict) -> Dict:
    """The identity as the page shows it: no password, only whether each is
    there."""
    born = date.fromisoformat(i['dob'])
    today = date.today()
    age = today.year - born.year - ((today.month, today.day) < (born.month, born.day))
    out = dict(i, vm=vm, full=f"{i['first']} {i['last']}", age=age,
               dob_uk=born.strftime('%d/%m/%Y'), dob_day=born.strftime('%d'),
               dob_month=born.strftime('%m'), dob_month_name=born.strftime('%B'),
               dob_year=str(born.year), proposed=proposed_emails(i['first'], i['last'], born))
    out['passwords'] = {w: bool(wincred.read(_target(w, vm))) for w in TARGETS}
    out['remote'] = remote_host(vm) is not None
    return out


class Identities:
    """The identities file, one lock for its read-modify-writes."""

    def __init__(self):
        self.lock = threading.Lock()
        self._clip = {'n': 0}

    def get(self, vm: str, new: bool = False) -> Dict:
        vm = _check_vm(vm)
        with self.lock:
            data = _read(IDENTITIES)
            i = data.get(vm)
            if i is None or new:
                i = make(*_person(vm))
                if new and data.get(vm):     # the addresses (and game name) already used stay
                    for k in ('email', 'jagex_email', 'game_name'):
                        i[k] = data[vm].get(k, '')
                data[vm] = i
                _write(IDENTITIES, data)
            else:
                i = _upgrade(dict(i))
        return view(vm, i)

    def set(self, vm: str, field: str, value: str) -> Dict:
        vm = _check_vm(vm)
        if field not in EDITABLE:
            raise ValueError(f'not a field that can be changed: {field}')
        value = str(value or '').strip()
        if len(value) > 200:
            raise ValueError('too long')
        if field == 'dob':
            date.fromisoformat(value)
        if field in ('email', 'jagex_email') and value and not re.fullmatch(
                r'[^@\s]+@[^@\s]+\.[^@\s]+', value):
            raise ValueError('not an email address')
        if field == 'game_name' and value and not GAME_NAME.fullmatch(value):
            raise ValueError('a game name is 1-12 letters, digits, spaces, - or _')
        with self.lock:
            data = _read(IDENTITIES)
            if vm not in data:
                raise ValueError(f'{vm} has no identity yet')
            i = _upgrade(dict(data[vm]))
            i[field] = value
            data[vm] = i
            _write(IDENTITIES, data)
        # the passwords' user is the address
        if field in ('email', 'jagex_email') and value:
            which = 'mail' if field == 'email' else 'jagex'
            t = _target(which, vm)
            pw = wincred.read(t)
            if pw:
                wincred.write(t, pw, user=value)
        return view(vm, i)

    def new_game_name(self, vm: str) -> Dict:
        """A new display name for the game account, made and kept."""
        vm = _check_vm(vm)
        self.get(vm)                    # (an identity first, if none yet)
        return self.set(vm, 'game_name', new_game_name())

    def _address(self, vm: str, which: str) -> str:
        i = _read(IDENTITIES).get(vm) or {}
        a = i.get('email') if which == 'mail' else (i.get('jagex_email') or i.get('email'))
        return a or 'not yet'

    def set_password(self, vm: str, which: str, secret: Optional[str]) -> str:
        """Store a pasted password, or make one when *secret* is empty."""
        vm = _check_vm(vm)
        t = _target(which, vm)
        made = not (secret or '').strip()
        pw = new_password() if made else secret.strip()
        if len(pw) < 8 or len(pw) > 128 or re.search(r'\s', pw):
            raise ValueError('a password is 8-128 characters, no spaces')
        wincred.write(t, pw, user=self._address(vm, which))
        if wincred.read(t) != pw:
            raise ValueError('stored, but it could not be read back')
        return f'{"made and " if made else ""}stored in Credential Manager {t}'

    def password(self, vm: str, which: str) -> str:
        pw = wincred.read(_target(which, _check_vm(vm)))
        if not pw:
            raise ValueError(f'no {which} password yet: make one or paste one in')
        return pw

    # ------------------------------------------------ clipboard + typing
    def copy_password(self, vm: str, which: str) -> str:
        pw = self.password(vm, which)
        set_clipboard(pw)
        self._clip['n'] += 1
        n = self._clip['n']

        def clear():
            time.sleep(CLIPBOARD_CLEAR)
            if self._clip['n'] == n:
                clear_clipboard_if(pw)
        threading.Thread(target=clear, daemon=True).start()
        return f'on the clipboard for {CLIPBOARD_CLEAR} s'

    def type_into_vm(self, vm: str, text: Optional[str] = None,
                     which: Optional[str] = None) -> str:
        """Types a field's text (or a password) into the VM's focused
        window."""
        vm = _check_vm(vm)
        if which:
            text = self.password(vm, which)
        text = str(text or '')
        if not text or len(text) > 200 or '\n' in text:
            raise ValueError('nothing to type (one line, at most 200 characters)')
        type_into_vm(vm, text)
        return f'typed into {vm}'


def _powershell(script: str, stdin: str = '', timeout: float = 60) -> subprocess.CompletedProcess:
    return subprocess.run(['powershell.exe', '-NoProfile', '-NonInteractive', '-Command', script],
                          input=stdin, capture_output=True, text=True, timeout=timeout,
                          creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))


def set_clipboard(text: str):
    """This PC's clipboard (the planner runs in the user's session). The text
    goes on stdin, base64, never on a command line."""
    r = _powershell('$t = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String([Console]::In.ReadLine())); '
                    'Set-Clipboard -Value $t', base64.b64encode(text.encode()).decode() + '\n')
    if r.returncode:
        raise OSError(f'clipboard: {(r.stderr or r.stdout).strip()[:200]}')


def clear_clipboard_if(text: str):
    """Empties the clipboard if it still holds *text* (a password)."""
    _powershell('$t = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String([Console]::In.ReadLine())); '
                'if ((Get-Clipboard -Raw) -ceq $t) { Add-Type -AssemblyName System.Windows.Forms; '
                '[Windows.Forms.Clipboard]::Clear() }',
                base64.b64encode(text.encode()).decode() + '\n')


def remote_host(vm: str) -> Optional[str]:
    for name, h in (_read(HOSTS) or {}).items():
        if isinstance(h, dict) and vm in (h.get('vms') or {}):
            return name
    return None


def _vboxmanage() -> str:
    return os.path.join(os.environ.get('VBOX_MSI_INSTALL_PATH') or r'C:\Program Files\Oracle\VirtualBox',
                        'VBoxManage.exe')


def type_into_vm(vm: str, text: str):
    if remote_host(vm):
        # a Lima VM on another computer: xdotool in it, the text in the script on stdin (vm-type.ps1)
        r = _powershell(f"& '{BOTFARM / 'vm-type.ps1'}' -Vm '{vm}'",
                        base64.b64encode(text.encode()).decode() + '\n', timeout=120)
        if r.returncode:
            raise OSError((r.stderr or r.stdout).strip()[-300:] or 'typing failed')
        return
    # a VirtualBox VM on this PC: its keyboard, scancodes for its UK layout (as the launcher sign-in)
    from ..botfarm.vminput import scancodes
    vbox = _vboxmanage()
    state = subprocess.run([vbox, 'showvminfo', vm, '--machinereadable'], capture_output=True, text=True,
                           timeout=30, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    if 'VMState="running"' not in state.stdout:
        raise ValueError(f'{vm} is not running')
    rng = random.SystemRandom()
    for group in scancodes(text):
        r = subprocess.run([vbox, 'controlvm', vm, 'keyboardputscancode'] + [f'{c:02x}' for c in group],
                           capture_output=True, timeout=30,
                           creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        if r.returncode:
            raise OSError(f'VBoxManage keyboardputscancode failed ({r.returncode})')
        time.sleep(rng.uniform(0.04, 0.12))
