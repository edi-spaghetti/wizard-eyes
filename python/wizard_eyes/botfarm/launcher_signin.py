"""Sign a game account into the Jagex Launcher in a VM, from the HOST (M4).

The host reads the VM's screen (VirtualBox screenshots + OCR) and clicks and
types into it through VirtualBox (:mod:`.vminput`): the email and password go
from the host's Credential Manager straight to the guest's keyboard, and a
sign-in code comes from the account's authenticator key or its mailbox
(:mod:`.mailcodes`). Nothing is stored in the VM except what the launcher
keeps itself (its signed-in session).

Screens are told apart by their words, and things are clicked where their
words are (no fixed positions). It stops, and says why, on anything a person
must look at: a CAPTCHA / block / "unusual activity" page, a wrong-password
answer, the launcher's own error page, or a screen it doesn't know for too
long. It never retries a password or a code on its own.

Run by setup (``botfarm\\setup.ps1`` step ``launcher:<role>``) once the VM's
VPN is up and the launcher has been (re)started behind it::

    python -m wizard_eyes.botfarm.launcher_signin --vm wizard-eyes-vm5 --account NAME

``--check`` only looks: is the launcher signed in (e.g. after the account was
made by hand in the VM), and which character does it show.
"""
import argparse
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy

from .. import wincred
from . import mailcodes
from .vminput import VmInput

Box = Tuple[int, int, int, int]

STOP_PHRASES = {
    'blocked': ('you have been blocked', 'sorry, you have been blocked', 'access denied'),
    'captcha': ('verify you are human', 'are you a robot', 'captcha', 'security check',
                'complete the challenge', 'i am human', 'confirm you are human'),
    'unusual': ('unusual activity', 'too many attempts', 'too many requests', 'try again later',
                'temporarily locked', 'account has been locked', 'account is locked'),
    'wrong': ('incorrect', 'invalid email', 'invalid password', 'wrong password',
              'not recognised', 'not recognized', 'does not match', "doesn't match",
              'invalid code', 'code is incorrect', 'code has expired'),
    'banned': ('banned', 'disabled', 'suspended'),
    'launcher-error': ('could not log you in', 'experienced an error and needs to close'),
}


@dataclass
class Word:
    text: str
    box: Box

    @property
    def centre(self) -> Tuple[int, int]:
        x1, y1, x2, y2 = self.box
        return (x1 + x2) // 2, (y1 + y2) // 2


@dataclass
class Screen:
    words: List[Word] = field(default_factory=list)

    @property
    def text(self) -> str:
        return ' '.join(w.text for w in self.words).lower()

    def has(self, *phrases: str) -> bool:
        t = self.text
        return any(p in t for p in phrases)

    def find(self, word: str, last: bool = False) -> Optional[Word]:
        """A word (case-insensitive, punctuation ignored)."""
        want = re.sub(r'\W', '', word.lower())
        hits = [w for w in self.words if re.sub(r'\W', '', w.text.lower()) == want]
        if not hits:
            return None
        return hits[-1] if last else hits[0]


def read_screen(img: numpy.ndarray, tessdata: str) -> Screen:
    """Words on the screen, from the plain and the inverted grey image (the
    launcher has light-on-dark and dark-on-gold text)."""
    import tesserocr
    from PIL import Image
    grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    seen: Dict[Tuple[str, int, int], Word] = {}
    with tesserocr.PyTessBaseAPI(path=tessdata, psm=tesserocr.PSM.SPARSE_TEXT) as api:
        for im in (grey, 255 - grey):
            api.SetImage(Image.fromarray(im))
            api.Recognize()
            level = tesserocr.RIL.WORD
            for w in tesserocr.iterate_level(api.GetIterator(), level):
                text = (w.GetUTF8Text(level) or '').strip()
                if not text or w.Confidence(level) < 55:
                    continue
                box = w.BoundingBox(level)
                key = (text.lower(), box[0] // 8, box[1] // 8)
                seen.setdefault(key, Word(text, box))
    words = sorted(seen.values(), key=lambda w: (w.box[1] // 12, w.box[0]))
    return Screen(words)


def signed_in(img: numpy.ndarray, screen: Screen) -> bool:
    """The launcher's game page (Play button) or its game selection page."""
    try:
        from .. import login
        if login.find(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 'launcher_play') is not None:
            return True
    except Exception:           # (no template here: fall back to words)
        pass
    if screen.has('old school') and (screen.find('Play') is not None
                                     or screen.has('dragonwilds', 'runescape 3')):
        return True
    # its signed-in top bar (Merch Store next to the account name) or the game selection page's
    # blurbs (vm5 2026-12-02, right after an account was made: no Old School page yet)
    return screen.has('merch store') or (screen.has('dragonwilds') and screen.has('player-shaped mmo', 'play now'))


def classify(img: numpy.ndarray, screen: Screen) -> str:
    for state, phrases in STOP_PHRASES.items():
        if screen.has(*phrases):
            return state
    if signed_in(img, screen):
        return 'signed-in'
    if screen.has('your privacy') and screen.has('cookie'):
        return 'cookies'
    if screen.has('authenticator') and screen.has('code'):
        return 'authenticator'
    if screen.has('code') and screen.has('email', 'sent', 'verify', 'verification', 'check your'):
        return 'email-code'
    if screen.has('password') and not screen.has('log in using your email'):
        return 'password'
    if screen.has('log in using your email') or (screen.find('LOGIN') and screen.find('Email')):
        return 'email'
    if screen.has('allow access', 'windows defender firewall', 'windows security'):
        return 'firewall'
    return 'unknown'


NO_NAME = 'No Name Set'
"""What the launcher's Character box shows for an account whose character has no name yet."""


def character(img: numpy.ndarray, screen: Optional[Screen] = None) -> Optional[str]:
    """The character name the launcher's Old School page shows, if it can be
    read: its Character box, by the engine's template + OCR, else the words
    under the "Character" label. :data:`NO_NAME` when it says so."""
    if screen is not None and screen.has('no name set'):
        return NO_NAME
    try:
        from .. import login
        name = (login.read_launcher_character(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)) or '').strip()
    except Exception:
        name = ''
    if name.lower() == NO_NAME.lower():
        return NO_NAME
    if re.fullmatch(r'[\w -]{1,12}', name):
        return name
    if screen is not None:
        label = screen.find('Character')
        if label is not None:
            x1, y1, x2, y2 = label.box
            below = [w for w in screen.words
                     if y2 < w.box[1] < y2 + 70 and x1 - 20 <= w.box[0] < x1 + 300]
            text = ' '.join(w.text for w in sorted(below, key=lambda w: w.box[0])).strip()
            text = re.sub(r'[^\w -]', '', text).strip()
            if text.lower() == NO_NAME.lower():
                return NO_NAME
            if re.fullmatch(r'[\w -]{1,12}', text):
                return text
    return None


def check(vm: VmInput, tessdata: str) -> Dict:
    """Look only: signed in or not (and the character), no input."""
    img = vm.screen()
    screen = read_screen(img, tessdata)
    state = classify(img, screen)
    return {'ok': state == 'signed-in', 'state': state,
            'character': character(img, screen) if state == 'signed-in' else None}


@dataclass
class Account:
    name: str
    email: str
    password: str
    mail: Optional[Tuple[str, str]] = None      # (address, app password)
    totp_key: Optional[str] = None

    @classmethod
    def from_credentials(cls, name: str) -> 'Account':
        j = wincred.read_entry(f'wizard-eyes/jagex/{name}')
        if not j:
            raise ValueError(f'no Jagex login stored for {name} (wizard-eyes/jagex/{name})')
        mail = wincred.read_entry(f'wizard-eyes/mail/{name}')
        totp = wincred.read_entry(f'wizard-eyes/totp/{name}')
        return cls(name, j[0], j[1], mail if mail else None, totp[1] if totp else None)


class SignIn:
    """One sign-in attempt. ``run()`` -> ``{'ok': bool, 'state': ..., 'reason': ...}``."""

    def __init__(self, vm: VmInput, account: Account, tessdata: str,
                 shots: Optional[Path] = None, log: Callable[[str], None] = print,
                 timeout: float = 420, unknown_for: float = 90):
        self.vm, self.account, self.tessdata = vm, account, tessdata
        self.shots, self.log = shots, log
        self.timeout, self.unknown_for = timeout, unknown_for
        self.done: Dict[str, int] = {}
        self.started = time.time()

    def shot(self, img, tag: str):
        if self.shots:
            self.shots.mkdir(parents=True, exist_ok=True)
            p = self.shots / f'{time.strftime("%H%M%S")}-{tag}.png'
            cv2.imwrite(str(p), img)
            return str(p)
        return ''

    def once(self, state: str, limit: int = 1) -> bool:
        """Whether *state*'s action may run again (each at most *limit* times:
        a screen that comes back means our input didn't work: stop, never loop)."""
        n = self.done.get(state, 0)
        if n >= limit:
            return False
        self.done[state] = n + 1
        return True

    def fill(self, screen: Screen, label: str, text: str):
        """Click the field labelled *label* (its placeholder) and type into it."""
        w = screen.find(label, last=True)
        if w is not None:
            self.vm.click(*w.centre)
            time.sleep(0.6)
        self.vm.combo('ctrl', 'a')
        self.vm.type(text)
        time.sleep(0.4)
        self.vm.key('enter')

    def run(self) -> Dict:
        last_state, since = None, time.time()
        while time.time() - self.started < self.timeout:
            img = self.vm.screen()
            screen = read_screen(img, self.tessdata)
            state = classify(img, screen)
            if state != last_state:
                self.log(f'screen: {state}')
                self.shot(img, state)
                last_state, since = state, time.time()
            if state == 'signed-in':
                return {'ok': True, 'state': state, 'character': character(img, screen)}
            if state in STOP_PHRASES:
                return {'ok': False, 'state': state, 'reason': self.reason(state, screen),
                        'screenshot': self.shot(img, 'stop-' + state)}
            if state == 'cookies':
                if not self.once(state, 2):
                    return self.stuck(img, state)
                w = screen.find('Necessary') or screen.find('Allow', last=True)
                if w is None:
                    return self.stuck(img, state, 'the cookie buttons were not found')
                self.vm.click(*w.centre)
            elif state == 'email':
                if not self.once(state):
                    return self.stuck(img, state, 'the email page came back after the email was sent')
                self.log('typing the email address')
                self.fill(screen, 'Email', self.account.email)
            elif state == 'password':
                if not self.once(state):
                    return self.stuck(img, state, 'the password page came back: not retrying a password')
                self.log('typing the password')
                self.fill(screen, 'Password', self.account.password)
            elif state == 'authenticator':
                if not self.account.totp_key:
                    return self.stuck(img, state, 'the account asks for an authenticator code and no '
                                      f'setup key is stored (wizard-eyes/totp/{self.account.name})')
                if not self.once(state):
                    return self.stuck(img, state, 'the authenticator page came back: not retrying a code')
                self.log('typing the authenticator code')
                self.fill(screen, 'Code', mailcodes.totp(self.account.totp_key))
            elif state == 'email-code':
                if not self.account.mail:
                    return self.stuck(img, state, 'a code was emailed and no mailbox is stored '
                                      f'(wizard-eyes/mail/{self.account.name})')
                if not self.once(state):
                    return self.stuck(img, state, 'the code page came back: not retrying a code')
                self.log('waiting for the code email')
                code = mailcodes.wait_for_code(*self.account.mail, since=self.started - 120,
                                               log=self.log)
                if not code:
                    return self.stuck(img, state, 'no code email arrived in 4 minutes')
                self.log('typing the emailed code')
                self.fill(screen, 'Code', code)
            elif state == 'firewall':
                return self.stuck(img, state, 'a Windows Firewall prompt is open in the VM')
            elif time.time() - since > self.unknown_for:
                return self.stuck(img, state, f'an unknown screen for {self.unknown_for:.0f} s')
            time.sleep(3)
        return {'ok': False, 'state': last_state, 'reason': f'not signed in after {self.timeout:.0f} s'}

    def reason(self, state: str, screen: Screen) -> str:
        what = {'blocked': 'a block page', 'captcha': 'a CAPTCHA / human check',
                'unusual': 'an "unusual activity" / too many attempts page',
                'wrong': 'the email / password / code was refused',
                'banned': 'the account looks banned or disabled',
                'launcher-error': 'the launcher could not log in (its own error page)'}[state]
        return f'{what}: a person must look (screen words: "{screen.text[:160]}")'

    def stuck(self, img, state: str, reason: str = '') -> Dict:
        return {'ok': False, 'state': state, 'reason': reason or f'stuck on {state}',
                'screenshot': self.shot(img, 'stuck-' + state)}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--vm', required=True)
    p.add_argument('--account', help='the account name (its credentials in Credential Manager)')
    p.add_argument('--check', action='store_true', help='only look: signed in? which character?')
    p.add_argument('--layout', default='0809', help="the guest's keyboard layout id (0809 en-GB, 0409 en-US)")
    p.add_argument('--tessdata', default=str(Path(__file__).resolve().parents[3].parent / 'tessdata'))
    p.add_argument('--shots', default=str(Path(os.environ.get('LOCALAPPDATA', '.'), 'wizard-eyes', 'signin')))
    p.add_argument('--timeout', type=float, default=420)
    a = p.parse_args(argv)
    log = lambda t: print(time.strftime('%H:%M:%S'), t, flush=True)
    with VmInput(a.vm, layout=a.layout) as vm:
        if a.check:
            result = check(vm, a.tessdata)
        else:
            if not a.account:
                p.error('--account is needed to sign in')
            account = Account.from_credentials(a.account)
            result = SignIn(vm, account, a.tessdata, Path(a.shots) / a.vm, log, a.timeout).run()
    print('RESULT ' + json.dumps(result), flush=True)
    return 0 if result['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
