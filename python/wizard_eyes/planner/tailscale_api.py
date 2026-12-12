"""The farm's Tailscale network through its API (user, 2026-12-12:
"reduce the back and forth" when someone joins).

The planner holds an OAuth client (Credential Manager
``wizard-eyes/tailscale/oauth``: user = client id, secret = client secret;
stored by the owner on the farm PC, never through the chat or a page). Its
scopes: ``auth_keys`` (tag ``tag:workstation``), ``device_invites`` and
``devices:core:read``. With it the planner makes a single-use, pre-approved
AUTH KEY tagged ``tag:workstation`` for a person's computer that joins as a
workstation (the tailnet policy lets that tag reach only the planner's port,
and this PC reach it on SSH).

SHARE INVITES of this PC (one per person's invite, single use: their own
Tailscale account accepts it and can then reach the planner, nothing else)
can't be made with an OAuth client: Tailscale answers "API access token must
be user-owned" (tried 2026-12-12). They need the owner's personal API access
token (``wizard-eyes/tailscale/api-key``, secret = the tskey-api-... key; it
runs out after at most 90 days). Without it the owner shares by hand.

Nothing here is printed or logged: the client secret, tokens and auth keys
stay in memory, an auth key goes only into the one join script it is for.
"""

import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Callable, Dict, List, Optional, Tuple

API = 'https://api.tailscale.com/api/v2'
CREDENTIAL = 'wizard-eyes/tailscale/oauth'
API_KEY_CREDENTIAL = 'wizard-eyes/tailscale/api-key'
WORKSTATION_TAG = 'tag:workstation'
INVITE_URL_START = 'https://login.tailscale.com/'


class TailscaleError(ValueError):
    pass


def _read_credential() -> Optional[Tuple[str, str]]:
    from .. import wincred
    try:
        return wincred.read_entry(CREDENTIAL)
    except OSError:
        return None


def _read_api_key() -> Optional[str]:
    from .. import wincred
    try:
        return wincred.read(API_KEY_CREDENTIAL) or None
    except OSError:
        return None


class TailscaleApi:
    """``read_credential``: () -> (client id, secret) or None (tests: a fake);
    ``read_api_key``: () -> the owner's API access token or None;
    ``opener``: urllib's ``urlopen`` (tests: a fake)."""

    def __init__(self, read_credential: Callable = _read_credential,
                 opener: Callable = urllib.request.urlopen,
                 clock: Callable = time.time,
                 read_api_key: Callable = _read_api_key):
        self._cred = read_credential
        self._api_key = read_api_key
        self._open = opener
        self._clock = clock
        self._lock = threading.Lock()
        self._token: Optional[str] = None
        self._token_until = 0.0
        self._scopes = ''
        self._status: Optional[Dict] = None
        self._status_at = 0.0

    # ------------------------------------------------------------ plumbing
    def configured(self) -> bool:
        return bool(self._cred())

    def can_share(self) -> bool:
        """Share invites can be made (the owner's API access token is stored)."""
        return bool(self._api_key())

    def _user_token(self) -> str:
        key = self._api_key()
        if not key:
            raise TailscaleError(f'no Tailscale API access token '
                                 f'({API_KEY_CREDENTIAL} in Credential Manager)')
        return key

    def _call(self, method: str, path: str, data=None, form=None,
              token: bool = True, user: bool = False):
        headers = {'Accept': 'application/json'}
        body = None
        if user:
            headers['Authorization'] = 'Bearer ' + self._user_token()
        elif token:
            headers['Authorization'] = 'Bearer ' + self._access()
        if form is not None:
            body = urllib.parse.urlencode(form).encode()
            headers['Content-Type'] = 'application/x-www-form-urlencoded'
        elif data is not None:
            body = json.dumps(data).encode()
            headers['Content-Type'] = 'application/json'
        req = urllib.request.Request(API + path, data=body, headers=headers,
                                     method=method)
        try:
            with self._open(req, timeout=20) as r:
                raw = r.read()
                return json.loads(raw) if raw.strip() else None
        except urllib.error.HTTPError as e:
            try:
                msg = json.loads(e.read()).get('message') or ''
            except (ValueError, AttributeError, OSError):
                msg = ''
            raise TailscaleError(f'Tailscale API {method} {path.split("?")[0]}'
                                 f': HTTP {e.code} {msg}'.strip()) from None
        except (urllib.error.URLError, OSError) as e:
            raise TailscaleError(f'Tailscale API not reachable: {e}') from None

    def _access(self) -> str:
        with self._lock:
            if self._token and self._clock() < self._token_until:
                return self._token
            cred = self._cred()
            if not cred:
                raise TailscaleError(
                    f'no Tailscale OAuth client ({CREDENTIAL} in Credential '
                    'Manager)')
            got = self._call('POST', '/oauth/token', token=False, form={
                'client_id': cred[0], 'client_secret': cred[1]})
            if not isinstance(got, dict) or not got.get('access_token'):
                raise TailscaleError('Tailscale gave no access token')
            self._token = got['access_token']
            self._token_until = self._clock() + max(
                60, int(got.get('expires_in') or 3600) - 120)
            self._scopes = str(got.get('scope') or '')
            return self._token

    # ------------------------------------------------------------- status
    def status(self, max_age: float = 300) -> Dict:
        """``{configured, ok, note, share}`` for the setup page (checked at
        most every ``max_age`` s; never raises). ``share``: share invites
        can be made (the API access token works)."""
        now = self._clock()
        if self._status and now - self._status_at < max_age:
            return self._status
        if not self.configured():
            st = {'configured': False, 'ok': False,
                  'note': 'no Tailscale OAuth client stored'}
        else:
            try:
                self._access()
                want = {'auth_keys', 'device_invites', 'devices:core:read'}
                have = set(self._scopes.split())
                missing = sorted(w for w in want if w not in have and not (
                    w == 'devices:core:read' and 'devices:core' in have))
                st = {'configured': True, 'ok': not missing,
                      'note': ('OAuth client works' if not missing else
                               'the OAuth client lacks: ' + ', '.join(missing))}
            except TailscaleError as e:
                st = {'configured': True, 'ok': False, 'note': str(e)}
        st['share'], st['share_note'] = False, 'no API access token stored'
        if self.can_share():
            try:
                self._call('GET', '/tailnet/-/devices?fields=default', user=True)
                st['share'], st['share_note'] = True, 'API access token works'
            except TailscaleError as e:
                st['share_note'] = f'API access token: {e}'
        self._status, self._status_at = st, now
        return st

    # ------------------------------------------------------------ devices
    def devices(self) -> List[Dict]:
        got = self._call('GET', '/tailnet/-/devices') or {}
        return list(got.get('devices') or [])

    def device_by_ip(self, ip: str) -> Dict:
        for d in self.devices():
            if ip in (d.get('addresses') or []):
                return d
        raise TailscaleError(f'no device with address {ip} on the tailnet')

    @staticmethod
    def dns_suffix(device: Dict) -> str:
        """'tail1234.ts.net' from a device's name 'motherbear.tail1234.ts.net'."""
        name = str(device.get('name') or '').rstrip('.')
        return name.split('.', 1)[1] if '.' in name else ''

    # ------------------------------------------------------ share invites
    def share_invite(self, device_id: str) -> Dict:
        """A single-use invite to share ``device_id``: ``{id, url}``."""
        got = self._call('POST', f'/device/{urllib.parse.quote(device_id)}'
                         '/device-invites', user=True,
                         data=[{'multiUse': False, 'allowExitNode': False}])
        inv = got[0] if isinstance(got, list) and got else got
        url = str((inv or {}).get('inviteUrl') or '')
        if not (inv and inv.get('id') and url.startswith(INVITE_URL_START)):
            raise TailscaleError('Tailscale made no share invite')
        return {'id': str(inv['id']), 'url': url}

    def drop_share_invite(self, invite_id: str) -> bool:
        """Delete a share invite nobody accepted (an accepted one stays: the
        share itself is removed in the admin console). True if deleted."""
        path = f'/device-invites/{urllib.parse.quote(str(invite_id))}'
        try:
            inv = self._call('GET', path, user=True) or {}
        except TailscaleError:
            return False
        if inv.get('accepted'):
            return False
        try:
            self._call('DELETE', path, user=True)
            return True
        except TailscaleError:
            return False

    # ----------------------------------------------------------- auth keys
    def workstation_key(self, hours: float = 1,
                        description: str = 'workstation-join') -> Dict:
        """A single-use, pre-approved auth key tagged ``tag:workstation``:
        ``{id, key}`` (the key: into the join script only)."""
        got = self._call('POST', '/tailnet/-/keys', data={
            'capabilities': {'devices': {'create': {
                'reusable': False, 'ephemeral': False, 'preauthorized': True,
                'tags': [WORKSTATION_TAG]}}},
            'expirySeconds': int(hours * 3600),
            'description': description[:50]})
        if not isinstance(got, dict) or not got.get('key') or not got.get('id'):
            raise TailscaleError('Tailscale made no auth key')
        return {'id': str(got['id']), 'key': str(got['key'])}

    def drop_key(self, key_id: str) -> bool:
        try:
            self._call('DELETE', f'/tailnet/-/keys/{urllib.parse.quote(str(key_id))}')
            return True
        except TailscaleError:
            return False
