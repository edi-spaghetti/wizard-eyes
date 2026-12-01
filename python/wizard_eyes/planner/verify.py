"""Live checks of credentials before they are kept or used (user, 2026-12-01:
"on submitting the credentials there should be a check that they're correct;
before anything else can happen they should be rejected if they're not, so the
VM provisioning cannot begin until all prerequisites are met").

Each check answers ``None`` (works) or a short reason, never the secret. One
that can't be checked from here (no answer, no network) is a reason too: the
setup doesn't go ahead on a credential nobody has seen work.

What can be checked live:

- ``r2``: a signed read of the bucket's ``manifest.json`` (what the engine and
  the VMs read), stdlib SigV4, so the planner venv needs no boto3
- ``telegram``: ``getMe``
- ``mail`` (a game account's mailbox, for the Jagex codes; ``gmail`` is the
  old single one): an IMAP login with the (app) password

Not checked live: Jagex logins (a scripted login attempt is exactly what the
farm must not do; the launcher sign-in checks them), WireGuard configs (only
a tunnel proves them: the VPN step does, with its exit address check).
"""
import datetime
import hashlib
import hmac
import imaplib
import json
import re
import socket
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, Iterable, List, Optional

TIMEOUT = 15
LIVE_KINDS = ('r2', 'telegram', 'gmail', 'mail')
R2_PROBE = 'manifest.json'
EMPTY_SHA256 = hashlib.sha256(b'').hexdigest()


# --------------------------------------------------------------------------
# R2 (S3 API, SigV4)
# --------------------------------------------------------------------------

def _sign(key: bytes, msg: str) -> bytes:
    return hmac.new(key, msg.encode(), hashlib.sha256).digest()


def r2_request(account_id: str, bucket: str, key_id: str, secret: str,
               obj: str = R2_PROBE, now: Optional[datetime.datetime] = None
               ) -> urllib.request.Request:
    """A signed ``GET`` of the object's first byte."""
    host = f'{account_id}.r2.cloudflarestorage.com'
    path = '/' + urllib.parse.quote(f'{bucket}/{obj}')
    now = now or datetime.datetime.now(datetime.timezone.utc)
    amz_date = now.strftime('%Y%m%dT%H%M%SZ')
    day = amz_date[:8]
    headers = {'host': host, 'range': 'bytes=0-0',
               'x-amz-content-sha256': EMPTY_SHA256, 'x-amz-date': amz_date}
    names = sorted(headers)
    canonical = '\n'.join(['GET', path, '',
                           ''.join(f'{n}:{headers[n]}\n' for n in names),
                           ';'.join(names), EMPTY_SHA256])
    scope = f'{day}/auto/s3/aws4_request'
    to_sign = '\n'.join(['AWS4-HMAC-SHA256', amz_date, scope,
                         hashlib.sha256(canonical.encode()).hexdigest()])
    k = _sign(('AWS4' + secret).encode(), day)
    for part in ('auto', 's3', 'aws4_request'):
        k = _sign(k, part)
    signature = hmac.new(k, to_sign.encode(), hashlib.sha256).hexdigest()
    headers['authorization'] = (
        f'AWS4-HMAC-SHA256 Credential={key_id}/{scope}, '
        f'SignedHeaders={";".join(names)}, Signature={signature}')
    return urllib.request.Request(f'https://{host}{path}',
                                  headers={k: v for k, v in headers.items() if k != 'host'})


def _s3_code(body: bytes) -> str:
    m = re.search(rb'<Code>([^<]+)</Code>', body or b'')
    return m.group(1).decode() if m else ''


def check_r2(account_id: str, bucket: str, key_id: str, secret: str) -> Optional[str]:
    req = r2_request(account_id, bucket, key_id, secret.strip())
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT):
            return None
    except urllib.error.HTTPError as e:
        code = _s3_code(e.read())
        if e.code == 404 and code == 'NoSuchKey':
            return None             # the keys work; the bucket just has no manifest yet
        if code == 'NoSuchBucket':
            return f'R2 has no bucket "{bucket}" in that account'
        if e.code in (401, 403) or code in ('InvalidAccessKeyId', 'SignatureDoesNotMatch',
                                            'AccessDenied', 'Unauthorized'):
            return (f'R2 refused the keys ({code or e.code}): check the access key ID and secret, '
                    'and that the token may read this bucket')
        return f'R2 answered {e.code} {code}'.strip()
    except (ssl.SSLError, socket.gaierror) as e:
        return (f'no R2 account "{account_id}" (the account ID is 32 hex characters: '
                f'Cloudflare dashboard > R2, right-hand side): {e.__class__.__name__}')
    except urllib.error.URLError as e:
        if isinstance(e.reason, (ssl.SSLError, socket.gaierror)):
            return (f'no R2 account "{account_id}" (the account ID is 32 hex characters: '
                    'Cloudflare dashboard > R2, right-hand side)')
        return f'could not check R2 (no answer: {e.reason})'
    except (OSError, ValueError) as e:
        return f'could not check R2 ({e.__class__.__name__}: {e})'


# --------------------------------------------------------------------------
# Telegram, mail
# --------------------------------------------------------------------------

def check_telegram(token: str) -> Optional[str]:
    url = f'https://api.telegram.org/bot{token.strip()}/getMe'
    try:
        with urllib.request.urlopen(url, timeout=TIMEOUT) as r:
            ok = json.load(r).get('ok')
        return None if ok else 'Telegram did not accept the token'
    except urllib.error.HTTPError as e:
        return 'Telegram refused the token' if e.code in (401, 404) else f'Telegram answered {e.code}'
    except (OSError, ValueError) as e:
        return f'could not check with Telegram ({e.__class__.__name__})'


IMAP_HOSTS = {
    'gmail.com': 'imap.gmail.com', 'googlemail.com': 'imap.gmail.com',
    'outlook.com': 'outlook.office365.com', 'hotmail.com': 'outlook.office365.com',
    'hotmail.co.uk': 'outlook.office365.com', 'live.com': 'outlook.office365.com',
    'live.co.uk': 'outlook.office365.com',
    'yahoo.com': 'imap.mail.yahoo.com', 'yahoo.co.uk': 'imap.mail.yahoo.com',
    'gmx.com': 'imap.gmx.com', 'gmx.co.uk': 'imap.gmx.com',
    'icloud.com': 'imap.mail.me.com', 'me.com': 'imap.mail.me.com',
    'aol.com': 'imap.aol.com', 'zoho.com': 'imap.zoho.com',
}


def mail_host(address: str) -> str:
    """The IMAP server of an address (well-known providers, else imap.<domain>)."""
    domain = address.strip().rsplit('@', 1)[-1].lower()
    return IMAP_HOSTS.get(domain, f'imap.{domain}')


def check_mail(address: str, app_password: str) -> Optional[str]:
    host = mail_host(address)
    try:
        m = imaplib.IMAP4_SSL(host, timeout=TIMEOUT)
    except (OSError, imaplib.IMAP4.error) as e:
        return f'could not reach {host} ({e.__class__.__name__})'
    try:
        m.login(address.strip(), re.sub(r'\s', '', app_password))
        return None
    except imaplib.IMAP4.error:
        return (f'{host} refused the address / password (IMAP on? Gmail / Outlook / Yahoo need an '
                'app password, not the normal one)')
    except OSError as e:
        return f'could not check with {host} ({e.__class__.__name__})'
    finally:
        try:
            m.logout()
        except Exception:
            pass


# --------------------------------------------------------------------------
# dispatch + the gate before a setup run
# --------------------------------------------------------------------------

def check_live(kind: str, user: str, secret: str) -> Optional[str]:
    """``None`` when the credential works (or *kind* has no live check)."""
    if kind == 'r2':
        account_id, bucket, key_id = user.strip().split('/')
        return check_r2(account_id, bucket, key_id, secret)
    if kind == 'telegram':
        return check_telegram(secret)
    if kind in ('gmail', 'mail'):
        return check_mail(user, secret)
    return None


class Cache:
    """Remembers credentials seen working (by a hash, never the value) for a
    while, so the page's refreshes don't hit the services every time."""

    def __init__(self, ttl: float = 600):
        self.ttl = ttl
        self.good: Dict[str, float] = {}

    @staticmethod
    def _key(kind: str, user: str, secret: str) -> str:
        return hashlib.sha256(f'{kind}\0{user}\0{secret}'.encode()).hexdigest()

    def check(self, kind: str, user: str, secret: str) -> Optional[str]:
        k = self._key(kind, user, secret)
        if time.time() - self.good.get(k, 0) < self.ttl:
            return None
        why = check_live(kind, user, secret)
        if why is None:
            self.good[k] = time.time()
        else:
            self.good.pop(k, None)
        return why


def engine_r2(engine: Path) -> Optional[Dict]:
    """The R2 read config the engine (and every VM it provisions) uses."""
    try:
        with open(Path(engine, 'config', 'assets.local.json'), encoding='utf-8-sig') as f:
            cfg = json.load(f)
    except (OSError, ValueError):
        return None
    r2 = cfg.get('r2') if cfg.get('backend') == 'r2' else None
    return r2 if isinstance(r2, dict) else None


def write_engine_r2(engine: Path, account_id: str, bucket: str, key_id: str, secret: str) -> bool:
    """Put new R2 read values into an EXISTING config\\assets.local.json (the
    engine step only writes it when it's missing, so a corrected credential
    would otherwise never reach it). Other keys (e.g. r2_publish) are kept."""
    path = Path(engine, 'config', 'assets.local.json')
    if not path.is_file():
        return False
    with open(path, encoding='utf-8-sig') as f:
        cfg = json.load(f)
    cfg['backend'] = 'r2'
    cfg['r2'] = {'account_id': account_id, 'bucket': bucket,
                 'access_key_id': key_id, 'secret_access_key': secret.strip()}
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(cfg, indent=2), encoding='utf-8')
    tmp.replace(path)
    return True


def gate(secrets: Iterable[Dict], read_entry, engine: Path,
         cache: Optional[Cache] = None) -> List[str]:
    """What stops a setup run: credentials the farm needs that are missing,
    known bad, or don't work when tried. *secrets* = the page's list
    (secrets.ps1 -Json), *read_entry(target)* -> (user, secret) or None."""
    cache = cache or Cache(ttl=0)
    problems = []
    for s in secrets:
        state, kind, target = s.get('state'), s.get('kind'), s.get('target', '')
        label = s.get('for') or target
        if s.get('stage'):
            continue            # asked for at its own setup step (a role's new mailbox, its account)
        if state in ('missing', 'bad'):
            if kind == 'vm-password':
                continue            # made by the first VM build
            problems.append(f'{label}: {state}' + (f' ({s["note"]})' if s.get('note') else ''))
            continue
        if kind not in LIVE_KINDS or state != 'ok':
            continue
        entry = read_entry(target)
        if entry:
            user, secret = entry
            if kind == 'telegram':
                user = 'bot'
            why = cache.check(kind, user, secret)
            if why:
                problems.append(f'{label}: {why}')
        if kind == 'r2':
            r2 = engine_r2(engine)
            if r2:
                try:
                    why = cache.check('r2', '/'.join([r2['account_id'], r2['bucket'],
                                                      r2['access_key_id']]),
                                      r2['secret_access_key'])
                except (KeyError, TypeError):
                    why = 'incomplete'
                if why:
                    problems.append(f'{label}, config\\assets.local.json (what the VMs get): {why}')
    return problems
