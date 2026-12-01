"""Codes the Jagex sign-in sends by email, read from the game account's own
mailbox over IMAP (Credential Manager ``wizard-eyes/mail/<account>``: user =
address, secret = app password), and authenticator (TOTP) codes computed
from the account's setup key (``wizard-eyes/totp/<account>``). Neither the
password, the key nor a code is ever logged.
"""
import base64
import email
import email.utils
import hashlib
import hmac
import imaplib
import re
import struct
import time
from email.header import decode_header, make_header
from typing import Optional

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
CODE = re.compile(r'(?<![\w-])([0-9]{6}|[A-Z0-9]{6,8})(?![\w-])')


def mail_host(address: str) -> str:
    domain = address.strip().rsplit('@', 1)[-1].lower()
    return IMAP_HOSTS.get(domain, f'imap.{domain}')


def totp(key: str, at: Optional[float] = None, digits: int = 6, step: int = 30) -> str:
    """RFC 6238 code for a base32 setup key."""
    k = re.sub(r'[\s-]', '', key).upper()
    k += '=' * (-len(k) % 8)
    counter = int((time.time() if at is None else at) // step)
    mac = hmac.new(base64.b32decode(k), struct.pack('>Q', counter), hashlib.sha1).digest()
    o = mac[-1] & 0x0F
    n = (struct.unpack('>I', mac[o:o + 4])[0] & 0x7FFFFFFF) % (10 ** digits)
    return str(n).zfill(digits)


def _text(msg) -> str:
    parts = []
    for part in msg.walk():
        if part.get_content_type() in ('text/plain', 'text/html'):
            try:
                parts.append(part.get_payload(decode=True).decode(
                    part.get_content_charset() or 'utf-8', 'replace'))
            except (AttributeError, LookupError):
                pass
    text = ' '.join(parts)
    text = re.sub(r'<style.*?</style>|<script.*?</script>', ' ', text, flags=re.S | re.I)
    return re.sub(r'<[^>]+>|&nbsp;', ' ', text)


def find_code(subject: str, body: str) -> Optional[str]:
    """The code in a Jagex email: prefer one next to the word 'code'."""
    for text in (subject, body):
        m = re.search(r'code[^A-Za-z0-9]{0,40}' + CODE.pattern, text, re.I)
        if m:
            return m.group(1)
    for text in (subject, body):
        for m in CODE.finditer(text):
            c = m.group(1)
            if c.isdigit() or (any(ch.isdigit() for ch in c) and any(ch.isalpha() for ch in c)):
                return c
    return None


def wait_for_code(address: str, password: str, since: float, timeout: float = 240,
                  sender: str = 'jagex', poll: float = 10, log=None) -> Optional[str]:
    """Wait for a new email from *sender* sent after *since* (epoch) and
    return its code, or None after *timeout*."""
    end = time.time() + timeout
    host = mail_host(address)
    while time.time() < end:
        try:
            m = imaplib.IMAP4_SSL(host, timeout=30)
            try:
                m.login(address.strip(), re.sub(r'\s', '', password))
                m.select('INBOX', readonly=True)
                day = time.strftime('%d-%b-%Y', time.gmtime(since - 86400))
                ok, data = m.search(None, f'(SINCE {day} FROM "{sender}")')
                ids = data[0].split() if ok == 'OK' and data and data[0] else []
                for mid in reversed(ids[-10:]):
                    ok, raw = m.fetch(mid, '(RFC822)')
                    if ok != 'OK' or not raw or not isinstance(raw[0], tuple):
                        continue
                    msg = email.message_from_bytes(raw[0][1])
                    sent = email.utils.parsedate_to_datetime(msg.get('Date')).timestamp() \
                        if msg.get('Date') else 0
                    if sent < since - 60:
                        continue
                    subject = str(make_header(decode_header(msg.get('Subject', ''))))
                    code = find_code(subject, _text(msg))
                    if code:
                        if log:
                            log(f'code email found ("{subject[:60]}")')
                        return code
            finally:
                try:
                    m.logout()
                except Exception:
                    pass
        except (OSError, imaplib.IMAP4.error) as e:
            if log:
                log(f'mailbox: {e.__class__.__name__}')
        time.sleep(poll)
    return None
