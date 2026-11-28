"""Windows Credential Manager: generic credentials, as the botfarm's
PowerShell keeps them (``Set-StoredSecret`` / ``Get-StoredSecret`` in
``botfarm\\lib\\BotFarm.psm1``): the secret is UTF-16 text in the
credential's blob, kept for this Windows user on this PC.

Never print or log what :func:`read` returns.
"""
import ctypes
import sys
from typing import Optional, Tuple

CRED_TYPE_GENERIC = 1
CRED_PERSIST_LOCAL_MACHINE = 2
ERROR_NOT_FOUND = 1168
MAX_BLOB = 2560


class _Credential(ctypes.Structure):
    _fields_ = [('Flags', ctypes.c_uint32), ('Type', ctypes.c_uint32),
                ('TargetName', ctypes.c_wchar_p),
                ('Comment', ctypes.c_wchar_p),
                ('LastWritten', ctypes.c_uint64),
                ('CredentialBlobSize', ctypes.c_uint32),
                ('CredentialBlob', ctypes.POINTER(ctypes.c_char)),
                ('Persist', ctypes.c_uint32),
                ('AttributeCount', ctypes.c_uint32),
                ('Attributes', ctypes.c_void_p),
                ('TargetAlias', ctypes.c_wchar_p),
                ('UserName', ctypes.c_wchar_p)]


def _api():
    if sys.platform != 'win32':
        raise OSError('Credential Manager is Windows only')
    advapi = ctypes.WinDLL('advapi32', use_last_error=True)
    advapi.CredReadW.argtypes = [ctypes.c_wchar_p, ctypes.c_uint32,
                                 ctypes.c_uint32,
                                 ctypes.POINTER(ctypes.POINTER(_Credential))]
    advapi.CredReadW.restype = ctypes.c_bool
    advapi.CredWriteW.argtypes = [ctypes.POINTER(_Credential),
                                  ctypes.c_uint32]
    advapi.CredWriteW.restype = ctypes.c_bool
    advapi.CredDeleteW.argtypes = [ctypes.c_wchar_p, ctypes.c_uint32,
                                   ctypes.c_uint32]
    advapi.CredDeleteW.restype = ctypes.c_bool
    advapi.CredFree.argtypes = [ctypes.c_void_p]
    advapi.CredFree.restype = None
    return advapi


def read_entry(target: str) -> Optional[Tuple[str, str]]:
    """``(user, secret)`` of a generic credential, or None if there's none."""
    api = _api()
    p = ctypes.POINTER(_Credential)()
    if not api.CredReadW(target, CRED_TYPE_GENERIC, 0, ctypes.byref(p)):
        err = ctypes.get_last_error()
        if err == ERROR_NOT_FOUND:
            return None
        raise ctypes.WinError(err)
    try:
        c = p.contents
        raw = ctypes.string_at(c.CredentialBlob, c.CredentialBlobSize)
        return c.UserName or '', raw.decode('utf-16-le')
    finally:
        api.CredFree(p)


def read(target: str) -> Optional[str]:
    """A generic credential's secret, or None."""
    entry = read_entry(target)
    return entry[1] if entry else None


def write(target: str, secret: str, user: str = 'wizard-eyes'):
    """Store (or replace) a generic credential."""
    blob = secret.encode('utf-16-le')
    if len(blob) > MAX_BLOB:
        raise ValueError(f'secret too long for Credential Manager '
                         f'({len(blob)} bytes)')
    buf = ctypes.create_string_buffer(blob, len(blob))
    c = _Credential(Type=CRED_TYPE_GENERIC, TargetName=target,
                    UserName=user, Persist=CRED_PERSIST_LOCAL_MACHINE,
                    CredentialBlobSize=len(blob),
                    CredentialBlob=ctypes.cast(
                        buf, ctypes.POINTER(ctypes.c_char)))
    if not _api().CredWriteW(ctypes.byref(c), 0):
        raise ctypes.WinError(ctypes.get_last_error())


def delete(target: str) -> bool:
    """Remove a generic credential; False if there was none."""
    if _api().CredDeleteW(target, CRED_TYPE_GENERIC, 0):
        return True
    err = ctypes.get_last_error()
    if err == ERROR_NOT_FOUND:
        return False
    raise ctypes.WinError(err)
