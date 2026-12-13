"""Hand play in the planner page (user, 2026-12-12: "Play by hand on this
phone"): the browser's VNC viewer (noVNC, ``novnc/``) talks to a VM's VNC
server through the planner. A remote VM (:class:`ServerLink`) or one of this
PC's VirtualBox VMs (:class:`LocalLink`, user 2026-12-13: x11vnc in the VM,
reached through its NAT port forward, botfarm lib Enable-GuestVnc).

The planner opens the VNC connection itself (``ssh -W`` to the VM's host,
Lima forwards the VM's x11vnc to the host's 127.0.0.1:5901), logs in with the
VM's VNC password (Credential Manager, never sent to the browser), and then
offers the browser a VNC server with no password of its own: the page key /
a person's key on the websocket is the login. From there the bytes are
relayed as they are.
"""
import asyncio
import os
import subprocess
import threading
from typing import Callable, List, Optional

RFB_VERSION = b'RFB 003.008\n'
HOST_VNC = '127.0.0.1:5901'


class VncError(Exception):
    pass


# --------------------------------------------------------------------------
# DES (one block, for the VNC password's challenge only: classic VNC auth)
# --------------------------------------------------------------------------

_PC1 = [57, 49, 41, 33, 25, 17, 9, 1, 58, 50, 42, 34, 26, 18, 10, 2, 59, 51,
        43, 35, 27, 19, 11, 3, 60, 52, 44, 36, 63, 55, 47, 39, 31, 23, 15, 7,
        62, 54, 46, 38, 30, 22, 14, 6, 61, 53, 45, 37, 29, 21, 13, 5, 28, 20,
        12, 4]
_PC2 = [14, 17, 11, 24, 1, 5, 3, 28, 15, 6, 21, 10, 23, 19, 12, 4, 26, 8, 16,
        7, 27, 20, 13, 2, 41, 52, 31, 37, 47, 55, 30, 40, 51, 45, 33, 48, 44,
        49, 39, 56, 34, 53, 46, 42, 50, 36, 29, 32]
_SHIFTS = [1, 1, 2, 2, 2, 2, 2, 2, 1, 2, 2, 2, 2, 2, 2, 1]
_IP = [58, 50, 42, 34, 26, 18, 10, 2, 60, 52, 44, 36, 28, 20, 12, 4, 62, 54,
       46, 38, 30, 22, 14, 6, 64, 56, 48, 40, 32, 24, 16, 8, 57, 49, 41, 33,
       25, 17, 9, 1, 59, 51, 43, 35, 27, 19, 11, 3, 61, 53, 45, 37, 29, 21,
       13, 5, 63, 55, 47, 39, 31, 23, 15, 7]
_FP = [40, 8, 48, 16, 56, 24, 64, 32, 39, 7, 47, 15, 55, 23, 63, 31, 38, 6,
       46, 14, 54, 22, 62, 30, 37, 5, 45, 13, 53, 21, 61, 29, 36, 4, 44, 12,
       52, 20, 60, 28, 35, 3, 43, 11, 51, 19, 59, 27, 34, 2, 42, 10, 50, 18,
       58, 26, 33, 1, 41, 9, 49, 17, 57, 25]
_E = [32, 1, 2, 3, 4, 5, 4, 5, 6, 7, 8, 9, 8, 9, 10, 11, 12, 13, 12, 13, 14,
      15, 16, 17, 16, 17, 18, 19, 20, 21, 20, 21, 22, 23, 24, 25, 24, 25, 26,
      27, 28, 29, 28, 29, 30, 31, 32, 1]
_P = [16, 7, 20, 21, 29, 12, 28, 17, 1, 15, 23, 26, 5, 18, 31, 10, 2, 8, 24,
      14, 32, 27, 3, 9, 19, 13, 30, 6, 22, 11, 4, 25]
_S = [
    [14, 4, 13, 1, 2, 15, 11, 8, 3, 10, 6, 12, 5, 9, 0, 7,
     0, 15, 7, 4, 14, 2, 13, 1, 10, 6, 12, 11, 9, 5, 3, 8,
     4, 1, 14, 8, 13, 6, 2, 11, 15, 12, 9, 7, 3, 10, 5, 0,
     15, 12, 8, 2, 4, 9, 1, 7, 5, 11, 3, 14, 10, 0, 6, 13],
    [15, 1, 8, 14, 6, 11, 3, 4, 9, 7, 2, 13, 12, 0, 5, 10,
     3, 13, 4, 7, 15, 2, 8, 14, 12, 0, 1, 10, 6, 9, 11, 5,
     0, 14, 7, 11, 10, 4, 13, 1, 5, 8, 12, 6, 9, 3, 2, 15,
     13, 8, 10, 1, 3, 15, 4, 2, 11, 6, 7, 12, 0, 5, 14, 9],
    [10, 0, 9, 14, 6, 3, 15, 5, 1, 13, 12, 7, 11, 4, 2, 8,
     13, 7, 0, 9, 3, 4, 6, 10, 2, 8, 5, 14, 12, 11, 15, 1,
     13, 6, 4, 9, 8, 15, 3, 0, 11, 1, 2, 12, 5, 10, 14, 7,
     1, 10, 13, 0, 6, 9, 8, 7, 4, 15, 14, 3, 11, 5, 2, 12],
    [7, 13, 14, 3, 0, 6, 9, 10, 1, 2, 8, 5, 11, 12, 4, 15,
     13, 8, 11, 5, 6, 15, 0, 3, 4, 7, 2, 12, 1, 10, 14, 9,
     10, 6, 9, 0, 12, 11, 7, 13, 15, 1, 3, 14, 5, 2, 8, 4,
     3, 15, 0, 6, 10, 1, 13, 8, 9, 4, 5, 11, 12, 7, 2, 14],
    [2, 12, 4, 1, 7, 10, 11, 6, 8, 5, 3, 15, 13, 0, 14, 9,
     14, 11, 2, 12, 4, 7, 13, 1, 5, 0, 15, 10, 3, 9, 8, 6,
     4, 2, 1, 11, 10, 13, 7, 8, 15, 9, 12, 5, 6, 3, 0, 14,
     11, 8, 12, 7, 1, 14, 2, 13, 6, 15, 0, 9, 10, 4, 5, 3],
    [12, 1, 10, 15, 9, 2, 6, 8, 0, 13, 3, 4, 14, 7, 5, 11,
     10, 15, 4, 2, 7, 12, 9, 5, 6, 1, 13, 14, 0, 11, 3, 8,
     9, 14, 15, 5, 2, 8, 12, 3, 7, 0, 4, 10, 1, 13, 11, 6,
     4, 3, 2, 12, 9, 5, 15, 10, 11, 14, 1, 7, 6, 0, 8, 13],
    [4, 11, 2, 14, 15, 0, 8, 13, 3, 12, 9, 7, 5, 10, 6, 1,
     13, 0, 11, 7, 4, 9, 1, 10, 14, 3, 5, 12, 2, 15, 8, 6,
     1, 4, 11, 13, 12, 3, 7, 14, 10, 15, 6, 8, 0, 5, 9, 2,
     6, 11, 13, 8, 1, 4, 10, 7, 9, 5, 0, 15, 14, 2, 3, 12],
    [13, 2, 8, 4, 6, 15, 11, 1, 10, 9, 3, 14, 5, 0, 12, 7,
     1, 15, 13, 8, 10, 3, 7, 4, 12, 5, 6, 11, 0, 14, 9, 2,
     7, 11, 4, 1, 9, 12, 14, 2, 0, 6, 10, 13, 15, 3, 5, 8,
     2, 1, 14, 7, 4, 10, 8, 13, 15, 12, 9, 0, 3, 5, 6, 11]]


def _perm(value: int, table: List[int], width: int) -> int:
    out = 0
    for pos in table:
        out = (out << 1) | ((value >> (width - pos)) & 1)
    return out


def des_encrypt(key: bytes, block: bytes) -> bytes:
    """One 8-byte block, DES (ECB)."""
    k = _perm(int.from_bytes(key, 'big'), _PC1, 64)
    c, d = k >> 28, k & 0xFFFFFFF
    subkeys = []
    for s in _SHIFTS:
        c = ((c << s) | (c >> (28 - s))) & 0xFFFFFFF
        d = ((d << s) | (d >> (28 - s))) & 0xFFFFFFF
        subkeys.append(_perm((c << 28) | d, _PC2, 56))
    v = _perm(int.from_bytes(block, 'big'), _IP, 64)
    left, right = v >> 32, v & 0xFFFFFFFF
    for sk in subkeys:
        x = _perm(right, _E, 32) ^ sk
        out = 0
        for i in range(8):
            six = (x >> (42 - 6 * i)) & 0x3F
            row = ((six & 0x20) >> 4) | (six & 1)
            out = (out << 4) | _S[i][row * 16 + ((six >> 1) & 0xF)]
        left, right = right, left ^ _perm(out, _P, 32)
    return _perm((right << 32) | left, _FP, 64).to_bytes(8, 'big')


def vnc_response(password: str, challenge: bytes) -> bytes:
    """VNC authentication's answer: the challenge DES-encrypted with the
    password (8 bytes at most, each byte's bits reversed: VNC's quirk)."""
    raw = password.encode('latin-1')[:8].ljust(8, b'\0')
    key = bytes(int(f'{b:08b}'[::-1], 2) for b in raw)
    return des_encrypt(key, challenge[:8]) + des_encrypt(key, challenge[8:16])


# --------------------------------------------------------------------------
# the VM's VNC server, through ssh -W
# --------------------------------------------------------------------------

class ServerLink:
    """A logged-in VNC connection to a remote VM (its host's
    ``HOST_VNC``, ``ssh -W``): after :meth:`login`, raw RFB from
    ServerInit on. ``popen`` for tests."""

    def __init__(self, host: dict, popen: Callable = subprocess.Popen):
        from pathlib import Path
        key = str(host.get('key') or '')
        if key and not os.path.isabs(key):
            key = str(Path.home() / '.ssh' / key)
        self.proc = popen(
            ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
             '-o', 'ServerAliveInterval=15', '-i', key, '-W', HOST_VNC,
             str(host['ssh'])],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, bufsize=0,
            creationflags=0x08000000 if os.name == 'nt' else 0)

    def recv(self, n: int) -> bytes:
        return self.proc.stdout.read(n)

    def read(self, n: int) -> bytes:
        out = b''
        while len(out) < n:
            got = self.recv(n - len(out))
            if not got:
                raise VncError('the VM closed the connection')
            out += got
        return out

    def read_some(self) -> bytes:
        return self.proc.stdout.read1(65536) if hasattr(
            self.proc.stdout, 'read1') else os.read(
            self.proc.stdout.fileno(), 65536)

    def write(self, data: bytes):
        self.proc.stdin.write(data)
        self.proc.stdin.flush()

    def login(self, password: str):
        """RFB 3.8 with VNC authentication, up to (not including) ClientInit."""
        version = self.read(12)
        if not version.startswith(b'RFB '):
            raise VncError('not a VNC server')
        self.write(RFB_VERSION)
        n = self.read(1)[0]
        if n == 0:
            raise VncError('the VM refused: '
                           + self.read(int.from_bytes(self.read(4), 'big'))
                           .decode('utf-8', 'replace'))
        types = self.read(n)
        if 2 not in types:
            raise VncError('the VM offers no VNC password login')
        self.write(b'\x02')
        self.write(vnc_response(password, self.read(16)))
        if int.from_bytes(self.read(4), 'big') != 0:
            raise VncError('the VM refused the VNC password')

    def close(self):
        try:
            self.proc.kill()
        except OSError:
            pass


LOCAL_RULE = 'we-vnc'


def local_port(vm: str, run: Callable = subprocess.run) -> Optional[int]:
    """The port on this PC's 127.0.0.1 forwarded to a VirtualBox VM's VNC
    (its NAT rule ``LOCAL_RULE``, made by Enable-GuestVnc), or None."""
    import re
    from .identity import _vboxmanage
    try:
        r = run([_vboxmanage(), 'showvminfo', vm, '--machinereadable'],
                capture_output=True, text=True, timeout=30,
                creationflags=0x08000000 if os.name == 'nt' else 0)
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r'^Forwarding\(\d+\)="' + LOCAL_RULE
                  + r',tcp,127\.0\.0\.1,(\d+),', r.stdout or '', re.M)
    return int(m.group(1)) if m else None


class LocalLink(ServerLink):
    """A logged-in VNC connection to one of this PC's VirtualBox VMs: a plain
    socket to its forwarded port (``local_port``)."""

    def __init__(self, port: int, connect: Callable = None):
        import socket
        self.sock = (connect or socket.create_connection)(
            ('127.0.0.1', int(port)), 10)
        self.sock.settimeout(None)

    def recv(self, n: int) -> bytes:
        return self.sock.recv(n)

    def read_some(self) -> bytes:
        return self.sock.recv(65536)

    def write(self, data: bytes):
        self.sock.sendall(data)

    def close(self):
        try:
            self.sock.close()
        except OSError:
            pass


# --------------------------------------------------------------------------
# the browser's side (a websocket)
# --------------------------------------------------------------------------

async def bridge(ws, link: ServerLink):
    """Be a password-less VNC server to the browser, then relay. ``ws``: an
    accepted Starlette WebSocket; ``link``: logged in."""
    buf = bytearray()

    async def need(n: int) -> bytes:
        while len(buf) < n:
            buf.extend(await ws.receive_bytes())
        out = bytes(buf[:n])
        del buf[:n]
        return out

    await ws.send_bytes(RFB_VERSION)
    await need(12)                          # (its version: 3.8 from noVNC)
    await ws.send_bytes(b'\x01\x01')        # one security type: None
    if (await need(1)) != b'\x01':
        raise VncError('the browser chose another login')
    await ws.send_bytes(b'\x00\x00\x00\x00')   # SecurityResult OK
    loop = asyncio.get_running_loop()
    if buf:                                 # (ClientInit, if it came along)
        await loop.run_in_executor(None, link.write, bytes(buf))
        buf.clear()
    done = asyncio.Event()

    def pump():                             # VM -> browser, in a thread
        try:
            while True:
                data = link.read_some()
                if not data:
                    break
                asyncio.run_coroutine_threadsafe(ws.send_bytes(data),
                                                 loop).result(30)
        except Exception:
            pass
        finally:
            loop.call_soon_threadsafe(done.set)

    threading.Thread(target=pump, daemon=True, name='vnc-pump').start()

    async def upstream():                   # browser -> VM
        while True:
            data = await ws.receive_bytes()
            await loop.run_in_executor(None, link.write, data)

    up = asyncio.ensure_future(upstream())
    waiter = asyncio.ensure_future(done.wait())
    try:
        await asyncio.wait({up, waiter}, return_when=asyncio.FIRST_COMPLETED)
    finally:
        up.cancel()
        waiter.cancel()
        link.close()
