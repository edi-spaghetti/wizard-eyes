"""The planner's VNC links (planner/vnc.py): this PC's VirtualBox VMs
(user, 2026-12-13: play on the phone for motherbear's VMs too)."""
import socket
import threading
import types
import unittest

from wizard_eyes.planner import vnc


class TestLocalVnc(unittest.TestCase):

    def test_local_port_is_the_vms_we_vnc_forward(self):
        out = ('name="wizard-eyes-vm12"\n'
               'Forwarding(0)="ssh,tcp,127.0.0.1,2222,,22"\n'
               'Forwarding(1)="we-vnc,tcp,127.0.0.1,15912,,5901"\n')
        run = lambda *a, **k: types.SimpleNamespace(stdout=out)
        self.assertEqual(vnc.local_port('wizard-eyes-vm12', run), 15912)
        none = lambda *a, **k: types.SimpleNamespace(stdout='name="x"\n')
        self.assertIsNone(vnc.local_port('x', none))

        def fails(*a, **k):
            raise OSError('no VirtualBox')
        self.assertIsNone(vnc.local_port('x', fails))

    def test_local_link_logs_in_with_the_vnc_password(self):
        server, client = socket.socketpair()
        challenge = bytes(range(16))
        got = {}

        def vm():
            server.sendall(vnc.RFB_VERSION)
            got['version'] = server.recv(12)
            server.sendall(b'\x01\x02')                 # one type: VNC auth
            got['type'] = server.recv(1)
            server.sendall(challenge)
            got['answer'] = b''
            while len(got['answer']) < 16:
                got['answer'] += server.recv(16 - len(got['answer']))
            server.sendall(b'\x00\x00\x00\x00')
        t = threading.Thread(target=vm)
        t.start()
        link = vnc.LocalLink(15912, connect=lambda addr, timeout: client)
        link.login('secret12')
        t.join(5)
        self.assertEqual(got['version'], vnc.RFB_VERSION)
        self.assertEqual(got['type'], b'\x02')
        self.assertEqual(got['answer'], vnc.vnc_response('secret12', challenge))
        server.sendall(b'frame')
        self.assertEqual(link.read_some(), b'frame')
        link.close()
        server.close()


if __name__ == '__main__':
    unittest.main()
