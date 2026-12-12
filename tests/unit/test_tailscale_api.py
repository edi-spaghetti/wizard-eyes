import io
import json
import unittest
import urllib.error
from unittest import TestCase

from wizard_eyes.planner.tailscale_api import (TailscaleApi, TailscaleError,
                                               expiry_warning)


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


class FakeTailscaleServer:
    """Answers like api.tailscale.com, records each call."""

    def __init__(self, scope='devices:core:read device_invites auth_keys'):
        self.calls = []
        self.scope = scope
        self.invites = {}

    def __call__(self, req, timeout=None):
        path = req.full_url.split('/api/v2', 1)[1]
        body = req.data.decode() if req.data else ''
        self.calls.append((req.get_method(), path, req.get_header('Authorization')))
        out = None
        if path == '/oauth/token':
            if 'client_secret=s3cret' not in body:
                raise urllib.error.HTTPError(req.full_url, 401, 'no', {},
                                             io.BytesIO(b'{"message":"bad client"}'))
            out = {'access_token': 'tok1', 'expires_in': 3600, 'scope': self.scope}
        elif path.startswith('/tailnet/-/devices'):
            out = {'devices': [{'nodeId': 'nMB', 'name': 'motherbear.tail1234.ts.net.',
                                'addresses': ['100.115.1.2', 'fd7a::1']}]}
        elif path == '/device/nMB/device-invites':
            self.invites['inv1'] = {'id': 'inv1', 'accepted': False,
                                    'inviteUrl': 'https://login.tailscale.com/admin/invite/abc'}
            assert json.loads(body) == [{'multiUse': False, 'allowExitNode': False}]
            out = [self.invites['inv1']]
        elif path.startswith('/device-invites/'):
            iid = path.rsplit('/', 1)[1]
            if req.get_method() == 'GET':
                out = self.invites[iid]
            else:
                del self.invites[iid]
        elif path == '/tailnet/-/keys':
            b = json.loads(body)
            assert b['capabilities']['devices']['create'] == {
                'reusable': False, 'ephemeral': False, 'preauthorized': True,
                'tags': ['tag:workstation']}
            out = {'id': 'kid1', 'key': 'tskey-auth-xyz'}
        elif path.startswith('/tailnet/-/keys/'):
            out = ({'id': 'kAPI', 'keyType': 'api', 'expires': '2027-03-12T16:12:57Z'}
                   if req.get_method() == 'GET' else None)
        else:
            raise AssertionError(path)
        return FakeResponse(json.dumps(out).encode() if out is not None else b'')


class TestTailscaleApi(TestCase):

    def api(self, server, cred=('cid', 's3cret'), api_key='tskey-api-user'):
        self.now = 1000.0
        return TailscaleApi(read_credential=lambda: cred, opener=server,
                            clock=lambda: self.now, read_api_key=lambda: api_key)

    def test_token_is_got_once_and_reused(self):
        srv = FakeTailscaleServer()
        api = self.api(srv)
        api.devices()
        api.devices()
        self.assertEqual([c[1] for c in srv.calls].count('/oauth/token'), 1)
        self.assertEqual(srv.calls[1][2], 'Bearer tok1')
        self.now += 3600
        api.devices()
        self.assertEqual([c[1] for c in srv.calls].count('/oauth/token'), 2)

    def test_share_invite_and_dropping_it(self):
        srv = FakeTailscaleServer()
        api = self.api(srv)
        mb = api.device_by_ip('100.115.1.2')
        self.assertEqual(api.dns_suffix(mb), 'tail1234.ts.net')
        inv = api.share_invite(mb['nodeId'])
        # (share invites need a user-owned token: the API access key, not OAuth)
        self.assertEqual(srv.calls[-1][2], 'Bearer tskey-api-user')
        self.assertFalse(self.api(srv, api_key=None).can_share())
        self.assertEqual(inv, {'id': 'inv1', 'url': 'https://login.tailscale.com/admin/invite/abc'})
        srv.invites['inv1']['accepted'] = True
        self.assertFalse(api.drop_share_invite('inv1'))     # (accepted: kept)
        srv.invites['inv1']['accepted'] = False
        self.assertTrue(api.drop_share_invite('inv1'))
        self.assertEqual(srv.invites, {})
        with self.assertRaises(TailscaleError):
            api.device_by_ip('100.64.0.9')

    def test_workstation_key(self):
        api = self.api(FakeTailscaleServer())
        self.assertEqual(api.workstation_key(), {'id': 'kid1', 'key': 'tskey-auth-xyz'})
        self.assertTrue(api.drop_key('kid1'))

    def test_status(self):
        self.assertEqual(self.api(FakeTailscaleServer(), cred=None).status()['configured'], False)
        st = self.api(FakeTailscaleServer()).status()
        self.assertEqual((st['ok'], st['share']), (True, True))
        self.assertFalse(self.api(FakeTailscaleServer(), api_key=None).status()['share'])
        st = self.api(FakeTailscaleServer(scope='auth_keys')).status()
        self.assertEqual((st['ok'], st['note']),
                         (False, 'the OAuth client lacks: device_invites, devices:core:read'))
        st = self.api(FakeTailscaleServer(), cred=('cid', 'wrong')).status()
        self.assertFalse(st['ok'])
        self.assertIn('HTTP 401 bad client', st['note'])
        self.assertNotIn('wrong', st['note'])

    def test_api_token_expiry_and_reminder(self):
        srv = FakeTailscaleServer()
        api = self.api(srv, api_key='tskey-api-kAPI-secretpart')
        exp = api.api_key_expiry()
        from datetime import datetime, timezone
        self.assertEqual(exp, datetime(2027, 3, 12, 16, 12, 57, tzinfo=timezone.utc).timestamp())
        self.assertEqual(srv.calls[-1][1:], ('/tailnet/-/keys/kAPI', 'Bearer tskey-api-kAPI-secretpart'))
        day = 86400
        self.assertIsNone(expiry_warning(exp, exp - 15 * day))
        self.assertIn('runs out on 12 Mar 2027 (14 days)', expiry_warning(exp, exp - 14 * day))
        self.assertIn('ran out', expiry_warning(exp, exp + 1))
        self.assertIsNone(expiry_warning(None, exp))
        self.assertIsNone(self.api(srv).api_key_expiry())   # (not shaped like one)
        self.now = exp - 3 * day
        st = api.status()
        self.assertTrue(st['share'])
        self.assertIn('3 days', st['share_note'])


if __name__ == '__main__':
    unittest.main()
