import http.client
import json
import os
import shutil
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import TestCase, mock

from wizard_eyes.planner import setup as wz

CONF = """[Interface]
PrivateKey = {key}
Address = 10.2.0.2/32
DNS = 10.2.0.1

[Peer]
PublicKey = abc
AllowedIPs = 0.0.0.0/0
Endpoint = 185.1.2.3:51820
""".format(key='k' * 44)


class TestChecks(TestCase):

    def test_wireguard(self):
        self.assertEqual(wz.wireguard_problems(CONF), [])
        self.assertEqual(wz.wireguard_endpoint(CONF), '185.1.2.3:51820')
        bad = wz.wireguard_problems('[Interface]\nAddress = 1.2.3.4\n')
        self.assertIn('no PrivateKey', bad)
        self.assertIn('not exactly one [Peer]', bad)

    def test_check_secret(self):
        self.assertIsNone(wz.check_secret('telegram', '', '123:' + 'a' * 35))
        self.assertTrue(wz.check_secret('telegram', '', 'nope'))
        self.assertTrue(wz.check_secret('jagex', 'name', 'pw'))
        self.assertIsNone(wz.check_secret('jagex', 'a@b.c', 'pw'))
        self.assertIsNone(wz.check_secret('gmail', 'a@b.c', 'abcd efgh ijkl mnop'))
        self.assertTrue(wz.check_secret('gmail', 'a@gmail.com', 'Password1'))
        # per-account mailboxes: Google wants an app password, other providers whatever they take
        self.assertTrue(wz.check_secret('mail', 'a@gmail.com', 'Password1'))
        self.assertIsNone(wz.check_secret('mail', 'a@gmail.com', 'abcd efgh ijkl mnop'))
        self.assertIsNone(wz.check_secret('mail', 'a@example.org', 'Password1'))
        self.assertTrue(wz.check_secret('mail', 'not-an-address', 'Password1'))
        self.assertIsNone(wz.check_secret('totp', '', 'jbsw y3dp ehpk 3pxp'))
        self.assertTrue(wz.check_secret('totp', '', '123456'))
        self.assertTrue(wz.check_secret('vpn', '', '[Interface]'))
        self.assertTrue(wz.check_secret('vpn', '', '  '))


class TestStages(TestCase):

    @staticmethod
    def mark(step, state, detail=''):
        return '@@STEP ' + json.dumps({'step': step, 'state': state,
                                       'detail': detail})

    def test_steps_followed_from_the_markers(self):
        m = self.mark
        j = wz.Job('all steps', [], [{'name': 'tools', 'title': 'Tools'}])
        for line in ['VMTest farm setup', '== tools: Tools',
                     m('tools', 'checking'), '   OK   git',
                     m('tools', 'done', 'git'),
                     '== vm:wizard-eyes-vm5: VM', m('vm:wizard-eyes-vm5', 'checking'),
                     '   TODO not built yet',
                     m('vm:wizard-eyes-vm5', 'running', 'not built yet'),
                     '== 3. Create',          # new-bot-vm's own lines: just output
                     '   OK   clone made',
                     m('vm:wizard-eyes-vm5', 'done', 'provisioned'),
                     m('hypervisor', 'skipped'),
                     m('vpn:check', 'checking'),
                     m('vpn:check', 'running', 'not connected'),
                     'connecting',
                     m('vpn:check', 'failed', 'no handshake')]:
            j.feed(line)
        stages = {s.name: s for s in j.stages}
        self.assertEqual(stages['tools'].state, 'done')
        self.assertEqual(stages['tools'].title, 'Tools')
        self.assertEqual(stages['vm:wizard-eyes-vm5'].state, 'done')
        self.assertEqual(stages['vm:wizard-eyes-vm5'].expected, 1200)
        self.assertEqual(stages['hypervisor'].state, 'skipped')
        self.assertEqual(stages['vpn:check'].state, 'failed')
        self.assertEqual(stages['vpn:check'].detail, 'no handshake')
        self.assertFalse(any(l.startswith('@@STEP') for l in j.lines))

    def test_running_step_shows_its_last_line(self):
        j = wz.Job('all steps', [])
        j.feed(self.mark('vm:x', 'checking'))
        j.feed(self.mark('vm:x', 'running', 'not built yet'))
        j.feed('waiting for Windows to be logged in')
        v = j.view()['stages'][0]
        self.assertEqual(v['state'], 'running')
        self.assertEqual(v['last_line'], 'waiting for Windows to be logged in')


class WizardCase(TestCase):

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.farm = os.path.join(self.dir, 'farm')
        os.makedirs(self.farm)
        with open(os.path.join(self.farm, 'farm.json'), 'w') as f:
            json.dump({'name': 'T', 'roles': {'check': {'vm': 'vmx'}}}, f)
        self.w = wz.Wizard(self.farm, ['check'])
        self.w._secrets = [
            {'target': 'wizard-eyes/vpn/vmx', 'kind': 'vpn', 'vm': 'vmx',
             'state': 'missing'},
            {'target': 'wizard-eyes/vm-user', 'kind': 'vm-password',
             'state': 'ok'}]
        self.downloads = Path(self.dir, 'Downloads')
        self.downloads.mkdir()
        p = mock.patch.object(wz.Wizard, 'downloads',
                              return_value=self.downloads)
        p.start()
        self.addCleanup(p.stop)
        self.stored = {}
        p = mock.patch.object(wz.wincred, 'write', side_effect=lambda t, s, user='wizard-eyes': self.stored.__setitem__(t, (user, s)))
        p.start()
        self.addCleanup(p.stop)
        p = mock.patch.object(wz.wincred, 'read', side_effect=lambda t: self.stored.get(t, (0, None))[1])
        p.start()
        self.addCleanup(p.stop)
        p = mock.patch.object(wz.Wizard, 'refresh')
        p.start()
        self.addCleanup(p.stop)
        # (never the real file: a test's fake phone once replaced the
        # "Your phone" step's real one)
        p = mock.patch.object(wz.Wizard, 'PHONE_SEEN', Path(self.dir, 'phone-seen.json'))
        p.start()
        self.addCleanup(p.stop)


class TestWizard(WizardCase):

    def test_only_known_targets_are_stored(self):
        with self.assertRaises(ValueError):
            self.w.store_secret('wizard-eyes/vm-user', 'x', 'y')
        with self.assertRaises(ValueError):
            self.w.store_secret('something/else', 'x', 'y')
        with self.assertRaises(ValueError):
            self.w.store_secret('wizard-eyes/vpn/vmx', '', 'not a config')
        note = self.w.store_secret('wizard-eyes/vpn/vmx', '', CONF)
        self.assertIn('185.1.2.3:51820', note)
        self.assertEqual(self.stored['wizard-eyes/vpn/vmx'][1], CONF.strip())

    def test_conf_file_from_downloads_is_stored_and_deleted(self):
        (self.downloads / 'vmx-UK-1.conf').write_text(CONF)
        (self.downloads / 'broken.conf').write_text('[Interface]')
        files = {c['name']: c for c in self.w.conf_files()}
        self.assertEqual(files['vmx-UK-1.conf']['problems'], [])
        self.assertTrue(files['broken.conf']['problems'])
        self.assertNotIn('k' * 44, json.dumps(files))     # never the key
        self.w.store_conf_file('wizard-eyes/vpn/vmx', 'vmx-UK-1.conf')
        self.assertFalse((self.downloads / 'vmx-UK-1.conf').exists())
        self.assertIn('wizard-eyes/vpn/vmx', self.stored)
        with self.assertRaises(ValueError):
            self.w.store_conf_file('wizard-eyes/vpn/vmx', '..\\x.conf')

    def test_account_name_saved_in_farm_local(self):
        self.w.set_account('check', 'Some Name')
        with open(os.path.join(self.farm, 'farm.local.json')) as f:
            self.assertEqual(json.load(f)['accounts']['check'], 'Some Name')
        with self.assertRaises(ValueError):
            self.w.set_account('nope', 'x')
        with self.assertRaises(ValueError):
            self.w.set_account('check', 'x' * 13)

    def test_email_address_saved_in_farm_local(self):
        self.assertEqual(self.w.set_email('check', ' new.one@gmail.com '), 'saved')
        with open(os.path.join(self.farm, 'farm.local.json')) as f:
            self.assertEqual(json.load(f)['emails'], {'check': 'new.one@gmail.com'})
        with self.assertRaises(ValueError):
            self.w.set_email('check', 'not an address')
        with self.assertRaises(ValueError):
            self.w.set_email('nope', 'a@b.c')

    def test_bots_from_the_planner_page_can_be_set_up(self):
        with open(os.path.join(self.farm, 'farm.local.json'), 'w') as f:
            json.dump({'bots': {'vm9': {'phase': 'new'},
                                'vmx': {'phase': 'hand'}}}, f)
        # (vmx is the check role's home: no bot of its own)
        self.assertEqual(self.w.choices(), ['check', 'vm9'])
        self.w.set_email('vm9', 'alt@gmail.com')
        self.w.set_account('vm9', 'Alt One')
        r = self.w.focus(['vm9'])
        self.assertEqual(r['roles'], ['vm9'])
        self.assertEqual(self.w.farm_args()[-2:], ['-Roles', 'vm9'])
        self.assertTrue(self.w.state()['focused'])
        with self.assertRaises(ValueError):
            self.w.focus(['nope'])
        self.w.focus([])
        self.assertEqual(self.w.state()['roles'], ['check', 'vm9'])

    def test_page_key_made_once_then_kept(self):
        k1 = wz.page_key()
        self.assertGreaterEqual(len(k1), 24)
        self.assertEqual(wz.page_key(), k1)
        self.assertEqual(self.stored[wz.PAGE_KEY_TARGET][1], k1)

    def test_from_this_pc(self):
        self.assertTrue(wz.from_this_pc({'host': '127.0.0.1:18765'}))
        self.assertTrue(wz.from_this_pc({'host': 'localhost'}))
        self.assertFalse(wz.from_this_pc({'host': '10.0.2.2:18765'}))
        self.assertFalse(wz.from_this_pc({'host': 'motherbear.x.ts.net'}))
        # tailscale serve forwards from 127.0.0.1 but says so
        self.assertFalse(wz.from_this_pc({'host': '127.0.0.1:18765',
                                          'tailscale-user-login': 'a@b'}))
        self.assertFalse(wz.from_this_pc({'host': '127.0.0.1:18765',
                                          'x-forwarded-for': '100.1.2.3'}))


try:
    import fastapi  # noqa: F401
    import uvicorn
except ImportError:
    uvicorn = None


class FakeTailscale:
    """The planner's Tailscale API, off the network (``on``: an OAuth client
    stored)."""

    def __init__(self, on=False):
        self.on = on
        self.made, self.dropped, self.keys, self.dropped_keys = [], [], [], []
        self.accepted = set()

    def configured(self):
        return self.on

    def can_share(self):
        return self.on

    def status(self, max_age=300):
        return {'configured': self.on, 'ok': self.on,
                'note': 'OAuth client works' if self.on else 'none'}

    def device_by_ip(self, ip):
        return {'nodeId': 'nMB', 'name': 'motherbear.tail1234.ts.net.',
                'addresses': [ip]}

    dns_suffix = staticmethod(lambda d: d['name'].rstrip('.').split('.', 1)[1])

    def share_invite(self, device_id):
        n = len(self.made) + 1
        self.made.append((device_id, f'i{n}'))
        return {'id': f'i{n}', 'url': f'https://login.tailscale.com/admin/invite/code{n}'}

    def drop_share_invite(self, invite_id):
        if invite_id in self.accepted:
            return False
        self.dropped.append(invite_id)
        return True

    def workstation_key(self, hours=1, description=''):
        n = len(self.keys) + 1
        self.keys.append(f'k{n}')
        return {'id': f'k{n}', 'key': f'tskey-auth-secret{n}'}

    def drop_key(self, key_id):
        self.dropped_keys.append(key_id)
        return True


@unittest.skipIf(uvicorn is None, 'no FastAPI here (the planner has its own venv)')
class TestRoutes(WizardCase):
    """The page's routes on the planner's app."""

    def setUp(self):
        super().setUp()
        import socket
        from wizard_eyes.planner.app import create_app
        from wizard_eyes.planner.store import PlannerStore
        store = PlannerStore(os.path.join(self.dir, 'p.sqlite'))
        self.addCleanup(store.close)
        self.store = store
        app = create_app(store, token='bot-token')
        from wizard_eyes.planner.people import People
        self.people = People(Path(self.dir, 'people.json'))
        from wizard_eyes.planner.workstations import Workstations
        self.stations = Workstations(Path(self.dir, 'workstations.json'))
        self.ts = FakeTailscale()
        wz.add_setup_routes(app, self.w, 'sekrit', hosts=['planner.example.ts.net'],
                            people=self.people, workstations=self.stations,
                            tailscale=self.ts)
        with socket.socket() as s:
            s.bind(('127.0.0.1', 0))
            self.port = s.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(app, host='127.0.0.1', port=self.port,
                                               log_level='warning'))
        t = threading.Thread(target=server.run, daemon=True)
        t.start()
        end = time.time() + 10
        while not server.started and time.time() < end:
            time.sleep(0.02)
        self.addCleanup(t.join, 5)
        self.addCleanup(setattr, server, 'should_exit', True)

    def call(self, method, path, body=None, host=None, key=None, cookie=None,
             ctype='application/json', **extra):
        c = http.client.HTTPConnection('127.0.0.1', self.port, timeout=10)
        headers = {'Host': host or f'127.0.0.1:{self.port}'}
        if key:
            headers['X-Page-Key'] = key
        if cookie:
            headers['Cookie'] = cookie
        if body is not None:
            headers['Content-Type'] = ctype
        headers.update(extra)
        c.request(method, path, body=None if body is None else json.dumps(body),
                  headers=headers)
        r = c.getresponse()
        data = r.read()
        try:
            data = json.loads(data)
        except ValueError:
            pass
        return r.status, data, r

    def test_the_phone_is_seen_when_it_comes_with_the_key(self):
        seen = Path(self.dir, 'phone-seen.json')
        with mock.patch.object(wz.Wizard, 'PHONE_SEEN', seen):
            self.assertIsNone(self.w.state()['phone_seen'])
            # this PC, keyed: not the phone
            self.call('GET', '/setup', key='sekrit')
            self.assertFalse(seen.exists())
            # through tailscale serve, no key: not seen either
            self.call('GET', '/api/health', host='planner.example.ts.net')
            self.assertFalse(seen.exists())
            ua = ('Mozilla/5.0 (Linux; Android 16; Pixel 10a Build/X; wv) '
                  'AppleWebKit/537.36 Chrome/140 Mobile Safari/537.36')
            self.call('GET', '/api/health', host='planner.example.ts.net',
                      key='sekrit', **{'User-Agent': ua,
                                       'Tailscale-User-Login': 'me@x'})
            s = self.w.state()['phone_seen']
            self.assertEqual((s['device'], s['via'], s['who']),
                             ('Pixel 10a Build/X', 'the app', 'me@x'))

    def test_page_key_into_a_cookie(self):
        self.assertEqual(self.call('GET', '/setup')[0], 403)
        self.assertEqual(self.call('GET', '/setup?k=wrong')[0], 403)
        status, _, r = self.call('GET', '/setup?k=sekrit')
        self.assertEqual(status, 303)
        self.assertEqual(r.getheader('Location'), '/setup')
        cookie = r.getheader('Set-Cookie')
        self.assertIn('HttpOnly', cookie)
        self.assertIn('samesite=lax', cookie.lower())
        status, page, _ = self.call('GET', '/setup', cookie=cookie.split(';')[0])
        self.assertEqual(status, 200)
        self.assertIn('Farm setup', page if isinstance(page, str) else page.decode())

    def test_no_key_here_opens_the_page_on_this_pc(self):
        """No key in this browser (user, 2026-12-10): a button has the planner
        open the page; the key is never in an answer."""
        status, page, _ = self.call('GET', '/setup')
        self.assertEqual(status, 403)
        self.assertIn(b'/api/setup-open', page)
        self.assertNotIn(b'sekrit', page)
        ts = {'host': 'planner.example.ts.net', 'Tailscale-User-Login': 'x'}
        self.assertNotIn(b'/api/setup-open', self.call('GET', '/setup', **ts)[1])
        with mock.patch.object(wz, 'open_page') as op:
            for kw in (ts, {'host': 'evil.example'}, {'ctype': 'text/plain'}):
                self.assertEqual(self.call('POST', '/api/setup-open', {}, **kw)[0], 403)
            op.assert_not_called()
            status, r, _ = self.call('POST', '/api/setup-open', {},
                                     host=f'localhost:{self.port}',
                                     **{'User-Agent': 'x Edg/140'})
            self.assertEqual((status, r), (200, {'ok': True}))
            op.assert_called_once_with(
                f'http://localhost:{self.port}/setup?k=sekrit', 'x Edg/140')
            self.assertEqual(self.call('POST', '/api/setup-open', {})[0], 429)
            op.assert_called_once()

    def test_key_and_host_needed(self):
        self.assertEqual(self.call('GET', '/api/setup/state')[0], 403)
        self.assertEqual(self.call('GET', '/api/setup/state', key='wrong')[0], 403)
        status, s, _ = self.call('GET', '/api/setup/state', key='sekrit')
        self.assertEqual(status, 200)
        self.assertEqual(s['farm'], 'T')
        self.assertTrue(s['credentials_here'])
        self.assertEqual(self.call('GET', '/api/setup/state', key='sekrit',
                                   host='evil.example')[0], 403)
        # (the planner's bot token isn't asked for here: the page has its own key)
        self.assertEqual(self.call('GET', '/api/bots')[0], 403)

    def test_credentials_only_from_this_pc(self):
        body = {'target': 'wizard-eyes/vpn/vmx', 'secret': CONF}
        # through tailscale serve (the phone): refused, nothing stored
        status, r, _ = self.call('POST', '/api/setup/secret', body, key='sekrit',
                                 host='planner.example.ts.net',
                                 **{'Tailscale-User-Login': 'me@example.com',
                                    'X-Forwarded-For': '100.1.2.3'})
        self.assertEqual(status, 403)
        self.assertIn('farm PC', r['error'])
        status, s, _ = self.call('GET', '/api/setup/state', key='sekrit',
                                 host='planner.example.ts.net',
                                 **{'Tailscale-User-Login': 'me@example.com'})
        self.assertEqual(status, 200)
        self.assertFalse(s['credentials_here'])
        self.assertEqual(self.stored, {})
        # not JSON: refused
        self.assertEqual(self.call('POST', '/api/setup/secret', body, key='sekrit',
                                   ctype='text/plain')[0], 415)
        # on this PC: stored
        status, r, _ = self.call('POST', '/api/setup/secret', body, key='sekrit')
        self.assertEqual(status, 200, r)
        self.assertIn('wizard-eyes/vpn/vmx', self.stored)
        status, r, _ = self.call('POST', '/api/setup/secret',
                                 {'target': 'wizard-eyes/vm-user', 'secret': 'x'},
                                 key='sekrit')
        self.assertEqual(status, 400)

    def test_whole_planner_needs_the_key_through_tailscale(self):
        ts = {'host': 'planner.example.ts.net',
              'Tailscale-User-Login': 'me@example.com'}
        h = dict(ts)
        h.pop('host')
        self.assertEqual(self.call('GET', '/', host=ts['host'], **h)[0], 403)
        self.assertEqual(self.call('GET', '/api/overview', host=ts['host'], **h)[0], 403)
        # with the key: no bot token needed either
        self.assertEqual(self.call('GET', '/api/overview', host=ts['host'], key='sekrit', **h)[0], 200)
        status, _, r = self.call('GET', '/?k=sekrit', host=ts['host'], **h)
        self.assertEqual((status, r.getheader('Location')), (303, '/'))
        self.assertIn('Secure', r.getheader('Set-Cookie'))
        # bots (VMs reach this PC as 10.0.2.2) still only need their token
        self.assertEqual(self.call('GET', '/bots', host='10.0.2.2:1')[0], 403)
        self.assertEqual(self.call('GET', '/bots', host='10.0.2.2:1',
                                   **{'X-Token': 'bot-token'})[0], 200)

    def test_the_qr_code_goes_to_the_join_page(self):
        """The planner is only reachable through Tailscale: the QR code opens
        the join page (from anywhere), everything else in its #fragment."""
        from urllib.parse import parse_qs, urlsplit
        self.w.phone = {'url': 'https://pc.example.ts.net:8443/',
                        'login': 'me@example.com'}
        with mock.patch.object(wz, 'HOST_DATA', Path(self.dir)):
            link = urlsplit(self.w.phone_link('sekrit'))
            self.assertEqual(link._replace(fragment='').geturl(), wz.JOIN_PAGE)
            self.assertEqual(link.query, '')            # nothing sent anywhere
            f = parse_qs(link.fragment)
            self.assertEqual((f['u'], f['k'], f['a']),
                             (['https://pc.example.ts.net:8443/'], ['sekrit'],
                              ['me@example.com']))
            Path(self.dir, 'botfarm.json').write_text(
                json.dumps({'join_page': 'https://x.example/join/'}))
            self.assertTrue(self.w.phone_link('k').startswith(
                'https://x.example/join/#'))

    def test_the_ping_image_needs_no_key(self):
        """The join page's sign the phone reached the planner itself."""
        status, body, r = self.call('GET', '/api/ping.gif',
                                    host='planner.example.ts.net',
                                    **{'Tailscale-User-Login': 'x'})
        self.assertEqual((status, r.getheader('Content-Type')),
                         (200, 'image/gif'))
        self.assertEqual(body[:6], b'GIF89a')
        try:
            from PIL import Image
        except ImportError:
            return
        import io
        self.assertEqual(Image.open(io.BytesIO(body)).size, (1, 1))
        # everything else there still needs the key
        self.assertEqual(self.call('GET', '/api/overview',
                                   host='planner.example.ts.net')[0], 403)

    def test_phone_qr_and_serving(self):
        self.w.phone = {'url': 'https://pc.example.ts.net:8443/'}
        status, svg, r = self.call('GET', '/api/setup/phone-qr', key='sekrit')
        self.assertEqual(status, 200)
        self.assertEqual(r.getheader('Content-Type'), 'image/svg+xml')
        self.assertEqual(self.call('GET', '/api/setup/phone-qr', key='sekrit',
                                   host='planner.example.ts.net',
                                   **{'Tailscale-User-Login': 'x'})[0], 403)
        status, link, _ = self.call('GET', '/api/setup/app-link', key='sekrit')
        self.assertTrue(link['link'].startswith('wizardeyes://connect?u=https'))
        serve = {'Web': {'pc.example.ts.net:8443': {'Handlers': {'/': {
            'Proxy': 'http://127.0.0.1:18765'}}}}}
        self.assertTrue(wz.serving(serve, 'pc.example.ts.net', 18765))
        self.assertFalse(wz.serving(serve, 'pc.example.ts.net', 18766))
        self.assertFalse(wz.serving({}, 'pc.example.ts.net', 18765))

    def test_other_calls_from_the_phone(self):
        status, r, _ = self.call('POST', '/api/setup/account',
                                 {'role': 'check', 'name': 'Some Name'}, key='sekrit',
                                 host='planner.example.ts.net',
                                 **{'Tailscale-User-Login': 'me@example.com'})
        self.assertEqual(status, 200, r)
        self.assertEqual(self.call('POST', '/api/setup/nope', {}, key='sekrit')[0], 404)



    # ------------------------------------------------ people (guests)
    def device(self, name, vms, workstation=None):
        """A person with one device: its key."""
        return self.people.redeem(self.people.add(name, vms, workstation))[1]

    def test_an_invite_works_once_and_gives_the_device_its_own_key(self):
        invite = self.people.add('Rob', ['vm14'])
        ts = 'planner.example.ts.net'
        rob = {'Tailscale-User-Login': 'rob@example.com'}
        # opening it (a chat app's preview too) uses nothing up
        for _ in range(2):
            status, page, r = self.call('GET', '/?k=' + invite, host=ts)
            self.assertEqual(status, 200)
            self.assertIn(b'Hello Rob', page)
            self.assertIsNone(r.getheader('Set-Cookie'))
        # its button: the device's own key, in the cookie only
        status, j, r = self.call('POST', '/api/invite', {'invite': invite},
                                 host=ts, **rob)
        self.assertEqual(status, 200, j)
        self.assertEqual(j, {'ok': True, 'name': 'Rob'})
        cookie = r.getheader('Set-Cookie').split(';')[0]
        self.assertNotIn(invite, cookie)
        status, me, _ = self.call('GET', '/api/guest/me', host=ts, cookie=cookie, **rob)
        self.assertEqual((status, me['name']), (200, 'Rob'))
        # used: no second device from it
        self.assertEqual(self.call('POST', '/api/invite', {'invite': invite}, host=ts, **rob)[0], 403)
        self.assertEqual(self.call('GET', '/?k=' + invite, host=ts)[0], 403)
        # tied to rob's Tailscale account now
        self.assertEqual(self.people.list()[0]['tailscale'], 'rob@example.com')
        self.assertEqual(self.call('GET', '/api/guest/me', host=ts, cookie=cookie,
                                   **{'Tailscale-User-Login': 'eve@example.com'})[0], 403)
        inv2 = self.people.invite('Rob')
        self.assertEqual(self.call('POST', '/api/invite', {'invite': inv2}, host=ts,
                                   **{'Tailscale-User-Login': 'eve@example.com'})[0], 403)
        # a second device of his; removing one leaves the other
        status, _, r2 = self.call('POST', '/api/invite', {'invite': inv2}, host=ts, **rob)
        self.assertEqual(status, 200)
        cookie2 = r2.getheader('Set-Cookie').split(';')[0]
        devices = self.people.list()[0]['devices']
        self.assertEqual(len(devices), 2)
        self.people.remove_device('Rob', devices[0]['id'])
        self.assertEqual(self.call('GET', '/api/guest/me', host=ts, cookie=cookie, **rob)[0], 403)
        self.assertEqual(self.call('GET', '/api/guest/me', host=ts, cookie=cookie2, **rob)[0], 200)
        # a form post from elsewhere can't use an invite
        inv3 = self.people.invite('Rob')
        self.assertEqual(self.call('POST', '/api/invite', {'invite': inv3}, host=ts,
                                   ctype='application/x-www-form-urlencoded')[0], 415)

    def test_wrong_invites_shut_the_door_for_a_while(self):
        from wizard_eyes.planner import setup as sp
        ts = 'planner.example.ts.net'
        for i in range(sp.INVITE_MISSES):
            self.assertEqual(self.call('GET', f'/?k=nope{i}', host=ts)[0], 403)
        self.assertEqual(self.call('GET', '/?k=nope', host=ts)[0], 429)
        self.assertEqual(self.call('POST', '/api/invite', {'invite': 'x'}, host=ts)[0], 429)
        # the owner's key still works
        self.assertEqual(self.call('GET', '/?k=sekrit', host=ts)[0], 303)

    def test_a_guest_key_opens_only_their_page(self):
        guest = self.device('Rob', ['vm14'])
        ts = 'planner.example.ts.net'
        status, _, r = self.call('GET', '/?k=' + guest, host=ts)
        self.assertEqual(status, 303)
        self.assertEqual(r.getheader('Location'), '/')
        cookie = r.getheader('Set-Cookie').split(';')[0]
        self.assertEqual(cookie, 'we_page_key=' + guest)
        status, page, _ = self.call('GET', '/', host=ts, cookie=cookie)
        self.assertEqual(status, 200)
        self.assertIn(b'/api/guest/me', page)
        status, me, _ = self.call('GET', '/api/guest/me', host=ts, cookie=cookie)
        self.assertEqual(status, 200)
        self.assertEqual(me['name'], 'Rob')
        self.assertEqual([b['vm'] for b in me['bots']], ['vm14'])
        self.assertFalse(me['bots'][0]['found'])
        # everything else is shut, on this PC too
        for host in (ts, None):
            for method, path, body in (
                    ('GET', '/api/overview', None), ('GET', '/api/setup/state', None),
                    ('GET', '/api/setup/people', None), ('GET', '/state', None),
                    ('POST', '/api/roles/mixer/start', {}),
                    ('POST', '/api/vms/vm14/hand/start', {}),
                    ('POST', '/api/vms/vm14/start', {}),
                    ('POST', '/api/setup/person-add', {'name': 'Me', 'vms': ['vm8']}),
                    ('PUT', '/heartbeat/mixer', {})):
                self.assertEqual(self.call(method, path, body, host=host,
                                           cookie=cookie)[0], 403, (host, path))
            status, _, r = self.call('GET', '/setup', host=host, cookie=cookie)
            self.assertEqual((status, r.getheader('Location')), (303, '/'))
        # not their VM; their VM with no bot in it
        status, r, _ = self.call('POST', '/api/guest/vms/vm8/bot/start', {},
                                 host=ts, cookie=cookie)
        self.assertEqual((status, r['error']), (403, 'vm8 is not one of yours'))
        status, r, _ = self.call('POST', '/api/guest/vms/vm14/bot/start', {},
                                 host=ts, cookie=cookie)
        self.assertEqual((status, r['error']), (403, 'no bot lives in vm14'))
        status, r, _ = self.call('POST', '/api/guest/vms/vm14/control',
                                 {'command': 'pause'}, host=ts, cookie=cookie)
        self.assertEqual(status, 409)
        # the owner's key isn't a guest's
        self.assertEqual(self.call('GET', '/api/guest/me', host=ts, key='sekrit')[0], 403)
        # removed: the link stops working at once
        self.people.remove('Rob')
        self.assertEqual(self.call('GET', '/api/guest/me', host=ts, cookie=cookie)[0], 403)
        self.assertEqual(self.call('GET', '/', host=ts, cookie=cookie)[0], 403)
        self.assertEqual(self.call('GET', '/?k=' + guest, host=ts)[0], 403)

    def test_a_guest_plays_only_on_their_workstation(self):
        self.store.save_host('mac', 'ssh', {'driver': 'nobody'})
        self.store.save_vm('vm14', host='mac', state='running')
        self.store.save_vm('vm15', host='robobutler', state='running')
        guest = self.device('Rob', ['vm14', 'vm15'])
        c = 'we_page_key=' + guest
        status, r, _ = self.call('POST', '/api/guest/vms/vm14/hand/start', {}, cookie=c)
        self.assertEqual((status, r['error']), (403, 'no home workstation set for you (ask the farm owner)'))
        self.people.set_workstation('Rob', 'mac')
        status, r, _ = self.call('POST', '/api/guest/vms/vm15/hand/start', {}, cookie=c)
        self.assertEqual((status, r['error']), (403, 'vm15 is not on your workstation (mac)'))
        _, me, _ = self.call('GET', '/api/guest/me', cookie=c)
        self.assertEqual({b['vm']: b['can_play'] for b in me['bots']},
                         {'vm14': True, 'vm15': False})
        # on his workstation: the job is asked for (no agent here to take it)
        status, r, _ = self.call('POST', '/api/guest/vms/vm14/hand/start',
                                 {'on': 'phone'}, cookie=c)
        self.assertEqual(status, 409)
        self.assertIn('agent', r['error'])

    def test_the_page_vnc_needs_a_key_and_a_hand_play_in_the_page(self):
        try:
            from websockets.sync.client import connect
            from websockets.exceptions import ConnectionClosed, InvalidStatus
        except ImportError:
            self.skipTest('no websockets here')
        self.store.save_vm('vm14', host='mac', state='running')
        url = f'ws://127.0.0.1:{self.port}/api/vms/vm14/vnc'

        def closed_with(**kw):
            try:
                with connect(url, **kw) as ws:
                    ws.recv(timeout=5)
            except ConnectionClosed as e:
                return e.rcvd.code if e.rcvd else None
            except InvalidStatus as e:
                return e.response.status_code
            return 'open'
        self.assertIn(closed_with(), (4403, 403))
        guest = self.device('Rob', ['vm14'], 'mac')
        self.assertIn(closed_with(additional_headers={'Cookie': 'we_page_key=' + guest}), (4403, 403))
        self.assertIn(closed_with(additional_headers={'Cookie': 'we_page_key=sekrit'}), (4403, 403))
        self.assertIn(closed_with(additional_headers={'Cookie': 'we_page_key=sekrit',
                                                      'Origin': 'https://evil.example'}), (4403, 403))
        # the viewer's files reach a guest; the setup page doesn't
        self.assertEqual(self.call('GET', '/novnc/core/rfb.js', cookie='we_page_key=' + guest)[0], 200)
        self.assertEqual(self.call('GET', '/play/vm14', cookie='we_page_key=' + guest)[0], 200)

    def test_this_pcs_screen_window_gets_the_vnc_without_a_hand_play(self):
        try:
            from websockets.sync.client import connect
            from websockets.exceptions import ConnectionClosed, InvalidStatus
        except ImportError:
            self.skipTest('no websockets here')
        import socket
        from wizard_eyes.planner import vnc
        self.store.save_host('mac', 'ssh', {'driver': socket.gethostname().lower()})
        self.store.save_vm('vm14', host='mac', state='running')
        url = f'ws://127.0.0.1:{self.port}/api/vms/vm14/vnc'

        def closed_with(**kw):
            try:
                with connect(url, **kw) as ws:
                    ws.recv(timeout=5)
            except ConnectionClosed as e:
                return e.rcvd.code if e.rcvd else None
            except InvalidStatus as e:
                return e.response.status_code
            return 'open'
        with mock.patch.object(vnc, 'ServerLink', side_effect=vnc.VncError('no link in tests')):
            # straight from this PC, no key, no hand play: past the gate (to the link, which fails here)
            self.assertEqual(closed_with(), 4500)
            # through a proxy (the phone), with the key: only while it's played in the page
            self.assertIn(closed_with(additional_headers={
                'Cookie': 'we_page_key=sekrit', 'X-Forwarded-For': '100.1.2.3'}), (4403, 403))
            # a guest's key on this PC is still a guest's
            guest = self.device('Rob', ['vm14'], 'mac')
            self.assertIn(closed_with(additional_headers={'Cookie': 'we_page_key=' + guest}), (4403, 403))

    def test_the_strip_pastes_by_typing_into_the_vm(self):
        from wizard_eyes.planner import identity
        self.store.save_vm('vm14', host='mac', state='running')
        with mock.patch.object(identity, 'type_into_vm') as typed:
            # (key: the tests' planner has a bot token; the live one, which the strip calls, has none)
            status, r, _ = self.call('POST', '/api/vms/vm14/type', {'text': 'p@ss £word\r\n'}, key='sekrit')
            self.assertEqual((status, r), (200, {'ok': True, 'typed': 10}))
            typed.assert_called_once_with('vm14', 'p@ss £word')
            # never logged
            self.assertNotIn('p@ss', json.dumps(self.store.events()))
            for body, ctype, extra, want in (
                    ({'text': 'a\nb'}, 'application/json', {}, 400),
                    ({'text': ''}, 'application/json', {}, 400),
                    ({'text': 'x' * 501}, 'application/json', {}, 400),
                    ({'text': 'abc'}, 'text/plain', {}, 415),
                    ({'text': 'abc'}, 'application/json', {'X-Forwarded-For': '100.1.2.3'}, 403)):
                self.assertEqual(self.call('POST', '/api/vms/vm14/type', body, ctype=ctype,
                                           key='sekrit', **extra)[0], want, (body, ctype, extra))
            self.assertEqual(self.call('POST', '/api/vms/nope/type', {'text': 'a'}, key='sekrit')[0], 400)
            self.assertEqual(typed.call_count, 1)
            typed.side_effect = ValueError('vm14 is not running')
            status, r, _ = self.call('POST', '/api/vms/vm14/type', {'text': 'abc'}, key='sekrit')
            self.assertEqual((status, r['error']), (409, 'vm14 is not running'))
        # a guest can't
        guest = self.device('Rob', ['vm14'])
        self.assertEqual(self.call('POST', '/api/vms/vm14/type', {'text': 'a'},
                                   cookie='we_page_key=' + guest)[0], 403)

    def test_a_guest_makes_their_computer_a_workstation(self):
        from wizard_eyes.planner import setup as sp
        self.w.phone = {'url': 'https://planner.example.ts.net:8443'}
        ts = 'planner.example.ts.net'
        rob = 'we_page_key=' + self.device('Rob', ['vm20'])
        status, r, _ = self.call('POST', '/api/guest/workstation', {}, host=ts, cookie=rob)
        self.assertEqual(status, 200, r)
        self.assertTrue(r['command'].startswith("curl -fsSL 'https://planner.example.ts.net:8443/ws/"))
        token = r['command'].split('/ws/')[1].split('/')[0]
        # the script, filled in (no key: the join is its key)
        pub = Path(self.dir, 'k'); pub.write_text('x')
        Path(self.dir, 'k.pub').write_text('ssh-ed25519 AAAAtest farm')
        with mock.patch.object(sp, 'tailscale_ip4', return_value='100.115.1.2'), \
                mock.patch.object(sp, 'host_key', return_value=pub):
            status, script, _ = self.call('GET', f'/ws/{token}/join.sh', host=ts)
        self.assertEqual(status, 200)
        script = script.decode()
        self.assertNotIn('@@', script)
        self.assertNotIn('\r', script)
        self.assertIn("FROM='100.115.1.2'", script)
        self.assertIn("PUBKEY='ssh-ed25519 AAAAtest farm'", script)
        self.assertIn(f"JOIN='{token}'", script)
        self.assertIn("AUTHKEY=''", script)     # (no OAuth client here)
        self.assertEqual(self.call('GET', '/ws/nope/join.sh', host=ts)[0], 403)
        # it checks in once; a bad report is refused
        info = {'user': 'rob', 'ip': '100.96.1.9', 'arch': 'arm64',
                'computer': "Rob's Mac mini", 'os': '26.1', 'lima': '2.3.1',
                'ssh': True, 'free_gb': '200', 'memory_gb': '16'}
        self.assertEqual(self.call('POST', f'/ws/{token}/checkin', {**info, 'ip': '8.8.8.8'}, host=ts)[0], 403)
        status, j, _ = self.call('POST', f'/ws/{token}/checkin', info, host=ts)
        self.assertEqual((status, j), (200, {'ok': True, 'person': 'Rob'}))
        self.assertEqual(self.call('POST', f'/ws/{token}/checkin', info, host=ts)[0], 403)
        _, me, _ = self.call('GET', '/api/guest/workstation', host=ts, cookie=rob)
        self.assertTrue(me['join']['checked_in'])
        # the owner sees it waiting (from the phone too) and approves it
        status, s, _ = self.call('GET', '/api/setup/people', host=ts, key='sekrit')
        j = s['joins'][0]
        self.assertEqual((j['person'], j['name'], j['checked_in']['ip']),
                         ('Rob', 'robs-mac-mini', '100.96.1.9'))
        ran = []

        def fake_run(cmd, **kw):
            ran.append(cmd)
            return mock.Mock(returncode=0, stdout='limactl version 2.3.1', stderr='')
        with mock.patch.object(sp, 'host_key', return_value=Path.home() / '.ssh' / 'k'), \
                mock.patch.object(sp, 'farm_hosts', return_value={}), \
                mock.patch.object(sp.subprocess, 'run', side_effect=fake_run), \
                mock.patch.object(sp, 'powershell', return_value=mock.Mock(returncode=0, stdout=b'')) as ps:
            status, r, _ = self.call('POST', '/api/setup/workstation-approve',
                                     {'id': j['id'], 'name': 'robs-mac'}, host=ts, key='sekrit')
        self.assertEqual(status, 200, r)
        self.assertEqual(ran[0][-2], 'rob@100.96.1.9')
        ps.assert_called_once_with('hosts.ps1', '-Add', 'robs-mac', '-Ssh', 'rob@100.96.1.9',
                                   '-Key', 'k', timeout=60)
        self.assertEqual(self.people.list()[0]['workstation'], 'robs-mac')
        self.assertEqual(r['joins'], [])
        # a guest can't approve
        self.assertEqual(self.call('POST', '/api/setup/workstation-approve', {'id': 'x'},
                                   host=ts, cookie=rob)[0], 403)

    def test_people_made_on_this_pc_only(self):
        self.w.phone = {'url': 'https://planner.example.ts.net:8443'}
        ts = {'host': 'planner.example.ts.net', 'key': 'sekrit'}
        status, r, _ = self.call('POST', '/api/setup/person-add',
                                 {'name': 'Rob', 'vms': ['vm14']}, **ts)
        self.assertEqual(status, 403)
        status, r, _ = self.call('POST', '/api/setup/person-add',
                                 {'name': 'Rob', 'vms': ['vm14']}, key='sekrit')
        self.assertEqual(status, 200, r)
        self.assertTrue(r['link'].startswith('https://planner.example.ts.net:8443/?k='))
        self.assertIn('<svg', r['qr'])
        self.assertEqual(r['hours'], 24)
        invite = r['link'].split('k=')[1]
        self.assertEqual(self.people.invite_for(invite), 'Rob')
        status, s, _ = self.call('GET', '/api/setup/people', **ts)
        self.assertEqual([p['name'] for p in s['people']], ['Rob'])
        self.assertIsNotNone(s['people'][0]['invite'])
        self.assertNotIn(invite, json.dumps(s))
        self.assertNotIn('sha256', json.dumps(s))
        # VMs changed, devices removed, Tailscale forgotten from the phone
        self.assertEqual(self.call('POST', '/api/setup/person-vms',
                                   {'name': 'Rob', 'vms': ['vm14', 'vm15']}, **ts)[0], 200)
        _, key = self.people.redeem(invite, 'Pixel', 'rob@example.com')
        self.assertEqual(self.people.who(key)['vms'], ['vm14', 'vm15'])
        dev = self.people.who(key)['device']
        self.assertEqual(self.call('POST', '/api/setup/person-forget-tailscale',
                                   {'name': 'Rob'}, **ts)[0], 200)
        self.assertIsNone(self.people.list()[0]['tailscale'])
        self.assertEqual(self.call('POST', '/api/setup/person-device-remove',
                                   {'name': 'Rob', 'device': dev}, **ts)[0], 200)
        self.assertIsNone(self.people.who(key))
        # invites only on this PC (they're shown)
        self.assertEqual(self.call('POST', '/api/setup/person-invite', {'name': 'Rob'}, **ts)[0], 403)
        status, r, _ = self.call('POST', '/api/setup/person-invite', {'name': 'Rob'}, key='sekrit')
        self.assertEqual(status, 200)
        self.assertIsNone(self.people.invite_for(invite))
        self.assertEqual(self.people.invite_for(r['link'].split('k=')[1]), 'Rob')
        self.assertEqual(self.call('POST', '/api/setup/person-remove', {'name': 'Rob'}, **ts)[0], 200)
        self.assertEqual(self.people.list(), [])
        # not served on Tailscale yet: no link, nobody added
        self.w.phone = {}
        status, r, _ = self.call('POST', '/api/setup/person-add', {'name': 'Al'}, key='sekrit')
        self.assertEqual(status, 400)
        self.assertEqual(self.people.list(), [])

    def test_with_an_oauth_client_invites_share_this_pc(self):
        from urllib.parse import parse_qs, urlsplit
        self.ts.on = True
        self.w.phone = {'url': 'https://planner.example.ts.net:8443'}
        with mock.patch.object(wz, 'tailscale_ip4', return_value='100.115.1.2'), \
                mock.patch.object(wz, 'qr_svg', side_effect=lambda t: t):
            status, r, _ = self.call('POST', '/api/setup/person-add',
                                     {'name': 'Rob', 'vms': ['vm14']}, key='sekrit')
            self.assertEqual(status, 200, r)
            self.assertEqual(self.ts.made, [('nMB', 'i1')])
            self.assertEqual(r['share'], 'https://login.tailscale.com/admin/invite/code1')
            frag = parse_qs(urlsplit(r['qr']).fragment)
            self.assertEqual((frag['g'], frag['s']), (['1'], [r['share']]))
            # a new invite drops the unaccepted share made with the last one
            status, r, _ = self.call('POST', '/api/setup/person-invite', {'name': 'Rob'}, key='sekrit')
            self.assertEqual((status, self.ts.dropped), (200, ['i1']))
            self.assertEqual(self.people.share_ids('Rob'), ['i2'])
            # (no person: nothing made)
            self.assertEqual(self.call('POST', '/api/setup/person-invite', {'name': 'Nobody'},
                                       key='sekrit')[0], 400)
            self.assertEqual(len(self.ts.made), 2)
            _, s, _ = self.call('GET', '/api/setup/people', key='sekrit')
            self.assertTrue(s['tailscale_api']['ok'])
            self.assertNotIn('code2', json.dumps(s))
            self.call('POST', '/api/setup/person-remove', {'name': 'Rob'}, key='sekrit')
            self.assertEqual(self.ts.dropped, ['i1', 'i2'])
        # without a client: the invite still works, the page says to share by hand
        self.ts.on = False
        with mock.patch.object(wz, 'tailscale_ip4', return_value='100.115.1.2'):
            status, r, _ = self.call('POST', '/api/setup/person-add', {'name': 'Al'}, key='sekrit')
        self.assertEqual((status, r['share']), (200, ''))
        self.assertIn('no Tailscale API access token', r['share_note'])

    def test_a_joining_computer_gets_a_single_use_farm_key(self):
        from wizard_eyes.planner import setup as sp
        self.ts.on = True
        self.w.phone = {'url': 'https://planner.example.ts.net:8443'}
        ts = 'planner.example.ts.net'
        rob = 'we_page_key=' + self.device('Rob', ['vm20'])
        _, r, _ = self.call('POST', '/api/guest/workstation', {}, host=ts, cookie=rob)
        token = r['command'].split('/ws/')[1].split('/')[0]
        pub = Path(self.dir, 'k'); pub.write_text('x')
        Path(self.dir, 'k.pub').write_text('ssh-ed25519 AAAAtest farm')
        with mock.patch.object(sp, 'tailscale_ip4', return_value='100.115.1.2'), \
                mock.patch.object(sp, 'host_key', return_value=pub):
            script = self.call('GET', f'/ws/{token}/join.sh', host=ts)[1].decode()
            self.assertIn("AUTHKEY='tskey-auth-secret1'", script)
            self.assertIn("TAILNET='tail1234.ts.net'", script)
            # fetched again: a new key, the first one deleted
            script = self.call('GET', f'/ws/{token}/join.sh', host=ts)[1].decode()
            self.assertIn("AUTHKEY='tskey-auth-secret2'", script)
            self.assertEqual(self.ts.dropped_keys, ['k1'])
        info = {'user': 'rob', 'ip': '100.96.1.9', 'arch': 'arm64', 'computer': 'Mac',
                'os': '26.1', 'lima': '2.3.1', 'ssh': True}
        self.assertEqual(self.call('POST', f'/ws/{token}/checkin', info, host=ts)[0], 200)
        self.assertEqual(self.ts.dropped_keys, ['k1', 'k2'])
        _, s, _ = self.call('GET', '/api/setup/people', key='sekrit')
        self.assertNotIn('key_id', json.dumps(s))
        self.assertNotIn('tskey', json.dumps(s))


class TestPeople(TestCase):

    def setUp(self):
        from wizard_eyes.planner.people import People
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.path = Path(self.dir, 'people.json')
        self.p = People(self.path)

    def device(self, name, vms, workstation=None, **kw):
        return self.p.redeem(self.p.add(name, vms, workstation), **kw)[1]

    def test_keys_kept_as_hashes_only(self):
        invite = self.p.add('Rob', ['vm14', 'vm14'])
        person, k = self.p.redeem(invite, 'Pixel 10a (browser)')
        text = self.path.read_text()
        self.assertNotIn(k, text)
        self.assertNotIn(invite, text)
        self.assertEqual(self.p.who(k), {
            'name': 'Rob', 'vms': ['vm14'], 'workstation': None,
            'tailscale': None, 'made': mock.ANY, 'seen': None,
            'devices': [{'id': 'd1', 'label': 'Pixel 10a (browser)',
                         'made': mock.ANY, 'seen': mock.ANY, 'login': None}],
            'invite': None, 'device': 'd1'})
        self.assertIsNone(self.p.who(k + 'x'))
        self.assertIsNone(self.p.who(''))
        self.assertIsNone(self.p.who(invite))       # (an invite isn't a key)

    def test_invites_run_out(self):
        now = [1000.0]
        from wizard_eyes.planner.people import People
        p = People(self.path, clock=lambda: now[0])
        invite = p.add('Rob', [])
        now[0] += 24 * 3600 + 1
        self.assertIsNone(p.invite_for(invite))
        with self.assertRaises(ValueError):
            p.redeem(invite)
        self.assertIsNone(p.list()[0]['invite'])
        # a new invite cancels the one before
        a, b = p.invite('Rob'), p.invite('Rob')
        self.assertIsNone(p.invite_for(a))
        self.assertEqual(p.invite_for(b), 'Rob')

    def test_tailscale_account_tie(self):
        k = self.device('Rob', [], login='Rob@Example.com')
        self.assertEqual(self.p.who(k)['tailscale'], 'Rob@Example.com')
        self.assertIsNotNone(self.p.who(k))                     # this PC: no login
        self.assertIsNotNone(self.p.who(k, 'rob@example.com'))
        self.assertIsNone(self.p.who(k, 'eve@example.com'))
        with self.assertRaises(ValueError):
            self.p.redeem(self.p.invite('Rob'), login='eve@example.com')
        self.p.forget_tailscale('Rob')
        self.assertIsNotNone(self.p.who(k, 'eve@example.com'))

    def test_old_single_key_files_still_work(self):
        import hashlib
        self.path.write_text(json.dumps({'people': [{
            'name': 'Rob', 'vms': ['vm14'], 'workstation': 'mac-mini',
            'key_sha256': hashlib.sha256(b'oldkey').hexdigest(),
            'made': 1.0, 'seen': None}]}))
        self.assertEqual(self.p.who('oldkey')['device'], 'd1')
        self.p.set_vms('Rob', ['vm14', 'vm15'])
        self.assertEqual(self.p.who('oldkey')['vms'], ['vm14', 'vm15'])
        self.assertNotIn('"key_sha256": "' + hashlib.sha256(b'oldkey').hexdigest() + '", "made": 1.0',
                         self.path.read_text())
        k2 = self.p.redeem(self.p.invite('Rob'))[1]
        self.assertEqual(self.p.who(k2)['device'], 'd2')

    def test_names_and_vms_checked(self):
        for bad in ('', '1rob', 'x' * 40, 'rob<b>', None):
            with self.assertRaises(ValueError):
                self.p.add(bad, [])
        with self.assertRaises(ValueError):
            self.p.add('Rob', ['../x'])
        self.p.add('Rob', [])
        with self.assertRaises(ValueError):
            self.p.add('rob', [])
        with self.assertRaises(KeyError):
            self.p.remove('Al')
        with self.assertRaises(KeyError):
            self.p.remove_device('Rob', 'd9')

    def test_workstations(self):
        self.assertIsNone(self.p.owner_workstation())
        self.p.set_owner_workstation('MotherBear')
        k = self.device('Rob', ['vm14'], 'mac-mini')
        self.assertEqual(self.p.who(k)['workstation'], 'mac-mini')
        self.assertEqual(self.p.owner_workstation(), 'motherbear')
        self.p.set_workstation('Rob', '')
        self.assertIsNone(self.p.who(k)['workstation'])
        self.assertEqual(self.p.owner_workstation(), 'motherbear')
        with self.assertRaises(ValueError):
            self.p.set_workstation('Rob', 'a b')

    def test_devices_and_seen(self):
        from wizard_eyes.planner.people import MAX_DEVICES, device_label
        keys = [self.p.redeem(self.p.add('Rob', ['vm14']))[1]]
        keys += [self.p.redeem(self.p.invite('Rob'))[1] for _ in range(MAX_DEVICES - 1)]
        with self.assertRaises(ValueError):
            self.p.redeem(self.p.invite('Rob'))
        self.assertEqual(len({self.p.who(k)['device'] for k in keys}), MAX_DEVICES)
        ua = ('Mozilla/5.0 (Linux; Android 16; Pixel 10a) AppleWebKit/537.36 '
              '(KHTML, like Gecko) Chrome/140.0 Mobile Safari/537.36')
        self.assertEqual(device_label(ua), 'Pixel 10a (browser)')
        self.assertEqual(device_label('Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)'), 'Mac (browser)')
        self.p.saw('Rob', 'd2', ua)
        rob = self.p.list()[0]
        self.assertEqual(rob['seen']['device'], 'Pixel 10a (browser)')
        self.assertIsNotNone(rob['devices'][1]['seen'])


class TestWorkstations(TestCase):

    def setUp(self):
        from wizard_eyes.planner.workstations import Workstations
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.now = [1000.0]
        self.w = Workstations(Path(self.dir, 'w.json'), clock=lambda: self.now[0])

    def test_joins_run_out_and_replace(self):
        a = self.w.start('Rob')
        b = self.w.start('Rob')
        self.assertIsNone(self.w.person_of(a))
        self.assertEqual(self.w.person_of(b), 'Rob')
        self.assertNotIn(b, Path(self.dir, 'w.json').read_text())
        self.now[0] += 24 * 3600 + 1
        self.assertIsNone(self.w.person_of(b))
        self.assertEqual(self.w.list(), [])

    def test_names_and_checks(self):
        from wizard_eyes.planner.workstations import host_name, check_info, approve_checks
        self.assertEqual(host_name("Rob's MacBook Air"), 'robs-macbook-air')
        self.assertEqual(host_name('!!'), 'workstation')
        good = {'user': 'rob', 'ip': '100.96.1.9', 'arch': 'arm64'}
        self.assertEqual(check_info(good)['ip'], '100.96.1.9')
        for bad in ({'ip': '192.168.1.2'}, {'user': 'Rob; rm'}, {'arch': 'ppc'}, {'ip': 'x'}):
            with self.assertRaises(ValueError):
                check_info({**good, **bad})
        self.assertEqual(check_info({**good, 'computer': 'a"b<c>'})['computer'], 'abc')
        j = {'checked_in': {'x': 1}, 'name': 'robs-mac'}
        self.assertEqual(approve_checks(j, '', {}), 'robs-mac')
        with self.assertRaises(ValueError):
            approve_checks(j, 'robs-mac', {'robs-mac': {}})
        with self.assertRaises(ValueError):
            approve_checks(j, 'Bad Name', {})
        with self.assertRaises(ValueError):
            approve_checks({'checked_in': None}, 'x1', {})

    def test_checked_in_stays_until_answered(self):
        t = self.w.start('Rob')
        j = self.w.check_in(t, {'user': 'rob', 'ip': '100.96.1.9', 'arch': 'arm64'})
        self.now[0] += 3 * 24 * 3600
        self.assertEqual([x['id'] for x in self.w.list()], [j['id']])
        self.w.start('Rob')                     # (a new join leaves it be)
        self.assertEqual(len(self.w.list()), 2)
        self.w.take(j['id'])
        with self.assertRaises(KeyError):
            self.w.take(j['id'])


class R2CredentialShapeTest(TestCase):
    """The account ID is the 32-hex Cloudflare account, not the token's name
    (cold start 2026-12-01: 'WE-coldstart' went in, R2 then failed its TLS
    handshake at https://WE-coldstart.r2.cloudflarestorage.com)."""

    HEX = '0123456789abcdef' * 2

    def test_good(self):
        self.assertIsNone(wz.check_secret(
            'r2', f'{self.HEX}/wizard-eyes-assets/{self.HEX}', self.HEX * 2))

    def test_token_name_as_account_id(self):
        problem = wz.check_secret(
            'r2', f'WE-coldstart/wizard-eyes-assets/{self.HEX}', self.HEX * 2)
        self.assertIn('account ID', problem)

    def test_bad_access_key_id(self):
        problem = wz.check_secret(
            'r2', f'{self.HEX}/wizard-eyes-assets/nope', self.HEX * 2)
        self.assertIn('access key ID', problem)


class LiveCheckTest(TestCase):
    """Credentials are tried for real before they're kept, and a setup run
    doesn't start while one is missing or doesn't work (user, 2026-12-01)."""

    HEX = '0123456789abcdef' * 2

    @staticmethod
    def http_error(code, s3_code):
        import io
        import urllib.error
        body = f'<Error><Code>{s3_code}</Code></Error>'.encode()
        return urllib.error.HTTPError('https://x', code, s3_code, {}, io.BytesIO(body))

    def r2(self, side_effect):
        from wizard_eyes.planner import verify
        with mock.patch.object(verify.urllib.request, 'urlopen', side_effect=side_effect):
            return verify.check_r2(self.HEX, 'b', self.HEX, self.HEX * 2)

    def test_r2_answers(self):
        import ssl
        import urllib.error
        ok = mock.MagicMock()
        ok.__enter__.return_value = ok
        self.assertIsNone(self.r2([ok]))
        self.assertIsNone(self.r2(self.http_error(404, 'NoSuchKey')))
        self.assertIn('refused the keys', self.r2(self.http_error(403, 'SignatureDoesNotMatch')))
        self.assertIn('no bucket', self.r2(self.http_error(404, 'NoSuchBucket')))
        self.assertIn('no R2 account', self.r2(urllib.error.URLError(ssl.SSLError('handshake'))))
        self.assertIn('could not check', self.r2(urllib.error.URLError(TimeoutError('slow'))))

    def test_r2_request_is_signed(self):
        from wizard_eyes.planner import verify
        import datetime
        req = verify.r2_request(self.HEX, 'bucket', 'KEY', 'secret',
                                now=datetime.datetime(2026, 12, 1, tzinfo=datetime.timezone.utc))
        self.assertEqual(req.full_url, f'https://{self.HEX}.r2.cloudflarestorage.com/bucket/manifest.json')
        auth = req.get_header('Authorization')
        self.assertTrue(auth.startswith('AWS4-HMAC-SHA256 Credential=KEY/20261201/auto/s3/aws4_request'))
        self.assertNotIn('secret', auth)

    def test_gate(self):
        from wizard_eyes.planner import verify
        secrets = [{'target': 'wizard-eyes/vm-user', 'kind': 'vm-password', 'state': 'missing'},
                   {'target': 'wizard-eyes/vpn/v', 'kind': 'vpn', 'state': 'missing', 'for': 'VPN of v'},
                   {'target': 'wizard-eyes/r2', 'kind': 'r2', 'state': 'ok', 'for': 'assets'},
                   {'target': 'wizard-eyes/gmail', 'kind': 'gmail', 'state': 'optional'},
                   # asked for at their own steps: never hold up the run
                   {'target': 'wizard-eyes/mail/pending-tester', 'kind': 'mail', 'state': 'missing', 'stage': 'mailbox'},
                   {'target': 'accounts.tester', 'kind': 'account', 'state': 'missing', 'stage': 'launcher'}]
        entries = {'wizard-eyes/r2': (f'{self.HEX}/b/{self.HEX}', 'x')}
        with mock.patch.object(verify, 'check_live', return_value='R2 refused the keys') as live:
            problems = verify.gate(secrets, entries.get, Path(tempfile.gettempdir(), 'no-engine'))
        self.assertEqual(problems, ['VPN of v: missing', 'assets: R2 refused the keys'])
        live.assert_called_once_with('r2', f'{self.HEX}/b/{self.HEX}', 'x')

    def test_engine_config_rewritten_keeping_publish_keys(self):
        from wizard_eyes.planner import verify
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, True)
        self.assertFalse(verify.write_engine_r2(d, 'a', 'b', 'c', 'd'))
        (d / 'config').mkdir()
        (d / 'config' / 'assets.local.json').write_text(json.dumps(
            {'backend': 'r2', 'r2': {'account_id': 'WE-coldstart'}, 'r2_publish': {'k': 1}}))
        self.assertTrue(verify.write_engine_r2(d, 'a', 'b', 'c', ' d '))
        cfg = json.loads((d / 'config' / 'assets.local.json').read_text())
        self.assertEqual(cfg['r2'], {'account_id': 'a', 'bucket': 'b',
                                     'access_key_id': 'c', 'secret_access_key': 'd'})
        self.assertEqual(cfg['r2_publish'], {'k': 1})


class TestWizardLiveChecks(WizardCase):

    def test_a_credential_that_does_not_work_is_not_stored(self):
        self.w._secrets.append({'target': 'wizard-eyes/r2', 'kind': 'r2', 'state': 'missing'})
        user = f'{LiveCheckTest.HEX}/b/{LiveCheckTest.HEX}'
        with mock.patch.object(wz.verify, 'check_live', return_value='no R2 account') as live:
            with self.assertRaises(ValueError) as e:
                self.w.store_secret('wizard-eyes/r2', user, LiveCheckTest.HEX * 2)
        self.assertIn('not stored', str(e.exception))
        self.assertNotIn('wizard-eyes/r2', self.stored)
        live.assert_called_once()

    def test_run_refused_until_credentials_work(self):
        with mock.patch.object(wz.Wizard, 'other_runs', return_value=[]), \
                mock.patch.object(wz.Wizard, 'blockers', return_value=['VPN of vmx: missing']), \
                mock.patch.object(wz.Job, 'start') as start:
            with self.assertRaises(ValueError) as e:
                self.w.run(None, [])
            self.assertIn('VPN of vmx: missing', str(e.exception))
            self.w._steps = [{'name': 'tools', 'ok': False}]
            with mock.patch.object(wz.threading, 'Thread'):
                self.w.run('tools', [])     # tools need no credentials
        start.assert_called_once()


class TestWaitingStep(TestCase):

    def test_a_step_waiting_for_the_person(self):
        j = wz.Job('all steps', [])
        j.feed('@@STEP ' + json.dumps({'step': 'mailbox:tester', 'state': 'running'}))
        j.feed('@@STEP ' + json.dumps({'step': 'mailbox:tester', 'state': 'waiting', 'detail': 'Sign up a NEW mailbox'}))
        st = j.view()['stages'][-1]
        self.assertEqual((st['state'], st['detail']), ('waiting', 'Sign up a NEW mailbox'))
        self.assertIsNotNone(st['ended'])
