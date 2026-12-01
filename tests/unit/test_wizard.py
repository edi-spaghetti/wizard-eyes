import http.client
import json
import os
import shutil
import tempfile
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import TestCase, mock

from wizard_eyes.botfarm import wizard as wz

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
        self.assertTrue(wz.check_secret('gmail', 'a@b.c', 'Password1'))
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


class TestServer(WizardCase):

    def setUp(self):
        super().setUp()
        wz.PAGE = '<html></html>'
        handler = type('H', (wz.Handler,), {'wizard': self.w, 'key': 'sekrit'})
        self.server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
        handler.port = self.server.server_address[1]
        self.port = handler.port
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def get(self, path, host=None, key=None):
        c = http.client.HTTPConnection('127.0.0.1', self.port, timeout=5)
        headers = {'Host': host or f'127.0.0.1:{self.port}'}
        if key:
            headers['X-Wizard-Key'] = key
        c.request('GET', path, headers=headers)
        r = c.getresponse()
        return r.status, r.read()

    def test_key_and_host_needed(self):
        self.assertEqual(self.get('/')[0], 403)
        self.assertEqual(self.get('/?k=wrong')[0], 403)
        self.assertEqual(self.get('/?k=sekrit')[0], 200)
        self.assertEqual(self.get('/api/state', key='sekrit')[0], 200)
        self.assertEqual(self.get('/api/state', key='sekrit',
                                  host='evil.example:80')[0], 403)
