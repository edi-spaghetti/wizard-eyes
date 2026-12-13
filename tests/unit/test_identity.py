"""planner.identity: signup details per VM (no real Credential Manager,
files in a temp folder)."""
import json
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

try:
    from wizard_eyes.planner import identity
except ImportError:          # (the 3.9 suite: no planner packages)
    identity = None


@unittest.skipIf(identity is None, 'planner packages not installed')
class IdentityTest(unittest.TestCase):

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.creds = {}
        (self.tmp / 'vm-users.json').write_text(json.dumps(
            {'wizard-eyes-vm15': {'user': 'nigel', 'full': 'Nigel Pryce'}}), 'utf-8')
        (self.tmp / 'hosts.json').write_text(json.dumps(
            {'mac-mini': {'ssh': 'a@b', 'vms': {'wizard-eyes-vm15': {}}}}), 'utf-8')
        patches = [
            mock.patch.object(identity, 'IDENTITIES', self.tmp / 'identities.json'),
            mock.patch.object(identity, 'VM_USERS', self.tmp / 'vm-users.json'),
            mock.patch.object(identity, 'HOSTS', self.tmp / 'hosts.json'),
            mock.patch.object(identity.wincred, 'read', side_effect=lambda t: (self.creds.get(t) or (None, None))[1]),
            mock.patch.object(identity.wincred, 'write',
                              side_effect=lambda t, s, user='wizard-eyes': self.creds.__setitem__(t, (user, s))),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.ids = identity.Identities()

    def test_made_from_the_vms_person_and_kept(self):
        a = self.ids.get('wizard-eyes-vm15')
        self.assertEqual((a['first'], a['last'], a['gender']), ('Nigel', 'Pryce', 'Male'))
        self.assertTrue(38 <= a['age'] <= 67)
        self.assertTrue(a['remote'])
        self.assertEqual(a['passwords'], {'mail': False, 'jagex': False})
        b = self.ids.get('wizard-eyes-vm15')
        self.assertEqual((a['dob'], a['first_pet'], a['proposed']), (b['dob'], b['first_pet'], b['proposed']))
        self.assertTrue(all('@' not in p and p.startswith(('nigel', 'npryce', 'pryce')) for p in a['proposed']))

    def test_no_password_in_the_file_or_the_view(self):
        self.ids.get('wizard-eyes-vm15')
        self.ids.set('wizard-eyes-vm15', 'email', 'nigel.pryce69@gmx.com')
        self.ids.set_password('wizard-eyes-vm15', 'mail', 'Pasted-From-1Password-77')
        self.assertEqual(self.creds['wizard-eyes/mail-signup/wizard-eyes-vm15'],
                         ('nigel.pryce69@gmx.com', 'Pasted-From-1Password-77'))
        v = self.ids.get('wizard-eyes-vm15')
        self.assertEqual(v['passwords'], {'mail': True, 'jagex': False})
        self.assertNotIn('Pasted-From-1Password-77', json.dumps(v))
        self.assertNotIn('Pasted-From-1Password-77', (self.tmp / 'identities.json').read_text('utf-8'))

    def test_made_password_and_jagex_address_follows_email(self):
        self.ids.get('wizard-eyes-vm15')
        self.ids.set('wizard-eyes-vm15', 'email', 'n@gmx.com')
        self.ids.set_password('wizard-eyes-vm15', 'jagex', '')
        user, pw = self.creds['wizard-eyes/jagex-signup/wizard-eyes-vm15']
        self.assertEqual(user, 'n@gmx.com')
        self.assertEqual(len(pw), 18)
        # a changed address moves to the stored password's user
        self.ids.set('wizard-eyes-vm15', 'jagex_email', 'game@gmx.com')
        self.assertEqual(self.creds['wizard-eyes/jagex-signup/wizard-eyes-vm15'], ('game@gmx.com', pw))

    def test_bad_input_refused(self):
        self.ids.get('wizard-eyes-vm15')
        for args in [('wizard-eyes-vm15', 'made', 'x'), ('wizard-eyes-vm15', 'dob', '4/1/69'),
                     ('wizard-eyes-vm15', 'email', 'not an address'), ("vm'; rm", 'first', 'x')]:
            with self.assertRaises(ValueError):
                self.ids.set(*args)
        with self.assertRaises(ValueError):
            self.ids.set_password('wizard-eyes-vm15', 'mail', 'short')
        with self.assertRaises(ValueError):
            self.ids.set_password('wizard-eyes-vm15', 'bank', 'Long-enough-1')
        with self.assertRaises(ValueError):
            self.ids.type_into_vm('wizard-eyes-vm15', 'two\nlines')

    def test_game_name_made_kept_and_checked(self):
        import random
        rng = random.Random(4)
        names = {identity.new_game_name(rng) for _ in range(400)}
        self.assertTrue(all(identity.GAME_NAME.fullmatch(n) for n in names))
        self.assertGreater(len(names), 300)
        self.assertTrue(any(' ' in n for n in names) and any('_' in n for n in names)
                        and any(n[-1].isdigit() for n in names) and any(n.islower() for n in names))
        self.assertEqual(self.ids.get('wizard-eyes-vm15')['game_name'], '')
        a = self.ids.new_game_name('wizard-eyes-vm15')
        self.assertTrue(identity.GAME_NAME.fullmatch(a['game_name']))
        self.assertEqual(self.ids.get('wizard-eyes-vm15')['game_name'], a['game_name'])
        # typed by hand: kept if Jagex would take it
        self.assertEqual(self.ids.set('wizard-eyes-vm15', 'game_name', 'Nige 64')['game_name'], 'Nige 64')
        for bad in ('ThirteenChars', 'no!', 'café'):
            with self.assertRaises(ValueError):
                self.ids.set('wizard-eyes-vm15', 'game_name', bad)
        # new details keep it
        self.assertEqual(self.ids.get('wizard-eyes-vm15', new=True)['game_name'], 'Nige 64')

    def test_new_keeps_addresses(self):
        self.ids.get('wizard-eyes-vm15')
        self.ids.set('wizard-eyes-vm15', 'email', 'n@gmx.com')
        v = self.ids.get('wizard-eyes-vm15', new=True)
        self.assertEqual(v['email'], 'n@gmx.com')

    def test_old_powershell_entry_read(self):
        (self.tmp / 'identities.json').write_text(json.dumps({'wizard-eyes-vm15': {
            'first': 'Nigel', 'last': 'Pryce', 'full': 'Nigel Pryce', 'gender': 'Male', 'dob': '1969-01-04',
            'dob_uk': '04/01/1969', 'town': 'Darlington', 'county': 'County Durham', 'country': 'United Kingdom',
            'security': {'mothers_maiden_name': 'Fenwick', 'first_pet': 'Bramble', 'town_of_birth': 'Darlington',
                         'first_school': 'Brookside Primary'}, 'made': '2026-12-12 23:17', 'vm': 'wizard-eyes-vm15',
            'proposed': ['x@example.com']}}), 'utf-8')
        v = self.ids.get('wizard-eyes-vm15')
        self.assertEqual((v['first_pet'], v['dob_day'], v['dob_month_name']), ('Bramble', '04', 'January'))
        self.assertEqual(v['proposed'][1], 'nigel.pryce69')

    def test_password_kinds(self):
        for _ in range(50):
            pw = identity.new_password()
            self.assertTrue(any(c.islower() for c in pw) and any(c.isupper() for c in pw)
                            and any(c.isdigit() for c in pw) and any(c in '!#%+-=?@_' for c in pw))
            self.assertFalse(set(pw) & set('0O1lI '))

    def test_proposed_stable(self):
        self.assertEqual(identity.proposed_emails('Nigel', 'Pryce', date(1969, 1, 4)),
                         identity.proposed_emails('Nigel', 'Pryce', date(1969, 1, 4)))


if __name__ == '__main__':
    unittest.main()
