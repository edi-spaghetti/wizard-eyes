from unittest import TestCase, mock

from wizard_eyes.botfarm import launcher_signin as ls
from wizard_eyes.botfarm import mailcodes
from wizard_eyes.botfarm.vminput import scancodes


def screen(text: str) -> ls.Screen:
    return ls.Screen([ls.Word(t, (10 * i, 0, 10 * i + 8, 10)) for i, t in enumerate(text.split())])


class TestScancodes(TestCase):

    def test_uk_and_us_differ_where_they_should(self):
        self.assertEqual(scancodes('@', '0809'), [[0x2A, 0x28, 0xA8, 0xAA]])
        self.assertEqual(scancodes('@', '0409'), [[0x2A, 0x03, 0x83, 0xAA]])
        self.assertEqual(scancodes('"', '0809'), [[0x2A, 0x03, 0x83, 0xAA]])
        self.assertEqual(scancodes('a1', '0809'), [[0x1E, 0x9E], [0x02, 0x82]])
        self.assertEqual(scancodes('A', '0809'), [[0x2A, 0x1E, 0x9E, 0xAA]])

    def test_unknown_character_or_layout_refused(self):
        with self.assertRaises(ValueError) as e:
            scancodes('é', '0809')
        self.assertNotIn('é', str(e.exception))      # (the text may be a password)
        with self.assertRaises(ValueError):
            scancodes('a', '0407')


class TestClassify(TestCase):

    def cls(self, text):
        with mock.patch.object(ls, 'signed_in', return_value=False):
            return ls.classify(None, screen(text))

    def test_screens(self):
        self.assertEqual(self.cls('Your Privacy We use cookies, data Use Necessary Cookies Only'), 'cookies')
        self.assertEqual(self.cls('RUNESCAPE LOGIN Log in using your email address. Email Create account'), 'email')
        self.assertEqual(self.cls('Enter your password Password Continue'), 'password')
        self.assertEqual(self.cls('Enter the code from your authenticator app Code'), 'authenticator')
        self.assertEqual(self.cls('We have sent a code to your email Enter code'), 'email-code')
        self.assertEqual(self.cls('Error The launcher has experienced an error and needs to close '
                                  'Could not log you in. Please try again.'), 'launcher-error')
        self.assertEqual(self.cls('Verify you are human by completing the action below'), 'captcha')
        self.assertEqual(self.cls('Sorry, you have been blocked'), 'blocked')
        self.assertEqual(self.cls('Incorrect email or password'), 'wrong')
        self.assertEqual(self.cls('something else entirely'), 'unknown')

    def test_signed_in_game_selection_page(self):
        img = __import__('numpy').zeros((10, 10, 3), 'uint8')
        # (OCR of vm5's launcher right after the account was made)
        self.assertTrue(ls.signed_in(img, screen('re merch store iamjeffett3073 a . & lenescape dragonwilds')))
        self.assertTrue(ls.signed_in(img, screen('dragonwilds survive the timeless, player-shaped mmo play now')))
        self.assertFalse(ls.signed_in(img, screen('LOGIN Log in using your email address. Email')))

    def test_signed_in_by_words(self):
        self.assertTrue(ls.signed_in(__import__('numpy').zeros((10, 10, 3), 'uint8'),
                                     screen('Old School RuneScape Play')))


class FakeVm:
    def __init__(self, screens):
        self.screens, self.typed, self.clicks = list(screens), [], []

    def screen(self):
        return self.screens.pop(0) if len(self.screens) > 1 else self.screens[0]

    def click(self, x, y, jitter=3):
        self.clicks.append((x, y))

    def combo(self, *a):
        pass

    def key(self, k):
        self.typed.append(f'<{k}>')

    def type(self, text):
        self.typed.append(text)


class TestSignIn(TestCase):

    def run_with(self, states, account=None):
        vm = FakeVm(states)
        acct = account or ls.Account('tester', 'me@example.org', 'pw', None, None)
        texts = {
            'email': 'LOGIN Log in using your email address. Email',
            'password': 'Enter your password Password',
            'auth': 'Enter the code from your authenticator Code',
            'signed': 'Old School Play',
            'again': 'LOGIN Log in using your email address. Email',
            'wrong': 'Incorrect password',
        }
        with mock.patch.object(ls, 'read_screen', side_effect=lambda img, td: screen(texts[img])), \
                mock.patch.object(ls, 'signed_in', side_effect=lambda img, s: img == 'signed'), \
                mock.patch.object(ls.time, 'sleep'):
            r = ls.SignIn(vm, acct, 'td', log=lambda t: None, timeout=60).run()
        return r, vm

    def test_email_password_signed_in(self):
        r, vm = self.run_with(['email', 'password', 'signed'])
        self.assertTrue(r['ok'])
        self.assertEqual(vm.typed, ['me@example.org', '<enter>', 'pw', '<enter>'])

    def test_a_screen_that_comes_back_stops_it(self):
        r, vm = self.run_with(['email', 'again'])
        self.assertFalse(r['ok'])
        self.assertIn('came back', r['reason'])
        self.assertEqual(vm.typed.count('me@example.org'), 1)

    def test_refused_password_is_never_retried(self):
        r, vm = self.run_with(['email', 'password', 'wrong'])
        self.assertFalse(r['ok'])
        self.assertEqual(r['state'], 'wrong')
        self.assertEqual(vm.typed.count('pw'), 1)

    def test_authenticator_needs_a_key(self):
        r, _ = self.run_with(['email', 'password', 'auth'])
        self.assertFalse(r['ok'])
        self.assertIn('wizard-eyes/totp/tester', r['reason'])
        acct = ls.Account('tester', 'me@example.org', 'pw', None, 'JBSWY3DPEHPK3PXP')
        r, vm = self.run_with(['email', 'password', 'auth', 'signed'], acct)
        self.assertTrue(r['ok'])
        self.assertRegex(vm.typed[-2], r'^\d{6}$')


class TestMailCodes(TestCase):

    def test_totp_rfc6238_vector(self):
        # RFC 6238 SHA1 test key "12345678901234567890" at T=59 -> 94287082 (8 digits)
        import base64
        key = base64.b32encode(b'12345678901234567890').decode()
        self.assertEqual(mailcodes.totp(key, at=59, digits=8), '94287082')

    def test_find_code(self):
        self.assertEqual(mailcodes.find_code('Your Jagex login code', 'Your code is 482913. It expires.'), '482913')
        self.assertEqual(mailcodes.find_code('Code: AB12CD', ''), 'AB12CD')
        self.assertIsNone(mailcodes.find_code('Welcome to RuneScape', 'Thanks for joining'))

    def test_mail_host(self):
        self.assertEqual(mailcodes.mail_host('a@gmail.com'), 'imap.gmail.com')
        self.assertEqual(mailcodes.mail_host('a@example.org'), 'imap.example.org')
