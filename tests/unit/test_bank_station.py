"""BankStation: opening with an expectation, closing, withdraw modes,
collecting."""
import unittest
from types import SimpleNamespace as NS
from unittest import mock

from wizard_eyes.bank_station import (CLOSE_SECONDS, OPEN_FRAMES,
                                      OPEN_SECONDS, BankStation)


def station(**kw):
    app = NS(client=mock.MagicMock(), msg=[], frame_number=0,
             continue_=True, _click_entity=mock.Mock(return_value=True))
    app.client.time = 1000.0
    app.client.bank.open = False
    app.client.collection_box.open = False
    app.client.bank.pin_requested.return_value = False
    s = BankStation(app, **kw)
    s.entity = mock.MagicMock(clicked=False)
    s.run_seconds = lambda: 0.0
    return s, app


class TestOpening(unittest.TestCase):

    def test_clicks_then_waits_then_stops_with_why(self):
        s, app = station()
        s.open_step()
        app._click_entity.assert_called_once()
        s.entity.clicked = True
        s.open_step()
        self.assertIn('waiting bank open', app.msg)
        app.client.time += OPEN_SECONDS + 1
        app.frame_number += OPEN_FRAMES
        s.open_step()
        self.assertFalse(app.continue_)

    def test_one_slow_frame_is_not_enough(self):
        s, app = station()
        s.open_step()
        app.client.time += OPEN_SECONDS + 1     # but only one frame later
        app.frame_number += 1
        s.entity.clicked = True
        s.open_step()
        self.assertTrue(app.continue_)

    def test_slow_client_has_longer(self):
        s, app = station(slow=True)
        s.open_step()
        app.client.time += OPEN_SECONDS + 1
        app.frame_number += OPEN_FRAMES
        s.open_step()
        self.assertTrue(app.continue_)

    def test_collect_first_when_due(self):
        s, app = station(collect_every=15)
        with mock.patch.object(s, 'collect_step') as collect:
            s.open_step()
        collect.assert_called_once()
        app._click_entity.assert_not_called()


class TestOpen(unittest.TestCase):

    def test_closing_waits_for_the_last_frame(self):
        s, app = station()
        app.client.bank.open = True
        s.close()
        app.client.bank.close.assert_called_once()
        self.assertTrue(s.closing())
        app.client.time += CLOSE_SECONDS + .1
        self.assertFalse(s.closing())

    def test_select_mode(self):
        s, app = station()
        button = NS(name='withdraw_x', state='withdraw_x', clicked=False,
                    click=mock.Mock(), add_timeout=mock.Mock())
        self.assertFalse(s.select_mode(button))
        button.click.assert_called_once()
        button.clicked = True
        self.assertFalse(s.select_mode(button))
        button.click.assert_called_once()
        button.state = 'withdraw_x_selected'
        self.assertTrue(s.select_mode(button))

    def test_reset_forgets_the_bank(self):
        s, _ = station()
        s.collect = {}
        s.reset()
        self.assertIsNone(s.entity)
        self.assertIsNone(s.collect)


class TestPin(unittest.TestCase):

    def test_a_pin_that_fails_stops_the_bot(self):
        s, app = station()
        s.pin_entry = mock.Mock()
        s.pin_entry.step.return_value = None
        self.assertTrue(s.busy())
        s.pin_entry.step.return_value = False
        self.assertTrue(s.busy())
        self.assertFalse(app.continue_)


if __name__ == '__main__':
    unittest.main()
