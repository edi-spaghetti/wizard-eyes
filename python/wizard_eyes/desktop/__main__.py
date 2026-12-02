"""Small desktop jobs for the botfarm's start scripts.

    python -m wizard_eyes.desktop numlock-on    Num Lock on (the bots only run
                                                while it, or Caps Lock, is on)
    python -m wizard_eyes.desktop look          what this desktop shows: its
                                                windows, the game clients
"""
import sys
import time

from . import lock_keys_on, top_level_windows, window_title
from .keyboard import press_and_release


def numlock_on() -> int:
    if not lock_keys_on():
        press_and_release('num lock')
        time.sleep(0.3)
    print('num lock on' if lock_keys_on() else 'num lock still off')
    return 0 if lock_keys_on() else 1


def look() -> int:
    from ..window import find_client_windows
    for h in top_level_windows():
        print(f'{h:#x} {window_title(h)!r}')
    print('clients:', [(w.title, w.pid, w.exe) for w in find_client_windows()])
    return 0


if __name__ == '__main__':
    jobs = {'numlock-on': numlock_on, 'look': look}
    job = sys.argv[1] if len(sys.argv) > 1 else ''
    if job not in jobs:
        sys.exit(__doc__)
    sys.exit(jobs[job]())
