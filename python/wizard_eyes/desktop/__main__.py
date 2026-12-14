"""Small desktop jobs for the botfarm's start scripts.

    python -m wizard_eyes.desktop numlock-on    deprecated, does nothing (bots no
                                                longer use Num / Caps Lock)
    python -m wizard_eyes.desktop look          what this desktop shows: its
                                                windows, the game clients
"""
import sys

from . import top_level_windows, window_title


def numlock_on() -> int:
    # (kept for farm start scripts that still call it: pressing Num Lock in
    #  the VMs upset the host's lock keys, and nothing reads it any more)
    print('numlock-on: deprecated, nothing done')
    return 0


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
