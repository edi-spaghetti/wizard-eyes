"""A heartbeat every bot sends without any code of its own.

``Application.run`` starts it when the bot was started by a farm
(wizard-eyes-farm's ``botfarm/bot-control.ps1`` sets the variables below in the VM), so a farm's
page and watchdog know every bot is alive, whatever the script:

- ``WIZARD_EYES_COORDINATOR``: the coordination service's URL (in a VM:
  ``http://10.0.2.2:PORT``)
- ``WIZARD_EYES_ROLE``: the bot's role in its farm

Every ``INTERVAL`` seconds, from a thread (never in the bot's way), it sends
``PUT /heartbeat/ROLE`` with what the engine knows: the script, how long it
has run, frames, whether it's sleeping (paused), the latest log
line, a rest it's taking (``resting``: kind and until, see
:mod:`wizard_eyes.rest`), the next scheduled one (``next_rest``: kind,
start, until; a farm doesn't plan work with the bot into it), ``banned`` once the login screen said so, and
``Application.progress`` (a bot may count whatever it gets done in
it: the farm's watchdog then also notices one that's alive but stuck),
``results`` (money, skills, targets: :mod:`wizard_eyes.results`), and
``code``: which commit of the engine and of the bot's repo it runs (the
``code.local.json`` a deploy leaves in each repo; see :func:`running_code`).

No service, no problem: it's said once in the log and the bot carries on.
"""
import json
import logging
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from .coordination import Coordinator, CoordinatorUnavailable

logger = logging.getLogger('wizard_eyes.heartbeat')

ENV_URL = 'WIZARD_EYES_COORDINATOR'
ENV_ROLE = 'WIZARD_EYES_ROLE'
INTERVAL = 60.0
LINE_LENGTH = 200


def from_env(environ=None) -> Optional[Dict[str, str]]:
    environ = os.environ if environ is None else environ
    url, role = environ.get(ENV_URL), environ.get(ENV_ROLE)
    if not (url and role):
        return None
    return {'url': url, 'role': role}


CODE_FILE = 'code.local.json'
_code: Optional[Dict[str, Any]] = None


def _code_in(start: Path) -> Optional[dict]:
    """The code.local.json of the repo ``start`` is in, if it has one."""
    for d in [start, *start.parents]:
        f = d / CODE_FILE
        if f.is_file():
            try:
                c = json.loads(f.read_text('utf-8-sig'))
            except (OSError, ValueError):
                return None
            return {k: c.get(k) for k in ('repo', 'ref', 'commit', 'short',
                                          'version', 'deployed')}
        if (d / '.git').exists():
            return None
    return None


def running_code() -> Dict[str, Any]:
    """What this process runs: ``{"engine": {...}, "farm": {...}}`` (farm:
    the bot's own repo; each repo, ref, commit, short, version), read once:
    files a later deploy changes are not what's loaded."""
    global _code
    if _code is None:
        _code = {}
        engine = _code_in(Path(__file__).resolve().parent)
        if engine:
            _code['engine'] = engine
        script = (Path(sys.argv[0]).resolve().parent
                  if sys.argv and sys.argv[0] else Path.cwd())
        bots = _code_in(script)
        if bots and bots != engine:
            _code['farm'] = bots
    return _code


def snapshot(app) -> Dict[str, Any]:
    """What the engine knows about a running application (read from another
    thread: only plain attributes, never the client's images)."""
    started = getattr(app, 'start_time', float('inf'))
    lines = getattr(app, 'msg_buffer', None) or []
    beat = {
        'script': Path(sys.argv[0]).name if sys.argv and sys.argv[0] else '',
        'pid': os.getpid(),
        'running_for': round(time.time() - started, 1)
        if started != float('inf') else 0.0,
        'frames': getattr(app, 'frame_number', 0),
        'sleeping': bool(getattr(app, 'sleeping', False)),
        'line': str(lines[-1])[:LINE_LENGTH] if lines else '',
    }
    if getattr(app, 'banned', False):
        beat['banned'] = True
    rest = getattr(app, 'resting', None)
    if rest is not None:
        beat['resting'] = {'kind': rest.kind, 'until': rest.end}
    schedule = getattr(app, 'rest_schedule', None)
    upcoming = getattr(schedule, 'next', None)
    if upcoming is not None:
        # (read only: planning one belongs to the bot's own thread)
        beat['next_rest'] = {'kind': upcoming.kind, 'start': upcoming.start,
                             'until': upcoming.end}
    if getattr(app, 'debug_overlay', None) is not None:
        # debug mode: the sections drawn in its overlay
        show = getattr(getattr(getattr(app, 'client', None), 'args', None),
                       'show', None)
        beat['debug'] = sorted(show or [])
    progress = getattr(app, 'progress', None)
    if progress is not None:
        beat['progress'] = progress
    results = getattr(app, 'results', None)
    if results:
        # money / skills / targets (wizard_eyes.results)
        beat['results'] = results
    chores = getattr(app, 'chores', None)
    if chores is not None and getattr(chores, 'every', None):
        # (the planner answers with when each is due: wizard_eyes.chores)
        beat['chores'] = chores.declared()
    code = running_code()
    if code:
        beat['code'] = code
    return beat


class Heartbeat:

    def __init__(self, url: str, role: str,
                 beat: Callable[[], Dict[str, Any]],
                 interval: float = INTERVAL, client=None):
        self.role = role
        self.beat = beat
        self.interval = interval
        self.client = client or Coordinator(url, role)
        self.stopped = threading.Event()
        self.failing = False
        self.sent = 0
        self.thread: Optional[threading.Thread] = None

    def send(self) -> bool:
        try:
            self.client.heartbeat(self.beat())
        except CoordinatorUnavailable as e:
            if not self.failing:
                logger.warning(f'No heartbeat to the farm ({e}); '
                               f'trying again quietly')
            self.failing = True
            return False
        except Exception as e:      # never the bot's problem
            if not self.failing:
                logger.warning(f'Heartbeat failed: {e!r}')
            self.failing = True
            return False
        if self.failing:
            logger.info('Heartbeat to the farm again')
        self.failing = False
        self.sent += 1
        return True

    def run(self):
        while not self.stopped.is_set():
            self.send()
            self.stopped.wait(self.interval)

    def start(self) -> 'Heartbeat':
        self.thread = threading.Thread(target=self.run, daemon=True,
                                       name='heartbeat')
        self.thread.start()
        return self

    def stop(self):
        self.stopped.set()


def start_for(app, environ=None) -> Optional[Heartbeat]:
    """The application's heartbeat, if the farm asked for one."""
    where = from_env(environ)
    if where is None:
        return None
    logger.info(f"Heartbeat to the farm as '{where['role']}'")
    return Heartbeat(where['url'], where['role'],
                     lambda: snapshot(app)).start()
