"""How a bot talks to the farm's planner: heartbeat, status, steps and
commands, with no network code in the bot.

``Application.run`` starts a :class:`Reporter` when a farm started the bot
(the same variables as :mod:`wizard_eyes.heartbeat`:
``WIZARD_EYES_COORDINATOR`` and ``WIZARD_EYES_ROLE``). Four kinds of
message:

=========  ===============  =========================  ======================
message    direction        when                       carries
=========  ===============  =========================  ======================
heartbeat  bot -> planner   every ``INTERVAL`` s       :func:`heartbeat.snapshot` + VM
status     bot -> planner   when it changes            a state from ``STATES``,
                                                       a one-line reason, numbers
step       bot -> planner   each step                  name, done / total
command    planner -> bot   in any message's answer    name + args
=========  ===============  =========================  ======================

**Status is not logging.** It's what the bot is doing, in words the planner
can act on (``stuck`` -> restart, ``banned`` -> stop and alert,
``resting`` -> leave alone). The engine sets ``starting``, ``logging_in``,
``working``, ``resting``, ``paused``, ``stopping``, ``failed`` and ``banned``
itself; a bot adds ``waiting`` (on a partner, an update...) and ``stuck``
with :meth:`Application.report`. Numbers are the farm's own (herbs cleaned,
gold made): a small dict of plain values.

**Steps** are what logs carry as prose ("bank: withdraw herbs 3/28"):
:meth:`Application.step`. They feed the UI's progress line and the
"no progress for N minutes" rule.

**Commands** come back in the answer to any message (a heartbeat at
least every ``INTERVAL`` s; a status or step sooner). The engine handles ``stop``, ``pause``, ``resume`` and ``rest_now``
(args ``minutes``); anything else goes to :meth:`Application.on_command`.
Each is answered once (done / failed + a result).

Nothing here may get in the bot's way: every message goes from one thread,
with short timeouts. A planner that can't be reached is said once in the log;
the latest status and step are kept and sent when it's back (steps in
between are counted, not queued).

Must stay Python 3.9 compatible (the VMs' venv).
"""
import collections
import logging
import socket
import threading
import time
from typing import Any, Callable, Deque, Dict, List, Optional

from . import heartbeat
from .coordination import (STATES, Coordinator, CoordinatorRefused,
                           CoordinatorUnavailable)

logger = logging.getLogger('wizard_eyes.planner_client')

INTERVAL = 30.0
STEP_GAP = 2.0          # at most one step message per STEP_GAP seconds
REASON_LENGTH = 200
ENGINE_COMMANDS = ('stop', 'pause', 'resume', 'rest_now')


class Command:
    """One command from the planner. :meth:`done` / :meth:`failed` answer
    it (once; a command nobody answers is answered 'not handled')."""

    def __init__(self, data: Dict[str, Any], reporter: 'Reporter'):
        self.id = data['id']
        self.name = data['name']
        self.args = data.get('args') or {}
        self.reporter = reporter
        self.answered = False

    def done(self, result: Any = None):
        self._answer(True, result)

    def failed(self, reason: str):
        self._answer(False, reason)

    def _answer(self, ok: bool, result: Any):
        if self.answered:
            return
        self.answered = True
        self.reporter.answer(self.id, ok, result)

    def __repr__(self):
        return f'Command({self.name!r}, {self.args!r})'


class Reporter:
    """The bot's side of the protocol: one thread sends everything.

    :param beat: what goes in a heartbeat (called from the thread)
    :param client: a :class:`~wizard_eyes.coordination.Coordinator`, or
        anything with its ``heartbeat`` / ``set_state`` / ``set_step`` /
        ``command_done`` calls (tests)
    """

    def __init__(self, url: str, role: str,
                 beat: Callable[[], Dict[str, Any]],
                 interval: float = INTERVAL, client=None,
                 step_gap: float = STEP_GAP):
        self.role = role
        self.beat = beat
        self.interval = interval
        self.step_gap = step_gap
        self.client = client or Coordinator(url, role)
        self.vm = socket.gethostname()
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.stopped = threading.Event()
        self.thread: Optional[threading.Thread] = None
        self.failing = False
        self.sent = 0
        # latest of each, sent when changed (None: nothing new)
        self.state: Optional[Dict[str, Any]] = None
        self._state_dirty = False
        self._step: Optional[Dict[str, Any]] = None
        self._steps_since = 0
        self._last_step_sent = 0.0
        self._answers: List[tuple] = []
        self._beat_now = False
        self.commands: Deque[Command] = collections.deque()
        self.timetable: Optional[Dict[str, Any]] = None
        """The planner's timetable for this bot, from the last heartbeat's
        answer: ``{"chores": {name: epoch due}, "play_until": epoch or
        None}`` (:mod:`wizard_eyes.chores`)."""

    # ------------------------------------------------- the bot's thread
    def report(self, state: str, reason: str = '',
               numbers: Optional[Dict[str, Any]] = None) -> bool:
        """Set the bot's status; sent at once (from the thread). Returns
        False for a state not in ``STATES`` (logged, not raised: a typo
        mustn't stop a bot)."""
        if state not in STATES:
            logger.warning(f'Unknown status {state!r} not reported '
                           f'(known: {", ".join(STATES)})')
            return False
        new = {'state': state, 'reason': str(reason or '')[:REASON_LENGTH],
               'numbers': dict(numbers or {})}
        with self.lock:
            if new == self.state:
                return True
            self.state = new
            self._state_dirty = True
        self.wake.set()
        return True

    def step(self, name: str, done: Any = None, total: Any = None):
        """The step the bot is on. Many steps a second are fine: the latest
        is sent, the others counted."""
        with self.lock:
            self._step = {'name': str(name), 'done': done, 'total': total}
            self._steps_since += 1
        self.wake.set()

    def next_command(self) -> Optional[Command]:
        try:
            return self.commands.popleft()
        except IndexError:
            return None

    def answer(self, command_id: str, ok: bool, result: Any):
        with self.lock:
            self._answers.append((command_id, ok, result))
        self.wake.set()

    # ---------------------------------------------------- the sender
    def _call(self, what: str, fn, *args, **kwargs) -> Any:
        try:
            out = fn(*args, **kwargs)
        except CoordinatorUnavailable as e:
            if not self.failing:
                logger.warning(f'No {what} to the planner ({e}); '
                               f'trying again quietly')
            self.failing = True
            raise
        except Exception as e:      # never the bot's problem
            if not self.failing:
                logger.warning(f'{what.capitalize()} to the planner '
                               f'failed: {e!r}')
            self.failing = True
            raise CoordinatorUnavailable(repr(e))
        if self.failing:
            logger.info('Talking to the planner again')
        self.failing = False
        self.sent += 1
        return out

    def send_heartbeat(self) -> bool:
        try:
            beat = dict(self.beat())
            beat['vm'] = self.vm
            answer = self._call('heartbeat', self.client.heartbeat, beat)
        except CoordinatorUnavailable:
            return False
        self._take_commands(answer)
        if isinstance(answer, dict) and isinstance(
                answer.get('timetable'), dict):
            self.timetable = answer['timetable']
        return True

    def _take_commands(self, answer: Any):
        if not isinstance(answer, dict):
            return
        for c in answer.get('commands') or []:
            try:
                cmd = Command(c, self)
            except (KeyError, TypeError):
                logger.warning(f'Bad command from the planner: {c!r}')
                continue
            logger.info(f'Command from the planner: {cmd.name} {cmd.args}')
            self.commands.append(cmd)

    def send_changes(self, now: float) -> bool:
        """Status, step and answers that changed. False if any didn't go."""
        ok = True
        with self.lock:
            state = self.state if self._state_dirty else None
            step = (dict(self._step, steps=self._steps_since)
                    if self._steps_since
                    and now - self._last_step_sent >= self.step_gap else None)
            answers, self._answers = self._answers, []
        if state is not None:
            try:
                self._take_commands(
                    self._call('status', self.client.set_state, **state))
                with self.lock:
                    if self.state == state:
                        self._state_dirty = False
            except CoordinatorUnavailable:
                ok = False
        if step is not None:
            try:
                self._take_commands(
                    self._call('step', self.client.set_step, **step))
                with self.lock:
                    self._steps_since -= step['steps']
                    self._last_step_sent = now
            except CoordinatorUnavailable:
                ok = False
        unsent = []
        for a in answers:
            try:
                self._call('answer', self.client.command_done, *a)
            except CoordinatorRefused:
                pass    # (a refusal won't change: not sent again)
            except CoordinatorUnavailable:
                unsent.append(a)
                ok = False
        if unsent:
            with self.lock:
                self._answers[:0] = unsent
        return ok

    def flush(self, now: Optional[float] = None) -> bool:
        """Send what's changed, then a heartbeat (also the command poll)."""
        now = time.time() if now is None else now
        ok = self.send_changes(now)
        return self.send_heartbeat() and ok

    def run(self):
        next_beat = 0.0
        while not self.stopped.is_set():
            now = time.time()
            if self._beat_now:
                self._beat_now = False
                next_beat = now
            if now >= next_beat:
                self.flush(now)
                next_beat = now + self.interval
            else:
                self.send_changes(now)
            with self.lock:
                pending_step = self._steps_since and \
                    now - self._last_step_sent < self.step_gap
            # a step held back by STEP_GAP: come back for it
            wait = max(0.05, next_beat - time.time())
            if pending_step:
                wait = min(wait, self.step_gap)
            self.wake.wait(wait)
            self.wake.clear()

    def start(self) -> 'Reporter':
        self.thread = threading.Thread(target=self.run, daemon=True,
                                       name='planner-client')
        self.thread.start()
        return self

    def stop(self, timeout: float = 5.0):
        """Stop the thread, then send the last status / answers once (a
        bot stopping says so)."""
        self.stopped.set()
        self.wake.set()
        if self.thread is not None and \
                self.thread is not threading.current_thread():
            self.thread.join(timeout)
        # (handed to the bot but never done: say so, rather than leave
        # the planner waiting)
        while True:
            cmd = self.next_command()
            if cmd is None:
                break
            cmd.failed('the bot stopped first')
        self._last_step_sent = 0.0
        self.flush()

    def send(self) -> bool:
        """A heartbeat now (e.g. a rest just started), from the thread
        (the old ``Heartbeat.send``)."""
        self._beat_now = True
        self.wake.set()
        return True


def report_once(state: str, reason: str = '', environ=None) -> bool:
    """One status to the farm's planner without a running application
    (e.g. the first login failed, before the bot's reporter starts), so
    the planner knows why it went down. False: no farm, or not reached."""
    where = heartbeat.from_env(environ)
    if where is None or state not in STATES:
        return False
    try:
        Coordinator(where['url'], where['role']).set_state(
            state, str(reason or '')[:REASON_LENGTH])
        return True
    except Exception as e:
        logger.warning(f'Could not tell the planner {state}: {e}')
        return False


def start_for(app, environ=None) -> Optional[Reporter]:
    """The application's reporter, if a farm started it."""
    where = heartbeat.from_env(environ)
    if where is None:
        return None
    logger.info(f"Reporting to the planner as '{where['role']}'")
    return Reporter(where['url'], where['role'],
                    lambda: heartbeat.snapshot(app)).start()
