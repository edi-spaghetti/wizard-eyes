"""A bot's chores: things it does every so often, e.g. the potion mixer's
move to another bank every 4-8 hours of play.

**The planner owns the timetable** (user, 2026-12-03: bots respect the
planner's schedule, not the other way round; a restart must not draw new
times). A bot run by a farm declares its chores in every heartbeat
(name, how often, when it last did each); the planner draws when each is
next due, in hours of the bot's PLAY time (its play hours on the planner
page; rests don't count), keeps that time, and sends it back in the
heartbeat's answer (``timetable``). The bot only reads it: due once the
time has come, and done when the bot says so, after which the planner
draws the next one. A restarted bot gets the same times back.

A bot run alone (no farm, so no planner) keeps its own timer, in play time
too, carried over between runs in a file.

Must stay Python 3.9 compatible (the VMs' venv).
"""
import json
import logging
import os
import random
import time
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

logger = logging.getLogger('wizard_eyes.chores')

SAVE_SECONDS = 300.0
"""Alone: save the play time left this often (a stop comes without
warning)."""


def local_file(role: str) -> Path:
    return Path(os.environ.get('LOCALAPPDATA') or Path.home()) / \
        'wizard-eyes' / f'chores-{role}.json'


class Chores:
    """
    :param reporter: returns the bot's planner reporter (or None: alone);
        called each time, as the reporter starts after the bot is set up
    :param role: names the local file when alone
    """

    def __init__(self, reporter: Callable[[], object], role: str = 'bot',
                 clock: Callable[[], float] = time.time,
                 path: Optional[Path] = None,
                 rng: Optional[random.Random] = None,
                 log: Optional[Callable[[str], None]] = None):
        self.reporter = reporter
        self.log = log or logger.info
        self.clock = clock
        self.path = path or local_file(role)
        self.rng = rng or random.Random()
        self.every: Dict[str, Tuple[float, float]] = {}
        self.last_done: Dict[str, float] = {}
        self._said: Dict[str, float] = {}
        # alone: name -> epoch it's due (play time left kept in the file)
        self._local: Dict[str, float] = {}
        self._loaded = False
        self._saved_at = 0.0

    # ------------------------------------------------------------ the bot
    def add(self, name: str, every: Tuple[float, float]):
        """A chore every ``every`` = (min, max) hours of play."""
        a, b = float(every[0]), float(every[1])
        if not 0 < a <= b:
            raise ValueError(f'chore {name}: expected 0 < min <= max hours')
        self.every[name] = (a, b)

    def due_at(self, name: str) -> Optional[float]:
        """When ``name`` is next due (epoch), or None: not known yet (the
        planner hasn't answered since the start)."""
        r = self.reporter()
        if r is not None:
            return (getattr(r, 'timetable', None) or {}).get(
                'chores', {}).get(name)
        self._load()
        return self._local.get(name)

    def due(self, name: str) -> bool:
        at = self.due_at(name)
        if at is None:
            return False
        self._keep()
        done = self.last_done.get(name)
        if done is not None and done >= at:
            return False        # done: waiting for the planner's next time
        due = self.clock() >= at
        if self._said.get(name) != at:
            self._said[name] = at
            when = time.strftime('%H:%M', time.localtime(at))
            self.log(f'Next {name.replace("_", " ")}: {when}'
                     + (' (now)' if due else '')
                     + ('' if self.reporter() is None
                        else " (the planner's timetable)"))
        return due

    def done(self, name: str):
        now = self.clock()
        self.last_done[name] = now
        if self.reporter() is None:
            self._load()
            self._local[name] = now + self._draw(name)
            self._save()
        r = self.reporter()
        if r is not None and hasattr(r, 'send'):
            r.send()        # (the planner draws the next time sooner)

    def declared(self) -> Dict[str, dict]:
        """What goes in the heartbeat."""
        return {n: {'every': list(e), 'done': self.last_done.get(n)}
                for n, e in self.every.items()}

    # -------------------------------------------------------------- alone
    def _draw(self, name: str) -> float:
        return self.rng.uniform(*self.every[name]) * 3600

    def _load(self):
        if self._loaded:
            return
        self._loaded = True
        now = self.clock()
        try:
            left = json.loads(self.path.read_text())
            if not isinstance(left, dict):
                left = {}
        except (OSError, ValueError):
            left = {}
        for name, (a, b) in self.every.items():
            s = left.get(name)
            if isinstance(s, (int, float)) and 0 <= s <= b * 3600:
                self._local[name] = now + s
            else:
                self._local[name] = now + self._draw(name)
        self._save()

    def _keep(self):
        if self.reporter() is None and \
                self.clock() - self._saved_at > SAVE_SECONDS:
            self._save()

    def _save(self):
        self._saved_at = self.clock()
        now = self.clock()
        left = {n: max(0.0, at - now) for n, at in self._local.items()}
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(left))
        except OSError as e:
            logger.warning(f'Could not save the chores: {e}')
