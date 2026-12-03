"""Each bot's timetable, owned by the planner (user, 2026-12-03: "the bots
should respect the planner's schedule, not the other way around"; a
restarted bot reads its schedule, it doesn't draw a new one).

The timetable goes back to the bot in every heartbeat's answer::

    {"play_until": epoch or None,      # end of its play block (None: no
                                       # end within a week / not playing)
     "chores": {"bank_move": epoch}}   # when each chore is next due

Chores (:mod:`wizard_eyes.chores`) are what a bot does every so often. The
bot declares them in its heartbeat (``{"bank_move": {"every": [4, 8],
"done": epoch or null}}``: how often, in hours of play, and when it last did
it); a farm.json role may override how often (``"chores": {"bank_move":
{"every": [4, 8]}}``). The planner draws each next time ONCE, counting only
the bot's play hours (its schedule's windows; no schedule = the clock), and
keeps it (meta ``chore:<role>:<name>``) until the bot says it's done.
"""
import json
import logging
import random
from typing import Dict, List, Optional, Tuple

from . import farms as farms_mod
from . import schedule as schedule_mod

logger = logging.getLogger(__name__)

MAX_HOURS = 7 * 24.0


def advance(blocks: Optional[List[dict]], vm: str, since: float,
            hours: float) -> float:
    """``since`` plus ``hours`` of play (only the bot's play windows count;
    no schedule: plain hours)."""
    left = hours * 3600
    if not blocks:
        return since + left
    t = since
    for _ in range(20):                         # (a week at a time)
        ws = schedule_mod.windows(blocks, vm, t, days=8)
        for w in ws:
            if w['end'] <= t:
                continue
            start = max(w['start'], t)
            if start + left <= w['end']:
                return start + left
            left -= w['end'] - start
            t = w['end']
        t = max(t, ws[-1]['end'] if ws else t) + 1
    return since + hours * 3600                 # (no play windows at all)


def _every(c) -> Optional[Tuple[float, float]]:
    try:
        a, b = (float(x) for x in c)
    except (TypeError, ValueError):
        return None
    return (a, b) if 0 < a <= b <= MAX_HOURS else None


class Timetable:

    def __init__(self, store, rng: Optional[random.Random] = None):
        self.store = store
        self.rng = rng or random.Random()

    def home(self, role: str) -> Tuple[Optional[str], Optional[list], dict]:
        """(vm, schedule, the role's farm.json chores) of a role."""
        for f in self.store.farms():
            try:
                farm = farms_mod.load(f['folder'])
            except Exception:
                continue
            if role not in farm['roles']:
                continue
            over = farm['roles'][role]['definition'].get('chores') or {}
            for vm, b in farm['bots'].items():
                if role in b['roles']:
                    return vm, b['schedule'], over
            return None, None, over
        return None, None, {}

    def key(self, role: str, name: str) -> str:
        return f'chore:{role}:{name}'

    def saved(self, role: str, name: str) -> Optional[dict]:
        try:
            v = json.loads(self.store.meta_get(self.key(role, name)) or 'null')
        except ValueError:
            return None
        return v if isinstance(v, dict) and 'at' in v else None

    def answer(self, role: str, beat: dict) -> dict:
        """The timetable for a heartbeat from ``role``."""
        now = self.store.clock()
        vm, blocks, over = self.home(role)
        out: Dict[str, float] = {}
        chores = beat.get('chores')
        for name, c in (chores.items() if isinstance(chores, dict) else []):
            if not isinstance(c, dict):
                continue
            every = _every((over.get(name) or {}).get('every')) or \
                _every(c.get('every'))
            if every is None:
                continue
            saved = self.saved(role, name)
            done = c.get('done')
            done = float(done) if isinstance(done, (int, float)) else None
            if saved is None or (done is not None
                                 and done > float(saved.get('from', 0)) + 1):
                base = done if done is not None else now
                hours = self.rng.uniform(*every)
                at = advance(blocks, vm or role, base, hours)
                saved = {'at': at, 'from': base, 'hours': round(hours, 2)}
                self.store.meta_set(self.key(role, name), json.dumps(saved))
                self.store.event('chore', role, (
                    f"{name.replace('_', ' ')} "
                    + ('done; ' if done is not None else '')
                    + f'next after {hours:.1f} h of play'))
            out[name] = saved['at']
        st = schedule_mod.state_at(blocks, vm or role, now) \
            if vm is not None and blocks is not None else None
        return {'chores': out,
                'play_until': (st['until'] if st and st['playing'] else None)}

    def chores_of(self, role: str) -> Dict[str, float]:
        """What's kept for ``role`` (for the page): name -> epoch due."""
        prefix = f'chore:{role}:'
        out = {}
        for row in self.store._q('select key from meta where key like ?',
                                 (prefix + '%',)):
            s = self.saved(role, row['key'][len(prefix):])
            if s:
                out[row['key'][len(prefix):]] = s['at']
        return out
