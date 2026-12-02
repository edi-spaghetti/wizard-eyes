"""The group loop (user, 2026-12-02: it replaces the old watchdog at the
swap). Every ``interval`` seconds, for each farm, it works out what each
bot should be doing (its play hours, its group's rules) and compares that
with what it is doing (its heartbeat), then starts, stops or restarts it.

It first only OBSERVES (user: "observe for a short period before acting"):
it shows and logs what it *would* do; a farm's switch on the planner page
(``farm.local.json`` ``"loop": {"act": true}``) lets it act, through the
same jobs a person's buttons queue (run by the host agents).

Left alone, always: a bot not in phase ``bot``; one being played by hand;
one with a job open on its VM; one the loop acted on in the last
``GRACE`` seconds (starting up); everything during a game blackout; a bot
a person stopped (bot-control's ``wanted`` = stop: a person's stop wins);
a bot with several runnable roles (which one is a person's choice); a
one-off role (farm.json ``"loop": false``, e.g. a test that runs once).

What a bot should do:

* its play hours (:mod:`.schedule`): play time = run, rest time = stop
  (no schedule: any time);
* its group's rules: ``start`` / ``rests`` ``together`` = all of the group
  or none; ``if_one_stops`` ``pause_partners`` = while a member is down
  (failed, or the loop gave up on it) the others stop, and go on when it's
  back; ``stop_all`` = the whole group stops and stays stopped until
  Resume on the page; ``rests`` ``staggered`` isn't enforced yet (each
  bot keeps its own hours).

Restarts (for now, one rule for every cause): at most ``MAX_STARTS``
starts of a bot in ``STARTS_WINDOW``; then it gives up on it (an alarm)
until a person starts or stops it.
"""
import logging
import threading
import time
from typing import Dict, List, Optional

from . import farms as farms_mod
from . import schedule as schedule_mod
from .jobs import Jobs, Refused
from .store import HAND, PlannerStore
from .watch import GONE_STATES, SILENT_AFTER

logger = logging.getLogger(__name__)

INTERVAL = 30.0
GRACE = 300.0
"""After the loop starts a bot, it waits this long before judging it."""
MAX_STARTS = 3
STARTS_WINDOW = 2 * 3600.0
DOWN_STATES = ('failed', 'banned')
BY = 'group loop'


class GroupLoop:
    def __init__(self, store: PlannerStore, interval: float = INTERVAL,
                 jobs: Optional[Jobs] = None):
        self.store = store
        self.interval = interval
        self.jobs = jobs or Jobs(store)
        self.stopped = threading.Event()
        self.thread: Optional[threading.Thread] = None
        self.starts: Dict[str, List[float]] = {}     # role -> loop starts
        self.acted: Dict[str, float] = {}            # role -> last action
        self.gave_up: Dict[str, float] = {}
        self.said: Dict[str, str] = {}               # role -> last "would"
        self.last: Dict[str, dict] = {}              # farm -> last tick
        self.lock = threading.Lock()

    # ------------------------------------------------------------ state
    def halted(self, group: str) -> Optional[str]:
        return self.store.meta_get(f'halted:{group}')

    def resume(self, group: str):
        self.store.meta_set(f'halted:{group}', None)
        self.store.event('loop', group, 'resumed')

    def _running(self, entry: dict, now: float) -> dict:
        seen = max(float(entry.get('alive') or 0),
                   float(entry.get('updated') or 0))
        state = (entry.get('state') or {}).get('state')
        heard = bool(seen) and now - seen <= SILENT_AFTER
        return {'running': heard and state not in GONE_STATES,
                'heard': heard, 'state': state,
                # was alive, now silent, never said it stopped: stuck
                'stuck': bool(seen) and not heard
                and state not in GONE_STATES}

    # ------------------------------------------------------------- tick
    def tick(self) -> Dict[str, dict]:
        now = self.store.clock()
        out = {}
        for f in self.store.farms():
            try:
                out[f['name']] = self.tick_farm(f, now)
            except Exception as e:                  # never the whole loop
                logger.exception(f"group loop, farm {f['name']}")
                out[f['name']] = {'error': str(e), 'at': now, 'bots': []}
        with self.lock:
            self.last = out
        return out

    def tick_farm(self, f: dict, now: float) -> dict:
        farm = farms_mod.load(f['folder'])
        act = bool((farm.get('loop') or {}).get('act'))
        bots_now = self.store.bots()
        hand_vms = {lk['vm'] for lk in self.store.locks()
                    if lk['role'] == HAND}
        blackout = self.store.in_blackout(now)
        open_vms = {j['vm'] for j in self.store.jobs(200, open_only=True)}
        plans: Dict[str, dict] = {}
        for vm, b in farm['bots'].items():
            runnable = [n for n in b['roles'] if farm['roles'][n]['script']]
            p = {'vm': vm, 'group': b['group'], 'role': None, 'want': None,
                 'why': '', 'action': None}
            plans[vm] = p
            if b['phase'] != 'bot':
                p['why'], p['off'] = f"phase {b['phase']}", True
                continue
            if len(runnable) != 1:
                p['why'] = ('no role' if not runnable else
                            f"{len(runnable)} roles: a person's choice")
                p['off'] = not runnable
                continue
            role = p['role'] = runnable[0]
            p.update(self._running(bots_now.get(role) or {}, now))
            if farm['roles'][role]['definition'].get('loop') is False:
                p['why'] = 'a one-off role (farm.json "loop": false)'
                continue
            if vm in hand_vms:
                p['why'] = 'played by hand'
                continue
            if blackout:
                p['why'] = f"blackout: {blackout[0]['reason']}"
                continue
            if vm in open_vms:
                p['why'] = 'a job is open on its VM'
                continue
            if now - self.acted.get(role, 0) < GRACE:
                p['why'] = 'just acted on: waiting'
                continue
            if farms_mod.wanted(f['state_dir'], role) == 'stop':
                p['why'], p['off'] = 'stopped by a person', True
                continue
            if role in self.gave_up:
                p['why'] = 'given up on (too many starts): start it by hand'
                p['off'] = True
                continue
            st = schedule_mod.state_at(b['schedule'], vm, now) \
                if b['schedule'] is not None else None
            p['want'] = True if st is None else st['playing']
            p['why'] = ('no play hours: any time' if st is None else
                        'play time' if st['playing'] else 'rest time')
            if p['state'] in DOWN_STATES and not p['heard']:
                p['down'] = True

        # the groups' rules
        for g, gd in farm['groups'].items():
            members = [plans[vm] for vm in gd.get('members') or []
                       if vm in plans]
            if not members:
                continue
            halted = self.halted(g)
            if halted:
                for p in members:
                    if p['want'] is not None:
                        p['want'], p['why'] = False, f'group halted: {halted}'
                continue
            judged = [p for p in members if p['want'] is not None]
            if 'together' in (gd.get('start'), gd.get('rests')):
                # (off: resting, or can't play; a bot just starting, being
                # played by hand or with a job open isn't)
                off = [p for p in members
                       if p['want'] is False or p.get('off')]
                if off and judged:
                    names = ', '.join(f"{p['vm']} ({p['why'] or 'off'})"
                                      for p in off)
                    for p in judged:
                        if p['want'] and p not in off:
                            p['want'] = False
                            p['why'] = f'group plays together: {names}'
            down = [p for p in members if p.get('down') or (
                p['role'] in self.gave_up)]
            rule = gd.get('if_one_stops')
            if down and rule in ('pause_partners', 'stop_all'):
                names = ', '.join(p['vm'] for p in down)
                if rule == 'stop_all' and act:
                    self.store.meta_set(f'halted:{g}', f'{names} down')
                    self.store.event('alarm', g,
                                     f'{names} down: the whole group stops '
                                     '(Resume on the planner page)')
                for p in judged:
                    if p not in down and p['want']:
                        p['want'] = False
                        p['why'] = (f'{names} down: group stops'
                                    if rule == 'stop_all'
                                    else f'partner {names} down: paused')

        # what to do about it
        for p in plans.values():
            if p['want'] is None:
                continue
            if p['want'] and not p['running']:
                p['action'] = 'restart' if p['stuck'] else 'start'
            elif not p['want'] and p['running']:
                p['action'] = 'stop'
            if p['action']:
                self._do(p, act, now)
        return {'at': now, 'act': act, 'bots': list(plans.values()),
                'halted': {g: self.halted(g) for g in farm['groups']
                           if self.halted(g)},
                'staggered': sorted(g for g, gd in farm['groups'].items()
                                    if gd.get('rests') == 'staggered')}

    def _do(self, p: dict, act: bool, now: float):
        role, action = p['role'], p['action']
        text = f"{action} {role}: {p['why']}" + (
            ' (stuck: silent)' if p.get('stuck') and action == 'restart'
            else '')
        if not act:
            if self.said.get(role) != action:
                self.said[role] = action
                self.store.event('loop', role, 'would ' + text)
            return
        self.said.pop(role, None)
        if action in ('start', 'restart'):
            recent = [t for t in self.starts.get(role, [])
                      if now - t < STARTS_WINDOW]
            if len(recent) >= MAX_STARTS:
                self.gave_up[role] = now
                p['action'] = None
                self.store.event('alarm', role,
                                 f'{len(recent)} starts in '
                                 f'{STARTS_WINDOW / 3600:.0f} h: the group '
                                 'loop gives up on it (start it by hand)')
                return
            self.starts[role] = recent + [now]
        self.acted[role] = now
        try:
            self.jobs.bot(role, action, by=BY)
            self.store.event('loop', role, text)
        except Refused as e:
            self.store.event('loop', role, f"can't {text}: {e}")

    def forget(self, role: str):
        """A person started or stopped it: the loop's count starts over."""
        self.gave_up.pop(role, None)
        self.starts.pop(role, None)

    # ------------------------------------------------------------- run
    def run(self):
        while not self.stopped.is_set():
            try:
                self.tick()
            except Exception:
                logger.exception('group loop')
            self.stopped.wait(self.interval)

    def start(self) -> 'GroupLoop':
        self.thread = threading.Thread(target=self.run, daemon=True,
                                       name='planner-loop')
        self.thread.start()
        return self

    def stop(self):
        self.stopped.set()
