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

Restarts depend on why it went down (user, 2026-12-02; :func:`cause`):

* **network** trouble (the bot said so: ``network: ...``, or its reason /
  its failed start's output names a connection, the VPN, a timeout...):
  it keeps trying, with longer breaks each time (``BACKOFF``: 2, 5, 15,
  30, then 60 min), and says so on Telegram at the ``ALERT_AFTER``-th try;
* anything **else** (it crashed, it's stuck = silent without saying it
  stopped, its login failed): at most ``MAX_STARTS`` starts in
  ``STARTS_WINDOW``; then it stops the bot for good (a stop job, so
  nothing is left hanging), raises an alarm and says so on Telegram,
  until a person starts or stops it.

Once a bot runs again, its count starts over. Alerts go only while the loop
acts (while it watches, the old watchdog's own alerts still go).
"""
import logging
import re
import threading
import time
from typing import Callable, Dict, List, Optional

from . import farms as farms_mod
from . import schedule as schedule_mod
from .jobs import Jobs, Refused
from .store import HAND, PlannerStore
from .watch import GONE_STATES, SILENT_AFTER

logger = logging.getLogger(__name__)

INTERVAL = 30.0
GRACE = 300.0
"""After the loop starts a bot, it waits this long before judging it."""
WARMUP = SILENT_AFTER + 2 * INTERVAL
"""After the planner starts, it only watches this long: until then a bot
that kept working while the planner was down looks silent (2026-12-03: a
planner restart nearly restarted the working mixer as "stuck")."""
MAX_STARTS = 3
STARTS_WINDOW = 2 * 3600.0
BACKOFF = (2 * 60.0, 5 * 60.0, 15 * 60.0, 30 * 60.0, 60 * 60.0)
"""Breaks before each next try while the trouble is the network."""
ALERT_AFTER = 3
DOWN_STATES = ('failed', 'banned')
FINE_STATES = ('working', 'resting', 'waiting', 'paused')
"""A bot in one of these is up again: its counts start over."""
BY = 'group loop'
NETWORK = re.compile(
    r'^network:|network|connect|disconnect|timed? ?out|unreachable|dns|'
    r'\bvpn\b|tunnel|wireguard|login server|socket|ssl|no route|internet',
    re.I)


def cause(p: dict, entry: dict, failed_job: Optional[dict]) -> str:
    """Why a bot that should run doesn't: ``network`` or ``other`` (its
    stuck / crashed / anything else). From what it said last (its state's
    reason), else its last failed start's output."""
    if p.get('stuck'):
        return 'other'
    texts = []
    if p.get('state') in GONE_STATES:
        texts.append(str((entry.get('state') or {}).get('reason') or ''))
    if failed_job:
        r = failed_job.get('result') or {}
        texts += [str(r.get('error') or ''), str(failed_job.get('last') or '')]
    return 'network' if any(NETWORK.search(t) for t in texts if t) \
        else 'other'


class GroupLoop:
    def __init__(self, store: PlannerStore, interval: float = INTERVAL,
                 jobs: Optional[Jobs] = None,
                 alert: Optional[Callable[[dict, str], None]] = None,
                 claims=None,
                 stale: Optional[Callable[[], Optional[str]]] = None,
                 warmup: float = WARMUP):
        self.store = store
        self.awake_at = store.clock() + warmup  # (acts from then on)
        self.stale = stale          # (why the bots' reports are old, if)
        self.claims = claims        # (.claims: one planner acts on a farm)
        self.interval = interval
        self.jobs = jobs or Jobs(store)
        self.alert = alert or self._telegram
        self._alerts: Dict[str, object] = {}
        self.stopped = threading.Event()
        self.thread: Optional[threading.Thread] = None
        self.starts: Dict[str, List[float]] = {}     # role -> loop starts
        self.net: Dict[str, int] = {}                # role -> network tries
        self.acted: Dict[str, float] = {}            # role -> last action
        self.gave_up: Dict[str, float] = {}
        self.said: Dict[str, str] = {}               # role -> last "would"
        self.last: Dict[str, dict] = {}              # farm -> last tick
        self.lock = threading.Lock()

    def _telegram(self, f: dict, text: str):
        """The farm's Telegram alerts (wizard_eyes.botfarm.alerts: paired
        chat in its state folder; nothing sent if it isn't set up)."""
        a = self._alerts.get(f['name'])
        if a is None:
            from ..botfarm.alerts import Alerts, Telegram, stored_token
            from ..botfarm.farm import DEFAULT_CREDENTIAL
            cred = ((f.get('definition') or {}).get('alerts') or {}).get(
                'credential') or DEFAULT_CREDENTIAL
            a = Alerts(Telegram(f['state_dir'], lambda: stored_token(cred)))
            a.start()
            self._alerts[f['name']] = a
        a.say(text)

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
            if (f.get('definition') or {}).get('holding'):
                continue            # (No group: nothing runs there)
            try:
                out[f['name']] = self.tick_farm(f, now)
            except Exception as e:                  # never the whole loop
                logger.exception(f"group loop, farm {f['name']}")
                out[f['name']] = {'error': str(e), 'at': now, 'bots': []}
        with self.lock:
            self.last = out
        if self.claims is not None:
            try:
                self.claims.save()      # (keeps its claim in the file)
            except OSError as e:
                logger.warning(f'planner claims: {e}')
        return out

    def tick_farm(self, f: dict, now: float) -> dict:
        farm = farms_mod.load(f['folder'])
        act = bool((farm.get('loop') or {}).get('act'))
        blocked = None
        if act and self.claims is not None and f['name'] in self.claims.farms \
                and not self.claims.acting(f['name']):
            from .claims import ClaimRefused
            try:
                self.claims.act(f['name'])
            except ClaimRefused as e:
                act, blocked = False, str(e)    # watching until it's free
        old_news = self.stale() if self.stale else None
        bots_now = self.store.bots()
        hand_vms = {lk['vm'] for lk in self.store.locks()
                    if lk['role'] == HAND}
        blackout = self.store.in_blackout(now)
        open_vms = {j['vm'] for j in self.store.jobs(200, open_only=True)}
        plans: Dict[str, dict] = {}
        for vm, b in farm['bots'].items():
            # (diagnostic roles are a person's to start: never the loop's)
            runnable = [n for n in b['roles'] if farm['roles'][n]['script']
                        and not farms_mod.is_diagnostic(farm['roles'][n])]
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
            entry = bots_now.get(role) or {}
            p.update(self._running(entry, now))
            if p['running'] and p['state'] in FINE_STATES:
                self.net.pop(role, None)            # up again: counts over
            p['tries'] = self.net.get(role, 0)
            if farm['roles'][role]['definition'].get('loop') is False:
                p['why'] = 'a one-off role (farm.json "loop": false)'
                continue
            if vm in hand_vms:
                p['why'] = 'played by hand'
                continue
            if blackout:
                p['why'] = f"blackout: {blackout[0]['reason']}"
                continue
            if old_news:
                p['why'] = old_news
                continue
            if now < self.awake_at:
                p['why'] = ('planner just started: watching for '
                            f'{self.awake_at - now:.0f} s first')
                continue
            if vm in open_vms:
                p['why'] = 'a job is open on its VM'
                continue
            acted = self.acted.get(role, 0)
            said_down = p['state'] in GONE_STATES and float(
                (entry.get('state') or {}).get('updated') or 0) > acted
            if now - acted < GRACE and not said_down:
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
            if p['want'] and not p['running']:
                p['cause'] = cause(p, entry, self._failed_start(role, acted))
                p['down_at'] = float((entry.get('state') or {}).get(
                    'since') or entry.get('alive') or 0)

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
                self._do(f, p, act, now)
        return {'at': now, 'act': act, 'blocked': blocked,
                'bots': list(plans.values()),
                'halted': {g: self.halted(g) for g in farm['groups']
                           if self.halted(g)},
                'staggered': sorted(g for g, gd in farm['groups'].items()
                                    if gd.get('rests') == 'staggered')}

    def _failed_start(self, role: str, since: float) -> Optional[dict]:
        """The loop's last start of ``role``, if it failed (its output may
        say why)."""
        if not since:
            return None
        for j in self.store.jobs(50):
            if j['role'] == role and j['kind'] in ('bot_start',
                                                   'bot_restart'):
                return j if j['state'] in ('failed', 'lost') and \
                    (j['created'] or 0) >= since - 1 else None
        return None

    def _do(self, f: dict, p: dict, act: bool, now: float):
        role, action = p['role'], p['action']
        why = p['why']
        if action in ('start', 'restart') and p.get('cause') == 'network':
            # a break before each try, longer each time (from when it went
            # down, or the last try)
            n = self.net.get(role, 0)
            wait = BACKOFF[min(n, len(BACKOFF) - 1)]
            left = max(self.acted.get(role, 0), p.get('down_at') or 0) \
                + wait - now
            if left > 0:
                p['action'] = None
                p['why'] = (f'{why}; network trouble: try {n + 1} in '
                            f'{left / 60:.0f} min')
                return
            why += f'; network trouble, try {n + 1}'
        elif action in ('start', 'restart'):
            if p.get('stuck'):
                why += '; stuck (silent)'
            elif p.get('state') in GONE_STATES:
                why += f"; it went down ({p['state']})"
        text = f'{action} {role}: {why}'
        if not act:
            if self.said.get(role) != action:
                self.said[role] = action
                self.store.event('loop', role, 'would ' + text)
            return
        self.said.pop(role, None)
        if action in ('start', 'restart') and p.get('cause') == 'network':
            self.net[role] = self.net.get(role, 0) + 1
            if self.net[role] == ALERT_AFTER:
                msg = (f'{role}: network trouble, {ALERT_AFTER} tries so '
                       'far; the planner keeps trying, at most hourly')
                self.store.event('alarm', role, msg)
                self.alert(f, msg)
        elif action in ('start', 'restart'):
            recent = [t for t in self.starts.get(role, [])
                      if now - t < STARTS_WINDOW]
            if len(recent) >= MAX_STARTS:
                self.gave_up[role] = now
                p['action'], p['why'] = 'stop', why + '; given up'
                msg = (f'{role}: {len(recent)} restarts in '
                       f'{STARTS_WINDOW / 3600:.0f} h and still down '
                       f"({p.get('state') or 'silent'}): stopped; "
                       'start it from the planner page')
                self.store.event('alarm', role, msg)
                self.alert(f, msg)
                action, text = 'stop', f'stop {role}: given up'
            else:
                self.starts[role] = recent + [now]
        self.acted[role] = now
        try:
            self.jobs.bot(role, action, by=BY, auto=True)
            self.store.event('loop', role, text)
        except Refused as e:
            self.store.event('loop', role, f"can't {text}: {e}")

    def forget(self, role: str):
        """A person started or stopped it: the loop's count starts over."""
        self.gave_up.pop(role, None)
        self.starts.pop(role, None)
        self.net.pop(role, None)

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
