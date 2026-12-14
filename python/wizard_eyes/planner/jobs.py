"""Jobs: the long actions host agents run for the planner (build step 3).

The planner never touches VirtualBox itself. It checks a request, picks the
host, takes what must be taken first (an account's lock), and queues a job;
the host's agent (:mod:`wizard_eyes.agent`) runs it with today's PowerShell
and streams its output back. When a job ends, :meth:`Jobs.finished` records
what it changed (a new VM, a released lock).

==============  =======================  =====================================
kind            args                     runs (engine ``botfarm\\``)
==============  =======================  =====================================
build_template  vm, farm                 vm\\new-bot-vm.ps1 -Template (~60 min)
clone_vm        vm, template, farm       vm\\new-bot-vm.ps1 -CloneFrom (~9 min)
provision_vm    vm, farm                 vm\\new-bot-vm.ps1 (repos, venv again)
lima_create     vm, host, farm           vm\\new-lima-vm.ps1 (a Linux VM on a remote host)
deploy_vm       vm, farm                 vm\\deploy-vm.ps1 (committed HEAD in)
vm_start        vm                       vm-control.ps1 -Action start
vm_stop         vm                       vm-control.ps1 -Action stop
vm_delete       vm[, account, keep_vpn]  vm-delete.ps1 (decommission: for good)
vpn_up          role, vm, farm           vpn.ps1 -Action up
vpn_down        role, vm, farm           vpn.ps1 -Action down
bot_start       role, vm, farm           bot-control.ps1 -Action start -Vm
bot_restart     role, vm, farm           bot-control.ps1 -Action restart -Vm
bot_stop        role, vm, farm           bot-control.ps1 -Action stop -Vm
hand_start      vm[, farm]               hand-play.ps1 -Action start
hand_stop       vm[, farm]               hand-play.ps1 -Action stop
==============  =======================  =====================================

``farm`` is the farm's folder (the agent runs on the same PC as the planner
so far). The VM-building kinds also take ``engine_ref`` / ``farm_ref``: the
commit of each repo to put in, resolved by the planner when the job is
asked for (:mod:`.code`), so a VM gets exactly that commit. A bot start on a
VM whose code isn't the farm's pinned ``code`` queues a deploy first (the
start waits for it: ``after``). Rules kept here, not left to care:

* a template is never started or provisioned (it would run Windows setup in
  itself), and a clone's source must be a template
* one bot per VM, the VM its home for good (user, 2026-12-02): a role only
  ever starts in its own VM, and only once its bot's phase is ``bot`` (not
  while it's new or played by hand: :mod:`.farms`)
* an account is on at most one VM, and a VM has one account: a bot start
  takes the account's lock for that VM first (refused if it's held for
  another, or the VM holds another account), a bot stop releases it
* a VM isn't shut down under a bot that is still heard from
* one job at a time per VM (the store hands them out in order)
* playing by hand (:meth:`Jobs.hand`): the bot's account is locked to its VM
  for the person (lock role ``HAND``) until "Done": no script starts there
  meanwhile. A bot running there is paused first (the window opens only once
  it says so) and resumed at "Done", where it left off (user, 2026-12-04); a
  diagnostic one (farm.json role ``"diagnostic": true``: it only watches and
  reports, takes no account lock; user, 2026-12-03) runs on
"""
import re
from typing import Optional

from ..coordination import CoordinationError
from . import code as code_mod
from . import farms as farms_mod
from .store import HAND, PAUSE_WAIT, LockConflict, PlannerStore
from .watch import GONE_STATES, SILENT_AFTER

KINDS = {
    'build_template': ('vm', 'farm'),
    'clone_vm': ('vm', 'template', 'farm'),
    'provision_vm': ('vm', 'farm'),
    'lima_create': ('vm', 'host', 'farm'),    # (+ vpn_from)
    'deploy_vm': ('vm', 'farm'),
    'vm_start': ('vm',),
    'vm_stop': ('vm',),
    'vm_delete': ('vm',),     # (+ account, forget_account, farm_name, keep_vpn)
    'vpn_up': ('role', 'vm', 'farm'),
    'vpn_down': ('role', 'vm', 'farm'),
    'bot_start': ('role', 'vm', 'farm'),
    'bot_restart': ('role', 'vm', 'farm'),
    'bot_stop': ('role', 'vm', 'farm'),
    'hand_start': ('vm',),    # (+ farm when the VM is a bot's home)
    'hand_stop': ('vm',),
}
HAND_KINDS = ('hand_start', 'hand_stop')


BROWSER = 'browser'
"""A hand play's screen in the planner page itself (the phone's Play by hand
on this phone, user 2026-12-12), not a window on a workstation."""


def hand_on(store: PlannerStore, vm: str) -> Optional[str]:
    """Where the newest hand play's screen went: a host, 'browser', or None
    (the agent's own PC)."""
    j = store.last_job(vm, ('hand_start',))
    return ((j or {}).get('args') or {}).get('screen_on')


def hand_state(store: PlannerStore, vm: str,
               running: Optional[bool] = None) -> Optional[str]:
    """Whether a person plays in ``vm`` (its newest hand-play job):
    'starting', 'playing', 'stopping', or None. ``running`` False (the VM is
    off): nobody plays there, whatever the jobs say."""
    j = store.last_job(vm, HAND_KINDS)
    if not j:
        return None
    if j['state'] in ('queued', 'running'):
        return 'starting' if j['kind'] == 'hand_start' else 'stopping'
    if running is False:
        return None
    # (a failed Done leaves the window open: still playing)
    if (j['kind'] == 'hand_start') == (j['state'] == 'done'):
        return 'playing'
    return None
NAME = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$')
SHOW_SECTION = re.compile(r'^[A-Za-z0-9_*^.-]{1,64}$')
"""A debug-mode section (``--show``): e.g. ``*bbox``, ``mixer_state``."""
AGENT_SEEN = 60.0
"""An agent not heard from for this long isn't offered new work."""



def driver_of(store, host: Optional[str]) -> Optional[str]:
    """The host whose agent drives ``host`` over SSH (a remote host of kind
    'ssh'), else None."""
    for h in store.hosts():
        if h['name'] == host and h['kind'] == 'ssh':
            return (h['info'] or {}).get('driver')
    return None

class Refused(CoordinationError):
    """A job the planner won't queue (answered 409)."""


def check_name(what: str, name: Optional[str]) -> str:
    if not name or not NAME.match(str(name)):
        raise Refused(f'bad {what} name: {name!r}')
    return str(name)


class Jobs:
    def __init__(self, store: PlannerStore):
        self.store = store

    # ------------------------------------------------------------ hosts
    def agents(self, live: bool = True) -> list:
        now = self.store.clock()
        return [h for h in self.store.hosts() if h['kind'] == 'agent'
                and (not live or now - (h['seen'] or 0) <= AGENT_SEEN)]

    def pick_host(self, host: Optional[str] = None,
                  vm: Optional[str] = None) -> str:
        """The host for a job: the one asked for, else the VM's, else the
        live agent with the most free memory."""
        names = {h['name'] for h in self.agents(live=False)}
        if host:
            if host not in names:
                raise Refused(f'no agent on host {host}')
            return host
        v = self.store.vm(vm) if vm else None
        if v and v['host']:
            if v['host'] in names:
                return v['host']
            # a remote host driven over SSH: its driver's agent runs the job
            # (user, 2026-12-11; watch.RemoteHosts)
            driver = driver_of(self.store, v['host'])
            if driver in names:
                return driver
            raise Refused(f"{vm} is on {v['host']}, which has no agent")
        live = sorted(self.agents(), key=lambda h: -float(
            (h['info'] or {}).get('memory_free_gb') or 0))
        if not live:
            raise Refused('no host agent connected')
        return live[0]['name']

    # ------------------------------------------------------------ farms
    def farm(self, name: Optional[str] = None) -> dict:
        """A farm as its files say now (:func:`farms.fresh`)."""
        farms = self.store.farms()
        if name:
            for f in farms:
                if f['name'] == name:
                    return farms_mod.fresh(self.store, f)
            raise Refused(f'no farm {name}')
        if len(farms) != 1:
            raise Refused('say which farm: '
                          + ', '.join(f['name'] for f in farms))
        return farms_mod.fresh(self.store, farms[0])

    def _vm(self, name: str, must_exist: bool = True) -> Optional[dict]:
        check_name('VM', name)
        v = self.store.vm(name)
        if must_exist and (not v or v['state'] == 'missing'):
            raise Refused(f'no VM {name}')
        return v

    def _queue(self, kind: str, args: dict, host: str, by: str) -> dict:
        missing = [a for a in KINDS[kind] if not args.get(a)]
        if missing:
            raise Refused(f"{kind} needs {', '.join(missing)}")
        return self.store.add_job(kind, args, host, by)

    def _busy(self, vm: str):
        for j in self.store.jobs(open_only=True, vm=vm):
            if j['kind'] in ('build_template', 'clone_vm', 'provision_vm',
                             'lima_create'):
                raise Refused(f"{vm} is being built (job {j['id']})")

    # -------------------------------------------------------------- VMs
    def _code(self, f: dict, refs: Optional[dict]) -> dict:
        """Job args for the code to put in: each repo's commit."""
        try:
            want = code_mod.wanted(f, refs)
        except code_mod.CodeError as e:
            raise Refused(str(e))
        return {f'{n}_ref': c['commit'] for n, c in want.items()}

    def create_vm(self, name: str, template: Optional[str] = None,
                  farm: Optional[str] = None, host: Optional[str] = None,
                  by: str = '', code: Optional[dict] = None) -> dict:
        """A new VM: a clone of ``template`` (default: the farm's
        ``template``), ~9 min. ``code``: ``{"engine": ref, "farm": ref}``
        (default: the farm's pin, else HEAD)."""
        v = self._vm(name, must_exist=False)
        if v and v['state'] != 'missing':
            raise Refused(f'{name} already exists')
        f = self.farm(farm)
        template = template or (f['definition'] or {}).get('template')
        if not template:
            raise Refused(f"no template given, and farm {f['name']} names "
                          'none')
        t = self._vm(template)
        if not t['template']:
            raise Refused(f'{template} is not a template')
        if t['state'] != 'off':
            raise Refused(f"{template} is {t['state']}: a template must be "
                          'off to clone')
        return self._queue('clone_vm', {'vm': name, 'template': template,
                                        'farm': f['folder'],
                                        **self._code(f, code)},
                           self.pick_host(host, template), by)

    def create_remote_vm(self, name: str, host: str,
                         farm: Optional[str] = None, by: str = '',
                         code: Optional[dict] = None,
                         vpn_from: Optional[str] = None) -> dict:
        """A new Linux VM on a remote host driven over SSH (a Mac with Lima:
        vm\\new-lima-vm.ps1, run by the host's driver's agent). Its VPN
        config must be stored first, or ``vpn_from`` names a deleted VM's
        kept one."""
        name = check_name('VM', name)
        v = self._vm(name, must_exist=False)
        if v and v['state'] != 'missing':
            raise Refused(f'{name} already exists')
        driver = driver_of(self.store, host)
        if not driver:
            raise Refused(f'{host} is not a remote host this planner drives')
        if vpn_from:
            vpn_from = check_name('VM', vpn_from)
            old = self._vm(vpn_from, must_exist=False)
            if old and old['state'] not in ('missing', None):
                raise Refused(f'{vpn_from} still exists: its VPN config is '
                              'its own')
        for j in self.store.jobs(open_only=True, vm=name):
            raise Refused(f"{name} has a job open ({j['kind']} {j['id']})")
        f = self.farm(farm)
        return self._queue('lima_create', {
            'vm': name, 'host': host, 'farm': f['folder'],
            **({'vpn_from': vpn_from} if vpn_from else {}),
            **self._code(f, code)}, self.pick_host(driver), by)

    def build_template(self, name: str, farm: Optional[str] = None,
                       host: Optional[str] = None, by: str = '',
                       code: Optional[dict] = None) -> dict:
        """A template from the Windows ISO, ~60 min."""
        v = self._vm(name, must_exist=False)
        if v and v['state'] != 'missing':
            raise Refused(f'{name} already exists')
        f = self.farm(farm)
        return self._queue('build_template',
                           {'vm': name, 'farm': f['folder'],
                            **self._code(f, code)},
                           self.pick_host(host), by)

    def provision_vm(self, name: str, farm: Optional[str] = None,
                     by: str = '', code: Optional[dict] = None) -> dict:
        v = self._vm(name)
        if v['template']:
            raise Refused(f'{name} is a template: never provision or start '
                          'it')
        self._busy(name)
        f = self.farm(farm)
        return self._queue('provision_vm', {'vm': name, 'farm': f['folder'],
                                            **self._code(f, code)},
                           self.pick_host(vm=name), by)

    def deploy(self, name: str, farm: Optional[str] = None,
               by: str = '', code: Optional[dict] = None) -> dict:
        """A commit of the engine and of the farm's repo into a running
        VM: ``code`` ``{"engine": ref, "farm": ref}``, else the farm's pin,
        else HEAD (packages aren't reinstalled: provision for that)."""
        v = self._vm(name)
        if v['template']:
            raise Refused(f'{name} is a template')
        self._busy(name)
        f = self.farm(farm)
        return self._queue('deploy_vm', {'vm': name, 'farm': f['folder'],
                                         **self._code(f, code)},
                           self.pick_host(vm=name), by)

    def power(self, name: str, action: str, force: bool = False,
              by: str = '') -> dict:
        v = self._vm(name)
        if action not in ('start', 'stop'):
            raise Refused(f'no VM action {action}')
        if v['template']:
            raise Refused(f'{name} is a template: never start it')
        if action == 'stop' and not force:
            heard = self.heard_on(name)
            if heard:
                raise Refused(f"{', '.join(heard)} still running on {name}: "
                              'stop the bot(s) first')
        if action == 'stop' and hand_state(
                self.store, name, v['state'] == 'running') in (
                'starting', 'playing'):
            raise Refused(f'{name} is being played by hand: press Done first')
        self._busy(name)
        return self._queue(f'vm_{action}', {'vm': name},
                           self.pick_host(vm=name), by)

    def decommission(self, name: str, reason: str, by: str = '',
                     keep_vpn: bool = False) -> dict:
        """A VM and its bot's account done with for good (user, 2026-12-03):
        ``reason`` ``banned`` or ``retired``. The bot's phase is set to it
        now (no script starts meanwhile); the job shuts the VM down, deletes
        it with its disks and its VPN config, and for a banned account its
        logins (Credential Manager); when it's done the bot and account are
        written down and a page bot forgotten (:func:`.farms.decommissioned`)."""
        if reason not in farms_mod.DECOMMISSION_REASONS:
            raise Refused('why: ' + ' or '.join(
                farms_mod.DECOMMISSION_REASONS))
        v = self._vm(name)
        if v['template']:
            raise Refused(f'{name} is a template: never decommissioned')
        heard = self.heard_on(name)
        if heard:
            raise Refused(f"{', '.join(heard)} still running on {name}: stop "
                          'the bot(s) first')
        if hand_state(self.store, name, v['state'] == 'running') in (
                'starting', 'playing'):
            raise Refused(f'{name} is being played by hand: press Done first')
        for j in self.store.jobs(open_only=True, vm=name):
            raise Refused(f"{name} has a job open ({j['kind']} {j['id']})")
        host = self.pick_host(vm=name)
        args = {'vm': name, **({'keep_vpn': True} if keep_vpn else {})}
        h = self.store.home(name)
        if h:
            if h.get('account'):
                args['account'] = h['account']
                args['forget_account'] = reason == 'banned'
            args['farm_name'] = h['farm']
            farms_mod.set_bot(self.store, name, h['farm'], phase=reason)
        self.store.event('vm', name, f"decommission asked: {reason} "
                         f"({by or '?'})")
        return self._queue('vm_delete', args, host, by)

    def heard_on(self, vm: str, diagnostic: bool = True) -> list:
        """Roles placed on ``vm`` whose bot is heard from and hasn't let go
        of its account (``diagnostic`` False: not the diagnostic ones)."""
        now = self.store.clock()
        bots = self.store.bots()
        out = []
        for p in self.store.placements():
            if p['vm'] != vm:
                continue
            if not diagnostic and farms_mod.is_diagnostic(
                    self.store.role(p['role']) or {}):
                continue
            b = bots.get(p['role']) or {}
            seen = max(float(b.get('alive') or 0),
                       float(b.get('updated') or 0))
            state = (b.get('state') or {}).get('state')
            if now - seen <= SILENT_AFTER and state not in GONE_STATES:
                out.append(p['role'])
        return out

    # ------------------------------------------------------------- bots
    def _role(self, name: str) -> dict:
        r = self.store.role(check_name('role', name))
        if not r:
            raise Refused(f'no role {name}')
        return r

    def bot(self, role: str, action: str, vm: Optional[str] = None,
            by: str = '', auto: bool = False,
            show: Optional[list] = None) -> dict:
        """Start / restart / stop a role's bot. One bot per VM, the VM its
        home for good: a role runs only in its own VM (``vm``, if given,
        must be that one), and only once its bot's phase is ``bot`` (not
        while it is new or played by hand). Start and restart take its
        account's lock for that VM first. ``auto``: the group loop asks (a
        rest-time stop isn't a person's stop: bot-control keeps what a person
        last wanted).

        A diagnostic role (farm.json ``"diagnostic": true``: it only watches
        and reports, no game input, no login) may run beside a person playing
        by hand and in any phase but retired / banned, and takes no account
        lock (user, 2026-12-03).

        ``show``: debug mode (user, 2026-12-04), for this start / restart:
        the sections the bot draws over its client in a transparent overlay
        it never sees itself (``--show``; Windows and Linux VMs)."""
        if action not in ('start', 'restart', 'stop'):
            raise Refused(f'no bot action {action}')
        if action != 'stop':
            # (its farm as its files say now: a pulled pin, a page edit)
            self.farm(self._role(role)['farm'])
        if show is not None:
            if isinstance(show, str):
                show = show.split()
            show = [str(s) for s in show if str(s).strip()]
            bad = [s for s in show if not SHOW_SECTION.match(s)]
            if bad:
                raise Refused(f"not a section name: {', '.join(bad)}")
            if action == 'stop':
                show = None
        r = self._role(role)
        diag = farms_mod.is_diagnostic(r)
        place = next((p for p in self.store.placements()
                      if p['role'] == role), None)
        if action == 'stop':
            here = (place or {}).get('vm') or r['vm']
            if vm and vm != here:
                raise Refused(f'{role} is on {here}, not {vm}')
            vm = here
        else:
            home = r['vm']
            if not home:
                raise Refused(f'{role} has no VM: its bot needs a home')
            if vm and vm != home:
                raise Refused(f"{role}'s bot lives in {home}: one bot per "
                              'VM, and it plays nowhere else')
            vm = home
            h = self.store.home(home) or {}
            phase = h.get('phase') or 'bot'
            if diag:
                # (it only watches: fine beside a person, in any live phase)
                if phase in farms_mod.GONE_PHASES:
                    raise Refused(f"{home}'s bot is {phase}")
            elif phase != 'bot':
                until = (f", by hand until {h['hand_until']}"
                         if phase == 'hand' and h.get('hand_until') else '')
                raise Refused(f"{home}'s bot is {phase}{until}: no scripts "
                              "until its phase is 'bot'")
            if not r['script']:
                raise Refused(f'{role} has no script')
        if not vm:
            raise Refused(f'{role} has no VM: say which')
        v = self._vm(vm)
        if v['template']:
            raise Refused(f'{vm} is a template')
        if action != 'stop':
            held = None if diag else self.hand_lock(vm)
            if held:
                raise Refused(f"{vm} is being played by hand ({held['account']}"
                              "): press Done on the planner page first (only "
                              'diagnostic bots run beside a person)')
            if not diag and hand_state(self.store, vm,
                                       v['state'] == 'running') in (
                    'starting', 'playing'):
                raise Refused(f'{vm} is being played by hand: press Done on '
                              'the planner page first (only diagnostic bots '
                              'run beside a person)')
            if place and place['vm'] != vm and role in self.heard_on(
                    place['vm']):
                raise Refused(f"{role} is running on {place['vm']}: stop it "
                              'there first')
            # one bot runs in a VM at a time, diagnostic or not (user,
            # 2026-12-07: the VM window's strip shows one bot's line)
            others = [o for o in self.heard_on(vm) if o != role]
            if others:
                raise Refused(f"{others[0]} is running in {vm}: stop it "
                              'first (one bot in a VM at a time)')
            self._busy(vm)
            # (a diagnostic bot plays no account: it takes no lock, and never
            # the one a person playing by hand holds)
            if r['account'] and not diag:
                try:
                    self.store.lock_account(r['account'], vm, role)
                except LockConflict as e:
                    raise Refused(str(e))
            self.store.place(role, vm, observed=False, planned=True)
        f = self.farm(r['farm'])
        args = {'role': role, 'vm': vm, 'farm': f['folder']}
        if auto:
            args['auto'] = True
        if show:
            args['show'] = show
        if action != 'stop' and code_mod.pinned(f):
            # the VM must have the farm's pinned code: deploy it first
            try:
                want = code_mod.wanted(f)
            except code_mod.CodeError as e:
                raise Refused(f"farm {f['name']}'s code pin: {e}")
            if not code_mod.same((v['info'] or {}).get('code'), want):
                d = self._queue('deploy_vm', {
                    'vm': vm, 'farm': f['folder'],
                    **{f'{n}_ref': c['commit'] for n, c in want.items()}},
                    self.pick_host(vm=vm), by)
                args['after'] = d['id']
        return self._queue(f'bot_{action}', args, self.pick_host(vm=vm), by)

    # ------------------------------------------------------ by hand
    def hand_lock(self, vm: str) -> Optional[dict]:
        """The account lock a person's hand play holds on ``vm``, if any."""
        return next((lk for lk in self.store.locks()
                     if lk['vm'] == vm and lk['role'] == HAND), None)

    def hand(self, vm: str, action: str, by: str = '',
             screen_on: Optional[str] = None) -> dict:
        """Play by hand in a VM (``start``): the VM started, its VPN up, its
        window shown on the PC at the VM's own screen size with no input
        lock, the launcher open; a bot's account locked to the VM for the
        person. ``stop`` ("Done"): the window put away (the VM runs on) and
        the lock let go; the game is left as the person left it.

        A bot running there is paused, not stopped (user, 2026-12-04): see
        :meth:`_pause_for_hand`; Done gives it its account back and resumes
        it. Stopping it meanwhile (its Stop button) stops it for good.

        A VM that is no bot's home works too (user, 2026-12-03): no account
        to lock and no farm; its own VPN config (if stored) is put up, and
        without a VPN the launcher isn't opened (hand-play.ps1)."""
        if action not in ('start', 'stop'):
            raise Refused(f'no hand-play action {action}')
        v = self._vm(vm)
        if v['template']:
            raise Refused(f'{vm} is a template')
        h = self.store.home(vm)
        # where its screen goes (user, 2026-12-12: the person's home
        # workstation): the agent's own PC (none given), or a remote VM's own
        # host, its display; Done closes it where Play by hand opened it
        driver = self.pick_host(vm=vm)
        if action == 'stop':
            last = self.store.last_job(vm, ('hand_start',))
            screen_on = ((last or {}).get('args') or {}).get('screen_on')
        elif screen_on and screen_on.lower() == driver.lower():
            screen_on = None
        elif screen_on == BROWSER:
            # (played in the page, on the person's phone: VNC through the
            # planner: remote Lima VMs, and the planner's own PC's VirtualBox
            # VMs (user, 2026-12-13: Linux ones; hand-play.ps1 refuses Windows)
            import socket
            if not driver_of(self.store, v.get('host')) and (
                    v.get('host') or '').lower() not in (
                    '', socket.gethostname().lower()):
                raise Refused(f"{vm} can't be played in the page (its host "
                              f"{v.get('host')} isn't driven from here)")
        elif screen_on and (screen_on.lower() != (v.get('host') or '').lower()
                            or not driver_of(self.store, v.get('host'))):
            raise Refused(f"{vm}'s screen can't be shown on {screen_on}: only "
                          f"on {driver}" + (f" or on {v['host']}"
                                            if v.get('host') else ''))
        where = {'screen_on': screen_on} if screen_on else {}
        if action == 'start':
            if h and (h.get('phase') or 'bot') in ('retired', 'banned'):
                raise Refused(f"{vm}'s bot is {h['phase']}")
            now = hand_state(self.store, vm, v['state'] == 'running')
            if now in ('starting', 'stopping'):
                raise Refused(f'{vm}: hand play is {now} (a job is open)')
            self._busy(vm)
        if not h:
            args = {'vm': vm, **where}
            if action == 'start':
                args.update(self._pause_for_hand(vm, by))
                self.store.event('hand', vm, f'hand play asked, no bot '
                                 f'({by or "?"})')
            return self._queue(f'hand_{action}', args, driver, by)
        f = next((f for f in self.store.farms() if f['name'] == h['farm']),
                 None)
        if not f:
            raise Refused(f"no farm {h['farm']}")
        args = {'vm': vm, 'farm': f['folder'], **where}
        if action == 'start':
            if h.get('account'):
                lock = next((lk for lk in self.store.locks()
                             if lk['account'] == h['account']), None)
                if lock and lock['role'] != HAND and lock['vm'] == vm:
                    # (a stopped bot's lock, kept: the person takes it over)
                    self.store.release_account(h['account'],
                                               'taken for hand play')
                try:
                    self.store.lock_account(h['account'], vm, HAND)
                except LockConflict as e:
                    raise Refused(str(e))
            args.update(self._pause_for_hand(vm, by))
            self.store.event('hand', vm, f'hand play asked ({by or "?"})'
                             + (f', its screen on {screen_on}'
                                if screen_on else ''))
        return self._queue(f'hand_{action}', args, driver, by)

    def _pause_for_hand(self, vm: str, by: str) -> dict:
        """Hand play over a running bot pauses it (user, 2026-12-04): a
        ``pause`` command to each script heard on ``vm`` (not the diagnostic
        ones: they only watch). The bot stops sending input at its next frame
        and stays as it is (logged in, mid-task); the hand_start job waits
        for every pause to be answered (:meth:`PlannerStore.take_jobs`), and
        Done resumes them (:meth:`_resume_after_hand`)."""
        paused = []
        for role in self.heard_on(vm, diagnostic=False):
            c = self.store.command(role, 'pause', {'why': 'played by hand'},
                                   by=by or 'hand play',
                                   expires_in=PAUSE_WAIT)
            paused.append({'role': role, 'command': c['id']})
            self.store.event('hand', role, f'paused for hand play on {vm}')
        return {'paused': paused} if paused else {}

    def _resume_after_hand(self, vm: str, job: dict, why: str):
        """The bots a hand play paused (its hand_start job's ``paused``),
        given their account back and told to carry on; one stopped
        meanwhile is left stopped."""
        for p in (job.get('args') or {}).get('paused') or []:
            role = p['role']
            if role not in self.heard_on(vm, diagnostic=False):
                self.store.event('hand', role, f'not resumed ({why}): it '
                                 'is no longer running')
                continue
            r = self.store.role(role) or {}
            if r.get('account'):
                try:
                    self.store.lock_account(r['account'], vm, role)
                except LockConflict as e:
                    self.store.event('alarm', role, f'not resumed: {e}')
                    continue
            self.store.command(role, 'resume', {'why': why}, by='hand play')
            self.store.event('hand', role, f'resumed ({why})')

    def vpn(self, role: str, action: str, by: str = '') -> dict:
        if action not in ('up', 'down'):
            raise Refused(f'no VPN action {action}')
        r = self._role(role)
        place = next((p for p in self.store.placements()
                      if p['role'] == role), None)
        vm = (place or {}).get('vm') or r['vm']
        if not vm:
            raise Refused(f'{role} has no VM')
        self._vm(vm)
        f = next(f for f in self.store.farms() if f['name'] == r['farm'])
        return self._queue(f'vpn_{action}', {'role': role, 'vm': vm,
                                             'farm': f['folder']},
                           self.pick_host(vm=vm), by)

    def take(self, host: str, slots: int) -> list:
        """The store's take_jobs, plus what a job that can no longer run
        (the job it waited for failed) undoes."""
        given = self.store.take_jobs(host, slots)
        while self.store.failed_waiting:
            job = self.store.job(self.store.failed_waiting.pop())
            if job:
                self.finished(job)
        return given

    # ------------------------------------------------------- when done
    def finished(self, job: dict):
        """What a closed job changed, recorded."""
        kind, args, ok = job['kind'], job['args'] or {}, job['state'] == 'done'
        vm, role = args.get('vm'), args.get('role')
        r = self.store.role(role) if role else None
        account = (r or {}).get('account')
        if r and farms_mod.is_diagnostic(r):
            account = None      # (it took no lock: it lets none go)
        if kind in ('clone_vm', 'build_template') and ok:
            self.store.save_vm(vm, host=job['host'],
                               template=kind == 'build_template')
            self.store.event('vm', vm, 'built' if kind == 'build_template'
                             else f"cloned from {args.get('template')}")
        if kind == 'lima_create' and ok:
            self.store.save_vm(vm, host=args.get('host'))
            self.store.event('vm', vm, f"built on {args.get('host')}")
        code = (job['result'] or {}).get('code') if ok else None
        if code and kind in ('clone_vm', 'provision_vm', 'deploy_vm',
                             'lima_create'):
            self.store.set_vm_code(vm, code)
            self.store.event('code', vm, code_mod.label(code))
        elif kind == 'bot_stop' and ok:
            # (its process was killed: it can't say so itself)
            if (self.store.bots().get(role) or {}).get('state'):
                self.store.set_state(role, {'state': 'stopping',
                                            'reason': 'stopped by the planner'})
            lock = next((lk for lk in self.store.locks()
                         if lk['account'] == account), None) if account else None
            if lock and lock['role'] != HAND:
                self.store.release_account(account, f'{role} stopped on {vm}')
        elif kind == 'vm_delete' and ok:
            self.store.save_vm(vm, state='missing')
            self.store.event('vm', vm, 'decommissioned: deleted with its '
                             'disks')
            for lk in self.store.locks():
                if lk['vm'] == vm or lk['account'] == args.get('account'):
                    self.store.release_account(lk['account'],
                                               f'{vm} decommissioned')
            if args.get('farm_name') and self.store.home(vm):
                h = self.store.home(vm)
                farms_mod.decommissioned(self.store, vm, h['phase'] if
                                         h['phase'] in farms_mod.
                                         DECOMMISSION_REASONS else 'retired',
                                         args['farm_name'])
        elif kind == 'hand_stop' and ok:
            held = self.hand_lock(vm)
            if held:
                self.store.release_account(held['account'],
                                           f'done playing by hand on {vm}')
            started = self.store.last_job(vm, ('hand_start',))
            if started:
                self._resume_after_hand(vm, started, 'done playing by hand')
        elif kind == 'hand_start' and not ok:
            held = self.hand_lock(vm)
            if held:
                self.store.release_account(
                    held['account'], f"hand play on {vm} didn't start "
                    f"({job['state']})")
            self._resume_after_hand(vm, job, "hand play didn't start")
        elif kind in ('bot_start', 'bot_restart') and not ok and account:
            # the lock was taken for this start; keep it only if the bot
            # is heard from there anyway
            lock = next((lk for lk in self.store.locks()
                         if lk['account'] == account), None)
            if lock and lock['vm'] == vm and role not in self.heard_on(vm):
                self.store.release_account(
                    account, f"{role} did not start on {vm} ({job['state']})")
