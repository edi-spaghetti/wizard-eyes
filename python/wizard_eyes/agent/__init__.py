"""The host agent: runs on every PC that has bot VMs and does the VirtualBox
work the planner asks for (build step 3 of the planner design).

It connects OUT to the planner (no open port on the host): every few
seconds it posts a poll with this PC's resources and the jobs it is running,
and gets back new jobs and jobs to cancel. Each job is one of today's
PowerShell scripts (:data:`COMMANDS`), run as a child process; its output
lines go back to the planner as the job's progress, its exit code says
whether it worked. The planner never sends a command line: only a job kind
and its names, which the agent checks and turns into the script's
arguments itself.

``--vm`` limits the VMs this agent will touch (patterns, e.g.
``wizard-eyes-vm5``): an agent run from a work branch is given only test
VMs, so the live farm's VMs can't get a job from it.

Its token comes from ``WIZARD_EYES_AGENT_TOKEN`` or this PC's Credential
Manager (``wizard-eyes/agent/<host>``; ``python -m wizard_eyes.planner
add-agent <host> --store`` makes one)::

    python -m wizard_eyes.agent --planner http://127.0.0.1:18765 --vm wizard-eyes-vm5
"""
import fnmatch
import json
import logging
import os
import re
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional
from urllib import error as urlerror
from urllib import request as urlrequest

from ..file_path_utils import get_root

logger = logging.getLogger('wizard_eyes.agent')

VERSION = 1
LINE_BATCH = 1.0
RESULT = 'RESULT '
"""A script's output line starting with this carries JSON for the job's
result (botfarm lib Write-JobResult)."""
"""Seconds an output line may wait before it is sent."""


def token_target(host: str, planner: Optional[str] = None) -> str:
    """Where this PC keeps the agent's token for a planner (its id: GET
    /api/agent/hello); without one, the old per-PC name."""
    return f'wizard-eyes/agent/{host}' + (f'@{planner}' if planner else '')


def planner_of(url: str, timeout: float = 10) -> Optional[str]:
    """The planner's id (None: it doesn't say, or can't be reached)."""
    try:
        with urlrequest.urlopen(url.rstrip('/') + '/api/agent/hello',
                                timeout=timeout) as r:
            return json.loads(r.read()).get('planner')
    except Exception:
        return None


def _ps(script: str) -> List[str]:
    return ['botfarm\\' + script]


SHOW_SECTION = re.compile(r'^[A-Za-z0-9_*^.-]{1,64}$')


def _show(a: dict) -> List[str]:
    """-Show: debug mode's sections (each checked: they go into the bot's
    command line in the VM)."""
    show = [s for s in (a.get('show') or []) if SHOW_SECTION.match(str(s))]
    return ['-Show', ' '.join(show)] if show else []


def _screen_on(a: dict) -> List[str]:
    """-ScreenOn: where a hand-play screen goes (a remote VM's own host, or
    'browser': no window anywhere, the page shows it on the person's phone)."""
    on = str(a.get('screen_on') or '')
    return ['-ScreenOn', on] if re.match(r'^[\w.-]{1,64}$', on) else []


def _refs(a: dict) -> List[str]:
    """-EngineRef / -FarmRef: the commits the planner chose."""
    out = []
    for key, param in (('engine_ref', '-EngineRef'), ('farm_ref', '-FarmRef')):
        if a.get(key):
            ref = str(a[key])
            if ref.startswith('-') or not ref.replace('.', '').replace(
                    '/', '').replace('-', '').replace('_', '').replace(
                    '^', '').replace('~', '').isalnum():
                raise JobError(f'bad {key}: {ref!r}')
            out += [param, ref]
    return out


# job kind -> (script under the engine, how its args become parameters)
COMMANDS: Dict[str, Callable[[dict], List[str]]] = {
    'build_template': lambda a: _ps('vm\\new-bot-vm.ps1') + [
        '-Name', a['vm'], '-Template', '-Farm', a['farm']] + _refs(a),
    'clone_vm': lambda a: _ps('vm\\new-bot-vm.ps1') + [
        '-Name', a['vm'], '-CloneFrom', a['template'], '-Farm',
        a['farm']] + _refs(a),
    'provision_vm': lambda a: _ps('vm\\new-bot-vm.ps1') + [
        '-Name', a['vm'], '-Farm', a['farm']] + _refs(a),
    # (a Linux VM on a remote host, driven from here over SSH)
    'lima_create': lambda a: _ps('vm\\new-lima-vm.ps1') + [
        '-Name', a['vm'], '-HostName', a['host'], '-Farm', a['farm']] + (
        ['-VpnFrom', a['vpn_from']] if a.get('vpn_from') else []) + _refs(a),
    'deploy_vm': lambda a: _ps('vm\\deploy-vm.ps1') + [
        '-Name', a['vm'], '-Farm', a['farm']] + _refs(a),
    'vm_start': lambda a: _ps('vm-control.ps1') + [
        '-Vm', a['vm'], '-Action', 'start'],
    'vm_stop': lambda a: _ps('vm-control.ps1') + [
        '-Vm', a['vm'], '-Action', 'stop'],
    # (decommission: the VM, its disks, its VPN config; a banned account's
    # logins too)
    'vm_delete': lambda a: _ps('vm-delete.ps1') + ['-Vm', a['vm']] + (
        ['-Account', a['account']] if a.get('account') else []) + (
        ['-ForgetAccount'] if a.get('account') and a.get('forget_account')
        else []) + (['-KeepVpn'] if a.get('keep_vpn') else []),
    'vpn_up': lambda a: _ps('vpn.ps1') + [
        '-Role', a['role'], '-Vm', a['vm'], '-Action', 'up',
        '-Farm', a['farm']],
    'vpn_down': lambda a: _ps('vpn.ps1') + [
        '-Role', a['role'], '-Vm', a['vm'], '-Action', 'down',
        '-Farm', a['farm']],
    # (-Background: no VM window and no input-lock cover on the PC; the
    # cover got in the way of other windows: user, 2026-12-02)
    # (-Auto: the group loop asked, not a person: bot-control keeps what a
    # person last wanted)
    # (show: debug mode, the sections the bot draws in its debug overlay)
    'bot_start': lambda a: _ps('bot-control.ps1') + [
        '-Role', a['role'], '-Vm', a['vm'], '-Action', 'start',
        '-Farm', a['farm'], '-Background'] + (['-Auto'] if a.get('auto')
                                              else []) + _show(a),
    'bot_restart': lambda a: _ps('bot-control.ps1') + [
        '-Role', a['role'], '-Vm', a['vm'], '-Action', 'restart',
        '-Farm', a['farm'], '-Background'] + (['-Auto'] if a.get('auto')
                                              else []) + _show(a),
    'bot_stop': lambda a: _ps('bot-control.ps1') + [
        '-Role', a['role'], '-Vm', a['vm'], '-Action', 'stop',
        '-Farm', a['farm']] + (['-Auto'] if a.get('auto') else []),
    # (no farm: a VM that is no bot's home, played by hand all the same)
    'hand_start': lambda a: _ps('hand-play.ps1') + [
        '-Vm', a['vm'], '-Action', 'start'] + (
            ['-Farm', a['farm']] if a.get('farm') else []) + (
            # (a bot paused for it: a quick look or fix, its RuneLite
            # profile left as it is; user, 2026-12-04)
            ['-BotPaused'] if a.get('paused') else []) + _screen_on(a),
    'hand_stop': lambda a: _ps('hand-play.ps1') + [
        '-Vm', a['vm'], '-Action', 'stop'] + (
            ['-Farm', a['farm']] if a.get('farm') else []) + _screen_on(a),
}


class JobError(Exception):
    pass


class Planner:
    """The few planner calls an agent makes."""

    def __init__(self, url: str, token: str, timeout: float = 15):
        self.url = url.rstrip('/')
        self.token = token
        self.timeout = timeout

    def post(self, path: str, body: dict) -> dict:
        req = urlrequest.Request(
            self.url + path, method='POST', data=json.dumps(body).encode(),
            headers={'Content-Type': 'application/json',
                     'X-Agent-Token': self.token})
        try:
            with urlrequest.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read() or b'null')
        except urlerror.HTTPError as e:
            try:
                why = json.loads(e.read()).get('error')
            except ValueError:
                why = e.reason
            finally:
                e.close()
            raise JobError(f'planner {path}: {e.code} {why}')


class RunningJob:
    """One job's child process, its output on the way to the planner."""

    def __init__(self, agent: 'Agent', job: dict):
        self.agent = agent
        self.id = job['id']
        self.kind = job['kind']
        self.args = job.get('args') or {}
        self.proc: Optional[subprocess.Popen] = None
        self.lines: List[str] = []
        self.tail: List[str] = []
        self.result: dict = {}
        self.lock = threading.Lock()
        self.cancelled = False
        self.thread = threading.Thread(target=self.run, daemon=True,
                                       name=f'job-{self.id}')

    def say(self, text: str):
        with self.lock:
            self.lines.append(text)
            self.tail = (self.tail + [text])[-20:]

    def flush(self):
        with self.lock:
            lines, self.lines = self.lines, []
        if not lines:
            return
        try:
            r = self.agent.planner.post(f'/api/agent/jobs/{self.id}/lines',
                                        {'lines': lines})
            if r.get('cancel'):
                self.cancel()
        except (OSError, JobError) as e:
            logger.warning(f'job {self.id}: output not sent ({e}); kept')
            with self.lock:
                self.lines = lines + self.lines

    def cancel(self):
        if self.cancelled:
            return
        self.cancelled = True
        self.say('(cancelled by the planner: stopping)')
        if self.proc and self.proc.poll() is None:
            # the whole tree: the script's own children (VBoxManage, ...)
            subprocess.run(['taskkill', '/T', '/F', '/PID',
                            str(self.proc.pid)], capture_output=True,
                           creationflags=getattr(
                               subprocess, 'CREATE_NO_WINDOW', 0))

    def run(self):
        result: dict = {}
        ok = False
        try:
            argv = self.agent.command(self.kind, self.args)
            self.say('> ' + ' '.join(argv[5:]))
            self.proc = subprocess.Popen(
                argv, cwd=str(self.agent.engine), stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                encoding='oem' if os.name == 'nt' else None,
                errors='replace',
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            last = time.time()
            reader = threading.Thread(target=self._read, daemon=True)
            reader.start()
            while reader.is_alive():
                reader.join(LINE_BATCH)
                if time.time() - last >= LINE_BATCH:
                    self.flush()
                    last = time.time()
            code = self.proc.wait()
            ok = code == 0 and not self.cancelled
            result = {**self.result, 'exit': code}
            if not ok:
                result['error'] = self.why()
        except Exception as e:      # a job never takes the agent down
            result = {'error': str(e) or repr(e)}
            self.say(f'FAILED {result["error"]}')
        self.flush()
        self.agent.finished(self, ok, result)

    def _read(self):
        for line in self.proc.stdout:
            line = line.rstrip()
            if line.startswith(RESULT):
                # (a script's result for the planner, e.g. the code it put in)
                try:
                    self.result.update(json.loads(line[len(RESULT):]))
                    continue
                except (ValueError, TypeError):
                    pass
            if line:
                self.say(line)

    def why(self) -> str:
        if self.cancelled:
            return 'cancelled'
        with self.lock:
            tail = list(self.tail)
        for t in reversed(tail):
            if t.startswith('FAILED') or 'Exception' in t or ': ' in t:
                return t[:300]
        return tail[-1][:300] if tail else 'failed with no output'


class Agent:
    def __init__(self, planner: Planner, host: Optional[str] = None,
                 vms: Optional[List[str]] = None, slots: int = 2,
                 engine: Optional[Path] = None,
                 powershell: str = 'powershell.exe',
                 info: Optional[Callable[[], dict]] = None,
                 vpn_every: float = 0):
        self.planner = planner
        self.host = host or socket.gethostname().lower()
        self.vms = list(vms or [])
        self.slots = slots
        self.engine = Path(engine or get_root())
        self.powershell = powershell
        self.info = info or self._info
        self.jobs: Dict[str, RunningJob] = {}
        self.done: List[tuple] = []         # (job id, body) not yet sent
        self.lock = threading.Lock()
        self.stopped = threading.Event()
        self.interval = 5.0
        self._vbox_version: Optional[str] = None
        # its VMs' VPNs (vpn-status.ps1), looked at every vpn_every s (0:
        # never) and right after a job that may have changed one
        self.vpn_every = vpn_every
        self.vpn: Dict[str, dict] = {}
        self.vpn_at = 0.0
        self.vpn_now = threading.Event()

    def _info(self) -> dict:
        from ..planner.watch import VirtualBox, host_info
        if self._vbox_version is None:
            try:
                self._vbox_version = VirtualBox().version()
            except Exception:
                self._vbox_version = ''
        return host_info(self._vbox_version or None)

    # -------------------------------------------------------- the VPNs
    def look_at_vpns(self):
        r = subprocess.run(
            [self.powershell, '-NoProfile', '-ExecutionPolicy', 'Bypass',
             '-File', str(self.engine / 'botfarm' / 'vpn-status.ps1')]
            + (['-Vms', ','.join(self.vms)] if self.vms else []),
            cwd=str(self.engine), capture_output=True, text=True,
            errors='replace', stdin=subprocess.DEVNULL, timeout=180,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        line = next((x for x in reversed(r.stdout.splitlines())
                     if x.startswith('{')), None)
        if r.returncode or not line:
            raise JobError(f'vpn-status: {(r.stderr or r.stdout).strip()[:300]}')
        with self.lock:
            self.vpn, self.vpn_at = json.loads(line), time.monotonic()

    def watch_vpns(self):
        failing = False
        while not self.stopped.is_set():
            self.vpn_now.clear()
            try:
                self.look_at_vpns()
                failing = False
            except Exception as e:      # (the planner sees it get old)
                if not failing:
                    logger.warning(f'VPN check failed: {e}')
                failing = True
            self.vpn_now.wait(self.vpn_every)

    def vpn_report(self) -> dict:
        """For the poll: what was seen, and how many seconds ago (not a
        time: another PC's clock may be off)."""
        with self.lock:
            if not self.vpn_at:
                return {}
            return {'vpn': {'age': round(time.monotonic() - self.vpn_at, 1),
                            'vms': self.vpn}}

    # ------------------------------------------------------------- jobs
    def allowed(self, vm: Optional[str]) -> bool:
        return not vm or not self.vms or any(
            fnmatch.fnmatch(vm.lower(), p.lower()) for p in self.vms)

    def command(self, kind: str, args: dict) -> List[str]:
        """The child process for a job; raises JobError if it may not
        run here."""
        build = COMMANDS.get(kind)
        if not build:
            raise JobError(f'this agent has no job kind {kind}')
        if not self.allowed(args.get('vm')):
            raise JobError(f"{args.get('vm')} is not one of this agent's "
                           f"VMs ({', '.join(self.vms)})")
        farm = args.get('farm')
        if farm and not (Path(farm) / 'farm.json').is_file():
            raise JobError(f'no farm.json in {farm}')
        try:
            rest = build(args)
        except KeyError as e:
            raise JobError(f'{kind} needs {e}')
        script = self.engine / rest[0]
        if not script.is_file():
            raise JobError(f'no {script}')
        return [self.powershell, '-NoProfile', '-ExecutionPolicy', 'Bypass',
                '-File', str(script)] + rest[1:]

    def start(self, job: dict):
        rj = RunningJob(self, job)
        with self.lock:
            self.jobs[rj.id] = rj
        logger.info(f"job {rj.id}: {rj.kind} {rj.args.get('vm') or ''} "
                    f"{rj.args.get('role') or ''}".rstrip())
        rj.thread.start()

    def finished(self, rj: RunningJob, ok: bool, result: dict):
        logger.info(f"job {rj.id}: {'done' if ok else 'FAILED'}"
                    + ('' if ok else f": {result.get('error')}"))
        body = {'ok': ok, 'result': result, 'cancelled': rj.cancelled}
        with self.lock:
            self.done.append((rj.id, body))
        self.vpn_now.set()
        self.send_done()

    def send_done(self):
        with self.lock:
            pending, self.done = self.done, []
        left, sent = [], []
        for job_id, body in pending:
            try:
                self.planner.post(f'/api/agent/jobs/{job_id}/done', body)
                sent.append(job_id)
            except (OSError, JobError) as e:
                if isinstance(e, JobError) and ' 404 ' in str(e):
                    sent.append(job_id)     # (the planner forgot it)
                    continue
                logger.warning(f'job {job_id}: end not sent ({e}); kept')
                left.append((job_id, body))
        with self.lock:
            self.done = left + self.done
            for job_id in sent:
                self.jobs.pop(job_id, None)

    def running(self) -> List[str]:
        """Jobs still running here, or ended but not yet reported."""
        with self.lock:
            return list(self.jobs)

    # ------------------------------------------------------------- loop
    def poll(self) -> dict:
        if self.done:
            self.send_done()
        r = self.planner.post('/api/agent/poll', {
            'info': {**self.info(), **self.vpn_report()},
            'running': self.running(),
            'slots': self.slots, 'vms': self.vms, 'version': VERSION})
        self.interval = float(r.get('poll') or self.interval)
        with self.lock:
            cancel = [self.jobs[j] for j in r.get('cancel') or []
                      if j in self.jobs]
        for rj in cancel:
            rj.cancel()
        for job in r.get('jobs') or []:
            self.start(job)
        return r

    def run(self):
        logger.info(f'Agent for {self.host} -> {self.planner.url}'
                    + (f" (VMs: {', '.join(self.vms)})" if self.vms
                       else ' (any VM)'))
        if self.vpn_every:
            threading.Thread(target=self.watch_vpns, daemon=True,
                             name='vpns').start()
        down = False
        while not self.stopped.is_set():
            try:
                self.poll()
                if down:
                    logger.info('planner reachable again')
                down = False
                wait = self.interval
            except (OSError, JobError) as e:
                if not down:
                    logger.warning(f'planner not reachable: {e}')
                down = True
                wait = 10.0
            self.stopped.wait(wait)

    def stop(self):
        self.stopped.set()
        self.vpn_now.set()
