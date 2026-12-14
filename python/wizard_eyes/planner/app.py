"""The planner's HTTP API (FastAPI).

Two halves on one port:

* **the coordination service's addresses, unchanged** (``/heartbeat``,
  ``/state``, ``/step``, ``/commands``, ``/bots``, ``/shared``,
  ``/meetings``): bots, the herb planner and
  :class:`wizard_eyes.coordination.Coordinator` talk to the planner as they
  did to the coordination service, with the same answers and errors
  (``{"error": ...}``; 409 refused, 400 bad request, 403 bad token)
* **the planner's own** under ``/api``: what it knows, blackouts, and jobs
  (new VM, VM start / stop / provision, bot start / restart / stop, VPN up /
  down: :mod:`.jobs`), and a small page at ``/``
* **the host agents'** under ``/api/agent`` (poll for jobs, job output,
  job done), each agent with its own token (``X-Agent-Token``)

A token (``X-Token``), when set, is needed for everything but the agents'.
"""
import json
import logging
import os
import socket
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Optional

from fastapi import FastAPI, Request, WebSocket
from fastapi.responses import HTMLResponse, JSONResponse, Response
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException

from ..coordination import CoordinationError
from ..file_path_utils import get_root
from . import capacity as capacity_mod
from . import farms as farms_mod
from . import code as code_mod
from . import groups as groups_mod
from . import nogroup
from . import plugins as plugins_mod
from . import schedule as schedule_mod
from . import jobs as jobs_mod
from .jobs import Jobs
from .store import PlannerStore
from .screen import NoPicture, RemoteScreens, Screens
from .timetable import Timetable
from .watch import SILENT_AFTER

logger = logging.getLogger(__name__)

VERSION = 2
AGENT_POLL = 5.0
"""Seconds between an agent's polls (it's told in every answer)."""
PAGE = Path(__file__).with_name('page.html')
GUEST_PAGE = Path(__file__).with_name('guest.html')
PLAY_PAGE = Path(__file__).with_name('play.html')
TYPE_MAX = 500
"""The most characters the strip's Paste types into a VM at once."""
NOVNC = Path(__file__).with_name('novnc')
APP_DIR = Path(os.environ.get('LOCALAPPDATA') or Path.home()) / \
    'wizard-eyes' / 'app'
"""Where the planner app's APK (planner.apk) and its version
(planner.apk.json: {"versionCode": n, "versionName": "..."}) are served
from (planner-app's README: copied there after each build)."""


def page_build(page: Path = PAGE) -> str:
    """Changes when the page does: an open page / the app offers a reload."""
    try:
        st = page.stat()
        return f'{int(st.st_mtime)}-{st.st_size}'
    except OSError:
        return ''


def app_version() -> Optional[dict]:
    try:
        d = json.loads((APP_DIR / 'planner.apk.json').read_text('utf-8-sig'))
        return {'code': int(d['versionCode']),
                'name': str(d.get('versionName') or d['versionCode'])}
    except (OSError, ValueError, KeyError, TypeError):
        return None


class BadRequest(ValueError):
    pass


class GuestRefused(Exception):
    """A guest (.people) asked for something not theirs."""


class AgentRefused(Exception):
    """No or a wrong X-Agent-Token."""


async def _body(request: Request) -> Any:
    raw = await request.body()
    try:
        return json.loads(raw or b'null')
    except ValueError as e:
        raise BadRequest(f'not JSON: {e}')


_engine_labels: dict = {}


def planner_version() -> str:
    """The planner's own version (user, 2026-12-14: shown on the page and in
    the app): its repo's version tag at the commit it runs (the farm repo's,
    wizard-eyes-farm, once the planner lives there), read once."""
    global _planner_version
    if _planner_version is None:
        from . import versions as versions_mod
        try:
            repo = Path(__file__).resolve().parent
            head = versions_mod._git(repo, 'rev-parse', 'HEAD')
            _planner_version = versions_mod.label(repo, head)
        except Exception:
            _planner_version = '?'
    return _planner_version


_planner_version = None


def engine_label(pin: Optional[str]) -> Optional[str]:
    """A group's engine pin as a version (user, 2026-12-14: versions, not
    hashes): a tag as it is, a commit as ``v1.0.0+3 (abc1234)``; looked up
    at most once a minute."""
    if not pin:
        return None
    from . import versions as versions_mod
    if versions_mod.key(pin):
        return pin
    hit = _engine_labels.get(pin)
    if hit and time.time() - hit[0] < 60:
        return hit[1]
    try:
        out = versions_mod.label(get_root(), pin)
    except Exception:
        out = pin
    _engine_labels[pin] = (time.time(), out)
    return out


def overview(store: PlannerStore) -> dict:
    """Everything the page shows, in one answer."""
    now = store.clock()
    bots = store.bots()
    places = {p['role']: p for p in store.placements()}
    vms = {v['name']: v for v in store.vms()}
    farm_dirs = {f['name']: f['state_dir'] for f in store.farms()}
    roles = []
    for r in store.roles():
        entry = bots.get(r['name']) or {}
        seen = max(float(entry.get('alive') or 0),
                   float(entry.get('updated') or 0))
        place = places.get(r['name']) or {}
        kind = r.get('kind') or r['name']
        roles.append({
            'name': r['name'], 'kind': kind,
            'label': r['name'] if kind == r['name'] else f"{kind}@{r['vm']}",
            'farm': r['farm'], 'group': r['grp'],
            'account': r['account'], 'script': r['script'],
            'diagnostic': farms_mod.is_diagnostic(r),
            'preferred_vm': r['vm'], 'rests': r['rests'],
            'wanted': farms_mod.wanted(farm_dirs.get(r['farm'], ''),
                                       r['name']),
            'vm': place.get('vm'), 'placement_seen': bool(
                place.get('observed')),
            'vm_state': (vms.get(place.get('vm')) or {}).get('state'),
            'last_seen': seen or None,
            'heard': bool(seen) and now - seen <= SILENT_AFTER,
            'state': entry.get('state'), 'step': entry.get('step'),
            'progress': (entry.get('heartbeat') or {}).get('progress'),
            # debug mode: the sections it draws over its client
            'debug': (entry.get('heartbeat') or {}).get('debug'),
            # when its chores are next due (the planner's timetable)
            'chores': Timetable(store).chores_of(r['name']),
            # what the bot runs (its heartbeat) and whether it's what its
            # VM was given since
            'code': (entry.get('heartbeat') or {}).get('code'),
            'code_label': code_mod.label(
                (entry.get('heartbeat') or {}).get('code')),
            'code_stale': bool((entry.get('heartbeat') or {}).get('code'))
            and ((vms.get(place.get('vm')) or {}).get('info') or {}).get(
                'code') is not None and not code_mod.same(
                (entry.get('heartbeat') or {}).get('code'),
                ((vms.get(place.get('vm')) or {}).get('info') or {}).get(
                    'code')),
        })
    for v in vms.values():
        v['code_label'] = code_mod.label((v['info'] or {}).get('code'))
        # a remote host's VM driven from a PC (its agent runs the VM's jobs)
        v['driver'] = jobs_mod.driver_of(store, v['host'])
        # a person playing in it (Play by hand), bot or no bot
        v['hand_on'] = jobs_mod.hand_on(store, v['name'])
        v['hand'] = jobs_mod.hand_state(store, v['name'],
                                        v['state'] == 'running')
    by_name = {r['name']: r for r in roles}
    homes = store.homes()
    defs = {f['name']: f['definition'] or {} for f in store.farms()}
    for h in homes:
        h['vm_state'] = (vms.get(h['vm']) or {}).get('state')
        d = defs.get(h['farm']) or {}
        # the roles it could be given (page bots; farm.json bots' are fixed)
        h['role_options'] = [] if h['source'] == 'farm' else [
            {'name': n, 'why': farms_mod.unfit(d, n, h)}
            for n in sorted(d.get('roles') or {})]
        # its play hours: the real windows (jitter applied) for the week,
        # and whether it should be playing now
        blocks = h.get('schedule')
        h['plan'] = schedule_mod.windows(blocks, h['vm'], now) \
            if blocks else []
        h['play_now'] = schedule_mod.state_at(blocks, h['vm'], now) \
            if blocks is not None else None
        h['runs'] = [{'role': n, 'label': by_name[n]['label'],
                      'heard': by_name[n]['heard'],
                      'diagnostic': by_name[n]['diagnostic'],
                      'state': (by_name[n]['state'] or {}).get('state')}
                     for n in h['roles'] or [] if n in by_name]
        for n in h['roles'] or []:
            if n in by_name:
                by_name[n]['phase'] = h['phase']
    from ..botfarm.farm import farm_config
    farm_groups = [{'name': f['name'],
                    'description': (f['definition'] or {}).get('description'),
                    'page': (f['definition'] or {}).get('made_by')
                    == 'planner page',
                    'holding': nogroup.is_holding(f),
                    # (versioned by tags, user 2026-12-14: versions.state)
                    'version': (f['definition'] or {}).get('_version'),
                    'engine': engine_label(((f['definition'] or {}).get(
                        'code') or {}).get('engine'))}
                   for f in store.farms()]
    # (No group last)
    farm_groups.sort(key=lambda g: g['holding'])
    return {'now': now, 'farm': farm_config()['name'],
            'page_build': page_build(), 'app_version': app_version(),
            'farm_groups': farm_groups,
            'roles': roles, 'bots': homes,
            'groups': store.groups(),
            'problems': {f['name']: f['problems'] or []
                         for f in store.farms()},
            'phases': list(farms_mod.PHASES),
            'vm_types': list(farms_mod.VM_TYPES),
            'built_vm_types': list(farms_mod.BUILT_VM_TYPES),
            'script_vm_types': list(farms_mod.SCRIPT_VM_TYPES),
            'this_host': socket.gethostname().lower(),
            'rules': {k: list(v) for k, v in farms_mod.RULES.items()},
            'vms': list(vms.values()),
            'hosts': [{**h, 'capacity': capacity_mod.room(h['info'])}
                      for h in store.hosts()],
            'kept_vpns': kept_vpns(),
            'locks': store.locks(), 'blackouts': store.blackouts(now - 86400),
            'in_blackout': store.in_blackout(now),
            'jobs': store.jobs(20),
            'events': store.events(limit=50)}


KEPT_VPN_FILE = Path(os.environ.get('LOCALAPPDATA', str(Path.home()))) / \
    'wizard-eyes' / 'vpn-kept.json'


def kept_vpns() -> list:
    """VPN configs kept from deleted VMs (vm-delete.ps1 -KeepVpn), for a
    new VM to take over: ``[{vm, server, kept}]``."""
    try:
        d = json.loads(KEPT_VPN_FILE.read_text('utf-8-sig'))
    except (OSError, ValueError):
        return []
    kept = d.get('kept') if isinstance(d, dict) else None
    if isinstance(kept, dict):
        kept = [kept]
    return [{'vm': str(k.get('vm')), 'server': k.get('server'),
             'kept': k.get('kept')} for k in kept or []
            if isinstance(k, dict) and k.get('vm')]


def has_vpn_config(vm: str) -> bool:
    try:
        from .. import wincred
        return bool(wincred.read_entry(f'wizard-eyes/vpn/{vm}'))
    except OSError:
        return False


def _clock(at: Optional[float]) -> Optional[str]:
    if not at:
        return None
    import datetime as dt
    t = dt.datetime.fromtimestamp(at)
    days = (t.date() - dt.date.today()).days
    return t.strftime('%H:%M') + ('' if days <= 0 else ' tomorrow'
                                  if days == 1 else t.strftime(' %a'))


PAUSE_CONTROLS = [{'command': 'pause', 'label': 'Pause', 'not': ['paused']},
                  {'command': 'resume', 'label': 'Resume', 'when': ['paused']}]
"""Every bot's own buttons on the strip (the engine's Application and the
route recorder answer both)."""


VPN_OLD = 200.0
"""A VPN last looked at longer ago than this (s) isn't known any more (the
agent looks every minute)."""


def vm_vpn(store: PlannerStore, vm: str) -> dict:
    """The VM's VPN as its host's agent last saw it (user, 2026-12-10: on
    the VM window's strip): ``text`` ("VPN: Active - UK#2") and ``level``
    (ok / warn / bad / unknown). Never "Active" from an old look."""
    now = store.clock()
    host = (store.vm(vm) or {}).get('host')
    for h in store.hosts():
        seen = (h['info'] or {}).get('vpn') or {}
        s = (seen.get('vms') or {}).get(vm)
        # (a VM on a remote host: the agent that drives it reports it)
        if h['name'] not in (host, jobs_mod.driver_of(store, host)) or not s:
            continue
        if now - (h['seen'] or 0) + float(seen.get('age') or 0) > VPN_OLD:
            break
        state = s.get('state')
        at = f" - {s['server']}" if s.get('server') else ''
        if s.get('leak'):
            return {'level': 'bad', 'text': "VPN: NOT WORKING - this PC's own "
                                            'address shows'}
        if state == 'Connected':
            if not s.get('lock'):
                return {'level': 'warn',
                        'text': f'VPN: Active{at} (firewall lock off)'}
            return {'level': 'ok', 'text': f'VPN: Active{at}'}
        if state == 'Connecting':
            return {'level': 'warn', 'text': f'VPN: No connection{at}'}
        if state == 'Disconnected':
            return {'level': 'bad', 'text': 'VPN: Off'}
        if state == 'none':
            return {'level': 'bad', 'text': 'VPN: None set up'}
        break
    return {'level': 'unknown', 'text': 'VPN: Not known'}


def vm_overlay(store: PlannerStore, vm: str,
               controls_of: Optional[Callable[[str], list]] = None) -> dict:
    """What the VM window's strip shows (botfarm\\vm\\vm-lock.ps1; user
    2026-12-04: one overlay with the mouse lock button and what the bot is
    doing, its scheduled breaks made clear; 2026-12-07: ONE strip, one row,
    the running bot's own buttons and one log line; one bot runs in a VM at
    a time, diagnostic or not): ``headline`` (one line), ``mood`` (working /
    resting / paused / stopped / problem / hand / idle), ``line`` (the
    running bot's latest status line), ``controls`` (its buttons:
    ``{command, label, busy}``; ``controls_of(role)``: its plugin's own, from
    the manifest), ``vpn`` (:func:`vm_vpn`)."""
    now = store.clock()
    v = store.vm(vm) or {}
    h = store.home(vm)
    out = {'vm': vm, 'bot': bool(h), 'account': (h or {}).get('account'),
           'phase': (h or {}).get('phase'), 'group': (h or {}).get('farm'),
           'hand': jobs_mod.hand_state(store, vm, v.get('state') == 'running'),
           'line': None, 'role': None, 'state': None, 'controls': [],
           'vpn': vm_vpn(store, vm)}
    if not h:
        out.update(mood='idle', headline='no bot lives here')
        return out
    bots = store.bots()
    running, latest = None, None
    for r in h.get('roles') or []:
        entry = bots.get(r) or {}
        seen = max(float(entry.get('alive') or 0),
                   float(entry.get('updated') or 0))
        heard = bool(seen) and now - seen <= SILENT_AFTER
        st = (entry.get('state') or {})
        cand = {'role': r, 'heard': heard, 'seen': seen,
                'state': st.get('state'), 'reason': st.get('reason'),
                'step': (entry.get('step') or {}).get('name'),
                'beat': (entry.get('heartbeat') or {}).get('line'),
                'diagnostic': farms_mod.is_diagnostic(store.role(r) or {})}
        if latest is None or seen > latest['seen']:
            latest = cand
        if heard and cand['state'] not in ('stopping', 'failed', 'banned'):
            # (one at a time; were there two, the one that isn't diagnostic)
            if running is None or running['diagnostic']:
                running = cand
    shown = running or latest
    if shown:
        # (lines only from a bot running now: a stopped one's last line, days
        # old, opened the log rows over a hand-played VM, user 2026-12-07)
        out.update(role=shown['role'], state=shown['state'],
                   line=(shown['beat'] or shown['step']) if running else None)
    hand = out['hand'] == 'playing'
    if running and not (hand and not running['diagnostic']):
        # (a bot hand play paused is resumed by Done, never by a button
        # under the person's hands)
        busy = {c['name'] for c in (store.commands(running['role']).get(
            running['role']) or []) if c['state'] in ('pending', 'sent')}
        st = running['state'] or ''
        for c in PAUSE_CONTROLS + list(
                (controls_of(running['role']) if controls_of else None) or []):
            if (c.get('when') and st not in c['when']) or \
                    st in (c.get('not') or []):
                continue
            out['controls'].append({'command': c['command'],
                                    'label': c['label'],
                                    'busy': c['command'] in busy})
    blocks = h.get('schedule')
    plan = schedule_mod.state_at(blocks, vm, now) if blocks else None
    who = h.get('account') or vm
    if hand:
        out.update(mood='hand', headline=f'{who}: played by hand' + (
            (f" · {running['role']} {running['state'] or 'running'}"
             if running['diagnostic'] else f" ({running['role']} paused)")
            if running else ''))
    elif running and running['state'] == 'resting':
        out.update(mood='resting', headline=f"{who}: resting"
                   + (f" ({running['reason']})" if running['reason'] else ''))
    elif running and running['state'] == 'paused':
        out.update(mood='paused', headline=f'{who}: paused'
                   + (f" ({running['reason']})" if running['reason'] else ''))
    elif running:
        out.update(mood='working', headline=f"{who}: {running['state'] or 'running'}"
                   + (f" - {running['step']}" if running['step'] else '')
                   + (f" · play time till {_clock(plan['until'])}"
                      if plan and plan['playing'] and plan['until'] else ''))
    elif plan and not plan['playing']:
        out.update(mood='resting',
                   headline=f'{who}: SCHEDULED BREAK'
                   + (f" - back at {_clock(plan['until'])}"
                      if plan['until'] else ''))
    elif h.get('phase') != 'bot':
        out.update(mood='idle', headline=f"{who}: phase {h.get('phase')} "
                   '(no scripts run)')
    elif latest and latest['state'] in ('failed', 'banned'):
        out.update(mood='problem', headline=f"{who}: {latest['state']}"
                   + (f" ({latest['reason']})" if latest['reason'] else ''))
    else:
        out.update(mood='stopped', headline=f'{who}: not running')
    out['play_until'] = plan['until'] if plan and plan['playing'] else None
    out['back_at'] = plan['until'] if plan and not plan['playing'] else None
    return out


def create_app(store: PlannerStore, token: Optional[str] = None,
               watcher=None, loop=None, claims=None) -> FastAPI:
    app = FastAPI(title='wizard-eyes planner', version=str(VERSION),
                  docs_url='/api/docs', openapi_url='/api/openapi.json',
                  redoc_url=None)
    started = time.time()
    app.state.store = store
    app.state.watcher = watcher
    app.state.loop = loop
    app.state.claims = claims
    jobs = Jobs(store)
    app.state.jobs = jobs

    @app.middleware('http')
    async def check_token(request: Request, call_next):
        # (host agents carry their own token: see agent_host)
        # (and the setup page its own key: see setup.add_setup_routes)
        # (a person's browser / the phone app with the page key needs no bot token)
        if request.url.path.startswith(('/api/agent/', '/api/setup/', '/app/', '/ws/',
                                        '/api/ping.gif')) \
                or request.url.path in ('/setup', '/api/setup-open',
                                        '/api/invite') \
                or getattr(request.state, 'page_key_ok', False) \
                or getattr(request.state, 'guest', None):
            # (a guest's key reaches only their page and calls: the setup
            # page's gate stops the rest)
            return await call_next(request)
        if token and request.headers.get('X-Token') != token:
            return JSONResponse({'error': 'bad token'}, 403)
        return await call_next(request)

    @app.exception_handler(code_mod.CodeError)
    async def bad_code(request, e):
        return JSONResponse({'error': str(e)}, 409)

    @app.exception_handler(CoordinationError)
    async def refused(request, e):
        return JSONResponse({'error': str(e)}, 409)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request, e):
        return JSONResponse({'error': 'not found' if e.status_code == 404
                             else str(e.detail)}, e.status_code)

    for bad in (KeyError, TypeError, ValueError):
        @app.exception_handler(bad)
        async def bad_request(request, e):
            return JSONResponse({'error': f'bad request: {e}'}, 400)

    def call(fn, *args):
        return run_in_threadpool(fn, *args)

    # ------------------------------------- the coordination service's
    @app.get('/state')
    async def snapshot():
        return await call(store.snapshot)

    @app.get('/bots')
    async def bots():
        return await call(store.bots)

    @app.put('/bots/{bot}')
    async def bot_status(bot: str, request: Request):
        return await call(store.set_status, bot, await _body(request))

    def _with_commands(fn):
        def go(bot, body):
            entry = fn(bot, body)
            entry['commands'] = store.take_commands(bot)
            return entry
        return go

    timetable = Timetable(store)

    def _beat(bot, body):
        entry = _with_commands(store.beat)(bot, body)
        try:
            # (the bot reads its schedule: wizard_eyes.planner.timetable)
            entry['timetable'] = timetable.answer(bot, body)
        except Exception:
            logger.exception(f'timetable for {bot}')
        return entry

    @app.put('/heartbeat/{bot}')
    async def heartbeat(bot: str, request: Request):
        return await call(_beat, bot, await _body(request))

    @app.put('/state/{bot}')
    async def state(bot: str, request: Request):
        return await call(_with_commands(store.set_state), bot,
                          await _body(request))

    @app.put('/step/{bot}')
    async def step(bot: str, request: Request):
        return await call(_with_commands(store.set_step), bot,
                          await _body(request))

    @app.get('/commands')
    async def commands(bot: Optional[str] = None):
        return await call(store.commands, bot)

    @app.post('/commands/{bot}')
    async def command(bot: str, request: Request):
        b = await _body(request)
        return await call(store.command, bot, b['name'], b.get('args'),
                          str(b.get('by') or ''),
                          float(b.get('expires_in', 600)))

    @app.post('/commands/{bot}/{command_id}')
    async def command_done(bot: str, command_id: str, request: Request):
        b = await _body(request)
        return await call(store.command_done, bot, command_id,
                          bool(b.get('ok', True)), b.get('result'))

    @app.get('/shared')
    async def shared():
        return await call(store.shared)

    @app.put('/shared/{key}')
    async def set_shared(key: str, request: Request):
        b = await _body(request)
        return await call(store.set_shared, key, b['value'], b['by'])

    @app.get('/meetings')
    async def meetings(bot: Optional[str] = None, open: str = '0'):
        return await call(store.meetings, bot, open == '1')

    @app.post('/meetings')
    async def propose(request: Request):
        b = await _body(request)
        return await call(store.propose, b['by'], b['to'],
                          b.get('details') or {},
                          float(b.get('expires_in', 1800)))

    @app.post('/meetings/{meeting_id}/{action}')
    async def act(meeting_id: str, action: str, request: Request):
        b = await _body(request)
        return await call(store.act, meeting_id, b['bot'], action,
                          b.get('info'))

    # ------------------------------------------------- the planner's
    def catalog():
        roots = [r for r in (
            Path((f.get('definition') or {})['repo'])
            if (f.get('definition') or {}).get('repo')
            else plugins_mod.repo_root(Path(f['folder']))
            for f in store.farms()) if r]
        found, problems = plugins_mod.discover(roots)
        return {'plugins': sorted(found.values(), key=lambda p: p['title']),
                'problems': problems}

    @app.get('/api/plugins')
    async def api_plugins():
        """The plugin catalog: bot scripts with a manifest (.plugins)."""
        return await call(catalog)

    # ----------------------------- groups made on the page (.groups)
    @app.get('/api/farm/new-group')
    async def api_new_group_form():
        """What the New group form offers: plugins, VMs with no bot."""
        def go():
            c = catalog()
            return {'plugins': c['plugins'],
                    'free_vms': groups_mod.free_vms(store),
                    'rules': {k: list(v) for k, v in farms_mod.RULES.items()},
                    'vm_types': list(farms_mod.BUILT_VM_TYPES)}
        return await call(go)

    @app.post('/api/farm/groups')
    async def api_new_group(request: Request):
        """{name, rules?: {start, if_one_stops, rests}, members: [{plugin,
        vm, vm_type?, account?, teleports?, settings?}]}"""
        b = await _body(request) or {}
        port = request.url.port or 80

        def go():
            plugins = {p['name']: p for p in catalog()['plugins']}
            return groups_mod.create(store, b, plugins, port,
                                     app.state.claims)
        p = await call(go)
        return {'group': p['name'], 'folder': p['folder'],
                'to_build': p['to_build']}

    @app.post('/api/farm/groups/{name}/adopt')
    async def api_adopt_group(name: str):
        """Move a group whose folder is in a repo over to the planner
        (.groups.adopt): nothing about its bots changes."""
        def go():
            plugins = {p['name']: p for p in catalog()['plugins']}
            out = groups_mod.adopt(store, name, plugins, app.state.claims)
            wizard = getattr(app.state, 'wizard', None)
            if wizard is not None and Path(wizard.farm).resolve() == \
                    Path(out['was']).resolve():
                try:
                    wizard.use_group(out['folder'])
                except ValueError:
                    pass        # (busy: it switches with the next focus)
            return out
        return await call(go)

    @app.delete('/api/farm/groups/{name}')
    async def api_remove_group(name: str):
        return await call(groups_mod.remove, store, name, farms_mod.running)

    @app.get('/api/health')
    async def health():
        w = app.state.watcher
        return {'ok': True, 'version': VERSION,
                'planner_version': planner_version(), 'started': started,
                'farms': [f['name'] for f in await call(store.farms)],
                'db': store.db_path, 'watching': bool(w),
                'watch_errors': dict(w.errors) if w else {}}

    @app.get('/api/overview')
    async def api_overview():
        o = await call(overview, store)
        o['setup'] = getattr(app.state, 'wizard', None) is not None
        o['planner_version'] = planner_version()
        lp = app.state.loop
        o['loop'] = None if not lp else {'running': True, 'farms': lp.last}
        o['planner'] = None if not claims else {
            'id': claims.me, 'agent': claims.agent,
            'acting': {n: claims.acting(n) for n in claims.farms}}
        return o

    @app.get('/api/farms')
    async def api_farms():
        return await call(store.farms)

    @app.post('/api/farms/{name}/version')
    async def api_farm_version(name: str, request: Request):
        """A tag-versioned group's version (user, 2026-12-14): ``{"to":
        "v1.2.0"}`` runs that one and LOCKS the group there; ``{"to":
        "latest"}`` unlocks it, onto the newest (fetched first; also the page's
        Check now). Bots get it at their next start."""
        from . import versions as versions_mod
        b = await _body(request) or {}
        to = str(b.get('to') or '')
        if to != 'latest' and not versions_mod.key(to):
            raise BadRequest('to: "latest" or a version (vX.Y.Z)')

        def go():
            f = jobs.farm(name)
            local = farms_mod._read(Path(f['folder']) / 'farm.local.json')
            if not versions_mod.settings(local):
                raise farms_mod.FarmEditRefused(
                    f"{f['name']} isn't versioned by tags")
            if to != 'latest':
                found = versions_mod.tags(f['folder'])
                if to not in found:
                    versions_mod.fetch(f['folder'])
                    if to not in versions_mod.tags(f['folder']):
                        raise farms_mod.FarmEditRefused(
                            f"{f['name']} has no version {to}")

            def change(loc):
                v = loc.setdefault('version', {'follow': 'tags'})
                v['locked'] = None if to == 'latest' else to
            local = farms_mod._edit_local(f['folder'], change)
            moved = versions_mod.update(f['folder'], local)
            farms_mod._reload(store, f)
            store.event('farm', f['name'], (
                f"version {moved['from']} -> {moved['to']}"
                if moved['moved'] else f"version {moved['to'] or '?'}")
                + (' (locked)' if to != 'latest' else ' (latest)')
                + (f" by {by(request, b)}"))
            if moved['error']:
                raise farms_mod.FarmEditRefused(moved['error'])
            return moved
        return await call(go)

    @app.get('/api/roles')
    async def api_roles():
        return (await call(overview, store))['roles']

    @app.get('/api/groups')
    async def api_groups():
        return await call(store.groups)

    # --------------------------- bots (one per VM) and groups, edited
    # (into the farm's farm.local.json: see farms)
    BOT_FIELDS = ('phase', 'hand_until', 'group', 'account', 'notes',
                  'vm_type', 'host', 'role')
    this_host = socket.gethostname().lower()
    RULE_FIELDS = tuple(farms_mod.RULES) + ('module',)

    @app.get('/api/bots')
    async def api_bots():
        return (await call(overview, store))['bots']

    def build_bot(vm: str, vpn_from: Optional[str] = None,
                  by: str = '') -> dict:
        """Set its VM up: the setup page (this PC's setup.ps1 steps: the
        VM, its VPN, the email + Jagex account made by hand, the character
        name), focused on this bot. Windows or Linux VMs. A bot on a remote
        host (a Mac): a lima_create job instead, its VPN config stored first
        or ``vpn_from`` a deleted VM's kept one (user, 2026-12-12)."""
        h = store.home(vm)
        if not h:
            raise farms_mod.FarmEditRefused(f'no bot lives in {vm}')
        if h.get('host') and jobs_mod.driver_of(store, h['host']):
            if (h.get('vm_type') or 'windows') != 'linux':
                raise farms_mod.FarmEditRefused(
                    f"{h['host']} runs Linux VMs only: set {vm}'s type to "
                    'linux')
            if not vpn_from and not has_vpn_config(vm):
                raise farms_mod.FarmEditRefused(
                    f'{vm} has no VPN config: pick a kept one, or enter it '
                    'on the setup page first')
            if vpn_from and vpn_from not in {k['vm'] for k in kept_vpns()}:
                raise farms_mod.FarmEditRefused(
                    f'no kept VPN config of {vpn_from}')
            farm = next((f['name'] for f in store.farms()
                         if f['name'] == h['farm']), None)
            job = jobs.create_remote_vm(vm, h['host'], farm, by,
                                        vpn_from=vpn_from)
            store.event('bot', vm, f"VM being built on {h['host']}")
            return {'bot': h, 'job': job}
        if (h.get('vm_type') or 'windows') not in farms_mod.BUILT_VM_TYPES:
            raise farms_mod.FarmEditRefused(
                f"{h['vm_type']} VMs can't be built yet (a {h['vm_type']} "
                'template, its VPN and launcher setup are still to come): '
                'only Windows for now')
        if h.get('host') and h['host'].lower() != this_host:
            raise farms_mod.FarmEditRefused(
                f"{vm} is for host {h['host']}: VMs on other machines can't "
                'be built yet (connecting a host is still to come)')
        wizard = getattr(app.state, 'wizard', None)
        if not wizard:
            raise farms_mod.FarmEditRefused('the setup page is off in this '
                                            'planner (--no-setup)')
        folder = next((f['folder'] for f in store.farms()
                       if f['name'] == h['farm']), None)
        wizard.focus(h['roles'] or [vm], folder)
        store.event('bot', vm, 'set up on the setup page')
        return {'bot': h, 'setup': '/setup'}

    @app.post('/api/bots')
    async def api_add_bot(request: Request):
        """{vm, farm?, phase?, hand_until?, group?, account?, notes?,
        vm_type?, host?, build?}; ``build``: then set its VM up (the setup
        page, focused on it: ``{"setup": "/setup"}``)."""
        b = await _body(request) or {}

        def go():
            bot = farms_mod.add_bot(
                store, b.get('vm'), b.get('farm'),
                **{k: b[k] for k in BOT_FIELDS if k in b})
            if b.get('build'):
                return {**bot, **build_bot(bot['vm'], b.get('vpn_from') or
                                           None, by(request, b))}
            return bot
        return await call(go)

    @app.post('/api/bots/{vm}/move')
    async def api_move_bot(vm: str, request: Request):
        """{to, farm?}: a page bot to another group (its account, phase,
        notes, play hours go with it; .farms.move_bot)."""
        b = await _body(request) or {}
        return await call(lambda: farms_mod.move_bot(
            store, vm, b.get('to'), b.get('farm'), app.state.claims))

    @app.post('/api/bots/{vm}/build')
    async def api_build_bot(vm: str, request: Request):
        b = await _body(request) or {}
        return await call(build_bot, vm, b.get('vpn_from') or None,
                          by(request, b))

    @app.patch('/api/bots/{vm}')
    async def api_set_bot(vm: str, request: Request):
        b = await _body(request) or {}
        return await call(lambda: farms_mod.set_bot(
            store, vm, b.get('farm'),
            **{k: b[k] for k in BOT_FIELDS if k in b}))

    @app.put('/api/bots/{vm}/schedule')
    async def api_set_schedule(vm: str, request: Request):
        """{farm?, blocks: [{from, to, days, jitter}] or null (reset)}"""
        b = await _body(request) or {}
        return await call(lambda: farms_mod.set_schedule(
            store, vm, b.get('blocks'), b.get('farm')))

    @app.delete('/api/bots/{vm}')
    async def api_remove_bot(vm: str, farm: Optional[str] = None):
        await call(farms_mod.remove_bot, store, vm, farm)
        return {'removed': vm}

    @app.post('/api/groups')
    async def api_add_group(request: Request):
        """{name, farm?, start?, if_one_stops?, rests?, module?}"""
        b = await _body(request) or {}
        return await call(lambda: farms_mod.set_group(
            store, b.get('name'), b.get('farm'), create=True,
            **{k: b[k] for k in RULE_FIELDS if k in b}))

    @app.patch('/api/groups/{name}')
    async def api_set_group(name: str, request: Request):
        b = await _body(request) or {}
        return await call(lambda: farms_mod.set_group(
            store, name, b.get('farm'),
            **{k: b[k] for k in RULE_FIELDS if k in b}))

    @app.delete('/api/groups/{name}')
    async def api_remove_group(name: str, farm: Optional[str] = None):
        await call(farms_mod.remove_group, store, name, farm)
        return {'removed': name}

    @app.get('/api/hosts')
    async def api_hosts():
        return await call(store.hosts)

    @app.get('/api/vms')
    async def api_vms():
        return await call(store.vms)

    @app.get('/api/templates')
    async def api_templates():
        return [v for v in await call(store.vms) if v['template']]

    @app.get('/api/placements')
    async def api_placements():
        return await call(store.placements)

    @app.get('/api/locks')
    async def api_locks():
        return await call(store.locks)

    # ------------------------------------------------------------ jobs
    @app.get('/api/jobs')
    async def api_jobs(limit: int = 100, open: str = '0',
                       vm: Optional[str] = None):
        return await call(store.jobs, limit, open == '1', vm)

    @app.get('/api/jobs/{job_id}')
    async def api_job(job_id: str, after: int = 0):
        job = await call(store.job, job_id)
        if not job:
            raise StarletteHTTPException(404)
        job['lines'] = await call(store.job_lines, job_id, after)
        return job

    @app.post('/api/jobs/{job_id}/cancel')
    async def api_cancel(job_id: str):
        return await call(store.cancel_job, job_id)

    def by(request: Request, b: dict) -> str:
        return str(b.get('by') or (request.client.host if request.client
                                   else 'api'))

    def _code(b: dict) -> dict:
        """A request's ``"code": {"engine": ref, "farm": ref}`` (either may
        be left out: the farm's pin, else HEAD). (Not top-level: there
        ``farm`` names the farm.)"""
        c = b.get('code') or {}
        if not isinstance(c, dict):
            raise BadRequest('code: {"engine": ref, "farm": ref}')
        return {n: c[n] for n in code_mod.REPOS if c.get(n)}

    @app.get('/api/code')
    async def api_code(farm: Optional[str] = None,
                       engine_ref: Optional[str] = None,
                       farm_ref: Optional[str] = None):
        """What a deploy would put in now (refs resolved to commits), and
        what each VM has."""
        def go():
            f = jobs.farm(farm)
            want = code_mod.wanted(f, {'engine': engine_ref,
                                       'farm': farm_ref})
            return {'farm': f['name'],
                    'pinned': (f['definition'] or {}).get('code') or {},
                    'would_deploy': want,
                    'vms': {v['name']: (v['info'] or {}).get('code')
                            for v in store.vms() if not v['template']
                            and v['state'] != 'missing'}}
        return await call(go)

    @app.post('/api/vms')
    async def api_new_vm(request: Request):
        """{name, template?, farm?, host?}: a clone of a template;
        {name, build_template: true, farm?, host?}: a new template."""
        b = await _body(request) or {}
        if b.get('build_template'):
            return await call(jobs.build_template, b['name'], b.get('farm'),
                              b.get('host'), by(request, b), _code(b))
        return await call(jobs.create_vm, b['name'], b.get('template'),
                          b.get('farm'), b.get('host'), by(request, b),
                          _code(b))

    screens = Screens()

    def remote_host_of(vm: str) -> Optional[dict]:
        """A remote VM's host entry in the register (hosts.json), if this
        PC drives that host."""
        from .watch import RemoteHosts, settings_dir
        v = store.vm(vm) or {}
        if jobs_mod.driver_of(store, v.get('host')) != this_host:
            return None
        h = RemoteHosts(settings_dir()).hosts().get(v.get('host')) or {}
        return h if vm in (h.get('vms') or {}) else None

    remote_screens = RemoteScreens(remote_host_of)

    @app.get('/api/vms/{vm}/screen.jpg')
    async def api_vm_screen(vm: str, full: bool = False):
        """The VM's screen now (a JPEG, at most ``screen.FRESH_SECONDS``
        old; the page asks at the frame rate chosen there): read without touching
        the VM (.screen). This PC's VMs and the remote hosts' it drives (read in
        the VM over SSH), not templates. ``?full=1``: at the VM's own size
        (zoomed in: a debug overlay's details)."""
        def go():
            v = store.vm(vm)
            if not v or v.get('template'):
                raise KeyError(f'no VM {vm}')
            if v.get('host') and v['host'].lower() != this_host:
                if jobs_mod.driver_of(store, v['host']) != this_host:
                    raise farms_mod.FarmEditRefused(
                        f"{vm} is on {v['host']}, which this PC doesn't drive")
                if v.get('state') != 'running':
                    raise NoPicture('the VM is off')
                return remote_screens.picture(vm, full=full)
            return screens.picture(vm, full=full)
        try:
            jpeg = await call(go)
        except NoPicture as e:
            return JSONResponse({'error': str(e)}, 409)
        return Response(jpeg, media_type='image/jpeg',
                        headers={'Cache-Control': 'no-store'})

    plugin_cache = {'at': 0.0, 'found': {}}

    def controls_of(role: str) -> list:
        """The role's plugin's own strip buttons (its manifest's
        ``controls``; the catalog read again at most once a minute)."""
        r = store.role(role) or {}
        name = (r.get('definition') or {}).get('plugin')
        if not name:
            return []
        if time.time() - plugin_cache['at'] > 60:
            plugin_cache['found'] = {p['name']: p
                                     for p in catalog()['plugins']}
            plugin_cache['at'] = time.time()
        return (plugin_cache['found'].get(name) or {}).get('controls') or []

    @app.get('/api/vms/{vm}/overlay')
    async def api_vm_overlay(vm: str):
        """What the VM window's strip says (:func:`vm_overlay`)."""
        return await call(vm_overlay, store, vm, controls_of)

    @app.post('/api/vms/{vm}/control')
    async def api_vm_control(vm: str, request: Request):
        """{command}: a button on the VM window's strip: that command to the
        bot running in the VM, if the strip offers it now."""
        b = await _body(request) or {}

        def go():
            o = vm_overlay(store, vm, controls_of)
            name = str(b.get('command') or '')
            if name not in {c['command'] for c in o['controls']}:
                raise farms_mod.FarmEditRefused(
                    f'{vm}: no {name or "command"} button now')
            return store.command(o['role'], name, b.get('args'),
                                 by=by(request, b) or 'vm strip',
                                 expires_in=120)
        return await call(go)

    @app.post('/api/vms/{vm}/type')
    async def api_vm_type(vm: str, request: Request):
        """{text}: the VM window strip's Paste button (user, 2026-12-13):
        this PC's clipboard typed into the VM's focused window, as keys, so it
        lands in anything (the game, the launcher) whatever the viewer passes
        on. From this PC only (the strip runs here), JSON only (no form from
        another site), one line. The text is never logged."""
        from .setup import from_this_pc
        if not from_this_pc(request.headers):
            return JSONResponse({'ok': False, 'error': 'from this PC only'},
                                403)
        if not request.headers.get('content-type', '').startswith(
                'application/json'):
            return JSONResponse({'ok': False, 'error': 'JSON only'}, 415)
        b = await _body(request) or {}
        text = str(b.get('text') or '').rstrip('\r\n')
        if not text:
            raise BadRequest('nothing to paste: the clipboard has no text')
        if '\n' in text or '\r' in text:
            raise BadRequest('one line only (the clipboard has several)')
        if len(text) > TYPE_MAX:
            raise BadRequest(f'too long to type ({len(text)} characters, '
                             f'at most {TYPE_MAX})')
        if not store.vm(vm):
            raise BadRequest(f'no VM {vm}')

        def go():
            from .identity import type_into_vm
            type_into_vm(vm, text)
            store.event('hand', vm, f'pasted {len(text)} characters '
                        f'({by(request, b) or "vm strip"})')
            return {'ok': True, 'typed': len(text)}
        try:
            return await call(go)
        except (OSError, ValueError, subprocess.TimeoutExpired) as e:
            return JSONResponse({'ok': False, 'error': str(e)[:300]}, 409)

    def people():
        return getattr(app.state, 'people', None)

    def owner_screen(b: dict) -> Optional[str]:
        """Where the owner's hand play shows (user, 2026-12-12): ``{"on":
        "phone"}`` in the page on the device that asked; else their home
        workstation (none set: this PC)."""
        if b.get('on') == 'phone':
            return jobs_mod.BROWSER
        p = people()
        return p.owner_workstation() if p else None

    @app.post('/api/vms/{vm}/hand/{action}')
    async def api_vm_hand(vm: str, action: str, request: Request):
        """Play by hand in any VM, a bot's home or not: start (VM on, its
        VPN, its window at its own screen size, the launcher) / stop
        ("Done": the window away, the VM runs on)"""
        b = await _body(request) or {}
        return await call(jobs.hand, vm, action, by(request, b),
                          owner_screen(b))

    @app.post('/api/vms/{vm}/{action}')
    async def api_vm_action(vm: str, action: str, request: Request):
        """start / stop (``{"force": true}``: even under a heard bot) /
        provision / deploy / decommission (``{"reason": "banned" |
        "retired", "confirm": <the VM's name>}``: the VM deleted for good)"""
        b = await _body(request) or {}
        if action == 'decommission':
            if b.get('confirm') != vm:
                raise CoordinationError(f'type {vm} to confirm: it is '
                                        'deleted for good')
            return await call(jobs.decommission, vm, str(b.get('reason')),
                              by(request, b), bool(b.get('keep_vpn')))
        if action == 'provision':
            return await call(jobs.provision_vm, vm, b.get('farm'),
                              by(request, b), _code(b))
        if action == 'deploy':
            return await call(jobs.deploy, vm, b.get('farm'), by(request, b),
                              _code(b))
        return await call(jobs.power, vm, action, bool(b.get('force')),
                          by(request, b))

    @app.post('/api/bots/{vm}/hand/{action}')
    async def api_hand(vm: str, action: str, request: Request):
        """Play by hand in a bot's VM: start (VM, VPN, window, launcher;
        no input lock) / stop ("Done": window away, account lock let go)"""
        b = await _body(request) or {}
        return await call(jobs.hand, vm, action, by(request, b),
                          owner_screen(b))

    @app.post('/api/roles/{role}/vpn/{action}')
    async def api_vpn(role: str, action: str, request: Request):
        b = await _body(request) or {}
        return await call(jobs.vpn, role, action, by(request, b))

    @app.post('/api/roles/{role}/{action}')
    async def api_bot(role: str, action: str, request: Request):
        """start / restart (``{"vm": ...}``: on that VM) / stop;
        ``{"show": [sections]}``: in debug mode (start / restart)"""
        b = await _body(request) or {}
        out = await call(jobs.bot, role, action, b.get('vm'),
                         by(request, b), False, b.get('show'))
        if app.state.loop:          # a person's start / stop: counts reset
            app.state.loop.forget(role)
        return out

    # ------------------------------------------------------ the group loop
    @app.post('/api/loop')
    async def api_loop(request: Request):
        """{farm?, act: bool}: the group loop only watches, or acts"""
        b = await _body(request) or {}
        act = bool(b.get('act'))
        if claims:
            name = farms_mod._farm_row(store, b.get('farm'))['name']
            await call(claims.act, name, act)      # (409: another acts)
        out = await call(farms_mod.set_loop, store, act, b.get('farm'))
        if app.state.loop:
            await call(app.state.loop.tick)
        return out

    @app.post('/api/groups/{name}/resume')
    async def api_resume(name: str):
        if not app.state.loop:
            raise farms_mod.FarmEditRefused('no group loop in this planner')
        await call(app.state.loop.resume, name)
        return {'resumed': name}

    # ------------------------------------------------------ host agents
    def agent_host(request: Request) -> str:
        host = store.agent_of(request.headers.get('X-Agent-Token'))
        if not host:
            raise AgentRefused()
        return host

    @app.exception_handler(AgentRefused)
    async def agent_refused(request, e):
        return JSONResponse({'error': 'bad agent token'}, 403)

    def _poll(host: str, b: dict) -> dict:
        info = dict(b.get('info') or {})
        info['agent'] = {k: b.get(k) for k in ('version', 'vms', 'slots')}
        store.save_host(host, 'agent', info)
        running = [str(x) for x in b.get('running') or []]
        for lost in store.lose_jobs(host, running):
            jobs.finished(lost)
        cancel = [j['id'] for j in store.jobs(open_only=True)
                  if j['host'] == host and j['state'] == 'cancelling']
        slots = max(0, int(b.get('slots') or 0) - len(running))
        given = jobs.take(host, slots) if slots else []
        return {'host': host, 'cancel': cancel, 'poll': AGENT_POLL,
                'jobs': [{'id': j['id'], 'kind': j['kind'],
                          'args': j['args']} for j in given]}

    @app.get('/api/agent/hello')
    async def agent_hello():
        """Which planner this is (an agent picks its token by it; other
        planners check a claim is still alive with it)."""
        return {'planner': claims.me if claims else None,
                'version': str(VERSION)}

    @app.post('/api/agent/poll')
    async def agent_poll(request: Request):
        """The agent's heartbeat: {info, running: [job ids], slots, vms,
        version} -> {jobs: [new ones to run], cancel: [ids to stop]}"""
        host = agent_host(request)
        if claims and not claims.agent:
            # an agent = this planner acts on its farms: only if no other
            # planner does (409 to the agent otherwise; it asks again)
            await call(claims.hands)
        return await call(_poll, host, await _body(request) or {})

    def _own(host: str, job_id: str) -> dict:
        job = store.job(job_id)
        if not job or job['host'] != host:
            raise StarletteHTTPException(404)
        return job

    @app.post('/api/agent/jobs/{job_id}/lines')
    async def agent_lines(job_id: str, request: Request):
        host = agent_host(request)
        b = await _body(request) or {}

        def go():
            _own(host, job_id)
            job = store.add_job_lines(job_id, list(b.get('lines') or []))
            return {'state': job['state'],
                    'cancel': job['state'] == 'cancelling'}
        return await call(go)

    @app.post('/api/agent/jobs/{job_id}/done')
    async def agent_done(job_id: str, request: Request):
        """{ok, result?, cancelled?}"""
        host = agent_host(request)
        b = await _body(request) or {}

        def go():
            was = _own(host, job_id)['state']
            state = ('cancelled' if b.get('cancelled')
                     else 'done' if b.get('ok') else 'failed')
            job = store.finish_job(job_id, state, b.get('result'))
            if job['state'] != was:
                jobs.finished(job)
            return job
        return await call(go)

    @app.get('/api/shifts')
    async def api_shifts():
        return await call(store.shifts)

    @app.get('/api/events')
    async def api_events(since: float = 0, limit: int = 200,
                         subject: Optional[str] = None):
        return await call(store.events, since, limit, subject)

    @app.get('/api/blackouts')
    async def api_blackouts(since: float = 0):
        return await call(store.blackouts, since)

    @app.post('/api/blackouts')
    async def api_add_blackout(request: Request):
        b = await _body(request)
        end = b.get('end')
        return await call(store.add_blackout, float(b['start']),
                          None if end is None else float(end),
                          str(b.get('reason') or 'by hand'), 'hand', True)

    @app.delete('/api/blackouts/{blackout_id}')
    async def api_delete_blackout(blackout_id: int):
        if not await call(store.delete_blackout, blackout_id):
            raise StarletteHTTPException(404)
        return {'deleted': blackout_id}

    # ------------------------------------------- people (guests): their bots
    # (user, 2026-12-11/12: a person other than the owner sees only the bots
    # in the VMs given to them, and may start / stop them and use their strip
    # buttons; .people, the gate in .setup)
    def guest_of(request: Request) -> dict:
        g = getattr(request.state, 'guest', None)
        if not g:
            raise GuestRefused('for people with their own key')
        return g

    def guest_vm(request: Request, vm: str) -> dict:
        g = guest_of(request)
        if vm not in g['vms']:
            raise GuestRefused(f'{vm} is not one of yours')
        return g

    def guest_bot(vm: str) -> dict:
        v = store.vm(vm) or {}
        h = store.home(vm)
        o = vm_overlay(store, vm, controls_of)
        roles = [r for r in (h or {}).get('roles') or []
                 if not farms_mod.is_diagnostic(store.role(r) or {})]
        return {'vm': vm, 'found': bool(v), 'vm_state': v.get('state'),
                'host': v.get('host'), 'hand': o['hand'],
                'hand_on': jobs_mod.hand_on(store, vm),
                'remote': bool(jobs_mod.driver_of(store, v.get('host'))),
                'account': o['account'], 'phase': o['phase'],
                'headline': o['headline'], 'mood': o['mood'],
                'line': o['line'], 'state': o['state'],
                'running': o['role'] if o['mood'] in (
                    'working', 'resting', 'paused') else None,
                'roles': roles, 'controls': o['controls'],
                'play_until': o.get('play_until'), 'back_at': o.get('back_at')}

    @app.exception_handler(GuestRefused)
    async def guest_refused(request, e):
        return JSONResponse({'error': str(e)}, 403)

    def guest_may_play(g: dict, vm: str) -> Optional[str]:
        """Why the person may not play ``vm`` by hand, or None: only VMs on
        their own home workstation (user, 2026-12-12)."""
        ws = (g.get('workstation') or '').lower()
        if not ws:
            return 'no home workstation set for you (ask the farm owner)'
        if ((store.vm(vm) or {}).get('host') or this_host).lower() != ws:
            return f'{vm} is not on your workstation ({ws})'
        return None

    @app.post('/api/guest/vms/{vm}/hand/{action}')
    async def api_guest_hand(vm: str, action: str, request: Request):
        """Play by hand (start / stop) in one of the person's VMs on their
        workstation: ``{"on": "phone"}`` in the page on the device that
        asked, else on the workstation's own display."""
        g = guest_vm(request, vm)
        b = await _body(request) or {}
        why = guest_may_play(g, vm)
        if why:
            raise GuestRefused(why)
        on = jobs_mod.BROWSER if b.get('on') == 'phone' else g['workstation']
        return await call(jobs.hand, vm, action, f"{g['name']} (guest)", on)

    @app.get('/api/guest/me')
    async def api_guest_me(request: Request):
        g = guest_of(request)
        bots = [await call(guest_bot, vm) for vm in g['vms']]
        for b in bots:
            b['can_play'] = guest_may_play(g, b['vm']) is None
        return {'name': g['name'], 'workstation': g.get('workstation'),
                'now': store.clock(),
                'page_build': page_build(GUEST_PAGE),
                'app_version': app_version(), 'bots': bots}

    @app.post('/api/guest/vms/{vm}/bot/{action}')
    async def api_guest_bot(vm: str, action: str, request: Request):
        """start / restart / stop the bot living in one of the person's
        VMs (``{"role": ...}`` if it has more than one)."""
        g = guest_vm(request, vm)
        b = await _body(request) or {}
        h = await call(store.home, vm)
        roles = [r for r in (h or {}).get('roles') or []
                 if not farms_mod.is_diagnostic(store.role(r) or {})]
        role = b.get('role') or (roles[0] if len(roles) == 1 else None)
        if role not in roles:
            raise GuestRefused(f'{vm}: which bot? ({", ".join(roles)})'
                               if roles else f'no bot lives in {vm}')
        if action not in ('start', 'restart', 'stop'):
            raise GuestRefused(f'no bot action {action}')
        out = await call(jobs.bot, role, action, vm, f"{g['name']} (guest)",
                         False, None)
        if app.state.loop:          # a person's start / stop: counts reset
            app.state.loop.forget(role)
        return out

    @app.post('/api/guest/vms/{vm}/control')
    async def api_guest_control(vm: str, request: Request):
        """{command}: one of the strip's buttons offered now (Pause /
        Resume, the plugin's own)."""
        g = guest_vm(request, vm)
        b = await _body(request) or {}

        def go():
            o = vm_overlay(store, vm, controls_of)
            name = str(b.get('command') or '')
            if name not in {c['command'] for c in o['controls']}:
                raise farms_mod.FarmEditRefused(
                    f'{vm}: no {name or "command"} button now')
            return store.command(o['role'], name, None,
                                 by=f"{g['name']} (guest)", expires_in=120)
        return await call(go)

    # --------------------- play by hand in the page (user, 2026-12-12)
    # ("Play by hand on this phone": noVNC in the page, .vnc relays it; the
    # same rules as Play by hand: a person's own key, a guest only their VMs
    # on their workstation; and only while that hand play is on, in the page)
    from starlette.staticfiles import StaticFiles
    app.mount('/novnc', StaticFiles(directory=str(NOVNC)), name='novnc')

    def ws_person(ws: WebSocket):
        """'owner', a guest's entry, or None, from the websocket's key (the
        page's cookie); the http gate doesn't see websockets."""
        import secrets as _s
        from .setup import COOKIE, from_this_pc, host_name, LOCAL_NAMES
        given = ws.cookies.get(COOKIE) or ''
        key = getattr(app.state, 'page_key', None)
        if given and key and _s.compare_digest(given.encode(), key.encode()):
            return 'owner'
        p = people()
        login = None if from_this_pc(ws.headers) else \
            ws.headers.get('tailscale-user-login')
        g = p.who(given, login) if (p and given) else None
        if g:
            return g
        if from_this_pc(ws.headers) and host_name(
                ws.headers.get('host', '')) in LOCAL_NAMES:
            # (this PC's own browser, straight: the owner, as the http gate
            # has it; the VM screen window remote-screen.ps1 opens is one)
            return 'owner'
        return None

    def may_play_here(who, vm: str, here: bool = False) -> Optional[str]:
        """Why ``who`` may not have ``vm``'s screen through the planner, or
        None. ``here``: asked straight from this PC (the VM screen window,
        remote-screen.ps1, user 2026-12-13): the owner's window to watch or
        play, as the VirtualBox windows are, hand play or not; its strip's
        cover keeps the mouse out while a bot works."""
        v = store.vm(vm) or {}
        if not who:
            return 'no key'
        if who != 'owner':
            if vm not in who['vms']:
                return f'{vm} is not one of yours'
            why = guest_may_play(who, vm)
            if why:
                return why
        # (a remote VM this PC drives, or one of this PC's own VirtualBox VMs:
        # user, 2026-12-13)
        if jobs_mod.driver_of(store, v.get('host')) != this_host and (
                (v.get('host') or this_host).lower() != this_host):
            return f'{vm} can only be played in its window'
        if who == 'owner' and here:
            return None
        if jobs_mod.hand_state(store, vm, v.get('state') == 'running') \
                != 'playing' or jobs_mod.hand_on(store, vm) != jobs_mod.BROWSER:
            return f'{vm} is not being played in the page now'
        return None

    @app.websocket('/api/vms/{vm}/vnc')
    async def vm_vnc(ws: WebSocket, vm: str):
        from .setup import host_name
        from . import vnc as vnc_mod
        from .. import wincred
        origin = ws.headers.get('origin', '')
        if origin and host_name(origin.split('://', 1)[-1]) != host_name(
                ws.headers.get('host', '')):
            await ws.close(code=4403)       # (another site's page)
            return
        from .setup import from_this_pc, LOCAL_NAMES
        here = from_this_pc(ws.headers) and host_name(
            ws.headers.get('host', '')) in LOCAL_NAMES
        why = await call(may_play_here, ws_person(ws), vm, here)
        if why:
            await ws.close(code=4403, reason=why[:120])
            return
        await ws.accept()

        def connect():
            h = remote_host_of(vm)
            if h:
                link = vnc_mod.ServerLink(h)
            else:
                # (this PC's VirtualBox VM: its NAT forward to the VM's
                # x11vnc, made by hand-play.ps1 for a hand play in the page)
                port = vnc_mod.local_port(vm)
                if not port:
                    raise vnc_mod.VncError(f'{vm} has no VNC desktop yet '
                                           '(Play on this phone sets it up)')
                link = vnc_mod.LocalLink(port)
            pw = wincred.read(f'wizard-eyes/vnc/{vm}')
            if not pw:
                raise vnc_mod.VncError(f'no VNC password stored for {vm}')
            try:
                link.login(pw)
            except Exception:
                link.close()
                raise
            return link
        try:
            link = await call(connect)
        except Exception as e:
            await ws.close(code=4500, reason=str(e)[:120])
            return
        store.event('hand', vm, 'played in the page: screen opened')
        try:
            await vnc_mod.bridge(ws, link)
        except Exception:
            pass
        finally:
            link.close()
            try:
                await ws.close()
            except Exception:
                pass

    @app.get('/play/{vm}', response_class=HTMLResponse)
    async def play_page(vm: str):
        return HTMLResponse(PLAY_PAGE.read_text('utf-8'),
                            headers={'Cache-Control': 'no-cache'})

    @app.get('/', response_class=HTMLResponse)
    async def page(request: Request):
        # (no-cache: the app's WebView takes a new page as soon as it's out;
        # the page itself says when one is, see page_build)
        page = GUEST_PAGE if getattr(request.state, 'guest', None) else PAGE
        return HTMLResponse(page.read_text('utf-8'),
                            headers={'Cache-Control': 'no-cache'})

    return app
