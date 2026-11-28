"""The planner's HTTP API (FastAPI).

Two halves on one port:

* **the coordination service's addresses, unchanged** (``/heartbeat``,
  ``/state``, ``/step``, ``/commands``, ``/bots``, ``/shared``,
  ``/meetings``): bots, the herb planner and
  :class:`wizard_eyes.coordination.Coordinator` talk to the planner as they
  did to the coordination service, with the same answers and errors
  (``{"error": ...}``; 409 refused, 400 bad request, 403 bad token)
* **the planner's own** under ``/api`` (read-only so far, except blackouts)
  and a small page at ``/``

A token (``X-Token``), when set, is needed for everything.
"""
import json
import time
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException

from ..coordination import CoordinationError
from . import farms as farms_mod
from .store import PlannerStore
from .watch import SILENT_AFTER

VERSION = 1
PAGE = Path(__file__).with_name('page.html')


class BadRequest(ValueError):
    pass


async def _body(request: Request) -> Any:
    raw = await request.body()
    try:
        return json.loads(raw or b'null')
    except ValueError as e:
        raise BadRequest(f'not JSON: {e}')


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
        roles.append({
            'name': r['name'], 'farm': r['farm'], 'group': r['grp'],
            'account': r['account'], 'script': r['script'],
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
        })
    return {'now': now, 'roles': roles, 'groups': store.groups(),
            'vms': list(vms.values()), 'hosts': store.hosts(),
            'locks': store.locks(), 'blackouts': store.blackouts(now - 86400),
            'in_blackout': store.in_blackout(now),
            'events': store.events(limit=50)}


def create_app(store: PlannerStore, token: Optional[str] = None,
               watcher=None) -> FastAPI:
    app = FastAPI(title='wizard-eyes planner', version=str(VERSION),
                  docs_url='/api/docs', openapi_url='/api/openapi.json',
                  redoc_url=None)
    started = time.time()
    app.state.store = store
    app.state.watcher = watcher

    @app.middleware('http')
    async def check_token(request: Request, call_next):
        if token and request.headers.get('X-Token') != token:
            return JSONResponse({'error': 'bad token'}, 403)
        return await call_next(request)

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

    @app.put('/heartbeat/{bot}')
    async def heartbeat(bot: str, request: Request):
        return await call(_with_commands(store.beat), bot,
                          await _body(request))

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
    @app.get('/api/health')
    async def health():
        w = app.state.watcher
        return {'ok': True, 'version': VERSION, 'started': started,
                'farms': [f['name'] for f in await call(store.farms)],
                'db': store.db_path, 'watching': bool(w),
                'watch_errors': dict(w.errors) if w else {}}

    @app.get('/api/overview')
    async def api_overview():
        return await call(overview, store)

    @app.get('/api/farms')
    async def api_farms():
        return await call(store.farms)

    @app.get('/api/roles')
    async def api_roles():
        return (await call(overview, store))['roles']

    @app.get('/api/groups')
    async def api_groups():
        return await call(store.groups)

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

    @app.get('/api/jobs')
    async def api_jobs():
        return await call(store.jobs)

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

    @app.get('/', response_class=HTMLResponse)
    async def page():
        return PAGE.read_text('utf-8')

    return app
