"""``python -m wizard_eyes.planner serve --farm <folder> [--farm ...]``"""
import argparse
import logging
import os
import socket
import threading
import time
from pathlib import Path

from ..file_path_utils import get_root
from ..coordination import DEFAULT_PORT

logger = logging.getLogger('wizard_eyes.planner')


def default_db() -> str:
    return str(Path(get_root()) / 'data' / 'farm-planner' / 'planner.sqlite')


def main(argv=None):
    p = argparse.ArgumentParser(prog='python -m wizard_eyes.planner',
                                description='The farm planner service.')
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('serve', help='run the planner')
    s.add_argument('--farm', action='append', default=[],
                   help='a group folder (farm.json); repeat for several. '
                        "Default: this PC's farm's groups (the machine file's "
                        '"groups"), else $WIZARD_EYES_FARM or its default')
    s.add_argument('--host', default='127.0.0.1',
                   help='address to listen on (VMs reach the host\'s '
                        '127.0.0.1 as 10.0.2.2)')
    s.add_argument('--port', type=int, default=None,
                   help="default: the farm's port, else "
                        f'{DEFAULT_PORT}')
    s.add_argument('--db', default=default_db(), help='the SQLite file')
    s.add_argument('--token', default=os.environ.get(
        'WIZARD_EYES_COORD_TOKEN'))
    s.add_argument('--import-coordination', metavar='STATE_JSON',
                   help="take over a coordination service's state file "
                        '(only into an empty planner)')
    s.add_argument('--no-watch', action='store_true',
                   help='no VirtualBox / bot / game status watching')
    s.add_argument('--no-game-status', action='store_true',
                   help="don't poll Jagex's game status page")
    s.add_argument('--no-setup', action='store_true',
                   help='no setup page (/setup) for the first farm')
    s.add_argument('--setup-roles', default='',
                   help='the setup page sets up only these roles '
                        '(comma separated)')
    s.add_argument('--no-ungrouped', action='store_true',
                   help='no "No group" for bots in no group yet (the '
                        "farm's own planner has it)")
    s.add_argument('--no-loop', action='store_true',
                   help='no group loop (it only watches until a farm is '
                        'switched to act on the page)')
    s.add_argument('--mirror', metavar='URL',
                   help="copy the bots' reports from another coordination "
                        'service every 10 s (a planner watching a farm whose '
                        'bots still report there, e.g. http://127.0.0.1:8765)')
    s.add_argument('--open', action='store_true',
                   help='open the setup page (Chrome) once the planner is up')
    o = sub.add_parser('open', help="open a running planner's setup page "
                       '(with its key) in Chrome')
    o.add_argument('--port', type=int, default=None)
    a = sub.add_parser('add-agent', help="a new token for a host's agent "
                       '(replaces its old one)')
    a.add_argument('host', help='the host name the agent runs as')
    a.add_argument('--db', default=default_db())
    a.add_argument('--store', action='store_true',
                   help="keep it in this PC's Credential Manager "
                        '(wizard-eyes/agent/<host>, where the agent looks) '
                        'instead of printing it')
    r = sub.add_parser('revoke-agent', help="remove a host agent's token")
    r.add_argument('host')
    r.add_argument('--db', default=default_db())
    args = p.parse_args(argv)
    from ..botfarm.farm import farm_config
    farm = farm_config()
    if getattr(args, 'port', 0) is None:
        args.port = farm['port'] or DEFAULT_PORT
    if args.cmd in ('add-agent', 'revoke-agent'):
        return agent_token(args)
    if args.cmd == 'open':
        from .setup import open_page, page_key
        open_page(setup_url(args.port, page_key()))
        print(f'Setup page opened: http://127.0.0.1:{args.port}/setup')
        return
    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s %(levelname)s %(name)s %(message)s')

    import uvicorn

    from .. import game_status
    from ..botfarm.farm import farm_folder
    from .app import create_app
    from .farms import import_farm
    from .store import PlannerStore
    from .watch import VirtualBox, Watcher

    from .claims import ClaimRefused, Claims, planner_id
    store = PlannerStore(args.db)
    folders = [farm_folder(f) for f in
               (args.farm or farm['groups'] or [None])]
    if not args.no_ungrouped and (not args.farm or
                                  args.port == farm['port']):
        # the farm's own planner: its bots in no group yet (.nogroup)
        from . import nogroup
        where = nogroup.ensure(args.port, folders, store)
        if where not in [Path(f).resolve() for f in folders]:
            folders.append(where)
    logger.info(f"Farm {farm['name']}: groups "
                f"{', '.join(f.name for f in folders)}")
    claims = Claims(planner_id(args.db), args.port)
    acts = []
    if args.import_coordination:
        if store.import_coordination(args.import_coordination):
            logger.info(f'Imported {args.import_coordination}')
        else:
            logger.info('Not importing the coordination state: the planner '
                        'already has bots / meetings / shared values')
    # groups versioned by tags (user, 2026-12-14): each moved to its newest
    # version (or the one the page locked it to) before it is read; the
    # engine's tags fetched too (the versions groups pin)
    from . import versions
    from .farms import _read as read_json
    err = versions.fetch(get_root())
    if err:
        logger.warning(f'engine: {err}')
    for f in folders:
        moved = versions.update(f, read_json(Path(f) / 'farm.local.json'))
        if moved:
            name = Path(f).name
            if moved['moved']:
                logger.info(f"{name}: version {moved['from']} -> {moved['to']}")
                store.event('farm', name, f"version {moved['from']} -> "
                            f"{moved['to']}")
            else:
                logger.info(f"{name}: version {moved['to'] or '?'}")
            if moved['error']:
                logger.warning(f"{name}: {moved['error']}")
    for f in folders:
        farm = import_farm(store, f)
        logger.info(f"Farm {farm['name']}: roles "
                    f"{', '.join(farm['roles']) or '-'}")
        claims.register(farm['name'], farm['definition'], list(farm['bots']))
        if farm['loop']['act']:
            acts.append(farm['name'])
    # one planner acts on a farm (see .claims); this one only watches a farm
    # another acts on
    claims.save()
    import atexit
    atexit.register(claims.release)
    for name in acts:
        try:
            claims.act(name)
            logger.info(f'Acting on {name}')
        except ClaimRefused as e:
            logger.error(f'Only watching {name}: {e}')
    watcher = None
    if not args.no_watch:
        watcher = Watcher(store, VirtualBox(), fetch_status=None
                          if args.no_game_status else game_status.fetch
                          ).start()
    stale = None
    if args.mirror:
        got = {'at': time.time()}
        threading.Thread(target=mirror, args=(store, args.mirror, got),
                         daemon=True, name='planner-mirror').start()
        logger.info(f"Bots' reports copied from {args.mirror}")

        def stale():
            # (old reports must never look like silent bots to restart)
            gap = time.time() - got['at']
            return (f"no bots' reports from {args.mirror} for "
                    f'{gap:.0f} s') if gap > MIRROR_STALE else None
    loop = None
    if not args.no_loop:
        from .loop import GroupLoop
        loop = GroupLoop(store, claims=claims, stale=stale).start()
    app = create_app(store, args.token, watcher, loop, claims)
    if not args.no_setup:
        from . import setup
        wizard = setup.Wizard(folders[0], [r for r in args.setup_roles.split(',') if r],
                              planner_port=args.port)
        key = setup.page_key()
        setup.add_setup_routes(app, wizard, key)

        def first_look():
            # once the planner answers (setup.ps1 -Look asks it whether it's up)
            if wait_for_port(args.port):
                if args.open:
                    setup.open_page(setup_url(args.port, key))
                    logger.info(f'Setup page opened in the browser: http://127.0.0.1:{args.port}/setup')
                wizard.refresh()
        threading.Thread(target=first_look, daemon=True).start()
        logger.info(f'Setup page: http://127.0.0.1:{args.port}/setup (key: '
                    f'python -m wizard_eyes.planner open --port {args.port})')
    logger.info(f'Planner on http://{args.host}:{args.port} (db {args.db})')
    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level='warning')
    except SystemExit:
        logger.error(f'Port {args.port} is in use (another planner?)')
        raise


MIRROR_STALE = 60.0


def mirror(store, url: str, got: dict, every: float = 10.0):
    import json
    import urllib.request
    failing = False
    while True:
        try:
            with urllib.request.urlopen(url.rstrip('/') + '/bots',
                                        timeout=10) as r:
                store.mirror_bots(json.load(r))
            got['at'] = time.time()
            failing = False
        except Exception as e:
            if not failing:
                logger.warning(f'mirror {url}: {e}')
            failing = True
        time.sleep(every)


def setup_url(port: int, key: str) -> str:
    return f'http://127.0.0.1:{port}/setup?k={key}'


def wait_for_port(port: int, timeout: float = 30) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        try:
            socket.create_connection(('127.0.0.1', port), 1).close()
            return True
        except OSError:
            time.sleep(0.5)
    return False


def agent_token(args):
    from .store import PlannerStore
    store = PlannerStore(args.db)
    try:
        if args.cmd == 'revoke-agent':
            print('revoked' if store.revoke_agent(args.host)
                  else f'no token for {args.host}')
            return
        token = store.new_agent_token(args.host)
        if args.store:
            from .. import wincred
            from ..agent import token_target
            from .claims import planner_id
            # (one per planner: a test planner's agent and the live one's
            # on the same PC don't overwrite each other's)
            target = token_target(args.host, planner_id(args.db))
            wincred.write(target, token, user=args.host)
            print(f'Token for {args.host} stored as {target} (not shown)')
        else:
            print(f'Agent token for {args.host} (shown once; give it to the '
                  f'agent as WIZARD_EYES_AGENT_TOKEN or store it):')
            print(token)
    finally:
        store.close()


if __name__ == '__main__':
    main()
