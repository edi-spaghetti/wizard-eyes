"""Report on a route recording (experiments bots/route/route_recorder.py): where the time
went and which walks could have been shorter or faster.

Usage::

    venv\\Scripts\\python utility\\route_report.py data\\routes\\X.jsonl
    venv\\Scripts\\python utility\\route_report.py data\\routes\\*.jsonl --json out.json

Each leg (walking between two stops) is compared with the shortest walk
on the collision map (``--no-paths`` skips that). Flags:

- ``detour +N tiles``: walked at least 8 tiles and 20 % more than needed
- ``walking, not running`` / ``slow``: well below running speed
  (3.3 tiles a second)
"""
import argparse
import glob
import json
import sys
from typing import List

from wizard_eyes.route_log import (
    Gap, Leg, Stop, Transport, add_shortest, load, split)


def fmt_time(seconds: float) -> str:
    seconds = int(round(seconds))
    if seconds < 60:
        return f'{seconds}s'
    m, s = divmod(seconds, 60)
    if m < 60:
        return f'{m}m{s:02d}s'
    h, m = divmod(m, 60)
    return f'{h}h{m:02d}m'


def tile_str(tile) -> str:
    return f'{tile[0]},{tile[1]},{tile[2]}'


def report(path: str, find_path=None, dwell: float = 8.0) -> dict:
    with open(path, encoding='utf-8') as f:
        samples, gaps, header = load(f)
    items = split(samples, gaps, dwell=dwell)
    if find_path is not None:
        add_shortest(items, find_path)
    legs = [i for i in items if isinstance(i, Leg)]
    stops = [i for i in items if isinstance(i, Stop)]
    transports = [i for i in items if isinstance(i, Transport)]
    total = (samples[-1].t - samples[0].t) if len(samples) > 1 else 0.0
    return {
        'file': path,
        'label': header.get('label', ''),
        'total_seconds': total,
        'moving_seconds': sum(leg.seconds for leg in legs),
        'stopped_seconds': sum(s.seconds for s in stops),
        'unreadable_seconds': sum(g.end - g.start for g in gaps),
        'tiles_walked': sum(leg.walked for leg in legs),
        'extra_tiles': sum(leg.extra or 0 for leg in legs),
        'slack_seconds': sum(leg.slack_seconds for leg in legs),
        'timeline': [_item(i) for i in sorted(items + list(gaps),
                                              key=_when)],
    }


def _when(item) -> float:
    if isinstance(item, Leg):
        return item.start.t
    if isinstance(item, Transport):
        return item.t
    return item.start


def _item(item) -> dict:
    if isinstance(item, Leg):
        return {'type': 'leg', 't': item.start.t,
                'from': item.start.tile, 'to': item.end.tile,
                'seconds': round(item.seconds, 1), 'walked': item.walked,
                'shortest': item.shortest,
                'speed': round(item.speed, 2), 'flags': item.flags(),
                'path': [s.tile for s in item.samples]}
    if isinstance(item, Stop):
        return {'type': 'stop', 't': item.start, 'at': item.tile,
                'seconds': round(item.seconds, 1)}
    if isinstance(item, Transport):
        return {'type': 'transport', 't': item.t, 'from': item.origin,
                'to': item.dest, 'kind': item.kind}
    if isinstance(item, Gap):
        return {'type': 'unreadable', 't': item.start,
                'seconds': round(item.end - item.start, 1),
                'state': item.reason}
    return {}


def print_report(r: dict, out=sys.stdout):
    p = lambda *a: print(*a, file=out)  # noqa: E731
    p(f'== {r["file"]}' + (f'  ({r["label"]})' if r['label'] else ''))
    p(f'Total {fmt_time(r["total_seconds"])}: moving '
      f'{fmt_time(r["moving_seconds"])}, stopped '
      f'{fmt_time(r["stopped_seconds"])}, unreadable '
      f'{fmt_time(r["unreadable_seconds"])}.')
    p(f'Walked {r["tiles_walked"]} tiles, {r["extra_tiles"]} more than the '
      f'shortest walks; about {fmt_time(r["slack_seconds"])} lost against '
      f'running the shortest way.')
    p('')
    t0 = r['timeline'][0]['t'] if r['timeline'] else 0
    for i in r['timeline']:
        at = fmt_time(i['t'] - t0).rjust(7)
        if i['type'] == 'leg':
            best = '' if i['shortest'] is None else \
                f' (shortest {i["shortest"]})'
            flags = ('  <- ' + ', '.join(i['flags'])) if i['flags'] else ''
            p(f'{at}  walk  {tile_str(i["from"])} -> {tile_str(i["to"])}: '
              f'{i["walked"]} tiles{best} in {fmt_time(i["seconds"])}'
              f'{flags}')
        elif i['type'] == 'stop':
            p(f'{at}  stop  {fmt_time(i["seconds"])} at {tile_str(i["at"])}')
        elif i['type'] == 'transport':
            p(f'{at}  jump  {tile_str(i["from"])} -> {tile_str(i["to"])} '
              f'({i["kind"]})')
        else:
            state = f' ({i["state"]})' if i['state'] else ''
            p(f'{at}  ----  coordinates unreadable for '
              f'{fmt_time(i["seconds"])}{state}')
    flagged = sorted((i for i in r['timeline']
                      if i['type'] == 'leg' and i['flags']),
                     key=lambda i: -(i['walked'] - (i['shortest'] or
                                                    i['walked'])))
    if flagged:
        p('')
        p('Worth a look:')
        for i in flagged[:10]:
            p(f'  {tile_str(i["from"])} -> {tile_str(i["to"])}: '
              + ', '.join(i['flags']))
    p('')


def main(argv: List[str] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('files', nargs='+')
    parser.add_argument('--dwell', type=float, default=8.0,
                        help='Seconds standing still that count as a stop.')
    parser.add_argument('--no-paths', action='store_true',
                        help='Skip the shortest-walk comparison.')
    parser.add_argument('--json', help='Also write the reports here.')
    args = parser.parse_args(argv)

    find_path = None
    if not args.no_paths:
        try:
            from wizard_eyes.navigation.collision_map import CollisionMap
            find_path = CollisionMap().find_path
        except Exception as e:
            print(f'No collision map ({e!r}): shortest walks skipped.')

    paths = [p for pattern in args.files for p in sorted(glob.glob(pattern))]
    if not paths:
        print('No recordings found.')
        return 1
    reports = [report(p, find_path, args.dwell) for p in paths]
    for r in reports:
        print_report(r)
    if args.json:
        with open(args.json, 'w', encoding='utf-8') as f:
            json.dump(reports, f, indent=1)
        print(f'Wrote {args.json}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
