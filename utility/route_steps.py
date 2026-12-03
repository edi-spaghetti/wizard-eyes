"""How each route step went, from the route recordings: time walking,
stopped and unreadable, tiles walked against the shortest walks, detours.

Usage::

    venv/bin/python utility/route_steps.py steps.json [--routes data/routes]

``steps.json``: ``{"<step id>": [start, end], ...}`` (epoch seconds; ``end``
may be null for the step in progress: up to now). Prints
``{"<step id>": {...numbers..., "summary": "..."}}`` as JSON.
"""
import argparse
import glob
import json
import os
import sys
import time
from typing import Dict, List, Optional

from wizard_eyes.route_log import (
    TICK, Gap, Leg, Sample, Stop, Transport, add_shortest, load, split)


def load_all(folder: str):
    samples: List[Sample] = []
    gaps: List[Gap] = []
    for path in sorted(glob.glob(os.path.join(folder, '*.jsonl'))):
        with open(path, encoding='utf-8') as f:
            s, g, _ = load(f)
        samples += s
        gaps += g
        # time between two recordings is unrecorded too
        if s:
            gaps.append(Gap(s[-1].t, s[-1].t + 0.001, 'recorder stopped'))
    samples.sort(key=lambda s: s.t)
    return samples, gaps


def fmt(seconds: float) -> str:
    seconds = int(round(seconds))
    if seconds < 60:
        return f'{seconds}s'
    m, s = divmod(seconds, 60)
    return f'{m}m {s:02d}s' if m < 60 else f'{m // 60}h {m % 60:02d}m'


def analyse(samples: List[Sample], gaps: List[Gap], start: float,
            end: float, find_path=None) -> Dict:
    inside = [s for s in samples if start <= s.t <= end]
    gaps_in = [Gap(max(g.start, start), min(g.end, end), g.reason)
               for g in gaps if g.end > start and g.start < end]
    items = split(inside, gaps_in)
    if find_path is not None:
        add_shortest(items, find_path)
    legs = [i for i in items if isinstance(i, Leg)]
    stops = [i for i in items if isinstance(i, Stop)]
    jumps = [i for i in items if isinstance(i, Transport)]
    walked = sum(leg.walked for leg in legs)
    # (moving about in one place isn't measured against a shortest walk)
    shortest = sum(leg.shortest if leg.shortest is not None and leg.is_trip
                   else leg.walked for leg in legs)
    slack = sum(leg.slack_seconds for leg in legs)
    unreadable = sum(g.end - g.start for g in gaps_in)
    detours = sorted((leg for leg in legs if any(
        f.startswith('detour') for f in leg.flags())),
        key=lambda leg: -(leg.extra or 0))
    slow = [leg for leg in legs if any(
        f.startswith(('walking', 'slow')) for f in leg.flags())]
    out = {
        'seconds': round(end - start),
        'moving': round(sum(leg.seconds for leg in legs)),
        'stopped': round(sum(s.seconds for s in stops)),
        'unreadable': round(unreadable),
        'walked': walked, 'shortest': shortest,
        'extra_tiles': walked - shortest,
        'slack_seconds': round(slack),
        'slack_ticks': round(slack / TICK),
        'jumps': [j.kind for j in jumps],
        'detours': [{'from': d.start.tile, 'to': d.end.tile,
                     'extra': d.extra} for d in detours[:3]],
        'slow_legs': len(slow),
        'longest_stop': round(max((s.seconds for s in stops), default=0)),
    }
    out['summary'] = summary(out)
    return out


def summary(a: Dict) -> str:
    if not a['walked'] and not a['stopped']:
        return f'Took {fmt(a["seconds"])}; nothing recorded for it.'
    parts = [f'Took {fmt(a["seconds"])}: walking {fmt(a["moving"])} '
             f'({a["walked"]} tiles'
             + (f', {a["extra_tiles"]} more than the shortest ways'
                if a['extra_tiles'] > 0 else ', the shortest ways') + ')',
             f'stopped {fmt(a["stopped"])}']
    if a['unreadable'] >= 30:
        parts.append(f'unrecorded {fmt(a["unreadable"])}')
    text = ', '.join(parts) + '.'
    if a['slack_seconds'] >= 10:
        text += (f' About {fmt(a["slack_seconds"])} ({a["slack_ticks"]} '
                 f'ticks) lost against running the shortest way')
        if a['detours']:
            d = a['detours'][0]
            text += (f'; biggest detour +{d["extra"]} tiles '
                     f'({d["from"][0]},{d["from"][1]} -> '
                     f'{d["to"][0]},{d["to"][1]})')
        text += '.'
    if a['slow_legs']:
        text += (f' {a["slow_legs"]} walk{"s" if a["slow_legs"] > 1 else ""}'
                 f' at walking pace: was run on?')
    if a['longest_stop'] >= 300:
        text += f' Longest stop {fmt(a["longest_stop"])}.'
    if a['jumps']:
        counts: Dict[str, int] = {}
        for kind in a['jumps']:
            counts[kind] = counts.get(kind, 0) + 1
        text += ' Jumps: ' + ', '.join(
            f'{n} x {k}' if n > 1 else k for k, n in counts.items()) + '.'
    return text


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('steps')
    parser.add_argument('--routes', default=os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        'data', 'routes'))
    parser.add_argument('--no-paths', action='store_true')
    args = parser.parse_args(argv)
    with open(args.steps, encoding='utf-8') as f:
        steps = json.load(f)
    find_path = None
    if not args.no_paths:
        try:
            from wizard_eyes.navigation.collision_map import CollisionMap
            find_path = CollisionMap().find_path
        except Exception:
            pass
    samples, gaps = load_all(args.routes)
    now = time.time()
    result = {sid: analyse(samples, gaps, float(se[0]),
                           float(se[1] if se[1] else now), find_path)
              for sid, se in steps.items()}
    print(json.dumps(result))
    return 0


if __name__ == '__main__':
    sys.exit(main())
