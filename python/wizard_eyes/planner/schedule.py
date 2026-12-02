"""A bot's play hours (user, 2026-12-02): per bot, edited on the planner
page's schedule (a Gantt chart: drag to move, drag the ends to resize, drag
on an empty stretch to add). Between its blocks the bot rests (its breaks).

Kept in ``farm.local.json`` ``bots.<vm>.schedule``::

    [{"from": "07:00", "to": "12:30", "days": "daily", "jitter": 20},
     {"from": "13:15", "to": "23:00", "days": [5, 6]}]

``days``: ``"daily"`` or weekdays (0 = Monday); ``from`` / ``to``: the
planner PC's local time, within one day (``24:00`` = midnight at its end;
play across midnight is two blocks); ``jitter``: minutes either way, so a
bot doesn't log in at the same minute every day. The real times of a day
are picked from a seed of the bot, the date and the block, so they are the
same every time they are worked out (the page shows them, the group loop
keeps them).

A bot with no schedule but a role run with ``--sleep 23:00-07:00`` plays
the rest of the day: that is its first schedule (``from_rests``).
"""
import datetime as dt
import random
import re
from typing import Dict, List, Optional, Tuple

TIME = re.compile(r'^([01]\d|2[0-3]):([0-5]\d)$|^24:00$')
MAX_JITTER = 120
MAX_BLOCKS = 48
MIN_PLAY = 5 * 60
"""A block jitter would shrink below this keeps this much."""


class BadSchedule(ValueError):
    pass


def minutes(t: str) -> int:
    h, m = t.split(':')
    return int(h) * 60 + int(m)


def hhmm(n: int) -> str:
    return f'{n // 60:02d}:{n % 60:02d}'


def check(blocks) -> List[dict]:
    """``blocks`` tidied (sorted, defaults filled), or :class:`BadSchedule`."""
    if not isinstance(blocks, list):
        raise BadSchedule('a schedule is a list of blocks')
    if len(blocks) > MAX_BLOCKS:
        raise BadSchedule(f'{MAX_BLOCKS} blocks at most')
    out = []
    for b in blocks:
        if not isinstance(b, dict):
            raise BadSchedule('a block is {from, to, days, jitter}')
        unknown = set(b) - {'from', 'to', 'days', 'jitter'}
        if unknown:
            raise BadSchedule(f"a block has no {', '.join(sorted(unknown))}")
        f, t = str(b.get('from', '')), str(b.get('to', ''))
        if not TIME.match(f) or not TIME.match(t) or f == '24:00':
            raise BadSchedule(f'times are HH:MM (00:00-24:00): {f}-{t}')
        if minutes(t) <= minutes(f):
            raise BadSchedule(f'{f}-{t}: a block ends after it starts, the '
                              'same day (across midnight: two blocks)')
        days = b.get('days', 'daily')
        if days != 'daily':
            if not isinstance(days, list) or not days or any(
                    not isinstance(d, int) or isinstance(d, bool)
                    or not 0 <= d <= 6 for d in days):
                raise BadSchedule('days: "daily" or weekdays 0-6 (Monday 0)')
            days = sorted(set(days))
            if len(days) == 7:
                days = 'daily'
        jitter = b.get('jitter', 0) or 0
        if not isinstance(jitter, int) or isinstance(jitter, bool) or \
                not 0 <= jitter <= MAX_JITTER:
            raise BadSchedule(f'jitter: whole minutes, 0-{MAX_JITTER}')
        out.append({'from': f, 'to': t, 'days': days, 'jitter': jitter})
    for wd in range(7):
        on = sorted((minutes(b['from']), minutes(b['to'])) for b in out
                    if applies(b, wd))
        for (f1, t1), (f2, _) in zip(on, on[1:]):
            if f2 < t1:
                raise BadSchedule(f'blocks overlap on {DAY_NAMES[wd]} '
                                  f'({hhmm(f2)} is before {hhmm(t1)})')
    return sorted(out, key=lambda b: (minutes(b['from']), str(b['days'])))


DAY_NAMES = ('Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday',
             'Saturday', 'Sunday')


def applies(block: dict, weekday: int) -> bool:
    return block['days'] == 'daily' or weekday in block['days']


def from_rests(rests: List[dict]) -> List[dict]:
    """The play hours a role's daily ``--sleep`` windows leave."""
    asleep = []
    for r in rests or []:
        if r.get('kind') != 'sleep':
            continue
        f, t = minutes(r['from']), minutes(r['to'])
        asleep += [(f, t)] if f < t else [(f, 1440), (0, t)]
    if not asleep:
        return []
    asleep.sort()
    out, at = [], 0
    for f, t in asleep:
        if f > at:
            out.append({'from': hhmm(at), 'to': hhmm(f), 'days': 'daily',
                        'jitter': 0})
        at = max(at, t)
    if at < 1440:
        out.append({'from': hhmm(at), 'to': hhmm(1440), 'days': 'daily',
                    'jitter': 0})
    return out


def _shift(seed: str, jitter: int) -> int:
    """Seconds, -jitter..+jitter minutes, the same for the same seed."""
    if not jitter:
        return 0
    return random.Random(seed).randint(-jitter * 60, jitter * 60)


def windows(blocks: List[dict], bot: str, since: float,
            days: int = 7) -> List[Dict[str, float]]:
    """The bot's real play windows (epoch seconds, jitter applied, touching
    ones joined) on the ``days`` days from the one ``since`` is in (and the
    day before, whose last block may run late)."""
    first = dt.datetime.fromtimestamp(since).date() - dt.timedelta(days=1)
    spans: List[Tuple[float, float]] = []
    for n in range(days + 1):
        day = first + dt.timedelta(days=n)
        midnight = dt.datetime.combine(day, dt.time()).timestamp()
        for i, b in enumerate(blocks):
            if not applies(b, day.weekday()):
                continue
            seed = f'{bot}|{day.isoformat()}|{i}|{b["from"]}-{b["to"]}'
            start = midnight + minutes(b['from']) * 60 + \
                _shift(seed + '|start', b['jitter'])
            end = midnight + minutes(b['to']) * 60 + \
                _shift(seed + '|end', b['jitter'])
            spans.append((start, max(end, start + MIN_PLAY)))
    spans.sort()
    out: List[Dict[str, float]] = []
    for s, e in spans:
        if out and s <= out[-1]['end']:
            out[-1]['end'] = max(out[-1]['end'], e)
        else:
            out.append({'start': s, 'end': e})
    return out


def state_at(blocks: List[dict], bot: str, at: float) -> dict:
    """``{"playing": bool, "until": epoch or None}`` (None: no schedule
    changes within a week; no blocks: always playing)."""
    if not blocks:
        return {'playing': True, 'until': None}
    ws = windows(blocks, bot, at, days=8)
    for w in ws:
        if w['start'] <= at < w['end']:
            return {'playing': True, 'until': w['end']}
        if w['start'] > at:
            return {'playing': False, 'until': w['start']}
    return {'playing': False, 'until': None}


def describe(blocks: Optional[List[dict]]) -> str:
    if not blocks:
        return 'no schedule'
    parts = []
    for b in blocks:
        days = 'daily' if b['days'] == 'daily' else ','.join(
            DAY_NAMES[d][:3] for d in b['days'])
        parts.append(f"{b['from']}-{b['to']} {days}"
                     + (f" ±{b['jitter']}m" if b['jitter'] else ''))
    return '; '.join(parts)
