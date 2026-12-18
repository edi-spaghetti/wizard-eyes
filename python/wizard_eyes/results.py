"""What a bot achieves, in the three kinds every bot's work comes down to
(user, 2026-12-15): **money** made, **skills** trained, and other
**targets** reached (e.g. a route's objectives). A bot reports what it has
with :meth:`wizard_eyes.application.Application.report_results`; the
heartbeat carries the latest to the farm's planner, which keeps their
history and sums each group's (its group summary page).

The shapes (any kind left out is kept as last reported):

- ``money``: gp, by where it is: ``{"coins": 73_000_000, "items":
  12_400_000, "offers": 40_000_000}`` (items at their market price, GE
  offers at their price; whatever the bot can tell). Its ``total`` is added.
- ``skills``: experience by skill: ``{"herblore": 13_034_431}``.
- ``targets``: by name, how far: ``{"route objectives": {"done": 37,
  "total": 120}}``. A target made of steps that don't all take the same
  time (user, 2026-12-18) may list them, in order, each with its
  estimated time in seconds and whether it's done: ``"steps": [{"name":
  "Cook's Assistant", "estimate": 900, "done": true}, ...]`` (``done`` and
  ``total`` are then counted from them). The planner times each step as
  it's done (the bot's working time since the step before) and says when
  the target should be reached and how each step went against its
  estimate. A step with no ``estimate`` counts as the others' average;
  names are how the planner knows a step again (none: by its place). A
  bot with its own record of a done step may add ``done_at`` (epoch s)
  and ``took`` (its working time, s): the planner keeps those over its
  own timing, so steps done before can be filled in. Steps done in one
  go: the same ``done_at`` on each and the stretch's ``took`` on the
  first only (kept together, not split). ``label``: a readable title to
  show (``name`` stays the key).
"""
from typing import Any, Dict, Optional

KINDS = ('money', 'skills', 'targets')
NAME_LENGTH = 60
MAX_STEPS = 2000


def _number(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{what}: expected a number, got {value!r}')
    return int(value) if float(value).is_integer() else float(value)


def _name(name: Any, what: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f'{what}: expected a name, got {name!r}')
    return name.strip()[:NAME_LENGTH]


def clean(money: Optional[Dict[str, Any]] = None,
          skills: Optional[Dict[str, Any]] = None,
          targets: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The kinds given, checked (``ValueError`` if not as above)."""
    out: Dict[str, Any] = {}
    if money is not None:
        m = {_name(k, 'money'): _number(v, f'money {k}')
             for k, v in money.items() if k != 'total'}
        m['total'] = sum(m.values())
        out['money'] = m
    if skills is not None:
        out['skills'] = {_name(k, 'skills').lower(): _number(v, f'skill {k}')
                         for k, v in skills.items()}
    if targets is not None:
        t = {}
        for k, v in targets.items():
            if not isinstance(v, dict):
                raise ValueError(f'target {k}: expected done and total')
            if v.get('steps') is not None:
                steps = _steps(v['steps'], k)
                t[_name(k, 'targets')] = {
                    'done': sum(1 for x in steps if x['done']),
                    'total': len(steps), 'steps': steps}
                continue
            done = _number(v.get('done'), f'target {k} done')
            total = v.get('total')
            t[_name(k, 'targets')] = {
                'done': done,
                'total': None if total is None
                else _number(total, f'target {k} total')}
        out['targets'] = t
    return out


def _steps(steps: Any, target: str) -> list:
    """A target's steps, checked: ``[{"name", "estimate", "done"}]``."""
    if not isinstance(steps, (list, tuple)):
        raise ValueError(f'target {target} steps: expected a list')
    if len(steps) > MAX_STEPS:
        raise ValueError(f'target {target}: over {MAX_STEPS} steps')
    out = []
    for i, x in enumerate(steps):
        if not isinstance(x, dict):
            raise ValueError(f'target {target} step {i + 1}: expected '
                             'name, estimate, done')
        step: Dict[str, Any] = {'done': bool(x.get('done'))}
        if x.get('name') is not None:
            step['name'] = _name(x['name'], f'target {target} step')
        if x.get('label') is not None:
            step['label'] = _name(x['label'], f'target {target} step label')
        if x.get('estimate') is not None:
            e = _number(x['estimate'], f'target {target} step {i + 1} '
                                       'estimate')
            if e < 0:
                raise ValueError(f'target {target} step {i + 1}: a '
                                 'negative estimate')
            step['estimate'] = e
        for k in ('done_at', 'took'):
            if x.get(k) is not None:
                v = _number(x[k], f'target {target} step {i + 1} {k}')
                if v < 0:
                    raise ValueError(f'target {target} step {i + 1}: a '
                                     f'negative {k}')
                step[k] = v
        out.append(step)
    return out
