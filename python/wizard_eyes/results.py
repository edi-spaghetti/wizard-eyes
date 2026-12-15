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
  "total": 120}}``.
"""
from typing import Any, Dict, Optional

KINDS = ('money', 'skills', 'targets')
NAME_LENGTH = 60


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
            done = _number(v.get('done'), f'target {k} done')
            total = v.get('total')
            t[_name(k, 'targets')] = {
                'done': done,
                'total': None if total is None
                else _number(total, f'target {k} total')}
        out['targets'] = t
    return out
