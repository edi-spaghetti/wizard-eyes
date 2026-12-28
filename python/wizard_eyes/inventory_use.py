"""Use every inventory item of a kind, one click each (e.g. "Open" on item
packs: one click on a pack opens them all, but slowly; a click on each opens
each at once, user 2026-12-21).

Slots are told apart by the mouse-over text alone, so no item templates are
needed: each filled slot is hovered and clicked only if the text is the
option on one of the names."""
import time
from typing import List, Optional

from .teleports import name_matches, squash

FILLED_STD = 12
"""A slot with an item in it: its picture varies more than this."""
TEXT_LAG = 0.25
"""The mouse-over text is read this long after the mouse got there."""
TEXT_SECONDS = 0.7
"""Not the option on the item this long after hovering: something else."""
EMPTY_SECONDS = 4.0
"""Every clicked slot is empty within this long of the last click."""


def option_on(text: str, option: str, names: List[str]) -> bool:
    """Whether mouse-over text is ``option`` on one of ``names``. The
    option's part (before the "|") often reads garbled after the option
    itself: 'Opentionseopl43mo' for "Open / 3 more options" (vm10
    2026-12-28), so only its start is compared."""
    parts = text.split('|')
    if not squash(parts[0]).startswith(squash(option)):
        return False
    # (the name can come back unread with some bots' colours: the option
    # alone then, as in :func:`wizard_eyes.shop.buy_text`)
    return name_matches(text, names) or not ''.join(parts[1:]).strip()


class UseEach:
    """Call :meth:`step` every frame with the inventory open and located:
    None while working, True when done, False on failure (``failed``).
    ``used`` counts the clicks.

    Expectation: every slot clicked is empty within :data:`EMPTY_SECONDS`
    of the last click, but ``keep`` of them (an opened pack's noted items
    stack in one slot: keep=1)."""

    def __init__(self, app, option: str, names: List[str],
                 slots: Optional[List[int]] = None, keep: int = 0):
        self.app = app
        self.client = app.client
        self.option, self.names = option, names
        self.keep = keep
        self.todo = list(slots if slots is not None else range(28))
        self.current: Optional[int] = None
        self.hovered_at = 0.0
        self.clicked: List[int] = []
        self.last_click = 0.0
        self.failed: Optional[str] = None
        self.started = False

    @property
    def used(self) -> int:
        return len(self.clicked)

    @property
    def log(self):
        return self.client.logger

    def _icon(self, i: int):
        return self.client.tabs.inventory.interface.icons.get(f'item{i}')

    def filled(self, i: int) -> bool:
        icon = self._icon(i)
        if icon is None:
            return False
        img = self.client.get_img_at(icon.get_bbox())
        return bool(img is not None and img.size and img.std() > FILLED_STD)

    def _matches(self) -> bool:
        return option_on(self.client.mouse_options.state or '', self.option,
                         self.names)

    def step(self) -> Optional[bool]:
        now = time.time()
        if not self.started:
            self.started = True
            icons = self.client.tabs.inventory.interface.icons
            if len(icons) < 28:
                self.failed = (f'{len(icons)} inventory slots located (set '
                               f'up its 28 with create_template_groups_from_'
                               f'alpha_mapping)')
                self.log.warning(f'Use each: {self.failed}')
                return False
        if self.current is not None:
            if now - self.hovered_at < TEXT_LAG:
                return None
            i = self.current
            if self._matches():
                x1, y1, x2, y2 = self._icon(i).get_bbox()
                self.client.screen.click_aoi(x1 + 6, y1 + 6, x2 - 6, y2 - 6)
                self.clicked.append(i)
                self.last_click = time.time()
                self.current = None
            elif now - self.hovered_at > TEXT_SECONDS:
                self.log.debug(f'Use each: slot {i} says '
                               f'{self.client.mouse_options.state!r}')
                self.current = None     # something else
            return None
        while self.todo:
            i = self.todo.pop(0)
            if not self.filled(i):
                continue
            x1, y1, x2, y2 = self._icon(i).get_bbox()
            self.client.screen.click_aoi(x1 + 6, y1 + 6, x2 - 6, y2 - 6,
                                         click=False)
            self.current, self.hovered_at = i, time.time()
            return None
        left = [i for i in self.clicked if self.filled(i)]
        if len(left) <= self.keep:
            self.log.info(f'Used {self.option!r} on {self.used} '
                          f'{self.names[0]!r}')
            return True
        if now - self.last_click < EMPTY_SECONDS:
            return None
        self.failed = (f'{len(left) - self.keep} of {self.used} '
                       f'{self.names[0]!r} still there {EMPTY_SECONDS} s '
                       f'after clicking')
        self.log.warning(f'Use each: {self.failed}')
        return False
