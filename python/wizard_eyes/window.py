"""Find and focus the game client window.

Windows are identified by the process that owns them (RuneLite.exe, or the
official client's osclient.exe; on Linux the Java process running RuneLite),
not just by title, so a browser tab or folder with "RuneLite" in its name
can't be mistaken for the client.
"""
import logging
from dataclasses import dataclass
from typing import List, Optional

from . import desktop
from .desktop import focus_window, maximise_window  # noqa: F401 (API)

logger = logging.getLogger('wizard_eyes.window')

CLIENT_EXECUTABLES = {'runelite.exe', 'osclient.exe'}
CLIENT_TITLES = ('RuneLite', 'Old School RuneScape')


@dataclass
class ClientWindow:
    handle: int
    title: str
    pid: int
    exe: str


def find_client_windows(title_contains: Optional[str] = None
                        ) -> List[ClientWindow]:
    """List visible top-level game client windows, ordered by process id.

    :param title_contains: Optionally only return windows whose title contains
        this text (case-insensitive), e.g. the account name RuneLite shows in
        its title, to pick between several clients.
    """
    found = []
    for handle in desktop.top_level_windows():
        try:
            title = desktop.window_title(handle)
            if not title.startswith(CLIENT_TITLES):
                continue
            pid = desktop.window_pid(handle)
        except desktop.WindowError:
            continue        # closed meanwhile
        exe = desktop.process_exe(pid)
        if exe not in CLIENT_EXECUTABLES:
            continue
        if title_contains and title_contains.lower() not in title.lower():
            continue
        found.append(ClientWindow(handle, title, pid, exe))
    found.sort(key=lambda w: (w.pid, w.handle))
    return found


def select_client_window(title_contains: Optional[str] = None,
                         index: int = 1) -> Optional[ClientWindow]:
    """Pick one client window.

    :param title_contains: see :func:`find_client_windows`.
    :param index: 1-based position among matching windows (ordered by process
        id, so roughly launch order) when there are several.
    """
    windows = find_client_windows(title_contains)
    if not windows:
        return None
    if len(windows) > 1 and not title_contains:
        logger.warning(
            f'{len(windows)} client windows found, using #{index}. '
            'Use --window-title to choose one by name: '
            + ', '.join(repr(w.title) for w in windows))
    if not 1 <= index <= len(windows):
        logger.warning(f'--window-index {index} out of range, using #1')
        index = 1
    return windows[index - 1]

