"""Route recorder: logs where a hand-played account goes. Read only: it
never clicks, types, moves the camera, focuses the window or logs in.

It reads the player's tile from RuneLite's World Location plugin (Grid Info
on, Grid Info Type "Local Coordinates") from screenshots of the client
window, and writes every tile change to a JSON-lines file (format:
``wizard_eyes/route_log.py``). Analyse a recording with
``utility/route_report.py``.

Two readers (``--reader``): ``template`` (exact digit templates, needs the
overlay 1:1 in RuneLite's default font, as in the "naughty" profile) and
``ocr`` (``wizard_eyes/grid_text.py``: any size, e.g. Stretched Mode in the
"good" profile). ``auto`` (default) uses the template reader while it
works and OCR otherwise.

A small status strip shows over the client's title bar what is being
recorded (``--no-overlay`` to leave it out).

Run beside the game while you play::

    venv\\Scripts\\python scripts\\route_recorder.py --label "phase 1"
    venv\\Scripts\\python scripts\\route_recorder.py --window-title MyName

Stop with Ctrl+C (or ``--run-time SECONDS``, or SIGTERM). Several RuneLite
windows open: pick one with ``--window-title`` (part of its title) or
``--window-index``.
"""
import argparse
import json
import os
import signal
import sys
import time
from datetime import datetime
from typing import Optional

import cv2

from wizard_eyes import login
from wizard_eyes.client import Client
from wizard_eyes.file_path_utils import get_root
from wizard_eyes.grid_text import GridText
from wizard_eyes.route_log import (
    FORMAT_VERSION, Tile, TileFilter, Transport, cheb, plausible)


try:
    from wizard_eyes.side_panel import LAYOUT, PanelReader
except ImportError:     # (an engine without it: no skills reading)
    PanelReader, LAYOUT = None, 'good-1920x1200'

PANEL_EVERY = 3.0
"""Seconds between looks at which side-panel tab is open."""
LOST_RETRY = 2.0
"""Seconds between tries while the coordinates are unreadable (a bank or
other interface over them, logged out)."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Record the tiles a hand-played account walks.')
    parser.add_argument('--label', default='',
                        help='Free text kept in the file (e.g. the route '
                             'step being played).')
    parser.add_argument('--out', help='File to write. Default: '
                        'data/routes/<date>-<time>.jsonl in the engine.')
    parser.add_argument('--interval', type=float, default=0.3,
                        help='Seconds between readings (a game tick is '
                             '0.6; running covers 2 tiles a tick).')
    parser.add_argument('--run-time', type=float, default=float('inf'),
                        help='Stop after this many seconds.')
    parser.add_argument('--lost-after', type=float, default=5.0,
                        help='Seconds without a reading before the file '
                             'notes the coordinates as unreadable.')
    parser.add_argument('--reader', choices=('auto', 'template', 'ocr'),
                        default='auto')
    parser.add_argument('--notify', help='URL to POST to when the route '
                        'page should be updated (new levels, the Sync '
                        'button), e.g. http://10.0.2.2:18799/route-sync '
                        'from a VirtualBox guest to its host.')
    parser.add_argument('--no-overlay', action='store_true',
                        help='No status strip over the client.')
    parser.add_argument('--window-title', help='Part of the RuneLite '
                        'window title to record (several clients open).')
    parser.add_argument('--window-index', type=int, default=1)
    args, _ = parser.parse_known_args()
    return args


class StatusStrip:
    """A one-line strip over the client's title bar: what is recorded.

    An undecorated always-on-top window that never asks for the focus; it
    sits over RuneLite's title bar, clear of the game. Nothing here may
    stop the recording: any failure just turns the strip off."""

    HEIGHT = 18
    LEFT = 330
    """From the window's left edge: clear of the window title."""
    WIDTH = 720

    def __init__(self, client: Client, on_pause=None, on_sync=None):
        self.client = client
        self.window = None
        self.label = None
        self.button = None
        self.sync_button = None
        try:
            import tkinter as tk
            self.window = tk.Tk()
            self.window.withdraw()
            self.window.title('route recorder')
            self.window.overrideredirect(True)
            self.window.attributes('-topmost', True)
            try:
                self.window.attributes('-alpha', 0.85)
            except tk.TclError:
                pass
            font = ('DejaVu Sans Mono', 9)
            if on_pause is not None:
                # the strip's only control: pause / resume the recording
                self.button = tk.Label(self.window, text='Pause', bg='#333',
                                       fg='white', padx=8, font=font,
                                       cursor='hand2')
                self.button.bind('<Button-1>', lambda _e: on_pause())
                self.button.pack(side='right', fill='y')
            if on_sync is not None:
                # re-read the Skills tab (if open) and ask for a page update
                self.sync_button = tk.Label(
                    self.window, text='Sync levels', bg='#2f5d3a', fg='white',
                    padx=8, font=font, cursor='hand2')
                self.sync_button.bind('<Button-1>', lambda _e: on_sync())
                self.sync_button.pack(side='right', fill='y', padx=(0, 2))
            self.label = tk.Label(self.window, bg='black', fg='#9fe89f',
                                  anchor='w', padx=6, font=font)
            self.label.pack(side='left', fill='both', expand=True)
            self.place()
            self.window.deiconify()
            self.window.update()
        except Exception as e:
            client.logger.warning(f'Route recorder: no status strip ({e!r})')
            self.window = None

    def place(self):
        x1, y1, x2, _ = self.client.get_bbox()
        width = max(200, min(self.WIDTH, x2 - x1 - self.LEFT - 260))
        self.window.geometry(f'{width}x{self.HEIGHT}'
                             f'+{x1 + self.LEFT}+{y1 + 1}')

    def sync_state(self, text: str, colour: str):
        """The Sync button's own label (Syncing... / Synced / Not synced)."""
        if self.sync_button is None:
            return
        try:
            self.sync_button.config(text=text, bg=colour)
        except Exception:
            pass

    def show(self, text: str, ok: bool = True, paused: bool = False):
        if self.window is None:
            return
        try:
            colour = '#f0c850' if paused else '#9fe89f' if ok else '#ff8a7a'
            self.label.config(text=text, fg=colour)
            if self.button is not None:
                self.button.config(text='Resume' if paused else 'Pause')
            self.place()
            self.window.update()
        except Exception:
            self.close()

    def close(self):
        if self.window is not None:
            try:
                self.window.destroy()
            except Exception:
                pass
            self.window = None


class Recorder:

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.client = Client('RuneLite')
        self.client.post_init()
        self.grid_info = self.client.gauges.grid_info
        glyphs = os.path.join(get_root(), 'data', 'side_panel', LAYOUT,
                              'glyphs.npz')
        self.grid_text = GridText(
            self.client.ocr, glyphs=glyphs if os.path.exists(glyphs) else None,
        ) if self.client.ocr else None
        if args.reader == 'ocr' and self.grid_text is None:
            sys.exit('No tesseract data (tessdata beside the engine): '
                     'the OCR reader cannot run.')
        self.reader_used = ''
        self.template_reads = 0
        self.ocr_reads = 0
        self.last_attempt = 0.0
        self.filter = TileFilter()
        self.path = args.out or os.path.join(
            get_root(), 'data', 'routes',
            datetime.now().strftime('%Y%m%d-%H%M%S') + '.jsonl')
        os.makedirs(os.path.dirname(os.path.abspath(self.path)),
                    exist_ok=True)
        self.file = open(self.path, 'a', encoding='utf-8')
        self.started = time.time()
        self.last_read = time.time()
        self.lost = False
        self.last_state_check = 0.0
        self.last_state = ''
        self.moves = 0
        self.tiles_walked = 0
        self.last_jump = ''
        self.error = ''
        self.running = True
        self.paused = False
        self.panel = PanelReader(self.client) if PanelReader else None
        self.last_panel_check = 0.0
        self.skills_seen = ''
        self.last_capture = 0.0
        self.sync_requested = False
        self.sync_note = None
        """(text, ok, until): the last Sync's outcome, shown on the strip."""
        self.panel_result = ''
        self.last_signal = ''
        self.strip = None if args.no_overlay else StatusStrip(
            self.client, on_pause=self.toggle_pause, on_sync=self.request_sync)

    def request_sync(self):
        """The strip's Sync button: look at the side panel now (new levels
        if the Skills tab is open) and ask for the route page update."""
        self.sync_requested = True
        self.last_panel_check = 0.0
        self.sync_note = ('Syncing levels: reading the Skills tab...', True,
                          time.time() + 30)
        if self.strip:
            self.strip.sync_state('Syncing...', '#7a6a20')
            self.strip.show(self.status(), ok=True, paused=self.paused)

    def signal(self, event: str):
        """Tell the listener on the host (``--notify``) that the route page
        should be updated. Never waits for it, never fails the recording."""
        if not self.args.notify:
            return
        import threading
        import urllib.request

        def send():
            try:
                req = urllib.request.Request(
                    self.args.notify, method='POST',
                    data=json.dumps({'event': event}).encode(),
                    headers={'Content-Type': 'application/json'})
                urllib.request.urlopen(req, timeout=2).close()
                self.last_signal = f'{event} sent {time.strftime("%H:%M")}'
            except Exception:
                self.last_signal = f'{event}: listener not reachable'

        threading.Thread(target=send, daemon=True).start()

    def toggle_pause(self):
        """The strip's button: nothing is read or written while paused (the
        report shows the time as a gap)."""
        self.paused = not self.paused
        self.write(event='pause' if self.paused else 'resume')
        if not self.paused:
            # don't join up the walk before and after the pause
            self.filter = TileFilter()
            self.last_read = time.time()
        self.client.logger.info(
            'Route recorder: ' + ('paused' if self.paused else 'resumed'))

    def write(self, **record):
        record = {'t': round(time.time(), 2), **record}
        self.file.write(json.dumps(record, separators=(',', ':')) + '\n')
        self.file.flush()

    # ---------------------------------------------------------- reading

    def read_tile(self) -> Optional[Tile]:
        try:
            return self._read_tile()
        except Exception as e:
            # e.g. the window is minimised: the grab is a few pixels wide
            self.error = repr(e)
            return None

    def _read_tile(self) -> Optional[Tile]:
        self.error = ''
        self.client.update()
        if self.client.skip_frame:
            self.client.skip_frame = False
            return None
        img = self.client.img
        if img is None or img.shape[0] < 200 or img.shape[1] < 200:
            self.error = 'window minimised or too small'
            return None
        # auto: once OCR has read the tile and the templates never have,
        # stop trying templates (in Stretched Mode they "find" the overlay
        # all over the screen, slowly)
        templates = self.args.reader == 'template' or (
            self.args.reader == 'auto'
            and not (self.ocr_reads and not self.template_reads))
        if templates:
            tile = self._template_tile()
            if tile is not None:
                self.reader_used = 'template'
                self.template_reads += 1
                return tile
        if self.args.reader in ('auto', 'ocr') and self.grid_text:
            # (colour: the reader looks for white writing)
            tile = self.grid_text.read(self.client.original_img)
            if tile is not None:
                self.reader_used = 'ocr'
                self.ocr_reads += 1
                return tile
        return None

    def _template_tile(self) -> Optional[Tile]:
        self.grid_info.update()
        if not self.grid_info.located:
            return None
        tile = self.grid_info.tile.coordinates()
        return tile if plausible(tile) else None

    def relocate(self):
        """The overlay may have moved (or a menu covered it): find it
        again on the next reading."""
        self.grid_info.located = False
        self.grid_info.elements = []
        if self.grid_text:
            self.grid_text.line = None

    def login_state(self) -> str:
        if self.error:
            return self.error
        img = self.client.img
        gray = img if img.ndim == 2 else cv2.cvtColor(
            img, cv2.COLOR_BGRA2GRAY)
        try:
            return login.classify(gray)[0]
        except Exception as e:
            return f'unknown ({e!r})'

    # ---------------------------------------------------------- loop

    def step(self):
        now = time.time()
        if self.paused:
            if self.sync_requested:
                self.panel_result = 'paused'
                self.sync_done()
                self.sync_requested = False
            return
        if self.lost and now - self.last_attempt < LOST_RETRY:
            return      # (looking for the overlay again is slow)
        self.last_attempt = now
        raw = self.read_tile()
        if self.panel and not self.error and \
                now - self.last_panel_check >= PANEL_EVERY:
            self.last_panel_check = now
            new_levels = self.check_panel()
            if new_levels or self.sync_requested:
                self.signal('skills' if new_levels else 'sync')
            if self.sync_requested:
                self.sync_done()
            self.sync_requested = False
        if raw is not None:
            self.last_read = now
            if self.lost:
                self.lost = False
                self.last_state = ''
                self.write(event='found')
            before = self.filter.tile
            tile = self.filter.feed(now, raw)
            if tile is not None:
                self.moves += 1
                self.write(tile=list(tile))
                if before is not None:
                    if tile[2] == before[2] and cheb(tile, before) <= 12:
                        self.tiles_walked += cheb(tile, before)
                    else:
                        self.last_jump = Transport(now, before, tile).kind
            return
        if now - self.last_read >= self.args.lost_after:
            if not self.lost:
                self.lost = True
                self.write(event='lost')
            self.relocate()
            if now - self.last_state_check >= 5:
                self.last_state_check = now
                state = self.login_state()
                if state != self.last_state:
                    self.last_state = state
                    self.write(event='state', state=state)

    def sync_done(self):
        """Say on the strip (and on the button) how the Sync went."""
        res, now = self.panel_result, time.time()
        if res in ('new', 'same'):
            lv = json.loads(self.skills_seen) if self.skills_seen else {}
            text = (f'Levels synced: total {lv.get("total", "?")}, Attack '
                    f'{lv.get("attack", "?")}, Strength {lv.get("strength", "?")}, '
                    f'Defence {lv.get("defence", "?")}. The route page picks them '
                    f'up within a minute.')
            if res == 'same':
                text = 'No change since the last sync: ' + text[len('Levels synced: '):]
            self.sync_note = (text, True, now + 20)
            if self.strip:
                self.strip.sync_state('Synced \u2713', '#2f7d3e')
        else:
            why = {'not-skills': 'open the Skills tab, then press Sync levels',
                   'paused': 'the recorder is paused (press Resume first)',
                   'no-panel': "couldn't find the tab buttons (is the game "
                               'window showing?)',
                   'unreadable': "couldn't read every level (a picture was "
                                 'saved to learn from)'}.get(res, res or 'unknown')
            self.sync_note = (f'Not synced: {why}.', False, now + 20)
            if self.strip:
                self.strip.sync_state('Not synced', '#8a2f25')
        self.client.logger.info('Route recorder: ' + self.sync_note[0])

    def check_panel(self) -> bool:
        """Skills tab open: read the levels; new levels go into the
        recording and ``data/routes/skills.json`` (for the route page)."""
        try:
            tab = self.panel.open_tab(self.client.original_img)
            if tab != 'skills':
                self.panel_result = 'no-panel' if tab is None and \
                    self.panel.origin is None else 'not-skills'
                return False
            img = self.client.original_img
            # keep a picture of the tab for new digit templates: on the
            # Sync button, or (at most once a minute) when a number has a
            # digit with no template yet (e.g. a drained Hitpoints 4)
            now = time.time()
            if self.sync_requested or (
                    now - self.last_capture >= 60
                    and self.panel.unknown_digits(img)):
                self.last_capture = now
                saved = self.panel.save_capture(
                    img, 'sync' if self.sync_requested else 'unknown-digit')
                self.client.logger.info(f'Route recorder: saved {saved}')
            levels = self.panel.read_skills(img)
        except Exception as e:
            self.client.logger.debug(f'Route recorder: panel: {e!r}')
            self.panel_result = repr(e)
            return False
        if not levels:
            self.panel_result = 'unreadable'
            return False
        key = json.dumps(levels, sort_keys=True)
        if key == self.skills_seen:
            self.panel_result = 'same'
            return False
        self.panel_result = 'new'
        self.skills_seen = key
        self.write(event='skills', levels=levels)
        path = os.path.join(os.path.dirname(os.path.abspath(self.path)),
                            'skills.json')
        tmp = path + '.tmp'
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump({'t': round(time.time()), 'window':
                       self.client.title or '', 'levels': levels}, f)
        os.replace(tmp, path)
        self.client.logger.info(f'Route recorder: skills read, total '
                                f'{levels.get("total", "?")}')
        return True

    def status(self) -> str:
        if self.sync_note and time.time() < self.sync_note[2]:
            return self.sync_note[0]
        if self.sync_note:
            self.sync_note = None
            if self.strip:
                self.strip.sync_state('Sync levels', '#2f5d3a')
        mins = int((time.time() - self.started) // 60)
        if self.paused:
            return f'PAUSED {mins}m  (nothing is recorded)'
        if self.lost:
            why = self.last_state or 'no coordinates'
            return f'REC {mins}m  coordinates unreadable ({why})'
        tile = self.filter.tile
        where = ','.join(map(str, tile)) if tile else 'finding the tile...'
        jump = f'  last jump: {self.last_jump}' if self.last_jump else ''
        sig = f'  ({self.last_signal})' if self.last_signal else ''
        return (f'REC {mins}m  {where}  {self.tiles_walked} tiles walked, '
                f'{self.moves} moves  [{self.reader_used or "-"}]{jump}{sig}')

    def run(self):
        log = self.client.logger
        log.info(f'Route recorder: window "{self.client.title}", '
                 f'reader {self.args.reader}, writing {self.path}')
        self.write(event='start', version=FORMAT_VERSION,
                   label=self.args.label, window=self.client.title or '',
                   reader=self.args.reader)
        last_status = time.time()
        try:
            while self.running and \
                    time.time() - self.started < self.args.run_time:
                t = time.time()
                self.step()
                if self.strip:
                    note = self.sync_note
                    self.strip.show(self.status(),
                                    ok=note[1] if note else not self.lost,
                                    paused=self.paused and not note)
                if t - last_status >= 30:
                    last_status = t
                    log.info('Route recorder: ' + self.status())
                time.sleep(max(0.0, self.args.interval - (time.time() - t)))
        except KeyboardInterrupt:
            pass
        finally:
            self.write(event='stop', moves=self.moves)
            self.file.close()
            if self.strip:
                self.strip.close()
            # (the GPS's map-loading thread runs until the client stops and
            # would keep the process alive)
            self.client.continue_ = False
            self.client.gauges.minimap.gps.stop()
            log.info(f'Route recorder: stopped, {self.moves} moves in '
                     f'{self.path}')


def main():
    if any(a == '--username' or a.startswith('--username=')
           for a in sys.argv[1:]):
        sys.exit('The route recorder never logs in or starts a client: '
                 'leave out --username and log in by hand.')
    recorder = Recorder(parse_args())
    signal.signal(signal.SIGTERM, lambda *_: setattr(
        recorder, 'running', False))
    recorder.run()


if __name__ == '__main__':
    main()
