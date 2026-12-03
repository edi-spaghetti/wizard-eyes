"""Route recorder: logs where a hand-played account goes. Read only: it
never clicks, types, moves the camera, focuses the window or logs in.

It reads the player's tile from RuneLite's World Location plugin (Grid Info
on, Grid Info Type "Local Coordinates"; see config/runelite_required.json)
from screenshots of the client window, and writes every tile change to a
JSON-lines file (format: ``wizard_eyes/route_log.py``). Analyse a recording
with ``utility/route_report.py``.

Run beside the game while you play::

    venv\\Scripts\\python scripts\\route_recorder.py --label "phase 1"
    venv\\Scripts\\python scripts\\route_recorder.py --window-title MyName

Stop with Ctrl+C (or ``--run-time SECONDS``). Several RuneLite windows open:
pick one with ``--window-title`` (part of its title) or ``--window-index``.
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
from wizard_eyes.route_log import FORMAT_VERSION, Tile, TileFilter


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
    parser.add_argument('--window-title', help='Part of the RuneLite '
                        'window title to record (several clients open).')
    parser.add_argument('--window-index', type=int, default=1)
    args, _ = parser.parse_known_args()
    return args


class Recorder:

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.client = Client('RuneLite')
        self.client.post_init()
        self.grid_info = self.client.gauges.grid_info
        self.filter = TileFilter()
        self.path = args.out or os.path.join(
            get_root(), 'data', 'routes',
            datetime.now().strftime('%Y%m%d-%H%M%S') + '.jsonl')
        os.makedirs(os.path.dirname(os.path.abspath(self.path)),
                    exist_ok=True)
        self.file = open(self.path, 'a', encoding='utf-8')
        self.last_read = time.time()
        self.lost = False
        self.last_state_check = 0.0
        self.last_state = ''
        self.moves = 0
        self.error = ''
        self.running = True

    def write(self, **record):
        record = {'t': round(time.time(), 2), **record}
        self.file.write(json.dumps(record, separators=(',', ':')) + '\n')
        self.file.flush()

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
        self.grid_info.update()
        if not self.grid_info.located:
            return None
        x, y, z = self.grid_info.tile.coordinates()
        return None if x < 0 else (x, y, z)

    def relocate(self):
        """The overlay may have moved (or a menu covered it): find it
        again on the next reading."""
        self.grid_info.located = False
        self.grid_info.elements = []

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

    def step(self):
        now = time.time()
        raw = self.read_tile()
        if raw is not None:
            self.last_read = now
            if self.lost:
                self.lost = False
                self.last_state = ''
                self.write(event='found')
            tile = self.filter.feed(now, raw)
            if tile is not None:
                self.moves += 1
                self.write(tile=list(tile))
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

    def run(self):
        log = self.client.logger
        log.info(f'Route recorder: window "{self.client.title}", '
                 f'writing {self.path}')
        self.write(event='start', version=FORMAT_VERSION,
                   label=self.args.label, window=self.client.title or '')
        start = last_status = time.time()
        try:
            while self.running and \
                    time.time() - start < self.args.run_time:
                t = time.time()
                self.step()
                if t - last_status >= 30:
                    last_status = t
                    log.info(f'Route recorder: {self.moves} moves, at '
                             f'{self.filter.tile}'
                             + (' (coordinates unreadable)'
                                if self.lost else ''))
                time.sleep(max(0.0, self.args.interval - (time.time() - t)))
        except KeyboardInterrupt:
            pass
        finally:
            self.write(event='stop', moves=self.moves)
            self.file.close()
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
