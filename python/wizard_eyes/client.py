import atexit
import json
from . import desktop
import argparse
import time
from os.path import join, exists
from typing import Callable, Optional, Union, Tuple

import cv2
import numpy
import tesserocr

from .game_objects.game_objects import GameObject
from .game_objects.right_click_menu import RightClickMenu
from .game_objects.tabs.container import Tabs
from .game_objects.chat.container import Chat
from .game_objects.bank.container import Bank
from .game_objects.collection_box import CollectionBox
from .game_objects.counters.container import Counters
from .game_objects.banner import Banner
from .game_objects.gauges.widget import GaugesWidget
from .screen_tools import Screen
from .game_entities.screen import GameScreen
from .mouse_options import MouseOptions
from .file_path_utils import get_root, ensure_local
from .constants import DEFAULT_ZOOM
from .window import focus_window, select_client_window


class Client(GameObject):
    """The client object is the main interface to the game screen."""

    TICK = 0.6
    STATIC_IMG_PATH_TEMPLATE = '{root}/data/client/{name}.png'
    INVENTORY_SIZE = 28
    ATTACK = 'attack'
    STRENGTH = 'strength'
    DEFENCE = 'defence'
    RANGED = 'ranged'
    PRAYER = 'prayer'
    MAGIC = 'magic'
    RUNECRAFTING = 'runecrafting'
    CONSTRUCTION = 'construction'
    HITPOINTS = 'hitpoints'
    AGILITY = 'agility'
    HERBLORE = 'herblore'
    THIEVING = 'thieving'
    CRAFTING = 'crafting'
    FLETCHING = 'fletching'
    SLAYER = 'slayer'
    HUNTER = 'hunter'
    MINING = 'mining'
    SMITHING = 'smithing'
    FISHING = 'fishing'
    COOKING = 'cooking'
    FIREMAKING = 'firemaking'
    WOODCUTTING = 'woodcutting'
    FARMING = 'farming'
    SKILLS = (
        ATTACK, STRENGTH, DEFENCE, RANGED, PRAYER, MAGIC, RUNECRAFTING,
        CONSTRUCTION, HITPOINTS, AGILITY, HERBLORE, THIEVING, CRAFTING,
        FLETCHING, SLAYER, HUNTER, MINING, SMITHING, FISHING, COOKING,
        FIREMAKING, WOODCUTTING, FARMING
    )

    HSV = 0
    BGRA = 1
    GRAY = 2

    def __init__(self, name, zoom=DEFAULT_ZOOM):
        self.args = self.parse_args()
        self.title = None
        self._rect = None
        self.continue_ = True
        self.skip_frame = False  # sometimes img fails
        self._original_img = None
        self._draw_img = None
        self._img = None
        self._hsv_img = None
        self._img_colour = None
        self._draw_calls = None
        self.last_time: float = -float('inf')
        self.time: float = time.time()
        self._start_time: float = self.time
        self.name: str = name
        self._win_handle: int = 0
        self._get_win_handle()
        self.containers = None
        self.screen: Screen = Screen(self)

        super().__init__(self, self)
        self.profile: Optional[str] = None
        """The RuneLite profile the client plays with (--profile, else the
        one RuneLite has active)."""
        self.stretched: bool = False
        """That profile scales the interface (Stretched Mode): objects are
        found by the stretched-mode ways (e.g. the grid info panel by its
        edge), not the 1:1 templates. Known at start, never guessed."""
        self.ui_scale: float = 1.0
        """How many times its size that profile draws the interface (2.0 for
        "good"): stretched-mode finders shrink the picture by it to use the
        1:1 templates."""
        self.load_profile()
        self.ocr: Union[tesserocr.PyTessBaseAPI, None] = self.init_ocr()
        self.config = get_config('clients')[name]

        self.bank: Bank = Bank(self)
        self.collection_box: CollectionBox = CollectionBox(self)
        self.tabs: Tabs = Tabs(self)
        self.chat: Chat = Chat(self)
        self.gauges: GaugesWidget = GaugesWidget(self)
        self.banner: Banner = Banner(self)
        self.game_screen: GameScreen = GameScreen(self, zoom=zoom)
        self.mouse_options: MouseOptions = MouseOptions(self)
        self.counters: Counters = Counters(self)
        self.right_click_menu: RightClickMenu = RightClickMenu(
            self, self, -1, -1)

    @property
    def minimap(self):
        self.client.logger.warning(
            'Client.minimap is deprecated, use Client.guages instead'
        )
        return self.gauges

    def load_profile(self):
        """Read which RuneLite profile is in use (again when a new client
        window opens: the profile is switched only while RuneLite is
        closed). Changing it doesn't change objects made already."""
        from .runelite_profile import active_profile, is_stretched, stretch_scale
        name = getattr(self.args, 'profile', None)
        try:
            prof = None if name else active_profile()
            self.profile = name or (prof.name if prof else None)
            self.stretched = is_stretched(prof, name) if (prof or name) else False
            self.ui_scale = stretch_scale(prof, name) if self.stretched else 1.0
        except Exception as e:      # (unreadable profile files: 1:1, as before)
            self.logger.warning(f'RuneLite profile not known ({e!r}): taken as not stretched')
            self.profile, self.stretched, self.ui_scale = None, False, 1.0
        self.logger.info(f'RuneLite profile {self.profile or "?"}'
                         f'{" (stretched)" if self.stretched else ""}')

    def init_ocr(self) -> Union[tesserocr.PyTessBaseAPI, None]:
        # Assume tessdata is cloned relative to this repo
        # download from https://github.com/tesseract-ocr/tessdata.git
        path = join(get_root(), '..', 'tessdata')
        if not exists(path):
            self.logger.warning(f'No OCR tessdata found at: {path}')
            return

        ocr = tesserocr.PyTessBaseAPI(path=path)
        atexit.register(ocr.End)
        return ocr

    def post_init(self):
        """Run some post init functions that require instantiated attributes"""

        self.setup_client_containers()

    def parse_args(self):
        """
        Create an arg parser namespace object to control behaviour of
        various features of the client and its child components.
        """

        parser = argparse.ArgumentParser()
        parser.add_argument(
            '--show', nargs='*', default=[],
            help='debug mode: the sections to draw (e.g. "*bbox" "*state" '
                 'mouse, or one object\'s "<name>_bbox"): what the bot sees '
                 'and thinks, drawn over the game client in a transparent, '
                 'click-through overlay the bot itself never sees.')

        parser.add_argument(
            '--username',
            help='Character to play as. If no RuneLite client for it is open, '
                 'the Jagex Launcher is opened and the character launched; '
                 'then the client is logged in if it is at the login screen.'
        )

        parser.add_argument(
            '--login-timeout', type=float, default=300,
            help='Seconds to wait for the client to load and log in.'
        )

        parser.add_argument(
            '--skip-checks', action='store_true', default=False,
            help='Skip start-up checks (RuneLite profile, game layout).'
        )

        parser.add_argument(
            '--skip-camera', action='store_true', default=False,
            help='Skip the start-up camera check (north, top-down, zoom).'
        )

        parser.add_argument(
            '--skip-maximise', action='store_true', default=False,
            help="Leave the client window's size alone at start-up."
        )

        parser.add_argument(
            '--recheck', action='store_true', default=False,
            help='Ignore cached start-up check results and check again.'
        )

        parser.add_argument(
            '--window-title',
            help='Pick the client window whose title contains this text '
                 '(e.g. the account name RuneLite shows in its title). Only '
                 'needed when several clients are open.'
        )

        parser.add_argument(
            '--window-index', type=int, default=1,
            help='When several client windows match, use the Nth one '
                 '(ordered by launch). Defaults to 1.'
        )

        parser.add_argument(
            '--show-gps', action='store_true', default=False,
            help='Show the feature matching used to run gps calculation.'
        )

        parser.add_argument(
            '--show-map', action='store_true', default=False,
            help='Show the local zone (if available) with player marked.'
        )

        parser.add_argument(
            '--save', action='store_true', default=False,
            help='With this enabled the application will be able to save '
                 'client images to a buffer, which can be optionally saved to '
                 'disk.'
        )

        parser.add_argument(
            '--log-overlay', action='store_true', default=False,
            help='Show the latest log lines in a strip over the client '
                 '(clicks go through it).'
        )
        parser.add_argument(
            '--message-buffer', action='store_true', default=False,
            help='Optionally display application logs to separate window.'
        )
        parser.add_argument(
            '--buffer-wh', type=int, nargs=2,
            default=(300, 700),
            help='Specify message buffer width and height (in that order)'
        )

        parser.add_argument(
            '--tracker', nargs='+', default=[],
            help='Use CSRT object tracker to track entity screen positions.'
        )

        parser.add_argument(
            '--profile',
            help="The RuneLite profile the client plays with (e.g. naughty, "
                 "good); default: the one RuneLite has active. Decides how "
                 "objects are found (Stretched Mode or not).")

        parser.add_argument(
            '--static-img',
            help='Optionally specific a static image for the client to read '
                 'on update. This allows you to test without being logged in.'
        )

        args, _ = parser.parse_known_args()
        args.show = set(args.show)
        return args

    def process_img(self, img):
        """
        Process raw image from screen grab into a format ready for template
        matching.
        TODO: refactor client class so we don't have to copy this in from
              game objects.
        :param img: BGRA image section for current slot
        :return: GRAY scaled image
        """
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)

        return img_gray

    def save_img(self, name=None, original=False):

        if self.args.static_img:
            print(f'Already loaded from static image')
            return

        path = self.static_img_path(name=name)
        img = self.img
        if original:
            img = self.original_img

        cv2.imwrite(path, img)
        print(f'Client image saved to: {path}')

    @property
    def img(self):
        """
        Collects and caches a processed, working image of the current
        client screen. If already cached, that image will be used. If the
        image needs to be refreshed, ensure :meth:`Client.update` is called
        before any methods access the client image.
        The original image is also cached under _original_image.
        """
        if self._img is not None:
            return self._img

        if self.args.static_img:
            path = self.static_img_path(name=self.args.static_img)
            ensure_local(path)
            try:
                img = cv2.imread(path)
                # static image gets saved as BGR, but the screen grab is
                # always BGRA - which causes things to break later in some
                # cases - so make sure we have a consistent format.
                img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
            except cv2.error:
                img = numpy.array(
                    (self.height, self.width, 3), dtype=numpy.uint8)
        else:
            try:
                img = self.screen.grab_client(
                    self._win_handle, *self.get_bbox())
            except Exception as e:
                if e is KeyboardInterrupt:
                    raise
                else:
                    self.skip_frame = True
                    return

        img_processed = self.process_img(img)
        self._hsv_img = self.convert_to_hsv(img)
        self._original_img = img
        self._img = img_processed
        return img_processed

    @property
    def original_img(self):
        return self._original_img

    @property
    def draw_img(self):
        """What draw calls draw on (client image coordinates), made on first
        use each frame: a transparent canvas the size of the client image,
        shown by the debug overlay (:mod:`wizard_eyes.debug_overlay`).
        Never the client image itself: what the bot reads stays as
        grabbed."""
        if self._draw_img is None and self._original_img is not None:
            self._draw_img = numpy.zeros_like(self._original_img)
        return self._draw_img

    @property
    def hsv_img(self):
        return self._hsv_img

    def convert_to_hsv(self, img):
        bgr = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        return hsv

    def get_img_at(self, bbox, mode=None):
        """Pass in a bounding box, get a subsection of client image at that
        location."""

        x1, y1, x2, y2 = self.localise(*bbox)
        if mode == self.BGRA:
            return self.original_img[y1:y2, x1:x2]
        elif mode == self.HSV:
            return self.hsv_img[y1:y2, x1:x2]
        else:
            return self.img[y1:y2, x1:x2]

    @property
    def draw_calls(self):
        return self._draw_calls

    def static_img_path(self, name=None):
        name = name or self.args.static_img

        return self.STATIC_IMG_PATH_TEMPLATE.format(
            root=get_root(), name=name
        )

    def add_draw_call(self, func: Callable):
        self._draw_calls.append(func)

    def remove_draw_call(self, func: Callable):
        idx = self._draw_calls.index(func)
        if idx > -1:
            self._draw_calls.pop(idx)

    def update(self):
        """Reload the client image and time."""

        # invalidate the img cache, the next time the client image is
        # accessed, it will re-grab the screen
        if not self.args.static_img:
            self._img = None
            self._original_img = None
            _ = self.img  # noqa

        if self.skip_frame:
            return

        # update the timer. All child components should use this time to
        # ensure consistent measurements
        self.last_time = self.time
        self.time = time.time()

        # reset draw calls, and what they draw on
        self._draw_calls = list()
        self._draw_img = None
        self.add_draw_call(self.screen.draw_mouse)

    def setup_client_containers(self):
        """
        Containers should be defined x: left to right, y: top to bottom
        :return: Dictionary of container configuration
        """

        containers = dict()

        containers['minimap'] = {
            'y': [self.banner, self.gauges]
        }

        containers['mouse_options'] = {
            'y': [self.banner, self.mouse_options, self.counters]
        }

        self.containers = containers
        return containers

    def _get_win_handle(self):
        """Find the game client window and store its handle.

        Matches windows owned by the client process (see
        :mod:`wizard_eyes.window`). Use ``--window-title`` (e.g. part of the
        account name RuneLite shows in its title) or ``--window-index`` to
        choose between several open clients.

        """
        username = getattr(self.args, 'username', None)
        if username:
            # launch through the Jagex Launcher and log in if needed
            from .login import LoginError, ensure_logged_in
            try:
                window = ensure_logged_in(
                    username, timeout=getattr(self.args, 'login_timeout', 300))
            except LoginError as e:
                # (the bot's reporter isn't up yet: tell a farm's planner why
                # it goes down, so it knows how to restart it)
                from .planner_client import report_once
                report_once('banned' if type(e).__name__ == 'AccountBanned'
                            else 'failed', ('network: ' if e.network
                                            else 'login: ') + str(e))
                raise
            self._win_handle = window.handle
            self.title = window.title
            return

        window = select_client_window(
            title_contains=getattr(self.args, 'window_title', None),
            index=getattr(self.args, 'window_index', 1) or 1,
        )
        if window is None:
            if getattr(self.args, 'static_img', None):
                # offline debugging from a saved image doesn't need a client
                return
            raise RuntimeError(
                'No game client window found. Start RuneLite (via the Jagex '
                'Launcher) and log in before running a script.')
        self._win_handle = window.handle
        self.title = window.title

    def activate(self):
        """Bring the client window to the foreground, wherever it is.

        No taskbar position or hotkey is needed; the window is restored if
        minimised and focused directly.

        """
        if not desktop.is_window(self._win_handle):
            # client was restarted since we started; find it again
            self._get_win_handle()
            self._rect = None

        if not focus_window(self._win_handle):
            self.logger.warning(
                f'Could not bring "{self.title}" to the foreground; '
                'click on the client window to focus it.')

    def set_rect(self):
        """Sets bounding box for current client."""
        self._rect = desktop.window_rect(self._win_handle)

    @property
    def width(self):
        if not self._rect:
            self.set_rect()

        return abs(self._rect[2] - self._rect[0]) - 1

    @property
    def height(self):
        if not self._rect:
            self.set_rect()

        return abs(self._rect[3] - self._rect[1]) - 1

    def resize(self, x, y):

        if not self._rect:
            self.set_rect()

        desktop.move_window(
            self._win_handle,
            self._rect[0], self._rect[1],
            self.width + x,
            self.height + y,
        )

        # update rect
        self.set_rect()

    def get_bbox(self) -> Tuple[int, int, int, int]:
        """Get bounding box for client.

        Returns cached bounding box if already set, otherwise sets and returns

        :return: Client window bounding box coordinates of format
                 (x1, y1, x2, y2)
        :rtype: tuple
        """

        if not self._rect:
            self.set_rect()

        return self._rect

    def logout(self):
        # TODO: implement logout method
        return False


def get_config(name):
    path = join(get_root(), 'config', name+'.json')
    with open(path, 'r') as f:
        return json.load(f)
