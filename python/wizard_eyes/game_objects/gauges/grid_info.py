from typing import Tuple

from ..readable import OCRReadable
from ...dynamic_menus.locatable import Locatable
from .constants import NUMBERS

import cv2
import numpy


class Coordinate(OCRReadable):
    """Coordinate widget for the grid info gauge."""

    WHITE_LIST = '0123456789,'
    BLACK_LIST = (
        '!?@#$%&*()<>_-+=/.:;\'"'
        'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz'
    )
    NUMERIC_MODE = '1'

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.add_colours('white')

    def update(self):
        """Checks for numerals in orb widget and sets a numerical value."""

        for img in self.process_img(self.img):
            results = []
            for number, template in NUMBERS.items():
                matches = cv2.matchTemplate(
                    img, template, cv2.TM_CCOEFF_NORMED
                )

                _, mx = numpy.where(matches >= 0.99)
                for x in mx:
                    results.append((number, x))

            results.sort(key=lambda n: n[1])
            stringified = map(lambda n: str(n[0]), results)
            number_str = ''.join(stringified)

            self.set_state(number_str)
            return

    def coordinates(self) -> Tuple[int, int, int]:
        """Return the x, y, z coordinates of the grid info widget."""
        try:
            x, y, z = self.state.split(',')
            return int(x), int(y), int(z)
        except ValueError:
            return -1, -1, -1


class Region(OCRReadable):
    """Region coordinate widget for the grid info gauge.

    Assumes the GridInfo plugin has been set up with
    Grid Info Type > Local Coordinates.

    """

    WHITE_LIST = '0123456789,'
    BLACK_LIST = (
        '!?@#$%&*()<>_-+=/.:;\'"'
        'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz'
    )
    NUMERIC_MODE = '1'

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.add_colours('white')

    def update(self):
        """Checks for numerals in orb widget and sets a numerical value."""

        for img in self.process_img(self.img):
            results = []
            for number, template in NUMBERS.items():
                matches = cv2.matchTemplate(
                    img, template, cv2.TM_CCOEFF_NORMED
                )

                _, mx = numpy.where(matches >= 0.99)
                for x in mx:
                    results.append((number, x))

            results.sort(key=lambda n: n[1])
            stringified = map(lambda n: str(n[0]), results)
            number_str = ''.join(stringified)

            self.set_state(number_str)
            return

    def region(self) -> Tuple[int, int]:
        """Return the player's x, y region coordinates."""
        try:
            x, y, _, _ = self.state.split(',')
            return int(x), int(y)
        except ValueError:
            return -1, -1

    def tile(self) -> Tuple[int, int]:
        """Return the x, y tile coordinates of the player within the region."""
        try:
            _, _, x, y = self.state.split(',')
            return int(x), int(y)
        except ValueError:
            return -1, -1


class GridInfo(Locatable):
    """Grid info gauge game object class."""

    PATH_TEMPLATE = '{root}/data/gauges/grid_info/{name}.npy'

    ALPHA_MAPPING = {
        (0, 0, 255, 255): 'tile',
        (0, 255, 0, 255): 'chunk',
        (255, 0, 0, 255): 'region',
    }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.locatable_init()

        self.tile: Coordinate = Coordinate(self.client, self)
        """Coordinate: The tile coordinate widget."""
        self.chunk: Region = Region(self.client, self)
        """Coordinate: The chunk coordinate widget."""
        self.region: Region = Region(self.client, self)
        """Coordinate: The region coordinate widget."""
        self.elements = []
        self.stretched: bool = bool(getattr(self.client, 'stretched', False))
        """Fixed when made, from the client's profile."""
        self._text = None

    def stretched_reader(self):
        """The stretched-mode reader (``grid_text.GridText``): the panel's
        first line found by its writing ("Tile ..."), read with the font's
        glyphs or tesseract. Made for a client whose profile is stretched."""
        if self._text is None and self.client.ocr is not None:
            import os
            from ...file_path_utils import get_root
            from ...grid_text import GridText
            from ...side_panel import LAYOUT
            glyphs = os.path.join(get_root(), 'data', 'side_panel', LAYOUT, 'glyphs.npz')
            self._text = GridText(self.client.ocr, glyphs=glyphs if os.path.exists(glyphs) else None)
        return self._text

    def relocate(self):
        """The panel may have moved (or a menu covered it): find it again on
        the next update."""
        self.located = False
        self.elements = []
        if self._text is not None:
            self._text.line = None
            self._text.near_search_at = self._text.word_search_at = 0.0

    def _update_stretched(self):
        reader = self.stretched_reader()
        img = self.client.original_img
        if reader is None or img is None:
            self.located = False
            return
        tile = reader.read(img)
        self.located = reader.line is not None
        self.tile.set_state('' if tile is None else '%d,%d,%d' % tile)

    def update(self):
        """In addition to the usual update, locate and update child elements.

        The grid info gauge is a container for tile, chunk and region widgets.
        These will be located (if configured to do so) and updated when the
        grid info gauge is updated.

        How it's found is fixed by the client's RuneLite profile (user,
        2026-12-14): 1:1 ("naughty") by the templates; stretched ("good")
        by the panel's closed edge and its first line's writing. Only the
        tile is read when stretched (chunk and region aren't).
        """
        if self.stretched:
            self._update_stretched()
            return
        prev_located = self.located
        super().update()

        # now that we've located the grid info widget, we can update the
        # elements of the UI - setting bounding boxes for them.
        if self.located:
            if not prev_located:
                for colour, bbox in self.iterate_alpha():
                    element = getattr(self, self.ALPHA_MAPPING[colour])
                    element.set_aoi(*bbox)
                    element.colour = colour
                    self.elements.append(element)

            for element in self.elements:
                element.update()
