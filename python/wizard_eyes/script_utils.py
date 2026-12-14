import sys
import time
import random
import threading
import warnings
from time import sleep
from functools import wraps

from .desktop import keyboard
import pyautogui
import numpy


lock = threading.Lock()


def wait_lock(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        while lock.locked():
            sleep(0.001)
        lock.acquire()
        func(*args, **kwargs)
        lock.release()
    return wrapper


def safety_catch(c, msg_length):
    """Deprecated: does nothing (returns None). It paused on the caps / num
    lock switch and exited on 'p'; the planner pauses and stops bots now."""
    warnings.warn('safety_catch is deprecated: the planner pauses and stops '
                  'bots', DeprecationWarning, stacklevel=2)
    return None


def weighted_random(candidates, distances):
    """
    Pick a random item from a list of candidates, weighted by distance.
    Indexes of candidates and distances must exactly match.
    """
    # ensure minimum value to avoid zero division error
    distances = map(lambda d: d or 0.01, distances)
    inverse = [1 / d for d in distances]
    normalised = [i / sum(inverse) for i in inverse]
    cum_sum = numpy.cumsum(normalised)
    r = random.random()
    for i, val in enumerate(cum_sum):
        if val > r:
            return candidates[i]


def logout(c):

    # TODO: add logout buttons to client as proper game objects
    pause = random.random() * 60
    time.sleep(pause)

    bbox = c.get_bbox()
    pyautogui.moveTo(bbox[2] - 20, bbox[1] + 40)

    time.sleep(0.1)
    pyautogui.click()

    pause = random.random() * 5
    time.sleep(pause)
    pyautogui.moveTo(c.get_bbox()[2] - 100,
                     c.get_bbox()[3] - 80)

    time.sleep(0.1)
    pyautogui.click()

    sys.stdout.write('Logged out\n')
    sys.stdout.flush()

    exit()


def int_or_str(value):
    """Data type for arg parser."""
    try:
        return int(value)
    except ValueError:
        return str(value)
