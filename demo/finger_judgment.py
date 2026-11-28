"""Finger-position rules shared by the desktop app and browser."""
from bisect import bisect_left
from collections import deque
from functools import lru_cache
from math import hypot


DEFAULT_WINDOW = 10
DEFAULT_DWELL = 0.6
WRONG_FRAMES_FOR_HINT = 3


@lru_cache(maxsize=16)
def fret_wires(scale_mm):
    return tuple(scale_mm * (1.0 - 2.0 ** (-fret / 12.0)) for fret in range(13))


def locate_position(u, v, scale_mm, span_nut_mm, span_per_fret_mm=0.35):
    """Return the nearest string and fret at a position on the board."""
    span = span_nut_mm + span_per_fret_mm * (u / (scale_mm / 17.817))
    first = -(span - span_nut_mm) / 2
    index = min(range(6), key=lambda index: abs(v - (first + index * span / 5)))
    return 6 - index, bisect_left(fret_wires(scale_mm), u)


class FingerState:
    """Track one finger using fretboard millimetres and timestamps in seconds."""

    def __init__(self, window=DEFAULT_WINDOW, dwell=DEFAULT_DWELL):
        self.points = deque(maxlen=window)
        self.dwell = dwell
        self.reset()

    def reset(self):
        self.points.clear()
        self.still_since = None
        self.wrong_frames = 0
        self.correct = False

    def mean_point(self):
        size = len(self.points)
        return tuple(sum(axis) / size for axis in zip(*self.points))

    def observe(self, u, v, want_string, want_fret, now, scale_mm, span_nut_mm, span_per_fret_mm=0.35):
        """Return smoothed coordinates, the current match, and the two feedback flags."""
        if self.still_since is None:
            self.still_since = now
        if self.points:
            mean_u, mean_v = self.mean_point()
            if hypot(u - mean_u, v - mean_v) > 3.0:
                self.still_since = now
        self.points.append((u, v))
        smooth_u, smooth_v = self.mean_point()
        string, fret = locate_position(smooth_u, smooth_v, scale_mm, span_nut_mm, span_per_fret_mm)
        detected_correct = (string, fret) == (want_string, want_fret)
        self.wrong_frames = 0 if detected_correct else min(self.wrong_frames + 1, WRONG_FRAMES_FOR_HINT)
        self.correct = detected_correct or (self.correct and self.wrong_frames < WRONG_FRAMES_FOR_HINT)
        settled = now - self.still_since >= self.dwell
        show_error = self.wrong_frames >= WRONG_FRAMES_FOR_HINT and settled
        return smooth_u, smooth_v, detected_correct, self.correct, show_error
