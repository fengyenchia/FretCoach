"""Finger-position rules for webcam practice."""
from bisect import bisect_left
from collections import deque
from functools import lru_cache
from math import hypot


DEFAULT_WINDOW = 10
DEFAULT_DWELL = 0.6
WRONG_FRAMES_FOR_HINT = 3
CORRECT_FRAMES_FOR_REPORT = 3
FOLLOW_SMOOTHING_SECONDS = 0.16
MAX_FOLLOW_SAMPLE_GAP = 0.30
STRING_BOUNDARY_MARGIN = 0.15


@lru_cache(maxsize=16)
def fret_wires(scale_mm):
    return tuple(scale_mm * (1.0 - 2.0 ** (-fret / 12.0)) for fret in range(13))


def string_layout(u, scale_mm, span_nut_mm, span_per_fret_mm):
    span = span_nut_mm + span_per_fret_mm * (u / (scale_mm / 17.817))
    return -(span - span_nut_mm) / 2, span / 5


def locate_position(u, v, scale_mm, span_nut_mm, span_per_fret_mm=0.35):
    """Return the nearest string and fret at a position on the board."""
    first, spacing = string_layout(u, scale_mm, span_nut_mm, span_per_fret_mm)
    index = min(range(6), key=lambda index: abs(v - (first + index * spacing)))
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
        self.wrong_position = None
        self.correct_frames = 0
        self.correct = False

    @property
    def confirmed_correct(self):
        return self.correct_frames >= CORRECT_FRAMES_FOR_REPORT

    def mean_point(self):
        size = len(self.points)
        return sum(p[0] for p in self.points) / size, sum(p[1] for p in self.points) / size

    def observe(self, u, v, want_string, want_fret, now, scale_mm, span_nut_mm, span_per_fret_mm=0.35, *, bpm=None, mini_barre=False):
        """Return smoothed coordinates, the current match, and the two feedback flags."""
        if mini_barre:
            # One index landmark represents the entire first/second-string contact.
            first, spacing = string_layout(u, scale_mm, span_nut_mm, span_per_fret_mm)
            if first + 4 * spacing <= v <= first + 5.5 * spacing:
                v = first + 4 * spacing
        if bpm is not None:
            # A fixed ten-frame average can retain most of a fast chord change on a slower camera.
            if self.points and now - self.points[-1][2] > MAX_FOLLOW_SAMPLE_GAP:
                self.reset()
            while self.points and now - self.points[0][2] > FOLLOW_SMOOTHING_SECONDS:
                self.points.popleft()
        if self.still_since is None:
            self.still_since = now
        if self.points:
            mean_u, mean_v = self.mean_point()
            if hypot(u - mean_u, v - mean_v) > 3.0:
                self.still_since = now
        self.points.append((u, v, now))
        smooth_u, smooth_v = self.mean_point()
        position = locate_position(smooth_u, smooth_v, scale_mm, span_nut_mm, span_per_fret_mm)
        raw_position = locate_position(u, v, scale_mm, span_nut_mm, span_per_fret_mm)
        string, fret = position
        uncertain = raw_position != position
        if not uncertain and fret == want_fret and abs(string - want_string) == 1:
            first, spacing = string_layout(smooth_u, scale_mm, span_nut_mm, span_per_fret_mm)
            target = first + (6 - want_string) * spacing
            # A fingertip landmark can cross the midpoint without reaching
            # the next string. Treat that narrow band as an uncertain reading.
            uncertain = abs(smooth_v - target) <= (0.5 + STRING_BOUNDARY_MARGIN) * spacing
        if uncertain:
            self.correct_frames = 0
            self.wrong_frames = 0
            self.wrong_position = None
            return smooth_u, smooth_v, False, self.correct, False

        detected_correct = position == (want_string, want_fret)
        if detected_correct:
            self.correct_frames = min(self.correct_frames + 1, CORRECT_FRAMES_FOR_REPORT)
            self.wrong_frames = 0
            self.wrong_position = None
        else:
            self.correct_frames = 0
            self.wrong_frames = (min(self.wrong_frames + 1, WRONG_FRAMES_FOR_HINT)
                                 if position == self.wrong_position else 1)
            self.wrong_position = position
        self.correct = detected_correct or (self.correct and self.wrong_frames < WRONG_FRAMES_FOR_HINT)
        dwell = self.dwell if bpm is None else self.dwell * 60 / bpm
        settled = now - self.still_since >= dwell
        show_error = self.wrong_frames >= WRONG_FRAMES_FOR_HINT and settled
        return smooth_u, smooth_v, detected_correct, self.correct, show_error
