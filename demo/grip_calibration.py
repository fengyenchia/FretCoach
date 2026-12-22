"""Collect one user-approved example per distinct chord before committing a new profile."""
from collections import deque

import numpy as np

from chorus import ARRANGEMENTS
from fretcoach import CHORDS, fret_distance


class GripCalibration:
    chords = tuple(dict.fromkeys(step.chord for step in ARRANGEMENTS["full_song"].steps))

    def __init__(self):
        self.samples = deque(maxlen=8)
        self.offsets = {}
        self.anchors = {}
        self.skipped = 0

    @property
    def chord(self):
        return self.chords[len(self.offsets)]

    @property
    def title(self):
        return f"按法校正 {len(self.offsets)+1}/{len(self.chords)}　請按 {self.chord}" + ("（食指小橫按 1、2 弦）" if self.chord == "F" else "")

    def observe(self, board, contacts):
        if board is None or not contacts:
            self.samples.clear()
            return "請露出琴頸與按弦手"
        errors = []
        for finger, (string, fret) in CHORDS[self.chord].items():
            u, v = board.to_world([contacts[finger]])[0]
            lo, hi = (float(fret_distance(i, board.scale_mm)) for i in (fret-1, fret))
            dv = v - board.string_v(string, u)
            errors.append((u - (lo + .7 * (hi-lo)), dv))
        self.samples.append(errors)
        if len(self.samples) < self.samples.maxlen or np.max(np.std(self.samples, axis=0)) > 2:
            return "可直接按空白鍵採用目前位置"
        return ""

    def save(self, tracker, frame, hand, *, skip=False):
        chord = self.chord
        if skip:
            self.skipped += 1
            self.offsets[chord] = tracker.finger_offsets.get(chord, {})
        else:
            if not self.samples:
                return False
            # The displayed frame is authoritative, even after a last-second adjustment.
            self.offsets[chord] = dict(zip(CHORDS[chord], np.asarray(self.samples[-1])))
            tracker.learn_grip(frame, hand, chord, self.anchors)
        if chord not in self.anchors and chord in tracker.grips:
            self.anchors[chord] = tracker.grips[chord]
        self.samples.clear()
        if len(self.offsets) != len(self.chords):
            return False
        tracker.grips = self.anchors
        tracker.finger_offsets = self.offsets
        return True
