import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from grip_calibration import GripCalibration
from fretboard_tracking import FretboardTracker
from fretcoach import CHORDS, fret_distance


class GripTests(unittest.TestCase):
    def test_full_sequence_is_atomic_and_learns_offsets(self):
        lesson = GripCalibration()
        self.assertEqual(lesson.chords, ('F', 'C', 'G', 'Am', 'Em', 'D'))
        frame = np.random.default_rng(1).integers(0, 255, (400, 800, 3), dtype=np.uint8)
        tracker = FretboardTracker(frame, dict(nut_6=(100,150), nut_1=(100,220),
                                               far_6=(400,150), far_1=(400,220)), None)
        board = tracker.reference
        hand = np.float32([[100,130],[220,130],[220,230],[100,230]])
        tracker.grips = {'old': None}
        for chord in lesson.chords:
            self.assertEqual(lesson.chord, chord)
            contacts = {}
            for finger, (string, fret) in CHORDS[chord].items():
                lo, hi = [fret_distance(i, board.scale_mm) for i in (fret-1, fret)]
                u = lo + .7*(hi-lo) + 2
                contacts[finger] = board.to_image([[u, board.string_v(string,u)+1]])[0]
            self.assertTrue(lesson.observe(board, contacts))
            self.assertTrue(lesson.observe(None, {}))
            for _ in range(7):
                self.assertTrue(lesson.observe(board, contacts))
            self.assertFalse(lesson.observe(board, contacts))
            self.assertEqual(list(tracker.grips), ['old'])
            self.assertEqual(lesson.save(tracker, frame, hand), chord == 'D')
        self.assertEqual(tuple(tracker.grips), lesson.chords)
        for profile in tracker.finger_offsets.values():
            for offset in profile.values():
                np.testing.assert_allclose(offset, [2,1], atol=.001)

    def test_user_choice_overrides_position_and_stability(self):
        from unittest.mock import Mock
        from fretcoach import finger_targets, STRINGS
        self.assertEqual(STRINGS['F'], 'xx3211')
        self.assertEqual([pos for f, pos in finger_targets('F') if f == 'index'], [(2,1),(1,1)])
        lesson = GripCalibration()
        tracker = Mock(grips={}, finger_offsets={})
        tracker.learn_grip.return_value = '特徵不足'
        board = Mock(scale_mm=645)
        board.to_world.side_effect = lambda points: points
        board.string_v.return_value = 0
        contacts = dict.fromkeys(CHORDS['F'], (5, 12))
        lesson.observe(board, contacts)
        lesson.save(tracker, None, None)
        self.assertEqual(lesson.chord, 'C')
        self.assertEqual(lesson.offsets['F']['index'][1], 12)
        self.assertLess(lesson.offsets['F']['index'][0], -5)
