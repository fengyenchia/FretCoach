import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fretboard_tracking import FretboardTracker, fit_calibration
from fretcoach import Fretboard, fret_distance


class RearTrackingTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.random.default_rng(13).integers(0, 255, (400, 800, 3), dtype=np.uint8)
        self.frame = cv2.GaussianBlur(self.frame, (3, 3), .7)
        self.points = dict(nut_6=(110,150), nut_1=(110,220), far_6=(420,145), far_1=(420,225))
        model = Fretboard(self.points)
        u = float(fret_distance(7, model.scale_mm))
        for string in (6, 1):
            self.points[f'seven_{string}'] = model.to_image([[u, model.string_v(string,u)]])[0]

    def test_six_point_fit_and_bad_seventh(self):
        for sign in (1, -1):
            points = {k: (400 + sign*(x-400), y) for k,(x,y) in self.points.items()}
            fitted = fit_calibration(points)
            for key, point in fitted.items():
                np.testing.assert_allclose(point, points[key], atol=.01)
        self.points['seven_1'] += [0, 45]
        with self.assertRaises(ValueError):
            fit_calibration(self.points)

    def test_rear_tracks_covered_nut_beyond_partial_grace(self):
        tracker = FretboardTracker(self.frame, self.points, None)
        hand = np.float32([[0,110],[360,110],[360,260],[0,260]])
        for i in range(16):
            dx, dy = i % 6, i % 3
            moved = cv2.warpAffine(self.frame, np.float32([[1,0,dx],[0,1,dy]]), (800,400))
            moved[:, :360] = 0
            board = tracker.update(moved, hand)
            self.assertIsNotNone(board)
            np.testing.assert_allclose(board.corners['nut_6'], [110+dx,150+dy], atol=1.5)
        self.assertIsNone(tracker.update(np.zeros_like(self.frame), None))

    def test_hold_expires_and_exit_clears_immediately(self):
        tracker = FretboardTracker(self.frame, self.points, None)
        tracker.display_board(tracker.reference, 1)
        self.assertIsNotNone(tracker.display_board(None, 1.1))
        self.assertIsNone(tracker.display_board(None, 1.46))
        tracker.display_board(tracker.reference, 2)
        tracker.out_of_view = True
        self.assertIsNone(tracker.display_board(None, 2.01))
