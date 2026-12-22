"""Regression checks: run python -m unittest discover -s demo/tests."""
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from chorus import Practice
from fretboard_tracking import FretboardTracker
from practice_view import render


class PlaybackTests(unittest.TestCase):
    def test_manual_tracking_freezes_and_resumes_phase(self):
        p = Practice('manual', bpm=60)
        p.tick(10)
        p.tick(10.5)
        p.update_manual_tracking(False, 10.5)
        p.tick(20)
        self.assertFalse(p.playing)
        self.assertIsNone(p.strum_sweep)
        self.assertEqual(p.position, 0.5)
        p.change_bpm(5, 20)
        p.update_manual_tracking(True, 20.5)
        p.tick(20.5)
        self.assertAlmostEqual(p.position, 0.5)

    def test_continuous_releases_tracking_pause(self):
        p = Practice('manual', bpm=60)
        p.tick(10)
        p.update_manual_tracking(False, 11)
        p.playback_policy = 'continuous'
        p.update_manual_tracking(False, 20)
        p.tick(21)
        self.assertTrue(p.playing)
        p.move(0)
        self.assertIsNone(p.manual_pause_since)

    def test_auto_tracking_pause_resume_and_user_pause(self):
        p = Practice('slow')
        p.toggle_play(10)
        p.tick(15)
        self.assertFalse(p.update_auto_tracking(False, 15, 15.1, False))
        paused = p.update_auto_tracking(False, 15, 15.5, False)
        self.assertTrue(paused)
        position = p.position
        self.assertIsNone(p.running_since)
        self.assertFalse(p.update_auto_tracking(True, None, 20, paused))
        p.tick(20)
        self.assertEqual(p.position, position)
        p.toggle_play(21)  # explicit user pause
        self.assertFalse(p.update_auto_tracking(True, None, 22, False))
        self.assertIsNone(p.running_since)

    def test_continuous_auto_never_pauses_for_missing_board(self):
        p = Practice('slow')
        p.playback_policy = 'continuous'
        p.toggle_play(10)
        self.assertFalse(p.update_auto_tracking(False, 10, 20, False))
        p.tick(20)
        self.assertTrue(p.playing)
        self.assertGreater(p.position, 0)

    def test_buttons_fit_both_policies(self):
        for policy in ('tracking', 'continuous'):
            for size in ((800, 600), (1040, 704), (1920, 1080)):
                p = Practice('slow')
                p.playback_policy = policy
                _, _, controls = render(np.zeros((480, 640, 3), np.uint8), p.step.chord, p, '', size)
                x, y, w, h = controls['playback_policy']
                rx, ry, rw, rh = controls['restart']
                self.assertGreaterEqual(x, 0)
                self.assertLessEqual(x + w, rx)
                self.assertLessEqual(rx + rw, size[0])


class MotionTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.gray = cv2.GaussianBlur(rng.integers(0, 256, (600, 900), dtype=np.uint8), (3, 3), 0.6)
        corners = {'nut_6': [180, 230], 'nut_1': [180, 290],
                   'far_6': [460, 230], 'far_1': [460, 290]}
        self.tracker = FretboardTracker(cv2.cvtColor(self.gray, cv2.COLOR_GRAY2BGR), corners, None)

    def moved(self, dx, dy):
        return cv2.warpAffine(self.gray, np.float32([[1, 0, dx], [0, 1, dy]]), (900, 600))

    def test_small_motion_tracks_geometry(self):
        for dx, dy in ((3, 2), (10, -4), (-8, 5)):
            pose = self.tracker.follow(self.moved(dx, dy), None)
            self.assertIsNotNone(pose)
            error = np.linalg.norm(pose[0] - (self.tracker.corners + [dx, dy]), axis=1)
            self.assertLess(error.max(), 1)

    def test_short_gap_recovers_without_accepting_blank_frame(self):
        self.tracker.lost_frames = 1
        self.assertIsNotNone(self.tracker.recover(self.moved(5, 2), None))
        self.assertIsNone(self.tracker.follow(np.zeros_like(self.gray), None))


if __name__ == '__main__':
    unittest.main()
