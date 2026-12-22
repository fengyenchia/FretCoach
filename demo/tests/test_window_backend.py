"""Regression coverage for Cocoa's stale image size and IME shortcuts."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from window_backend import PracticeWindow, shortcut_key
from practice_view import render, HEADER_HEIGHT, restart_button, playback_policy_button
import numpy as np


class WindowBackendTests(unittest.TestCase):
    def test_native_content_size_overrides_stale_image_size(self):
        window = PracticeWindow.__new__(PracticeWindow)
        bounds = SimpleNamespace(size=SimpleNamespace(width=1437, height=751))
        native = MagicMock()
        native.contentView.return_value.bounds.return_value = bounds
        window.native_window = lambda: native
        with patch('window_backend.cv2.getWindowImageRect', return_value=(0, 0, 960, 1100)) as stale:
            self.assertEqual(window.size(), (1437, 751))
            stale.assert_not_called()

    def test_cocoa_physical_keys_ignore_input_method(self):
        self.assertEqual(shortcut_key(17, 'ㄔ'), 't')
        self.assertEqual(shortcut_key(8, 'ㄏ'), 'c')
        self.assertEqual(shortcut_key(15, 'ㄐ'), 'r')
        self.assertEqual(shortcut_key(46, 'ㄩ'), 'm')
        self.assertEqual(shortcut_key(53), '\x1b')

    def test_cocoa_event_pump_decodes_t_with_chinese_input(self):
        window = PracticeWindow.__new__(PracticeWindow)
        native = object()
        window.native_window = lambda: native
        event = MagicMock()
        event.type.return_value = 10
        event.window.return_value = native
        event.keyCode.return_value = 17
        event.charactersIgnoringModifiers.return_value = 'ㄔ'
        app = MagicMock()
        app.nextEventMatchingMask_untilDate_inMode_dequeue_.side_effect = lambda *args: (
            events.pop(0) if events else None)
        events = [event]
        kit = MagicMock()
        kit.NSEventTypeKeyDown = 10
        kit.NSApplication.sharedApplication.return_value = app
        window.appkit = kit
        self.assertEqual(window.read_key(1), 't')
        app.sendEvent_.assert_not_called()

    def test_no_key_does_not_turn_into_unicode_character(self):
        window = PracticeWindow.__new__(PracticeWindow)
        window.appkit = None
        with patch('window_backend.cv2.waitKeyEx', return_value=-1):
            self.assertEqual(window.read_key(1), '')
        with patch('window_backend.cv2.waitKeyEx', return_value=ord('T')):
            self.assertEqual(window.read_key(1), 't')

    def test_calibration_pixels_round_trip_at_resized_window(self):
        frame = np.zeros((720, 1280, 3), np.uint8)
        for size in ((1437, 751), (1040, 704), (1920, 1080)):
            _, rect, _ = render(frame, 'C', None, '校正', size, calibrating=True)
            left, top, width, height = rect
            for px, py in ((320, 280), (320, 440), (900, 280), (900, 440)):
                x = left + (px + 0.5) * width / 1280 - 0.5
                y = top + (py + 0.5) * height / 720 - 0.5
                mapped_x = (x - left + 0.5) * 1280 / width - 0.5
                mapped_y = (y - top + 0.5) * 720 / height - 0.5
                self.assertAlmostEqual(mapped_x, px)
                self.assertAlmostEqual(mapped_y, py)

    def test_playback_buttons_are_not_clipped_by_header(self):
        for button in (restart_button, playback_policy_button):
            _, y, _, h = button(960)
            self.assertLessEqual(y + h, HEADER_HEIGHT)


if __name__ == '__main__':
    unittest.main()
