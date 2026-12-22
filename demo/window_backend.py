"""Keep HighGUI rendering and input in one coordinate system on each platform.

Cocoa's getWindowImageRect reports NSImage.size, not the resized content view.
Use the content bounds instead, and read hardware shortcut keys before the IME.
"""
import time

import cv2


# macOS ANSI physical keys; stable even when the active input source is Chinese.
MAC_SHORTCUT_KEYS = {1: 's', 4: 'h', 8: 'c', 15: 'r', 17: 't', 46: 'm', 49: ' ', 53: '\x1b',
                     18: '1', 19: '2', 20: '3', 21: '4', 23: '5', 22: '6'}


def shortcut_key(code, characters=''):
    return MAC_SHORTCUT_KEYS.get(code, characters.lower() if characters else '')


class PracticeWindow:
    def __init__(self, title):
        self.title = title
        self.cocoa = cv2.currentUIFramework() == 'COCOA'
        self.appkit = None
        if self.cocoa:
            import AppKit
            self.appkit = AppKit

    def native_window(self):
        if self.appkit is not None:
            app = self.appkit.NSApplication.sharedApplication()
            return next((window for window in app.windows() if str(window.title()) == self.title), None)
        return None

    def size(self):
        window = self.native_window()
        if window is not None:
            bounds = window.contentView().bounds()
            return max(1, round(bounds.size.width)), max(1, round(bounds.size.height))
        _, _, width, height = cv2.getWindowImageRect(self.title)
        return (width, height) if width > 2 and height > 2 else (1040, 704)

    def read_key(self, delay):
        if self.appkit is None:
            key = cv2.waitKeyEx(delay)
            return chr(key).lower() if 0 <= key <= 0x10ffff else ''
        kit = self.appkit
        app = kit.NSApplication.sharedApplication()
        deadline = time.monotonic() + max(delay, 1) / 1000
        key = ''
        # This is the Cocoa HighGUI event pump, with physical shortcut decoding.
        # Only consume keys belonging to our own window, never global keyboard input.
        while time.monotonic() < deadline:
            event = app.nextEventMatchingMask_untilDate_inMode_dequeue_(
                kit.NSEventMaskAny, kit.NSDate.dateWithTimeIntervalSinceNow_(
                    min(0.005, max(0, deadline - time.monotonic()))), kit.NSDefaultRunLoopMode, True)
            if event is None:
                continue
            if event.type() == kit.NSEventTypeKeyDown and event.window() == self.native_window():
                if not key:
                    key = shortcut_key(event.keyCode(), str(event.charactersIgnoringModifiers() or ''))
            else:
                app.sendEvent_(event)
            app.updateWindows()
        app.updateWindows()
        return key
