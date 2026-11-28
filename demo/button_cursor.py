"""Use the Windows link cursor over buttons drawn inside the HighGUI window."""
import ctypes
from ctypes import wintypes


WM_SETCURSOR = 0x0020
WM_NCDESTROY = 0x0082
HTCLIENT = 1
IDC_HAND = 32649


def button_at(controls, x, y):
    return next((name for name, (left, top, width, height) in controls.items()
                 if left <= x < left + width and top <= y < top + height), None)


class ButtonCursor:
    def __init__(self, title):
        self._controls = {}
        self._window = None
        self._user32 = user32 = ctypes.WinDLL("user32")
        self._comctl32 = comctl32 = ctypes.WinDLL("comctl32")

        user32.FindWindowW.argtypes = (wintypes.LPCWSTR, wintypes.LPCWSTR)
        user32.FindWindowW.restype = wintypes.HWND
        user32.FindWindowExW.argtypes = (wintypes.HWND, wintypes.HWND, wintypes.LPCWSTR, wintypes.LPCWSTR)
        user32.FindWindowExW.restype = wintypes.HWND
        parent = user32.FindWindowW("Main HighGUI class", title)
        window = user32.FindWindowExW(parent, None, "HighGUI class", None) if parent else None
        if not window:
            return

        user32.LoadCursorW.argtypes = (wintypes.HINSTANCE, ctypes.c_void_p)
        user32.LoadCursorW.restype = wintypes.HANDLE
        user32.SetCursor.argtypes = (wintypes.HANDLE,)
        user32.SetCursor.restype = wintypes.HANDLE
        user32.GetCursorPos.argtypes = (ctypes.POINTER(wintypes.POINT),)
        user32.ScreenToClient.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.POINT))
        user32.WindowFromPoint.argtypes = (wintypes.POINT,)
        user32.WindowFromPoint.restype = wintypes.HWND

        message_args = (wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)
        callback = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, *message_args, ctypes.c_size_t, ctypes.c_size_t)
        for procedure in (user32.SendMessageW, comctl32.DefSubclassProc):
            procedure.argtypes = message_args
            procedure.restype = ctypes.c_ssize_t
        comctl32.SetWindowSubclass.argtypes = (wintypes.HWND, callback, ctypes.c_size_t, ctypes.c_size_t)
        comctl32.RemoveWindowSubclass.argtypes = (wintypes.HWND, callback, ctypes.c_size_t)
        self._hand = user32.LoadCursorW(None, IDC_HAND)
        self._callback = callback(self._on_message)
        if self._hand and comctl32.SetWindowSubclass(window, self._callback, 0, 0):
            self._window = window

    def update(self, controls):
        if not self._window or controls == self._controls:
            return
        self._controls = controls
        point = wintypes.POINT()
        user32 = self._user32
        if user32.GetCursorPos(ctypes.byref(point)) and user32.WindowFromPoint(point) == self._window:
            user32.SendMessageW(self._window, WM_SETCURSOR, self._window, HTCLIENT)

    def close(self):
        if self._window:
            self._comctl32.RemoveWindowSubclass(self._window, self._callback, 0)
            self._window = None

    def _on_message(self, window, message, wparam, lparam, _id, _data):
        if message == WM_SETCURSOR and (lparam & 0xffff) == HTCLIENT:
            point = wintypes.POINT()
            user32 = self._user32
            if (user32.GetCursorPos(ctypes.byref(point)) and user32.ScreenToClient(window, ctypes.byref(point))
                    and button_at(self._controls, point.x, point.y) is not None):
                user32.SetCursor(self._hand)
                return 1
        elif message == WM_NCDESTROY:
            self.close()
        return self._comctl32.DefSubclassProc(window, message, wparam, lparam)
