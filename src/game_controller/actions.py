"""Keyboard output for the game (SendInput / pydirectinput / pyautogui / keyboard)."""
import os
import time


class InputController:
    """Sends key inputs using the most reliable backend available for games.

    Priority: pydirectinput > pyautogui > keyboard.
    """

    def __init__(self):
        self.backend = None
        self._pdi = None
        self._pag = None
        self._kbd = None
        self._win = None

        # 1) Try Win32 SendInput scancodes (best for some games)
        try:
            if os.name == 'nt':
                self._win = _WindowsSendInput()
                self.backend = 'sendinput'
        except Exception:
            self._win = None

        # 2) Try pydirectinput
        if self.backend is None:
            try:
                import pydirectinput  # type: ignore
                self._pdi = pydirectinput
                self._pdi.PAUSE = 0
                self.backend = 'pydirectinput'
            except Exception:
                pass

        if self.backend is None:
            try:
                import pyautogui  # type: ignore
                self._pag = pyautogui
                self._pag.FAILSAFE = False
                self._pag.PAUSE = 0
                self.backend = 'pyautogui'
            except Exception:
                pass

        if self.backend is None:
            try:
                import keyboard  # type: ignore
                self._kbd = keyboard
                self.backend = 'keyboard'
            except Exception:
                pass

        print(f"Input backend: {self.backend if self.backend else 'none'}")

    @staticmethod
    def focus_window(title_part: str = "Champions") -> bool:
        """Bring the game window to the foreground (keys go to the focused window)."""
        if os.name != 'nt':
            return False
        import ctypes
        user32 = ctypes.windll.user32
        found = []
        cb_t = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)

        def cb(hwnd, _):
            n = user32.GetWindowTextLengthW(hwnd)
            if n and user32.IsWindowVisible(hwnd):
                buf = ctypes.create_unicode_buffer(n + 1)
                user32.GetWindowTextW(hwnd, buf, n + 1)
                if buf.value.strip().lower() == title_part.lower():
                    found.append(hwnd)
            return True

        user32.EnumWindows(cb_t(cb), 0)
        if not found:
            return False
        user32.ShowWindow(found[0], 9)  # SW_RESTORE
        user32.keybd_event(0x12, 0, 0, 0)          # Alt trick lets SetForegroundWindow succeed
        user32.SetForegroundWindow(found[0])
        user32.keybd_event(0x12, 0, 2, 0)
        return True

    def press(self, key: str, duration_ms: int):
        if not key or self.backend is None:
            return
        duration_s = max(0.0, duration_ms / 1000.0)
        if self.backend == 'sendinput':
            self._win.press(key, duration_s)
        elif self.backend == 'pydirectinput':
            self._pdi.keyDown(key)
            time.sleep(duration_s)
            self._pdi.keyUp(key)
        elif self.backend == 'pyautogui':
            self._pag.keyDown(key)
            time.sleep(duration_s)
            self._pag.keyUp(key)
        elif self.backend == 'keyboard':
            # keyboard.press handles press/release automatically if using send
            self._kbd.press(key)
            time.sleep(duration_s)
            self._kbd.release(key)


class _WindowsSendInput:
    """Minimal Windows SendInput scancode sender for WASD and Space."""

    # Map to scan codes (US layout): W=0x11, A=0x1E, S=0x1F, D=0x20, Space=0x39
    KEY_TO_SCANCODE = {
        'w': 0x11,
        'a': 0x1E,
        's': 0x1F,
        'd': 0x20,
        'space': 0x39,
    }

    def __init__(self):
        import ctypes
        from ctypes import wintypes

        self.ctypes = ctypes
        self.wintypes = wintypes

        # Setup SendInput structures (wintypes has no ULONG_PTR; the union must
        # include MOUSEINPUT so sizeof(INPUT) is 40 on 64-bit, or SendInput fails)
        ULONG_PTR = ctypes.c_size_t

        class MOUSEINPUT(ctypes.Structure):
            _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG),
                        ("mouseData", wintypes.DWORD), ("dwFlags", wintypes.DWORD),
                        ("time", wintypes.DWORD), ("dwExtraInfo", ULONG_PTR)]

        class KEYBDINPUT(ctypes.Structure):
            _fields_ = [
                ("wVk", wintypes.WORD),
                ("wScan", wintypes.WORD),
                ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD),
                ("dwExtraInfo", ULONG_PTR),
            ]

        class INPUT(ctypes.Structure):
            class _I(ctypes.Union):
                _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT)]
            _anonymous_ = ("i",)
            _fields_ = [("type", wintypes.DWORD), ("i", _I)]

        self.KEYBDINPUT = KEYBDINPUT
        self.INPUT = INPUT
        self.SendInput = ctypes.windll.user32.SendInput
        self.KEYEVENTF_SCANCODE = 0x0008
        self.KEYEVENTF_KEYUP = 0x0002
        self.INPUT_KEYBOARD = 1

    def _send_scan(self, scancode: int, keyup: bool = False):
        flags = self.KEYEVENTF_SCANCODE | (
            self.KEYEVENTF_KEYUP if keyup else 0)
        ki = self.KEYBDINPUT(0, scancode, flags, 0, 0)
        inp = self.INPUT(type=self.INPUT_KEYBOARD, ki=ki)
        n = self.SendInput(1, self.ctypes.byref(
            inp), self.ctypes.sizeof(self.INPUT))
        return n

    def press(self, key: str, duration_s: float):
        sc = self.KEY_TO_SCANCODE.get(key.lower())
        if sc is None:
            return
        self._send_scan(sc, keyup=False)
        time.sleep(max(0.0, duration_s))
        self._send_scan(sc, keyup=True)
