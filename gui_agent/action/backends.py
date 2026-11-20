"""Low-level input backends.

The executor talks to a backend, never to pyautogui directly. This keeps
unit tests display-free (RecordingBackend) and lets you swap libraries later.

Platform notes (PRD risk #1 — test these early, on the real machine):
  * macOS: System Settings > Privacy & Security > Accessibility AND Screen
    Recording must include your terminal / IDE / python binary.
  * Windows: clicks into elevated (admin) windows are silently ignored unless
    the agent also runs as admin.
  * Linux: works on X11. Wayland blocks synthetic input — log in with an
    "Ubuntu on Xorg" session.
"""
from __future__ import annotations

from typing import Protocol


class InputBackend(Protocol):
    def size(self) -> tuple[int, int]: ...
    def position(self) -> tuple[int, int]: ...
    def move(self, x: int, y: int, duration: float) -> None: ...
    def click(self, x: int, y: int, button: str, clicks: int) -> None: ...
    def drag(self, x1: int, y1: int, x2: int, y2: int, duration: float) -> None: ...
    def scroll(self, amount: int, x: int | None, y: int | None) -> None: ...
    def type_text(self, text: str) -> None: ...
    def press(self, key: str) -> None: ...
    def hotkey(self, keys: list[str]) -> None: ...


TYPE_METHODS = ("unicode", "clipboard", "auto")


class PyAutoGUIBackend:
    """type_method (Windows) — chosen from measurements (`run check type-check`, 14 exact cases):
      unicode   - every character via SendInput KEYEVENTF_UNICODE, char_delay apart (default, 20 ms).
                  Bypasses the IME and keyboard layout; 14/14 in all 3 runs. Too fast (2 ms) makes WinUI
                  apps (Win11 Notepad) repeat/drop/reorder characters; 10 ms was the measured threshold.
      clipboard - Ctrl+V of Unicode text tagged with the system locale; restores the old TEXT clipboard.
                  Fallback for apps that ignore injected characters. Can't restore images/files.
      auto      - legacy: pyautogui/pynput key presses. The Chinese IME swallows ASCII; mixed text drops chars.
    """

    def __init__(self, pause: float = 0.05, failsafe: bool = True, type_method: str = "unicode",
                 char_delay: float = 0.02, mouse_impl: str = "sendinput"):
        import pyautogui

        if type_method not in TYPE_METHODS:
            raise ValueError(f"type_method must be one of {TYPE_METHODS}")
        self.pg = pyautogui
        pyautogui.PAUSE = pause
        pyautogui.FAILSAFE = failsafe
        self._kb = None
        self.type_method = type_method
        self.char_delay = char_delay
        if mouse_impl not in ("sendinput", "pyautogui"):
            raise ValueError("mouse_impl must be 'sendinput' or 'pyautogui'")
        self.mouse_impl = mouse_impl

    # ------------------------------------------------------------------ mouse
    # On Windows the mouse goes through winmouse (SendInput): pyautogui's scroll ignores x/y and
    # sends 1/120 of a notch. mouse_impl="pyautogui" keeps the old path for comparison only.
    def _win(self):
        import sys

        return sys.platform == "win32" and self.mouse_impl == "sendinput"

    def _failsafe(self):
        if not self.pg.FAILSAFE:
            return
        from .winmouse import cursor_pos, fails_safe, primary_size

        if fails_safe(cursor_pos(), *primary_size()):
            raise self.pg.FailSafeException("FailSafeException: mouse moved to a screen corner (user abort)")

    def size(self):
        s = self.pg.size()
        return int(s[0]), int(s[1])

    def position(self):
        if self._win():
            from .winmouse import cursor_pos

            return cursor_pos()
        p = self.pg.position()
        return int(p[0]), int(p[1])

    def move(self, x, y, duration):
        if not self._win():
            return self.pg.moveTo(x, y, duration=duration)
        from . import winmouse

        self._failsafe()
        if duration > 0:
            winmouse.glide(*winmouse.cursor_pos(), x, y, duration)
        winmouse.move_to(x, y)

    def click(self, x, y, button, clicks):
        if not self._win():
            return self.pg.click(x=x, y=y, button=button, clicks=clicks, interval=0.08)
        from . import winmouse

        self._failsafe()
        winmouse.click(x, y, button, clicks)

    def drag(self, x1, y1, x2, y2, duration):
        if not self._win():
            self.pg.moveTo(x1, y1)
            self.pg.mouseDown(button="left")
            self.pg.moveTo(x2, y2, duration=max(duration, 0.2))
            self.pg.mouseUp(button="left")
            return
        from . import winmouse

        self._failsafe()
        winmouse.drag(x1, y1, x2, y2, duration=max(duration, 0.4))

    def scroll(self, amount, x=None, y=None):
        if not self._win():
            return self.pg.scroll(amount, x=x, y=y)
        from . import winmouse

        self._failsafe()
        winmouse.scroll(amount, x, y)

    def type_text(self, text):
        import sys

        method = self.type_method if sys.platform == "win32" else "auto"
        if method == "unicode":
            from .winput import send_unicode_text

            send_unicode_text(text, self.char_delay)
        elif method == "clipboard":
            self._paste(text)
        else:
            self._type_auto(text)

    def _paste(self, text):
        import sys
        import time

        from .winput import get_clipboard_text, set_clipboard_text

        from .winput import clipboard_has_non_text

        try:
            old = get_clipboard_text()
            if old is None and clipboard_has_non_text():
                import logging

                logging.getLogger(__name__).warning(
                    "clipboard holds non-text data (image/files); it will be replaced by the typed text")
        except OSError:
            old = None
        set_clipboard_text(text)
        # Clipboard listeners (Win+V history, screenshot tools, chat apps) open the clipboard right
        # after it changes; a Ctrl+V landing in that moment pastes NOTHING (measured: 1 empty paste in
        # 30). Give them a moment first.
        time.sleep(0.1)
        self.pg.hotkey("command" if sys.platform == "darwin" else "ctrl", "v")
        time.sleep(0.3)  # let the target app read the clipboard before we restore it
        if old is not None:
            try:
                set_clipboard_text(old)
            except OSError:
                pass

    def _type_auto(self, text):
        if text.isascii():
            self.pg.write(text, interval=0.01)
        else:
            if self._kb is None:
                from pynput.keyboard import Controller

                self._kb = Controller()
            self._kb.type(text)

    def press(self, key):
        self.pg.press(key)

    def hotkey(self, keys):
        self.pg.hotkey(*keys)


class RecordingBackend:
    """Fake backend for tests and dry runs: records calls, moves a virtual cursor."""

    def __init__(self, width: int = 1920, height: int = 1080):
        self._size = (width, height)
        self._pos = (0, 0)
        self.calls: list[tuple] = []

    def size(self):
        return self._size

    def position(self):
        return self._pos

    def move(self, x, y, duration):
        self._pos = (x, y)
        self.calls.append(("move", x, y))

    def click(self, x, y, button, clicks):
        self._pos = (x, y)
        self.calls.append(("click", x, y, button, clicks))

    def drag(self, x1, y1, x2, y2, duration):
        self._pos = (x2, y2)
        self.calls.append(("drag", x1, y1, x2, y2))

    def scroll(self, amount, x=None, y=None):
        self.calls.append(("scroll", amount, x, y))

    def type_text(self, text):
        self.calls.append(("type", text))

    def press(self, key):
        self.calls.append(("press", key))

    def hotkey(self, keys):
        self.calls.append(("hotkey", tuple(keys)))
