"""Windows mouse via SendInput — replaces pyautogui for the mouse (FR-101).

Measured/verified problems with pyautogui on Windows (pyautogui 0.9.54 source):
  * scroll(clicks, x, y) never moves the cursor: the wheel event goes wherever the mouse
    happens to be, x/y are ignored.
  * it sends `clicks` raw as the wheel delta: scroll(-3) = -3, but one wheel notch is 120,
    so "3 notches" was 1/40 of ONE notch -> most apps don't scroll at all.
  * scroll x/y are clamped to the PRIMARY monitor.
This module: real input events (apps that listen to pointer events see the motion), exact final
position (verified with GetCursorPos, corrected if Windows' normalised-coordinate rounding is off
by a pixel), one 120-unit event per wheel notch.
"""
from __future__ import annotations

import ctypes
import sys
import time

WHEEL_DELTA = 120
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP = 0x0002, 0x0004
MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP = 0x0008, 0x0010
MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP = 0x0020, 0x0040
MOUSEEVENTF_WHEEL = 0x0800
MOUSEEVENTF_HWHEEL = 0x1000
MOUSEEVENTF_VIRTUALDESK = 0x4000
MOUSEEVENTF_ABSOLUTE = 0x8000
BUTTON_FLAGS = {"left": (MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP),
                "right": (MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP),
                "middle": (MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP)}


def normalized(x: int, y: int, vx: int, vy: int, vw: int, vh: int) -> tuple[int, int]:
    """Pixel -> 0..65535 virtual-desktop coordinate that Windows maps back to exactly (x, y).

    Windows computes pixel = floor(n * size / 65536); the smallest n with floor(...) == p is
    ceil(p * 65536 / size). (Pure function: unit-tested.)
    """
    px, py = x - vx, y - vy
    nx = -(-px * 65536 // vw)
    ny = -(-py * 65536 // vh)
    return max(0, min(65535, nx)), max(0, min(65535, ny))


def wheel_data(notches: int) -> list[int]:
    """One event per notch, as unsigned 32-bit mouseData (negative = towards the user = down)."""
    step = WHEEL_DELTA if notches > 0 else -WHEEL_DELTA
    return [step & 0xFFFFFFFF for _ in range(abs(int(notches)))]


def fails_safe(pos: tuple[int, int], width: int, height: int) -> bool:
    """pyautogui-style fail-safe: cursor parked in a corner of the primary screen = user abort."""
    x, y = pos
    return (x, y) in {(0, 0), (width - 1, 0), (0, height - 1), (width - 1, height - 1)}


if sys.platform == "win32":
    from ctypes import wintypes

    from .winput import INPUT, MOUSEINPUT, _INPUTUNION  # same struct layout as keyboard input

    INPUT_MOUSE = 0
    _u = ctypes.windll.user32
    _u.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int]
    _u.SendInput.restype = wintypes.UINT
    _u.SetCursorPos.argtypes = [ctypes.c_int, ctypes.c_int]

    def _send(flags: int, dx: int = 0, dy: int = 0, data: int = 0) -> None:
        mi = MOUSEINPUT(dx=dx, dy=dy, mouseData=data, dwFlags=flags, time=0, dwExtraInfo=0)
        inp = (INPUT * 1)(INPUT(type=INPUT_MOUSE, u=_INPUTUNION(mi=mi)))
        if _u.SendInput(1, inp, ctypes.sizeof(INPUT)) != 1:
            raise OSError("SendInput (mouse) was blocked - target app may run as administrator (UIPI)")

    def _virtual_screen() -> tuple[int, int, int, int]:
        g = _u.GetSystemMetrics
        return g(76), g(77), g(78), g(79)  # SM_X/YVIRTUALSCREEN, SM_CX/CYVIRTUALSCREEN

    def cursor_pos() -> tuple[int, int]:
        pt = wintypes.POINT()
        _u.GetCursorPos(ctypes.byref(pt))
        return pt.x, pt.y

    def primary_size() -> tuple[int, int]:
        return _u.GetSystemMetrics(0), _u.GetSystemMetrics(1)

    def move_to(x: int, y: int) -> None:
        """Real move event to (x, y), then guarantee the exact pixel."""
        vx, vy, vw, vh = _virtual_screen()
        nx, ny = normalized(x, y, vx, vy, vw, vh)
        _send(MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK, nx, ny)
        if cursor_pos() != (x, y):
            _u.SetCursorPos(int(x), int(y))

    def glide(x1: int, y1: int, x2: int, y2: int, duration: float, steps: int | None = None) -> None:
        steps = steps or max(8, int(duration / 0.015))
        for i in range(1, steps + 1):
            t = i / steps
            move_to(round(x1 + (x2 - x1) * t), round(y1 + (y2 - y1) * t))
            time.sleep(duration / steps)

    def button(name: str, down: bool) -> None:
        _send(BUTTON_FLAGS[name][0 if down else 1])

    def click(x: int, y: int, name: str = "left", clicks: int = 1, interval: float = 0.06) -> None:
        move_to(x, y)
        time.sleep(0.02)
        for i in range(clicks):
            button(name, True)
            button(name, False)
            if i < clicks - 1:
                time.sleep(interval)  # well inside the double-click time (default 500 ms)

    def drag(x1: int, y1: int, x2: int, y2: int, duration: float = 0.5, hold: float = 0.15) -> None:
        """Press at start, move in many small real steps, pause on the target (lets drop targets
        such as Explorer folders react), release."""
        move_to(x1, y1)
        time.sleep(0.05)
        button("left", True)
        time.sleep(hold)
        glide(x1, y1, x2, y2, duration)
        move_to(x2, y2)
        time.sleep(hold)
        button("left", False)

    def scroll(notches: int, x: int | None = None, y: int | None = None, horizontal: bool = False) -> None:
        """notches > 0 = up (or right if horizontal), matching pyautogui's sign convention."""
        if x is not None and y is not None:
            move_to(x, y)
            time.sleep(0.03)
        flag = MOUSEEVENTF_HWHEEL if horizontal else MOUSEEVENTF_WHEEL
        for d in wheel_data(notches):
            _send(flag, data=d)
            time.sleep(0.03)
