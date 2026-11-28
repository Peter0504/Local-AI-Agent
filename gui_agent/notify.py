"""Tell the user a run is over, even when the terminal is hidden behind the windows the agent used.

    term = remember_terminal()            # at start: the window the user typed the command in
    ...                                   # the agent works in other windows
    notify_finished(term, ok=True)        # at the end: sound + terminal back in front + taskbar flash

Windows built-ins only (winsound, user32) - no extra package, nothing leaves the machine.
The terminal is remembered as "the foreground window at start" rather than GetConsoleWindow(): in
Windows Terminal (Win11's default) GetConsoleWindow returns a hidden pseudo window.
"""
from __future__ import annotations

import sys

FLASHW_ALL, FLASHW_TIMERNOFG = 0x3, 0xC          # caption + taskbar button, until it is in front


def remember_terminal() -> int | None:
    if sys.platform != "win32":
        return None
    import ctypes

    return int(ctypes.windll.user32.GetForegroundWindow() or 0) or None


def _beep(ok: bool) -> None:
    import winsound

    winsound.MessageBeep(winsound.MB_OK if ok else winsound.MB_ICONHAND)


def _flash(hwnd: int) -> None:
    import ctypes
    from ctypes import wintypes

    class FLASHWINFO(ctypes.Structure):
        _fields_ = [("cbSize", wintypes.UINT), ("hwnd", wintypes.HWND), ("dwFlags", wintypes.DWORD),
                    ("uCount", wintypes.UINT), ("dwTimeout", wintypes.DWORD)]

    info = FLASHWINFO(ctypes.sizeof(FLASHWINFO), hwnd, FLASHW_ALL | FLASHW_TIMERNOFG, 0, 0)
    ctypes.windll.user32.FlashWindowEx(ctypes.byref(info))


def _activate(hwnd: int) -> None:
    from .perception.window import activate_window

    activate_window(hwnd)


def notify_finished(hwnd: int | None, ok: bool, beep=None, activate=None, flash=None) -> list[str]:
    """Sound, terminal to the front, taskbar flash. Each part is best-effort: one failing (e.g.
    Windows refusing the focus change) never hides the others. Returns what was done (for logs/tests)."""
    if sys.platform != "win32" and beep is None:
        return []
    beep, activate, flash = beep or _beep, activate or _activate, flash or _flash
    done = []
    for name, fn, arg in (("beep", beep, ok), ("activate", activate, hwnd), ("flash", flash, hwnd)):
        if name != "beep" and not hwnd:
            continue
        try:
            fn(arg)
            done.append(name)
        except Exception:  # noqa: BLE001  a notification must never turn a result into a crash
            pass
    return done
