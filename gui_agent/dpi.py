"""Process DPI awareness — must be set BEFORE pyautogui / mss / uiautomation touch Windows.

Why this matters for precision:
  A process's DPI awareness can be set only once; the first library to call it wins.
    * pyautogui calls SetProcessDPIAware() at IMPORT  -> "system aware"
    * mss calls SetProcessDpiAwareness(2) at first use -> "per-monitor aware"
    * uiautomation sets per-monitor at import
  So the mode used to depend on import order. In "system aware" mode, Windows silently
  rescales coordinates on any monitor whose scaling differs from the primary one, and
  clicks drift there. We set Per-Monitor V2 first (gui_agent/__init__.py calls this), so
  screenshots, UIA rectangles, cursor positions and clicks are all in the same physical pixels.
"""
from __future__ import annotations

import sys

_DONE = False
AWARENESS_NAMES = {0: "unaware", 1: "system", 2: "per-monitor"}


def ensure_dpi_awareness() -> str:
    """Set Per-Monitor-V2 awareness if nothing has set awareness yet. Returns the mode in effect."""
    global _DONE
    if sys.platform != "win32":
        return "n/a"
    if not _DONE:
        _DONE = True
        import ctypes

        try:  # Windows 10 1703+: per-monitor v2 (also scales dialogs/non-client areas correctly)
            ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
        except (AttributeError, OSError):
            try:  # Windows 8.1+
                ctypes.windll.shcore.SetProcessDpiAwareness(2)
            except (AttributeError, OSError):
                try:
                    ctypes.windll.user32.SetProcessDPIAware()
                except (AttributeError, OSError):
                    pass
    return current_dpi_awareness()


def current_dpi_awareness() -> str:
    """'per-monitor-v2' | 'per-monitor' | 'system' | 'unaware' | 'unknown' | 'n/a'."""
    if sys.platform != "win32":
        return "n/a"
    import ctypes

    u = ctypes.windll.user32
    try:
        u.GetThreadDpiAwarenessContext.restype = ctypes.c_void_p
        ctx = u.GetThreadDpiAwarenessContext()
        u.AreDpiAwarenessContextsEqual.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        if u.AreDpiAwarenessContextsEqual(ctx, ctypes.c_void_p(-4)):
            return "per-monitor-v2"
        u.GetAwarenessFromDpiAwarenessContext.argtypes = [ctypes.c_void_p]
        return AWARENESS_NAMES.get(u.GetAwarenessFromDpiAwarenessContext(ctx), "unknown")
    except (AttributeError, OSError):
        return "unknown"


def window_scale_percent(hwnd: int) -> int | None:
    """Scaling of the monitor a window is on (100, 125, 150...), Windows 10 1607+."""
    if sys.platform != "win32":
        return None
    import ctypes

    try:
        dpi = ctypes.windll.user32.GetDpiForWindow(hwnd)
        return round(dpi * 100 / 96) if dpi else None
    except (AttributeError, OSError):
        return None
