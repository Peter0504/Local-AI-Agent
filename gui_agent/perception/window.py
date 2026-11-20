"""Foreground-window geometry.

Returns {left, top, width, height, title} in OS coordinates, or None.

Windows: implemented with ctypes (no extra dependency).
macOS / Linux: TODO for you if you test there — see the hints in each branch.
"""
from __future__ import annotations

import platform


def get_active_window() -> dict | None:
    system = platform.system()
    if system == "Windows":
        return _active_window_windows()
    if system == "Darwin":
        # TODO(optional): pip install pyobjc-framework-Quartz, then use
        # CGWindowListCopyWindowInfo(kCGWindowListOptionOnScreenOnly, ...) and take the
        # first entry with kCGWindowLayer == 0 -> kCGWindowBounds.
        raise NotImplementedError("active-window capture not implemented on macOS yet")
    # TODO(optional): Linux/X11 -> `xdotool getactivewindow getwindowgeometry --shell`
    raise NotImplementedError(f"active-window capture not implemented on {system} yet")


def _win_info(hwnd) -> dict | None:
    """Geometry + title of one window handle (Windows)."""
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    rect = wintypes.RECT()
    # Prefer DWM "extended frame bounds": GetWindowRect includes the invisible ~8 px
    # resize border on Windows 10/11, which would add a strip of desktop to the capture.
    try:
        DWMWA_EXTENDED_FRAME_BOUNDS = 9
        hr = ctypes.windll.dwmapi.DwmGetWindowAttribute(
            wintypes.HWND(hwnd), DWMWA_EXTENDED_FRAME_BOUNDS, ctypes.byref(rect), ctypes.sizeof(rect)
        )
        if hr != 0:
            raise OSError(hr)
    except (OSError, AttributeError):
        user32.GetWindowRect(hwnd, ctypes.byref(rect))

    length = user32.GetWindowTextLengthW(hwnd)
    buf = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(hwnd, buf, length + 1)

    w, h = rect.right - rect.left, rect.bottom - rect.top
    if w <= 0 or h <= 0:  # minimised windows report a -32000 rect
        return None
    return {"left": rect.left, "top": rect.top, "width": w, "height": h, "title": buf.value, "hwnd": hwnd}


def _active_window_windows() -> dict | None:
    import ctypes

    hwnd = ctypes.windll.user32.GetForegroundWindow()
    return _win_info(hwnd) if hwnd else None


def _require_windows():
    if platform.system() != "Windows":
        raise NotImplementedError("window search/activation is implemented for Windows only")


def find_windows(title_contains: str) -> list[dict]:
    """Visible top-level windows whose title contains `title_contains` (case-insensitive)."""
    _require_windows()
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    needle = title_contains.lower()
    found = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def _cb(hwnd, _lparam):
        if user32.IsWindowVisible(hwnd) and user32.GetWindowTextLengthW(hwnd) > 0:
            info = _win_info(hwnd)
            if info and needle in info["title"].lower():
                found.append(info)
        return True

    user32.EnumWindows(_cb, 0)
    return found


def windows_of_process(exe_names: list[str], min_size: int = 200) -> list[dict]:
    """Top-level windows (visible or minimised) owned by any of `exe_names` (case-insensitive).

    Skips tiny helper windows (< min_size px). Minimised windows come back with
    `minimized: True` and no usable rect — call activate_window() first, then _win_info().
    """
    _require_windows()
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    wanted = {n.lower() for n in exe_names}
    found = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def _cb(hwnd, _lparam):
        if not user32.IsWindowVisible(hwnd):
            return True
        exe = process_name(hwnd)
        if exe.lower() not in wanted:
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        if user32.IsIconic(hwnd):
            found.append({"hwnd": hwnd, "title": buf.value, "process": exe, "minimized": True})
            return True
        info = _win_info(hwnd)
        if info and info["width"] >= min_size and info["height"] >= min_size:
            info.update(process=exe, minimized=False)
            found.append(info)
        return True

    user32.EnumWindows(_cb, 0)
    return found


SHELL_CLASSES = {"Progman", "WorkerW", "Shell_TrayWnd", "Shell_SecondaryTrayWnd"}  # desktop + taskbars


def window_class(hwnd) -> str:
    """Win32 class name, e.g. 'CabinetWClass' (Explorer folder), 'Progman' (desktop)."""
    _require_windows()
    import ctypes

    buf = ctypes.create_unicode_buffer(256)
    ctypes.windll.user32.GetClassNameW(hwnd, buf, 256)
    return buf.value


def is_foreground(hwnd) -> bool:
    _require_windows()
    import ctypes

    return int(ctypes.windll.user32.GetForegroundWindow() or 0) == int(hwnd)


def window_info(hwnd) -> dict | None:
    """Public wrapper: geometry + title of a window handle."""
    _require_windows()
    return _win_info(hwnd)


def activate_window(hwnd) -> None:
    """Restore + bring a window to the front so a screen capture shows it unobstructed."""
    _require_windows()
    import ctypes

    user32 = ctypes.windll.user32
    iconic = bool(user32.IsIconic(hwnd))
    if not iconic and int(user32.GetForegroundWindow() or 0) == int(hwnd):
        # Already in front: do NOTHING. The Alt tap below would reach this window itself and close
        # an open menu / put it into menu-bar mode (seen: a second click-text closed the File menu).
        return
    if iconic:
        user32.ShowWindow(hwnd, 9)  # SW_RESTORE
    # Windows refuses SetForegroundWindow from background processes unless a key event just
    # happened. An Alt tap satisfies that rule; it lands on the CURRENT foreground window
    # (e.g. the terminal), not on the target.
    user32.keybd_event(0x12, 0, 0, 0)
    user32.keybd_event(0x12, 0, 2, 0)
    user32.SetForegroundWindow(hwnd)


def close_window(hwnd) -> None:
    """Politely ask a window to close (same as clicking its X)."""
    _require_windows()
    import ctypes

    ctypes.windll.user32.PostMessageW(hwnd, 0x0010, 0, 0)  # WM_CLOSE


def process_name(hwnd) -> str:
    """Executable name of the process owning a window, e.g. 'Weixin.exe' (Windows)."""
    _require_windows()
    import ctypes
    from ctypes import wintypes

    pid = wintypes.DWORD()
    ctypes.windll.user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    h = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
    if not h:
        return ""
    try:
        size = wintypes.DWORD(1024)
        buf = ctypes.create_unicode_buffer(size.value)
        if not ctypes.windll.kernel32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(size)):
            return ""
        return buf.value.replace("/", "\\").rsplit("\\", 1)[-1]
    finally:
        ctypes.windll.kernel32.CloseHandle(h)


def find_windows_by_process(exe_names: set[str] | list[str]) -> list[dict]:
    """Visible top-level windows owned by any of these executables (case-insensitive).
    More reliable than titles: a browser tab can also be called '微信'."""
    wanted = {n.lower() for n in exe_names}
    out = []
    for w in find_windows(""):  # every visible titled window
        try:
            exe = process_name(w["hwnd"])
        except OSError:
            continue
        if exe.lower() in wanted:
            out.append({**w, "exe": exe})
    return out
