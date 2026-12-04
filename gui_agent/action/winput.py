"""Windows text input that bypasses the IME, plus clipboard helpers.

Why not pyautogui.write / pynput for text?
  Both send ordinary VIRTUAL-KEY presses for any character that exists on the keyboard layout
  (all ASCII). With a Chinese IME in Chinese mode, those key presses go into the pinyin
  composition window: typing "hello" may produce candidates instead of "hello".
  KEYEVENTF_UNICODE sends the character itself (WM_CHAR), which the IME does not intercept.
"""
from __future__ import annotations

import ctypes
import sys
import time

if sys.platform == "win32":
    from ctypes import wintypes

    ULONG_PTR = ctypes.c_size_t

    class MOUSEINPUT(ctypes.Structure):
        _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("mouseData", wintypes.DWORD),
                    ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD), ("dwExtraInfo", ULONG_PTR)]

    class KEYBDINPUT(ctypes.Structure):
        _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD), ("dwFlags", wintypes.DWORD),
                    ("time", wintypes.DWORD), ("dwExtraInfo", ULONG_PTR)]

    class HARDWAREINPUT(ctypes.Structure):
        _fields_ = [("uMsg", wintypes.DWORD), ("wParamL", wintypes.WORD), ("wParamH", wintypes.WORD)]

    class _INPUTUNION(ctypes.Union):
        _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]

    class INPUT(ctypes.Structure):
        _fields_ = [("type", wintypes.DWORD), ("u", _INPUTUNION)]

    INPUT_KEYBOARD = 1
    KEYEVENTF_KEYUP = 0x0002
    KEYEVENTF_UNICODE = 0x0004
    VK_RETURN, VK_TAB = 0x0D, 0x09

    _user32 = ctypes.windll.user32
    _kernel32 = ctypes.windll.kernel32
    _user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int]
    _user32.SendInput.restype = wintypes.UINT


def utf16_units(text: str) -> list[int]:
    """UTF-16 code units (characters outside the BMP, e.g. emoji, become surrogate pairs)."""
    data = text.encode("utf-16-le")
    return [data[i] | (data[i + 1] << 8) for i in range(0, len(data), 2)]


def plan_keystrokes(text: str) -> list[tuple[str, int]]:
    """[('vk', VK_RETURN) | ('unicode', code_unit), ...]  — pure, testable."""
    out = []
    for ch in text.replace("\r\n", "\n").replace("\r", "\n"):
        if ch == "\n":
            out.append(("vk", 0x0D))
        elif ch == "\t":
            out.append(("vk", 0x09))
        else:
            out += [("unicode", u) for u in utf16_units(ch)]
    return out


def send_unicode_text(text: str, char_delay: float = 0.002) -> None:
    """Type `text` exactly, regardless of keyboard layout or IME state."""
    for kind, code in plan_keystrokes(text):
        if kind == "vk":
            down = KEYBDINPUT(wVk=code, wScan=0, dwFlags=0, time=0, dwExtraInfo=0)
            up = KEYBDINPUT(wVk=code, wScan=0, dwFlags=KEYEVENTF_KEYUP, time=0, dwExtraInfo=0)
        else:
            down = KEYBDINPUT(wVk=0, wScan=code, dwFlags=KEYEVENTF_UNICODE, time=0, dwExtraInfo=0)
            up = KEYBDINPUT(wVk=0, wScan=code, dwFlags=KEYEVENTF_UNICODE | KEYEVENTF_KEYUP, time=0, dwExtraInfo=0)
        arr = (INPUT * 2)(INPUT(type=INPUT_KEYBOARD, u=_INPUTUNION(ki=down)),
                          INPUT(type=INPUT_KEYBOARD, u=_INPUTUNION(ki=up)))
        sent = _user32.SendInput(2, arr, ctypes.sizeof(INPUT))
        if sent != 2:
            raise OSError(f"SendInput sent {sent}/2 events (blocked by UIPI? target app runs as admin?)")
        if char_delay:
            time.sleep(char_delay)


# ------------------------------------------------------------------ clipboard
CF_UNICODETEXT = 13
GMEM_MOVEABLE = 0x0002


def _clip_api():
    u, k = _user32, _kernel32
    u.OpenClipboard.argtypes = [wintypes.HWND]
    u.GetClipboardData.argtypes = [wintypes.UINT]
    u.GetClipboardData.restype = wintypes.HANDLE
    u.SetClipboardData.argtypes = [wintypes.UINT, wintypes.HANDLE]
    u.SetClipboardData.restype = wintypes.HANDLE
    k.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
    k.GlobalAlloc.restype = wintypes.HGLOBAL
    k.GlobalLock.argtypes = [wintypes.HGLOBAL]
    k.GlobalLock.restype = ctypes.c_void_p
    k.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
    return u, k


def _open_clipboard(u, tries: int = 10) -> None:
    for _ in range(tries):  # another app may hold it briefly
        if u.OpenClipboard(None):
            return
        time.sleep(0.05)
    raise OSError("could not open the clipboard")


def get_clipboard_text() -> str | None:
    u, k = _clip_api()
    _open_clipboard(u)
    try:
        h = u.GetClipboardData(CF_UNICODETEXT)
        if not h:
            return None
        p = k.GlobalLock(h)
        try:
            return ctypes.wstring_at(p) if p else None
        finally:
            k.GlobalUnlock(h)
    finally:
        u.CloseClipboard()


def clipboard_has_non_text() -> bool:
    """True if the clipboard holds something but no Unicode text (we can only restore text)."""
    u, _ = _clip_api()
    return bool(u.CountClipboardFormats()) and not u.IsClipboardFormatAvailable(CF_UNICODETEXT)


CF_LOCALE = 16


def _global_copy(k, raw: bytes):
    h = k.GlobalAlloc(GMEM_MOVEABLE, len(raw))
    if not h:
        raise OSError("GlobalAlloc failed")
    p = k.GlobalLock(h)
    ctypes.memmove(p, raw, len(raw))
    k.GlobalUnlock(h)
    return h


def clipboard_bytes(text: str) -> bytes:
    """CF_UNICODETEXT payload: NUL-terminated UTF-16-LE (emoji become surrogate pairs)."""
    return (text + "\0").encode("utf-16-le", errors="surrogatepass")


def set_clipboard_text(text: str) -> None:
    """Put Unicode text on the clipboard, tagged with the SYSTEM locale.

    Apps that read the ANSI format (CF_TEXT) get it converted by Windows using CF_LOCALE.
    Without it, Windows uses the keyboard layout active right now: with the ENG layout on a
    Chinese system, Chinese became '??' (measured). The system locale matches the ANSI code
    page every app on this machine uses (936 on Chinese Windows).
    """
    u, k = _clip_api()
    h_text = _global_copy(k, clipboard_bytes(text))
    lcid = ctypes.windll.kernel32.GetSystemDefaultLCID()
    h_loc = _global_copy(k, int(lcid).to_bytes(4, "little"))
    _open_clipboard(u)
    try:
        u.EmptyClipboard()
        if not u.SetClipboardData(CF_UNICODETEXT, h_text):
            raise OSError("SetClipboardData failed")
        u.SetClipboardData(CF_LOCALE, h_loc)  # best effort; text is already there
    finally:
        u.CloseClipboard()


def set_clipboard_files(paths: list[str]) -> None:
    """Files on the clipboard like Explorer's Ctrl+C (CF_HDROP + "Preferred DropEffect" = copy), so a
    Ctrl+V in a chat attaches them. Replaces what was on the clipboard."""
    from .system import dropfiles_bytes

    u, k = _clip_api()
    u.RegisterClipboardFormatW.argtypes = [wintypes.LPCWSTR]
    u.RegisterClipboardFormatW.restype = wintypes.UINT
    h_drop = _global_copy(k, dropfiles_bytes(paths))
    h_effect = _global_copy(k, (1).to_bytes(4, "little"))          # DROPEFFECT_COPY, never "move"
    effect = u.RegisterClipboardFormatW("Preferred DropEffect")
    _open_clipboard(u)
    try:
        u.EmptyClipboard()
        if not u.SetClipboardData(15, h_drop):                       # CF_HDROP
            raise OSError("SetClipboardData(CF_HDROP) failed")
        u.SetClipboardData(effect, h_effect)
    finally:
        u.CloseClipboard()


def ime_state(hwnd: int | None = None) -> dict:
    """Best-effort: keyboard layout language + whether the IME is in native (Chinese) mode."""
    imm = ctypes.windll.imm32
    hwnd = hwnd or _user32.GetForegroundWindow()
    tid = _user32.GetWindowThreadProcessId(hwnd, None)
    hkl = _user32.GetKeyboardLayout(tid)
    lang = hkl & 0xFFFF
    imm.ImmGetDefaultIMEWnd.argtypes = [wintypes.HWND]
    imm.ImmGetDefaultIMEWnd.restype = wintypes.HWND
    ime_wnd = imm.ImmGetDefaultIMEWnd(hwnd)
    _user32.SendMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    _user32.SendMessageW.restype = ctypes.c_ssize_t
    WM_IME_CONTROL, IMC_GETOPENSTATUS, IMC_GETCONVERSIONMODE = 0x283, 0x5, 0x1
    opened = bool(_user32.SendMessageW(ime_wnd, WM_IME_CONTROL, IMC_GETOPENSTATUS, 0)) if ime_wnd else False
    conv = _user32.SendMessageW(ime_wnd, WM_IME_CONTROL, IMC_GETCONVERSIONMODE, 0) if ime_wnd else 0
    return {"layout": f"0x{lang:04x}", "chinese_layout": lang == 0x0804, "ime_open": opened,
            "native_mode": bool(conv & 1)}
