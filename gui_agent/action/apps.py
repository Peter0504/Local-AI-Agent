"""Open (or focus) an allowed desktop application and confirm it is ready.

"Open WeChat" is only DONE when all of these hold (that is what open() checks):
  1. a window of the app's process exists      (not just "we double-clicked something")
  2. it is restored and in the foreground       (so screenshots/clicks hit it)
  3. we know its rectangle                      (so perception can capture just that window)
  4. we know its state: ready / login_required  (WeChat needs a phone confirmation to log in,
                                                 which the agent must hand back to a human)

Launch strategy, most to least reliable:
  already running  -> just focus it (never start a second instance)
  shortcut         -> Start-menu / desktop .lnk whose name matches an alias
  command          -> explicit `launch:` in config (e.g. notepad.exe)
  start_search     -> press Win, type the name, Enter (what a person would do; slowest)

Only apps listed in config `apps:` can be opened (NFR-002 allow-list).
"""
from __future__ import annotations

import glob
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Callable

from .safety import SafetyViolation

SHORTCUT_EXTS = (".lnk", ".url", ".appref-ms")
SKIP_WORDS = ("卸载", "uninstall", "help", "帮助", "readme", "官网", "website")


@dataclass
class AppSpec:
    name: str
    aliases: list[str]
    processes: list[str]
    launch: str | None = None
    login_keywords: list[str] = field(default_factory=list)
    login_max_width: int | None = None


@dataclass
class AppOpenResult:
    success: bool
    app: str
    method: str | None = None          # already_running | shortcut | command | start_search
    state: str = "unknown"             # ready | login_required | unknown
    window: dict | None = None
    elapsed: float = 0.0
    error: str | None = None
    launched_from: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def default_shortcut_dirs() -> list[str]:
    env = os.environ.get
    dirs = [
        os.path.join(env("APPDATA", ""), r"Microsoft\Windows\Start Menu\Programs"),
        os.path.join(env("PROGRAMDATA", ""), r"Microsoft\Windows\Start Menu\Programs"),
        os.path.join(env("USERPROFILE", ""), "Desktop"),
        os.path.join(env("PUBLIC", ""), "Desktop"),
    ]
    if env("OneDrive"):  # desktops redirected to OneDrive
        dirs += [os.path.join(env("OneDrive"), "Desktop"), os.path.join(env("OneDrive"), "桌面")]
    return [d for d in dirs if d and os.path.isdir(d)]


def find_shortcut(aliases: list[str], dirs: list[str]) -> str | None:
    """Best shortcut for an app: exact name match beats 'name contains alias'."""
    best, best_score = None, 0
    for d in dirs:
        for path in glob.glob(os.path.join(d, "**", "*"), recursive=True):
            stem, ext = os.path.splitext(os.path.basename(path))
            if ext.lower() not in SHORTCUT_EXTS:
                continue
            low = stem.lower()
            if any(w in low for w in SKIP_WORDS):
                continue
            for a in aliases:
                al = a.lower()
                score = 3 if low == al else 2 if low.startswith(al) else 1 if al in low else 0
                if score > best_score:
                    best, best_score = path, score
    return best


# "打开浏览器" names no browser: these words mean the user's DEFAULT browser (Windows setting).
def known_folders() -> dict[str, str]:
    """{"Desktop": path, "Documents": path} of THIS user, read from Windows (the Desktop may be
    redirected to OneDrive). Given to the model so "save to the desktop" = one typed path instead of
    clicking through the Save dialog (measured: it ended in drive C and a Steam folder, 15 steps)."""
    import sys

    if sys.platform != "win32":
        return {}
    import ctypes

    out = {}
    for name, csidl in (("Desktop", 0x10), ("Documents", 0x05)):
        buf = ctypes.create_unicode_buffer(260)
        if ctypes.windll.shell32.SHGetFolderPathW(0, csidl, 0, 0, buf) == 0:
            out[name] = buf.value
    downloads = _downloads_folder()
    if downloads:
        out["Downloads"] = downloads
    return out


def _downloads_folder() -> str | None:
    """Downloads has no CSIDL: SHGetKnownFolderPath(FOLDERID_Downloads); it may be moved to another drive."""
    import ctypes
    import os
    import uuid
    from ctypes import wintypes

    guid = (ctypes.c_byte * 16).from_buffer_copy(uuid.UUID("374DE290-123F-4565-9164-39C4925E467B").bytes_le)
    out = ctypes.c_wchar_p()
    try:
        if ctypes.windll.shell32.SHGetKnownFolderPath(ctypes.byref(guid), 0, None, ctypes.byref(out)) == 0:
            path = out.value
            ctypes.windll.ole32.CoTaskMemFree(out)
            return path
    except (AttributeError, OSError):
        pass
    p = os.path.join(os.environ.get("USERPROFILE", ""), "Downloads")
    return p if os.path.isdir(p) else None


BROWSER_WORDS = ["浏览器", "默认浏览器", "browser", "web browser", "default browser"]


def default_browser() -> dict | None:
    """The Windows default browser, read live - no browser names stored in the agent:
    {"name": "Microsoft Edge", "exe": "msedge.exe", "path": "C:\\...\\msedge.exe"} or None.
    Same source Windows uses to open a link: the user's https choice (UserChoice ProgId) -> that
    ProgId's open command (program path) and its ApplicationName (display name)."""
    try:
        import winreg
    except ImportError:
        return None
    try:
        key = r"Software\Microsoft\Windows\Shell\Associations\UrlAssociations\https\UserChoice"
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key) as k:
            progid = winreg.QueryValueEx(k, "ProgId")[0]
        with winreg.OpenKey(winreg.HKEY_CLASSES_ROOT, progid + r"\shell\open\command") as k:
            cmd = winreg.QueryValueEx(k, "")[0]
    except OSError:
        return None
    name = ""
    try:
        with winreg.OpenKey(winreg.HKEY_CLASSES_ROOT, progid + r"\Application") as k:
            name = winreg.QueryValueEx(k, "ApplicationName")[0]
    except OSError:
        pass
    return browser_from_command(cmd, name)


def browser_from_command(cmd: str, name: str = "") -> dict | None:
    """'"C:\\Program Files\\...\\chrome.exe" --single-argument %1' -> name / exe / path.
    A name like "@C:\\...dll,-123" is a resource reference, not text: then the program's file name."""
    cmd = (cmd or "").strip()
    import ntpath   # registry paths are always Windows paths (also when the tests run on Linux)

    path = cmd.split('"')[1] if cmd.startswith('"') else (cmd.split() or [""])[0]
    exe = ntpath.basename(path)
    if not exe.lower().endswith(".exe"):
        return None
    if not name or name.startswith("@"):
        name = ntpath.splitext(exe)[0]
    return {"name": name.strip(), "exe": exe, "path": path}


def shortcut_names(spec: "AppSpec") -> list[str]:
    """Aliases to look for in shortcut file names: NOT the generic 浏览器 / browser - those would
    match "QQ浏览器.lnk" and start another browser."""
    return [a for a in spec.aliases if a.lower() not in {w.lower() for w in BROWSER_WORDS}]


def add_default_browser(specs: dict[str, "AppSpec"], info: dict | None) -> str | None:
    """Make the default browser openable as 浏览器 / browser. If the config already lists it (same
    process), that entry gets the words; otherwise an entry is created from the registry data -
    so ANY default browser works without being written in the config. Returns its name."""
    if not info:
        return None
    exe = info["exe"].lower()
    for spec in specs.values():
        if exe in (p.lower() for p in spec.processes):
            spec.aliases += [w for w in BROWSER_WORDS if w not in spec.aliases]
            return spec.name
    spec = AppSpec(info["name"], [info["name"], *BROWSER_WORDS], [info["exe"]], launch=info["path"])
    specs[spec.name] = spec
    return spec.name


class AppLauncher:
    def __init__(
        self,
        specs: dict[str, AppSpec],
        find_windows: Callable[[list[str]], list[dict]],
        activate: Callable[[int], None],
        window_info: Callable[[int], dict | None],
        start: Callable[[str], None] = None,
        start_search: Callable[[str], None] | None = None,
        check_state: Callable[[AppSpec, dict], str] | None = None,
        shortcut_dirs: list[str] | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.time,
    ):
        self.specs = specs
        self.find_windows = find_windows
        self.activate = activate
        self.window_info = window_info
        self.start = start or os.startfile  # type: ignore[attr-defined]  (Windows)
        self.start_search = start_search
        self.check_state = check_state
        self.shortcut_dirs = shortcut_dirs if shortcut_dirs is not None else default_shortcut_dirs()
        self.sleep, self.clock = sleep, clock
        self.default_browser: str | None = None       # set by build_launcher (Windows setting)

    def available(self, spec: AppSpec) -> bool:
        """Can this app be opened HERE: running, a launch command, or a shortcut on this PC.
        Only these are offered to the model - it should not pick a browser that is not installed
        (that would end in the Start-menu search fallback, which may search the web)."""
        return bool(self.find_windows(spec.processes) or spec.launch
                    or find_shortcut(shortcut_names(spec), self.shortcut_dirs))

    def available_specs(self) -> list[AppSpec]:
        return [s for s in self.specs.values() if self.available(s)]

    def resolve(self, name: str) -> AppSpec:
        n = name.strip().lower()
        for spec in self.specs.values():
            if n == spec.name.lower() or n in (a.lower() for a in spec.aliases):
                return spec
        raise SafetyViolation(f"app {name!r} is not in the allowed list: {sorted(self.specs)}")

    def _focus_existing(self, spec: AppSpec) -> dict | None:
        wins = self.find_windows(spec.processes)
        if not wins:
            return None
        # prefer a normal (non-minimised) window, the biggest one = the main window
        wins.sort(key=lambda w: (not w.get("minimized"), w.get("width", 0) * w.get("height", 0)), reverse=True)
        hwnd = wins[0]["hwnd"]
        self.activate(hwnd)
        self.sleep(0.6)  # restore animation
        info = self.window_info(hwnd)
        if info:
            info["process"] = wins[0].get("process")
        return info

    def open(self, name: str, timeout: float = 20.0, settle: float = 1.0) -> AppOpenResult:
        t0 = self.clock()
        try:
            spec = self.resolve(name)
        except SafetyViolation as e:
            return AppOpenResult(False, name, error=str(e))
        res = AppOpenResult(False, spec.name)

        win = self._focus_existing(spec)
        if win:
            res.method = "already_running"
        else:
            shortcut = find_shortcut(shortcut_names(spec), self.shortcut_dirs)
            try:
                if shortcut:
                    res.method, res.launched_from = "shortcut", shortcut
                    self.start(shortcut)
                elif spec.launch:
                    res.method, res.launched_from = "command", spec.launch
                    self.start(spec.launch)
                elif self.start_search:
                    res.method, res.launched_from = "start_search", spec.aliases[0]
                    self.start_search(spec.aliases[0])
                else:
                    res.error = f"no shortcut found for {spec.aliases} and no launch command configured"
                    res.elapsed = self.clock() - t0
                    return res
            except OSError as e:
                res.error = f"launch failed: {e}"
                res.elapsed = self.clock() - t0
                return res
            while self.clock() - t0 < timeout:  # wait for its window to appear
                self.sleep(0.5)
                win = self._focus_existing(spec)
                if win:
                    break
        if not win:
            res.error = f"no window of {spec.processes} appeared within {timeout:.0f}s"
            res.elapsed = self.clock() - t0
            return res

        self.sleep(settle)  # first paint after launch / restore
        process = win.get("process")
        win = self.window_info(win["hwnd"]) or win
        # "process" must survive: the agent checks the next screenshot is really THIS program's window.
        # (It was dropped here - so a failed activation, WeChat still in front, was reported as OK.)
        res.window = {k: win[k] for k in ("hwnd", "title", "left", "top", "width", "height") if k in win}
        res.window["process"] = process
        res.state = self.check_state(spec, win) if self.check_state else "unknown"
        res.success = True
        res.elapsed = self.clock() - t0
        return res


def specs_from_config(cfg: dict) -> dict[str, AppSpec]:
    """`apps:` entries that are dicts are app specs; plain values (e.g. wechat_path) are settings."""
    cfg = cfg or {}
    specs = {name: AppSpec(name=name, aliases=d.get("aliases", [name]), processes=d.get("processes", []),
                           launch=d.get("launch"), login_keywords=d.get("login_keywords", []),
                           login_max_width=d.get("login_max_width"))
             for name, d in cfg.items() if isinstance(d, dict)}
    if cfg.get("wechat_path") and "微信" in specs and not specs["微信"].launch:
        specs["微信"].launch = cfg["wechat_path"]  # apps.wechat_path in config/local.yaml
    return specs


def build_launcher(cfg: dict, capturer=None, ocr=None, backend=None) -> AppLauncher:
    """Wire the real Windows implementation."""
    from ..perception.perceiver import find_text
    from ..perception.window import activate_window, window_info, windows_of_process

    def check_state(spec: AppSpec, win: dict) -> str:
        if spec.login_max_width and win.get("width", 10**6) < spec.login_max_width:
            return "login_required"  # e.g. WeChat's small QR-login window
        if not (capturer and ocr and spec.login_keywords):
            return "unknown"
        img, _ = capturer.capture(capturer.clip_region(win))
        items = ocr.recognize(img)
        return "login_required" if any(find_text(items, k, 0.8) for k in spec.login_keywords) else "ready"

    def start_search(text: str) -> None:
        if backend is None:
            raise OSError("no input backend for Start-menu search")
        backend.press("win")
        time.sleep(1.0)
        backend.type_text(text)
        time.sleep(1.5)  # let Windows Search find it
        backend.press("enter")

    specs = specs_from_config(cfg.get("apps", {}))
    browser = add_default_browser(specs, default_browser())
    launcher = AppLauncher(specs, windows_of_process, activate_window, window_info,
                           start_search=start_search, check_state=check_state)
    launcher.default_browser = browser
    return launcher
