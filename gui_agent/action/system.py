"""System channel (Week 3): do things WITHOUT reading the screen - no OCR, no coordinates.

    open_file  open a document with its default program (like double-clicking it in Explorer)
    open_url   open a web address in the default browser (like typing it into the address bar)
    close_app  close an allow-listed app's windows normally (like clicking X: a "save?" question
               still appears and is left to the model / user)
    attach_file put a document on the clipboard AS A FILE (like Ctrl+C in Explorer) and Ctrl+V it into
               the window in front - e.g. a WeChat chat - instead of clicking through a file dialog

Each one replaces a GUI action that only needed the screen to FIND something (the file in a list, the
X button). What the task is ABOUT still happens in the app's UI: there is deliberately no
"write file" - "type 你好 in Notepad and save it" must use Notepad, and writing files directly could
overwrite a user's file.

Safety (resolve_file / check_url here, SafetyGuard again right before execution):
  - a file is looked up by NAME only in the configured folders (desktop, documents, test files),
    never in subfolders; a path the model writes must lie directly in one of them
  - only document extensions (config system.open_extensions); programs / scripts / shortcuts never
  - URLs: http / https only
"""
from __future__ import annotations

import ntpath
import os
import re
import struct
import time
from urllib.parse import urlparse

# never opened, whatever the config says (SafetyGuard checks this list too)
EXECUTABLE_EXTENSIONS = {".exe", ".com", ".bat", ".cmd", ".ps1", ".psm1", ".vbs", ".vbe", ".js", ".jse",
                         ".wsf", ".wsh", ".msi", ".msp", ".scr", ".lnk", ".url", ".reg", ".hta", ".cpl",
                         ".dll", ".jar", ".py", ".pyw", ".sh", ".appref-ms"}


def roots_from_config(sys_cfg: dict, known_folders: dict, project_root: str, key_name: str = "open_roots") -> list[str]:
    """config system.open_roots (or attach_roots) -> absolute folders. 'desktop' / 'documents' /
    'downloads' = this user's folders (read from Windows: the Desktop may be on OneDrive); other entries
    relative to the project."""
    out, seen = [], set()
    for r in (sys_cfg or {}).get(key_name) or []:
        key = str(r).lower()
        if key in ("desktop", "documents", "downloads"):
            p = (known_folders or {}).get(key.capitalize())
        else:
            p = r if os.path.isabs(r) else os.path.join(project_root, r)
        if not p:
            continue
        p = os.path.normpath(p)
        # compare NORMALISED and case-folded: measured on Windows, "C:/x" and "C:\x" (the same folder)
        # were both kept -> every file in it was "in several folders" and open_file refused it
        k = os.path.normcase(p)
        if k not in seen:
            seen.add(k)
            out.append(p)
    return out


def _ext(name: str) -> str:
    return ntpath.splitext(name)[1].lower()


def resolve_file(name: str, roots: list[str], extensions, exists=os.path.isfile) -> tuple[str | None, str | None]:
    """(path, None) or (None, reason). `name` = a file name ("项目说明.txt") or a full path."""
    name = (name or "").strip().strip("\"'")
    if not name:
        return None, "open_file needs the file name in 'text'"
    ext = _ext(name)
    if ext in EXECUTABLE_EXTENSIONS:
        return None, f"{ext} files are programs or shortcuts - open_file only opens documents"
    allowed = {e.lower() for e in extensions or []}
    if ext not in allowed:
        return None, f"open_file opens only {', '.join(sorted(allowed))} files (not {ext or 'no extension'})"
    if ntpath.isabs(name) or os.path.isabs(name):
        folder = os.path.normcase(os.path.normpath(ntpath.dirname(name)))
        if folder not in {os.path.normcase(r) for r in roots}:
            return None, f"{name!r} is not directly in an allowed folder ({'; '.join(roots)})"
        return (name, None) if exists(name) else (None, f"no file {name!r}")
    if ntpath.basename(name) != name:
        return None, "give a file name or a full path, not a relative path"
    hits = [os.path.join(r, name) for r in roots if exists(os.path.join(r, name))]
    if not hits:
        return None, f"no file {name!r} in {'; '.join(roots)} - open it from the screen instead"
    if len(hits) > 1:
        return None, f"{name!r} exists in several folders ({'; '.join(hits)}) - give the full path"
    return hits[0], None


SKIP_DIRS = {"node_modules", "__pycache__", "appdata", "site-packages", "$recycle.bin", "windows"}


def find_file(name: str, roots: list[str], extensions, depth: int = 4, seconds: float = 2.0,
              walk=os.walk, clock=time.perf_counter) -> tuple[str | None, str | None, list[str]]:
    """(path, None, []) | (None, reason, []) | (None, reason, candidates) when several files match.
    Unlike resolve_file it also looks in SUBFOLDERS (up to `depth` levels, at most `seconds`), and a
    name without extension matches any allowed type ("周报" -> 周报.docx). Several matches are never
    guessed - the user chooses (a wrong file sent is worse than none). Hidden / system folders skipped."""
    name = (name or "").strip().strip("\"'")
    if not name:
        return None, "attach_file needs the file name in 'text'", []
    allowed = {e.lower() for e in extensions or []}
    ext = _ext(name)
    if ext in EXECUTABLE_EXTENSIONS:
        return None, f"{ext} files are programs or shortcuts - never sent", []
    if ext and ext not in allowed:
        ext = ""                              # "v1.2 草稿" - a dot in the name, not an extension
    norm_roots = [os.path.normcase(os.path.normpath(r)) for r in roots]
    if ntpath.isabs(name) or os.path.isabs(name):
        full = os.path.normcase(os.path.normpath(name))
        if not any(full == r or full.startswith(r + os.sep) for r in norm_roots):
            return None, f"{name!r} is not in an allowed folder ({'; '.join(roots)})", []
        if _ext(name) not in allowed:
            return None, f"only {', '.join(sorted(allowed))} files can be sent", []
        return (name, None, []) if os.path.isfile(name) else (None, f"no file {name!r}", [])
    if ntpath.basename(name) != name or os.path.basename(name) != name:
        return None, "give a file name or a full path, not a relative path", []
    want = name.lower()
    hits, seen, cut = [], set(), []
    for folder, f in _files(roots, depth, seconds, walk, clock, cut):
        low = f.lower()
        ok = low == want if ext else (os.path.splitext(low)[0] == want and _ext(low) in allowed)
        if ok and _ext(low) in allowed:
            p = os.path.join(folder, f)
            k = os.path.normcase(os.path.normpath(p))
            if k not in seen:
                seen.add(k)
                hits.append(p)
    where = f"{'; '.join(roots)} (and subfolders, {depth} levels)"
    if not hits:
        more = f" - searched only {seconds:g} s, not everything" if cut else ""
        return None, f"no file {name!r} in {where}{more}", []
    if len(hits) > 1:
        return None, f"several files match {name!r} - which one?", hits[:10]
    return hits[0], None, []


def _files(roots, depth, seconds, walk, clock, cut: list):
    """(folder, file name) of every file in `roots` and their subfolders (up to `depth` levels, at most
    `seconds` in all; hidden / system folders skipped). `cut` gets True appended when time ran out."""
    t0 = clock()
    for root in roots:
        base_depth = os.path.normpath(root).count(os.sep)
        for folder, dirs, files in walk(root):
            if clock() - t0 > seconds:
                cut.append(True)
                break
            if os.path.normpath(folder).count(os.sep) - base_depth >= depth:
                dirs[:] = []
            dirs[:] = [d for d in dirs if not d.startswith((".", "$", "~")) and d.lower() not in SKIP_DIRS]
            for f in files:
                yield folder, f


def file_variants(name: str, extensions) -> list[str]:
    """The name as written, then as the file name it most likely means: "Guide SOP PDF" / "Guide SOP的pdf
    文件" / "周报 docx" -> "Guide SOP.pdf", "周报.docx" (the planner is asked for the extension, but a
    small model may write the type as a word)."""
    name = (name or "").strip().strip("\"'“”「」《》")
    out = [name]
    exts = sorted({e.lower().lstrip(".") for e in extensions or []}, key=len, reverse=True)
    base = re.sub(r"\s*(文件|file)$", "", name, flags=re.I)
    for e in exts:
        m = re.match(r"^(.*?[^.\s])\s*(?:的|这个|个)?\s*" + re.escape(e) + r"$", base, re.I)   # not "x.pdf" itself
        if m and m.group(1).strip():
            out.append(f"{m.group(1).strip()}.{e}")
            break
    if base != name:
        out.append(base)
    return list(dict.fromkeys(out))


def dropfiles_bytes(paths: list[str]) -> bytes:
    """CF_HDROP clipboard data = what Explorer puts there on Ctrl+C: a DROPFILES header (offset 20 to
    the list, no point, not non-client, WIDE chars) + the paths in UTF-16, each ending in \\0, then \\0."""
    return struct.pack("<IiiII", 20, 0, 0, 0, 1) + ("\0".join(paths) + "\0\0").encode("utf-16-le")


def check_url(url: str, schemes) -> str | None:
    """None if the URL may be opened, else the reason."""
    u = urlparse((url or "").strip())
    if u.scheme.lower() not in {s.lower() for s in schemes or []}:
        return f"open_url opens only {', '.join(schemes)} addresses (got {u.scheme or 'no scheme'!r})"
    if not u.netloc:
        return f"{url!r} has no host"
    return None


class SystemOps:
    """Executes ALREADY checked system actions. Injected functions keep it testable off Windows."""

    def __init__(self, start=None, windows=None, close=None, clip_files=None):
        self.start = start                     # None = os.startfile, looked up when used (Windows only)
        self._windows, self._close = windows, close
        self._clip_files = clip_files

    def copy_file(self, path: str) -> None:
        """The file onto the clipboard AS A FILE (Explorer's Ctrl+C) - not its content."""
        if self._clip_files is None:
            from .winput import set_clipboard_files

            self._clip_files = set_clipboard_files
        self._clip_files([path])

    def open(self, target: str) -> None:
        (self.start or os.startfile)(target)                       # type: ignore[attr-defined]  (Windows)

    def close_app(self, processes) -> int:
        """WM_CLOSE to every window of these processes (= clicking X). Returns how many."""
        if self._windows is None:
            from ..perception.window import close_window, open_windows

            self._windows, self._close = open_windows, close_window
        procs = {p.lower() for p in processes}
        ws = [w for w in self._windows() if (w.get("process") or "").lower() in procs]
        for w in ws:
            self._close(w["hwnd"])
        return len(ws)
