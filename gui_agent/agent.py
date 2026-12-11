"""The agent loop (Week 2, task e / FR-204): instruction -> plan -> [perceive -> model -> check -> act]*.

    agent = build_agent(cfg)
    result = agent.run("打开记事本，输入你好，然后保存")
    result.status   # done | needs_user | max_steps | no_progress | stuck | model_errors | model_unreachable |
                    #   action_errors | user_stopped

One perception per step: the effect of step N is checked at the start of step N+1 with that step's
fresh perception (text typed now visible? window changed? anything changed?), written into the
history, and the model sees it as "result" - feedback without a second screenshot or model call.

The plan is a list of PARTS (planning/planner.py), worked through in order; a part only ever moves
ITSELF on. Program parts (send_file, web_search) are done by the program and checked on the screen -
no model step. A generic part is done by the model step by step; it moves on when the model answers
`subtask_done` (checked: the part's app must be in front) or when the program confirms its result (a
message it sent, the app it opened). "done" in the middle of the plan only ends the current part.

Stops: the model says done / needs the user; max_steps; going in circles (the same action 3x with
no visible change, or the same action with the same result 3x within 8 steps = stuck); 3 invalid replies in a row; 3 failed actions in a row; the user (mouse into a screen
corner = fail-safe, or Ctrl+C).
"""
from __future__ import annotations

import logging
import ntpath
import re
import time
from dataclasses import dataclass, field

from PIL import Image

from .action.schema import ActionResult
from .adapters import build_adapters, for_process
from .adapters.base import is_send
from .action.verify import change_ratio
from .perception.types import PerceptionResult, ScreenInfo
from .planning.planner import Part, plan_parts
from .planning.prompt import CLICKS, StepLog, build_step_prompt
from .planning.validate import Decision, _resolve_app, resolve_attach, retry_note, validate_reply, which_file_question

log = logging.getLogger(__name__)


@dataclass
class AgentResult:
    status: str
    message: str = ""
    task: str = ""
    plan: list[str] = field(default_factory=list)
    must_act: bool = True               # DO IT NOW (True) or MAKE SURE (False), from the planner
    steps: int = 0
    seconds: float = 0.0
    history: list[StepLog] = field(default_factory=list)
    session_dir: str | None = None
    choices: list[str] = field(default_factory=list)   # needs_user with a fixed list of answers (files)
    parts: list = field(default_factory=list)          # the plan's parts (planner.Part); plan = their goals

    @property
    def ok(self) -> bool:
        return self.status == "done"


@dataclass
class _Pending:
    """An executed step whose effect is checked with the NEXT perception."""
    desc: str
    expected: str
    decision: Decision
    before: object                  # PerceptionResult the action was decided on
    results: list = field(default_factory=list)
    sent_text: str | None = None    # a chat send: the message it should have sent (verify_send)
    windows: list | None = None     # open windows when the step was decided (None = not known)


def describe(d: Decision) -> str:
    """Short, model-readable description of what was done: 'click mark 7 "保存"', 'type "你好"'."""
    a = d.actions[0] if d.actions else {}
    if d.kind in ("click", "double_click", "right_click", "fill"):
        where = f"mark {d.mark}" if d.mark else f"x,y on {d.target!r}"
        extra = f" text {d.actions[-1].get('text')!r}" if d.kind == "fill" else ""
        return f'{d.kind} {where} "{d.target}"{extra}'
    if d.kind == "type":
        where = f'mark {d.mark} "{d.target}" ' if d.mark else ""
        return f"type {where}{d.actions[-1].get('text')!r}"
    if d.kind == "hotkey":
        return "hotkey " + ("+".join(a.get("keys", [])) or a.get("key", ""))
    if d.kind == "open_app":
        return f"open_app {a.get('app')}"
    if d.kind in ("open_file", "open_url", "close_app", "attach_file"):    # system channel
        return f"{d.kind} {d.target!r}"
    if d.kind == "scroll":
        return f"scroll {'up' if a.get('amount', 0) > 0 else 'down'}"
    return d.kind


_URLISH = re.compile(r"^(https?://|file:///|edge://|chrome://|about:|[\w-]+(\.[\w-]+)+(/|:|$))", re.I)


def page_address(p) -> str | None:
    """A browser's address bar, read through UI Automation (exact text, no OCR): an edit box in the
    top quarter of the window whose content looks like a URL. None for other apps."""
    h = p.image.height
    for e in p.ui_elements:
        v = (e.value or "").strip()
        if e.control_type == "EditControl" and v and e.bbox.y2 <= 0.25 * h and _URLISH.match(v):
            return v
    return None


_SEARCH_PAGE = re.compile(r"(google\.[a-z.]+/search|bing\.com/search|baidu\.com/s\b|search\.yahoo\.com/search|"
                          r"duckduckgo\.com/\?)", re.I)
# A site that asks a PERSON to prove they are one: only the user can pass it -> needs_user, not a failure.
# Measured: Baidu answered the search address with the window "百度安全验证 - Google Chrome".
_VERIFY_PAGE = re.compile(r"安全验证|人机验证|验证码|captcha", re.I)
_NEW_TAB = re.compile(r"^(chrome|edge)://newtab|^about:blank", re.I)


def address_bar(p):
    """The browser's address bar element (UIA edit box in the top quarter) and its content, or None."""
    h = p.image.height
    for e in p.ui_elements:
        if e.control_type != "EditControl" or e.bbox.y2 > 0.25 * h:
            continue
        v = (e.value or "").strip()
        name = (e.name or "").lower()
        if (v and _URLISH.match(v)) or "address" in name or "地址" in name:
            return e
    return None


def browser_adjust(d: Decision, p) -> str | None:
    """Rewrite a browser step so the user's pages stay as they are (the user's rule):
    - the address bar of a page that is open (not a new tab): a NEW tab first (ctrl+t - it has the
      cursor in its address bar), never typing over the open page. Measured: the model clicked the
      address bar of the user's ChatGPT page and searched there - the page was gone.
    - a result link on a search results page: middle click = opened in a new background tab, the
      results page stays. Measured: "打开头两个链接" - link 1 opened in the same tab, link 2 was
      clicked on the stale screen, then Back, then link 1 again; the 2nd link never opened.
    Returns a note for the step log, or None (unchanged)."""
    if not d.ok or not d.point or d.kind not in ("click", "type", "fill"):
        return None
    bar = address_bar(p)
    if bar is None:
        return None
    page = (bar.value or "").strip()
    x, y = d.point
    b = bar.bbox
    if b.x1 <= x <= b.x2 and b.y1 <= y <= b.y2:
        note = _go_to_address(d)
        if not page or _NEW_TAB.match(page):
            return note
        typed = [a for a in d.actions if a.get("action") == "type"]
        d.actions = [{"action": "hotkey", "keys": ["ctrl", "t"]}] + typed
        return "in a NEW tab (ctrl+t) - the page that was open stays" + (f"; {note}" if note else "")
    if d.kind == "click" and _SEARCH_PAGE.search(page) and (d.under or "").startswith("[Hyperlink]"):
        d.actions = [{**d.actions[0], "button": "middle"}]
        return "opened in a NEW background tab (middle click) - this results page stays in front"
    return None


_WEB_ADDRESS = re.compile(r"^(?:https?://|www\.)\S+$|^[\w-]+(?:\.[\w-]+)+(?:/\S*)?$", re.I)


def _go_to_address(d: Decision) -> str | None:
    """A web address typed into the address bar is opened (Enter added). Measured (accept A08, 3/3):
    "https://example.com" typed, no Enter - the tab stayed "New Tab", the model saw the address in
    the bar and said done."""
    for a in d.actions:
        text = a.get("text") or ""
        if a.get("action") == "type" and not text.endswith("\n") and _WEB_ADDRESS.match(text.strip()):
            a["text"] = text.strip() + "\n"
            return "Enter added: the address is opened"
    return None


_OPEN_WORDS = re.compile(r"已经|已|打开|启动|运行|并且|并|且|在|最前面|最前|前台|前面|显示|窗口|浏览器|"
                         r"\b(is|are|open|opened|and|in|the|front|window|browser|running|shown)\b", re.I)


def only_open(subtask: str, names: list[str]) -> bool:
    """Is this subtask ONLY "<app> is open and in front" (e.g. "Chrome 浏览器已打开并在最前面")? Then an
    open_app of that app, verified on the screen, reaches it. Measured: the model never said
    subtask_done for it - 8 steps on it, NO_PROGRESS."""
    s = subtask or ""
    if not any(n.lower() in s.lower() for n in names if n):
        return False
    for n in sorted((n for n in names if n), key=len, reverse=True):
        s = re.sub(re.escape(n), "", s, flags=re.I)
    s = _OPEN_WORDS.sub("", s)
    return not re.sub(r"[\W_]", "", s)


_CLOSE_WORDS = re.compile(r"已经|已|被|关闭|关掉|关上|退出|并且|并|且|窗口|程序|应用|"
                          r"\b(is|are|was|closed|close|quit|exited|and|the|window|app)\b", re.I)


def only_closed(subtask: str, names: list[str]) -> bool:
    """Is this subtask ONLY "<app> is closed" (e.g. "记事本已关闭")?"""
    s = subtask or ""
    if not any(n.lower() in s.lower() for n in names if n) or not re.search(r"关闭|关掉|关上|退出|closed", s, re.I):
        return False
    for n in sorted((n for n in names if n), key=len, reverse=True):
        s = re.sub(re.escape(n), "", s, flags=re.I)
    return not re.sub(r"[\W_]", "", _CLOSE_WORDS.sub("", s))


def closed_problem(subtask: str, names: list[str], windows: list[dict]) -> str | None:
    """"done" for "<app> is closed" while a window of that app is still open: checked by the program, not
    seen by the model. Measured (accept A15, 3/3): the close click brought WeChat to the front; next
    step Notepad was in front again, but the model read the history ("now in front: 微信") and said
    "Notepad is already closed" - it was still open."""
    if not only_closed(subtask, names):
        return None
    left = next((w for w in windows if app_in_front(names, w)), None)
    return (f"{subtask!r} is not reached: the window {left.get('title')!r} is still open. Close it (bring it "
            f"to the front first if needed); the program checks the open windows") if left else None


def app_in_front(names: list[str], window: dict | None) -> bool:
    front = f"{(window or {}).get('title', '')} {(window or {}).get('process', '')}".lower()
    return any(x and x.lower() in front for x in names)


# a file name in a goal: "桌面文件'归档说明_9844.txt'已创建" -> 归档说明_9844.txt (the extension starts with a letter)
_GOAL_FILE = re.compile(r"[^\s'\"“”‘’「」《》<>|:*?/\\，。、；：]+\.[A-Za-z][A-Za-z0-9]{0,4}(?![A-Za-z0-9])")


def goal_files(goal: str, file: str = "") -> list[str]:
    """The file names a subtask is about: its part's file, then every 'name.ext' in its goal text."""
    names = [file.strip()] if (file or "").strip() else []
    goal = re.sub(r"(?:https?://|www\.)\S+", " ", goal or "", flags=re.I)  # "打开 https://example.com": no file
    return names + [m for m in _GOAL_FILE.findall(goal) if m not in names]


def saved_since(names: list[str], folders: list[str], since: float, goal: str = "") -> str | None:
    """Path of a file with one of these names written at/after `since` (this run), directly in one of
    the folders or one level below. When the goal names one of those sub-folders ("保存到文件夹 资料_1"),
    only that sub-folder counts - the same name elsewhere is not the goal."""
    import os

    for root in dict.fromkeys(f for f in folders if f):
        if not os.path.isdir(root):
            continue
        try:
            subs = [os.path.join(root, d) for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))]
        except OSError:
            subs = []
        named = [s for s in subs if os.path.basename(s) in (goal or "")]
        for d in named or [root, *subs]:
            for n in names:
                path = os.path.join(d, n)
                if os.path.isfile(path) and os.path.getmtime(path) >= since - 1:
                    return path
    return None


def file_evidence(names: list[str], window: dict | None, folders: list[str], since: float,
                  goal: str = "") -> str | None:
    """Program evidence that a FILE subtask is reached, whatever window is in front now: the window in
    front IS that file ("项目说明_1.txt - Notepad"; not File Explorer - its title also holds a search
    text), or the file was saved during this run. Measured (accept 1b476c1): A19 2/3 - the file was
    saved and Notepad closed with close_app, but "the text you typed last is not on the screen" and
    "this part is in 记事本, bring it to the front" refused the true completion and made the model
    open Notepad again; A16 1/3 - the file open in Notepad, refused as "this part is in 文件资源管理器"."""
    import os

    title = (window or {}).get("title") or ""
    if ((window or {}).get("process") or "").lower() != "explorer.exe":
        for n in names:      # "*name" = unsaved changes: the window shows them, the file may not hold them
            if re.search(r"(?:^|[\s\\/>])" + re.escape(n) + r"(?=\s|$)", title, re.I) and not unsaved(n, title):
                return f"the window {title!r} is {n!r}"
    path = saved_since(names, folders, since, goal) if names else None
    return f"{os.path.basename(path)!r} was saved during this run" if path else None


def unsaved(name: str, title: str) -> bool:
    """An editor title "*name - App": the document has changes that are not saved yet."""
    return bool(re.search(r"\*\s*" + re.escape(name) + r"(?=\s|$)", title or "", re.I))


_SAVE_GOAL = re.compile(r"保存|另存|存到|存为|\bsaved?\b", re.I)
_OPEN_GOAL = re.compile(r"打开|\bopen(?:ed)?\b", re.I)


def file_goal_problem(goal: str, names: list[str], window: dict | None, windows: list[dict] = ()) -> str | None:
    """"done" for a subtask that names a file, with no program evidence (file_evidence found neither its
    window nor a file saved during this run). Measured (accept fc50438, 3 of 6 overclaims): A04 "...并保存"
    accepted while the title was "*会议记录_1977.txt" (never saved); A03 "销售统计表_6291.csv 已打开"
    accepted on File Explorer's search results for that name (the typed name was on the screen)."""
    if not names:
        return None
    n, title = names[0], (window or {}).get("title") or ""
    if _SAVE_GOAL.search(goal or ""):
        if unsaved(n, title):
            return (f"{n!r} is NOT saved: the title {title!r} starts with '*' (unsaved changes). Save it "
                    f"(ctrl+s), then look at the title again")
        return (f"{n!r} was NOT saved during this run (the program checked the folders). Save it under "
                f"that name first")
    if _OPEN_GOAL.search(goal or ""):
        if any(file_evidence([n], w, [], 0) for w in windows):     # open behind another window: it is open.
            return None                                               # measured: accept 9be5a79, A03 r1 passed so
        return (f"no window shows {n!r} itself: a file list or search results that contain the name do not "
                f"count (the program checks the window titles). Open the file (open_file, or double-click it "
                f"in the file list) and check that its own window comes to the front")
    return None


# a folder a subtask creates: "桌面上已有一个名为 项目归档_1 的文件夹", "桌面已新建文件夹 资料_1"
_FOLDER_NAMES = (re.compile(r"(?:名为|名叫|叫做?|命名为)\s*[“\"'‘「]?([^\s“”\"'‘’「」，。、；]+?)[”\"'’」]?\s*的?(?:文件夹|folder)", re.I),
                 re.compile(r"(?:文件夹|folder)\s*[：:]?\s*[“\"'‘「]?([^\s“”\"'‘’「」，。、；的]+)", re.I))
_FOLDER_GOAL = re.compile(r"新建|创建|建立|建好|已有|存在|\bcreated?\b|\bexists?\b", re.I)
_NOT_A_NAME = re.compile(r"^(?:已|被|新建|创建|建立|里|中|内|下)")


def goal_folder(goal: str) -> str | None:
    """The folder a subtask says exists / was created - None for a subtask about a file (in a folder)."""
    g = goal or ""
    if not _FOLDER_GOAL.search(g) or not re.search(r"文件夹|folder", g, re.I) or goal_files(g):
        return None
    for rx in _FOLDER_NAMES:
        m = rx.search(g)
        if m and len(m.group(1)) >= 2 and not _NOT_A_NAME.match(m.group(1)):
            return m.group(1)
    return None


def folder_on_disk(name: str, roots: list[str]) -> str | None:
    """Path of a folder with this name directly in one of the roots or one level below."""
    import os

    for root in dict.fromkeys(r for r in roots if r):
        if os.path.isdir(os.path.join(root, name)):
            return os.path.join(root, name)
        try:
            subs = [os.path.join(root, d) for d in os.listdir(root)]
        except OSError:
            continue
        for d in subs:
            if os.path.isdir(os.path.join(d, name)):
                return os.path.join(d, name)
    return None


def wrong_app_problem(app: str, names: list[str], window: dict | None) -> str | None:
    """"done" for a part that happens in `app` while another window is in front: nothing on that
    screenshot can show it. Measured: on "搜索栏中输入了…并显示了搜索结果列表" (Chrome) the model looked
    at WeChat and said "the search results are already visible" - DONE, no search had happened."""
    if not app or app_in_front(names, window):
        return None
    return (f"this part of the task is in {app}, but the screenshot shows "
            f"{(window or {}).get('title') or 'no window'!r} - nothing here shows it is done. Bring "
            f"{app} to the front (open_app) and do it")


def _occurrences(texts: list[str], s: str) -> int:
    s = "".join(s.split()).lower()
    return sum("".join(t.split()).lower().count(s) for t in texts) if s else 0


def observe(pending: _Pending, after, change_threshold: float = 0.002, windows: list | None = None) -> str:
    """What the last step visibly did - checked by the program, not claimed by the model.
    windows: the open windows now; with pending.windows they say which window this step CLOSED."""
    bad = [r for r in pending.results if not r.success]
    if bad:
        r = bad[0]
        return ("BLOCKED: " if r.blocked else "FAILED: ") + (r.error or "unknown error")
    d, before = pending.decision, pending.before
    closed = closed_windows(pending.windows, windows)
    if d.kind == "open_app":
        # verified on THIS step's perception, not taken from the launcher's word: is the window the
        # agent now looks at really that app (same program)? In a browser: which page is it on?
        info = (pending.results[-1].info or {}) if pending.results else {}
        app = info.get("app", "")
        if info.get("state") == "login_required":
            return f"{app} is open but needs a human to log in"
        want = ((info.get("window") or {}).get("process") or "").lower()
        now = after.window or {}
        if not now:
            return f"opened {app}, but no window of it is visible"
        if want and (now.get("process") or "").lower() != want:
            return f"opened {app}, but the window in front is {now.get('title')!r} ({now.get('process')})"
        main = (info.get("window") or {}).get("hwnd")
        if main and now.get("hwnd") and now["hwnd"] != main:
            return (f"opened {app}, but ANOTHER window of it is in front: {now.get('title')!r} - a dialog? "
                    f"close it (esc / Cancel) if the task does not need it")
        addr = page_address(after)
        return f"OK: {app} is open and in front (window {now.get('title')!r})" + (f", page {addr}" if addr else "")
    if d.kind in ("type", "fill"):
        typed = typed_key(next((a["text"] for a in reversed(d.actions) if a.get("action") == "type"), ""))
        # + the window evidence (measured: a search typed with Enter changed the title to
        # "SEARCH_RESULT: 苹果", but the result only said "OK: '苹果' is now visible" - the model then
        # clicked 搜索 and Reload and lost the result page)
        win = [e for e in _evidence(before, after, closed=closed) if not e.startswith("new on screen")]
        tail = "".join("; " + e for e in win)
        n_before, n_after = _occurrences(before.all_text(), typed), _occurrences(after.all_text(), typed)
        if typed and n_after > n_before:
            return f"OK: {typed!r} is now visible" + tail
        # same count but the text around it changed: it REPLACED a selection that already held it
        # (measured: ctrl+a, type -> "NOT visible" -> typed again -> the file held it twice)
        if typed and n_after and sorted(after.all_text()) != sorted(before.all_text()):
            return f"OK: {typed!r} is visible (it replaced the selected text)" + tail
        if typed:
            return f"typed, but {typed!r} is NOT visible in the window text" + tail
    bw, aw = before.window or {}, after.window or {}
    if (d.kind == "hotkey" and any(a.get("key") == "esc" for a in d.actions) and bw.get("hwnd")
            and aw.get("hwnd") != bw["hwnd"] and (aw.get("process") or "").lower() != (bw.get("process") or "").lower()):
        # measured: a 2nd esc in WeChat's MAIN window hid it to the tray; the model then believed the
        # dialog was still open and pressed esc again after every open_app
        return (f"esc HID {bw.get('title')!r} - {aw.get('title')!r} is in front now. There is no dialog "
                f"any more; if you still need {bw.get('title')!r}, open_app it and do NOT press esc in it")
    # Evidence first, pixels last. Measured: a search turned "（尚未搜索）" into "搜索结果：苹果" and
    # changed the page title, but < 0.2 % of the pixels -> "NO visible change", and the model
    # kept pressing Enter for 7 steps although the search had worked.
    evidence = _evidence(before, after, closed=closed)
    if evidence:
        return "; ".join(evidence)
    if before.image.size != after.image.size:
        return "the window changed (different size or another window is in front)"
    ratio = change_ratio(before.image, after.image)
    return "the screen changed (no new text, same window title)" if ratio >= change_threshold else "NO visible change"


def closed_windows(before: list | None, after: list | None) -> list[dict]:
    """Windows open before a step and gone after it (by handle, else by title + process)."""
    if before is None or after is None:
        return []
    key = lambda w: w.get("hwnd") or (w.get("title"), (w.get("process") or "").lower())  # noqa: E731
    now = {key(w) for w in after}
    return [w for w in before if key(w) not in now]


def _evidence(before, after, max_new: int = 3, closed: list | None = None) -> list[str]:
    """Concrete changes the program can state: a window was CLOSED, another program's window is now in
    front, the window title changed, new text appeared (OCR + UIA, texts that were not there before).
    Closed first - a vanished window shows on no screenshot. Measured (accept A15, 3/3): the close click
    worked, the result only said "now in front: '微信'", the model took it for a failure and opened
    Notepad again."""
    out = [f"CLOSED: {w.get('title')!r} is no longer open" for w in closed or []]
    bw, aw = before.window or {}, after.window or {}
    if aw and bw and (aw.get("process") or "").lower() != (bw.get("process") or "").lower():
        out.append(f"now in front: {aw.get('title')!r} ({aw.get('process')})")
    elif aw.get("title") and bw.get("title") and aw["title"] != bw["title"]:
        out.append(f"window title now {aw['title']!r} (was {bw['title']!r})")
    old = {"".join(t.split()) for t in before.all_text()}
    new = []
    for t in after.all_text():
        k = "".join(t.split())
        if len(k) >= 2 and k not in old and t.strip() not in new:
            new.append(t.strip())
    if new:
        out.append("new on screen: " + ", ".join(repr(t[:40]) for t in new[:max_new])
                   + (f" (+{len(new) - max_new} more)" if len(new) > max_new else ""))
    return out


def pick_window(wins: list[dict], allowed_processes: set[str]) -> dict | None:
    """The window the agent may work on: ONLY windows of allow-listed apps - the foreground one if it
    is such a window, else the topmost such window. Measured: picking "whatever is in front" made
    the agent operate the Claude desktop app the user was reading (it typed into its chat box)."""
    ok = [w for w in wins if (w.get("process") or "").lower() in allowed_processes]
    return next((w for w in ok if w.get("foreground")), ok[0] if ok else None)


def focus_problem(hwnd, is_foreground, activate, sleep=time.sleep) -> str | None:
    """Right before a click / key: is the window we looked at still the one in front? If not, bring
    it back; if that fails, the action must NOT run (it would land in whatever window is in front)."""
    if is_foreground(hwnd):
        return None
    try:
        activate(hwnd)
        sleep(0.3)
    except Exception:  # noqa: BLE001
        pass
    return None if is_foreground(hwnd) else "the target window is not in front any more - action NOT executed"


# "<file>.<ext> - <app>" (Notepad, WPS; "*" = unsaved changes)
_DOC_TITLE = re.compile(r"^\*?\s*(.+?\.(?:txt|md|log|csv|json|ini|py|rtf|docx?|xlsx?|pptx?|wps|et|dps))\s+-\s", re.I)


def document_problem(task: str, d: Decision, p, marks) -> str | None:
    """Never change a document the task does not name (safety + measured: Notepad reopened the
    previous task's notes_5503.txt; the model typed into it 3 times out of 3 and once saved over
    项目说明.txt with Ctrl+S). Typing into the document area or Ctrl+S there is refused; one-line
    fields (Find box ...) and a new tab ("Untitled") are fine."""
    m = _DOC_TITLE.match((p.window or {}).get("title", ""))
    if not m:
        return None
    name = m.group(1).strip()
    if ntpath.splitext(name)[0].lower() in task.lower():
        return None                                           # the task names this document
    role = next((k.role for k in marks if k.id == d.mark), None) if d.mark else None
    writes = d.kind in ("type", "fill") and not d.single_line and role in (None, "Document", "Edit")
    saves = d.kind == "hotkey" and any(a.get("keys") == ["ctrl", "s"] for a in d.actions)
    if writes or saves:
        return (f"{name!r} is an existing document the task does not name - do not change or save it. "
                f"Open a new one first: hotkey ctrl+n")
    return None


def typed_key(text: str) -> str:
    """What should become visible after typing `text`: a typed path shows only its file name."""
    t = (text or "").strip()
    return ntpath.basename(t) if "\\" in t else t


_QUOTED = re.compile(r'[“"「]([^”"」]{2,})[”"」]')


def send_text(d, adapter, p, typed_last, attached=None) -> str | None:
    """The message this action would SEND in a chat app (None = not a send, or no chat adapter):
    the text typed with "\n" in this action, else the file attached last if its name is in the message
    box (the box shows "name + size": the NAME is what the conversation shows after sending), else what
    is in the message box, else the text typed last."""
    if not hasattr(adapter, "sent_messages") or not is_send(d):
        return None
    typed = next((a["text"] for a in d.actions if a.get("action") == "type" and a.get("text", "").endswith("\n")), "")
    box = adapter.input_box_text(p)
    if not typed.strip() and attached and any("".join(attached.split()) in "".join(t.split()) for t in box):
        return attached
    return typed.strip() or " ".join(box).strip() or typed_last or None


def verify_send(adapter, before, after, text) -> tuple[str | None, str | None]:
    """After a send in a chat app: (result line, chat) - chat only when the send is CONFIRMED.
    Confirmed = the same chat is still open, the text is no longer in the message box, and it is a new
    message in the conversation or it was in the box before. Measured: Enter sent "今晚要交paper"; the
    result only said "new on screen: '18:17'" - the model pressed Enter / 发送 4 more times, switched
    apps and later typed and sent the message AGAIN."""
    if not text or not hasattr(adapter, "sent_messages"):
        return None, None
    if ((after.window or {}).get("process") or "").lower() != ((before.window or {}).get("process") or "").lower():
        return None, None
    chat = "".join(adapter.chat_title(after))
    if not chat or chat != "".join(adapter.chat_title(before)):
        return None, None
    conv0, box0 = adapter.sent_messages(before, text)
    conv1, box1 = adapter.sent_messages(after, text)
    if box1:
        return f"NOT sent: {text!r} is still in the message box", None
    if conv1 > conv0 or box0:
        return (f"SENT: {text!r} is now a message in the chat {chat!r} (checked by the program) - this part "
                f"of the task is done, do not send it again"), chat
    return None, None


def claim_problem(p, typed_last: str | None, task: str = "", must_act: bool = True) -> str | None:
    """Before accepting "the task is done":
    - the text this run typed last must be on the screen (measured: a WeChat message typed into a
      file dialog, then "done - the message is already in the chat", twice in one evaluation)
    - a MAKE SURE task with a quoted text ("确保有一条“X”"): X itself must be on the screen. Measured:
      nothing typed, "the PLAN says it was already sent" -> done, 2 of 3 runs. A plan is no evidence."""
    if typed_last and _occurrences(p.all_text(), typed_last) == 0:
        return (f"{typed_last!r}, the text you typed last, is NOT on the screen - nothing shows that the "
                f"task is done. Find out where it went (another window? not sent?) and finish the task")
    if not must_act:
        for q in _QUOTED.findall(task):
            if _occurrences(p.all_text(), q) == 0:
                return (f"{q.strip()!r} is NOT on the screen, so it is not there yet - the plan is not "
                        f"evidence. Do it now")
    return None


def _nospace(s: str) -> str:
    return "".join((s or "").split()).lower()


def no_window_perception() -> PerceptionResult:
    """When no allow-listed app window is open: an empty screen (no marks), so the model's only
    sensible move is open_app - instead of capturing other apps the agent must not touch."""
    return PerceptionResult(Image.new("RGB", (640, 400), (40, 40, 40)), ScreenInfo(0, 0, 640, 400, 640, 400))


class Agent:
    def __init__(self, vlm, perceive, execute, focus, windows, apps, app_names, guard=None, coords="norm1000",
                 max_steps=15, max_marks=120, max_side=1280, settle=0.6, change_threshold=0.002, steps_per_subtask=None,
                 session=None, sleep=time.sleep, out=print, folders=None, adapters=None, system=None):
        """perceive(prefix, region) -> PerceptionResult; execute(action_dict, perception) -> ActionResult;
        focus() -> capture region of the window to work on (with hwnd) or None; windows() -> open windows.
        Injected so the whole loop runs in tests without a screen, Ollama or a mouse."""
        self.vlm, self.perceive, self.execute, self.focus, self.windows = vlm, perceive, execute, focus, windows
        self.apps, self.app_names, self.guard, self.coords = apps, app_names, guard, coords
        self.max_steps, self.max_marks, self.max_side = max_steps, max_marks, max_side
        # steps ONE subtask may take; the count starts again whenever the plan moves on. None = no
        # per-subtask limit (only max_steps). Measured: a 2-part task needed 9 steps without a wasted one,
        # so a flat 15 for the whole task cuts longer tasks off, while a loop on one subtask ran all 15.
        self.steps_per_subtask = steps_per_subtask
        self.settle, self.change_threshold = settle, change_threshold
        self.session, self.sleep, self.out = session, sleep, out
        self.folders = folders or {}                  # known folders (Desktop ...) shown to the model
        self.adapters = adapters or {}                # process -> its Application Adapter (adapters/)
        self.system = system                          # system channel limits (validate_reply), None = off
        self.done: list[dict] = []                    # this run: what the PROGRAM confirmed (sent messages)
        self._attached: str | None = None             # file name of the last attach_file (its send = that name)
        self.parts: list[Part] = []                   # the current run's plan
        self.summary_check: dict = {}                 # last summarize part: page size, grounded share
        self._started = time.time()                   # wall clock of the run's start: files saved since then
        self._seen_windows: set = set()               # windows this run already offered to adapter.fresh_tab

    def _warm(self) -> float | None:
        """The model loaded BEFORE the planner's call (vlm.warm). A loading model is not a planning
        failure; if Ollama is down, the planner call says so itself."""
        warm = getattr(self.vlm, "warm", None)
        if not warm:
            return None
        try:
            s = warm()
        except Exception:  # noqa: BLE001
            return None
        if s > 3:
            self.out(f"(model loaded: {s:.0f} s)")
        return round(s, 2)

    def _log(self, kind, **data):
        if self.session:
            self.session.write(kind, **data)

    def _decide(self, task, plan, current, p, history, must_act=True, typed_last=None, not_fields=None):
        """Prompt -> model -> validation, with ONE retry carrying the refusal reason.
        Two checks that need the run's memory (validate.py only sees one reply):
          - a final "done" must show the text typed last (claim_problem)
          - type / fill into an element whose click opened another window earlier is refused"""
        adapter = for_process(self.adapters, (p.window or {}).get("process"))   # the app in front
        sp = build_step_prompt(task, plan, current, p, self.app_names, self.windows(), history,
                               max_marks=self.max_marks, max_side=self.max_side, address=page_address(p),
                               must_act=must_act, folders=self.folders, hints=adapter.hints(p),
                               context=adapter.context(p),
                               done=[x.get("line") or f"sent {x['text']!r} in the chat {x['chat']!r} (step {x['step']})"
                                     for x in self.done])
        replies, user, d = [], sp.user, None
        for attempt in (1, 2):
            t0 = time.perf_counter()
            try:
                r = self.vlm.ask(user, image=sp.image, system=sp.system, schema=sp.schema)
                text = r.text
            except Exception as e:  # noqa: BLE001  e.g. Ollama aborting a degenerate answer
                text = ""
                d = Decision(ok=False, error=f"model call failed: {type(e).__name__}: {e}")
            else:
                d = validate_reply(text, sp.marks, p, self.apps, self.guard, self.coords, self.system)
                final = d.terminal == "done" or (d.terminal == "subtask_done" and current >= len(plan) - 1)
                part = self.parts[current] if current < len(self.parts) else None
                words = self._app_words(part.app) if part else []
                closing = bool(part and part.app and only_closed(plan[current], words))
                # decided by the program, not by the screenshot: a FILE subtask by the file (saved / its window
                # in front), "<app> is closed" by the open windows. Measured (accept 43a458f, A19 2/2): Notepad
                # closed, "done" - refused as "'归档说明_8536', the text you typed last, is NOT on the screen";
                # the text left with the window. The model opened Notepad again, 14 and 18 steps.
                proof = None
                folder = where = None
                if d.ok and part and d.terminal in ("done", "subtask_done"):
                    folder = goal_folder(plan[current])            # a folder subtask: the disk decides
                    where = folder and folder_on_disk(folder, self._file_roots())
                    proof = ((None if closed_problem(plan[current], words, self.windows()) else
                              f"no {part.app} window is open") if closing else
                             f"the folder {folder!r} exists ({where})" if where else
                             file_evidence(goal_files(plan[current], part.file), p.window, self._file_roots(),
                                           self._started, plan[current]))
                problem = claim_problem(p, None if proof else typed_last, task, must_act) if d.ok and final else None
                problem = problem or (document_problem(task, d, p, sp.marks) if d.ok else None)
                problem = problem or (self._file_again(d) if d.ok else None)
                if d.ok and part and d.terminal in ("done", "subtask_done") and not proof:
                    # "<app> is closed": its window cannot be in front - the open windows decide
                    problem = problem or (closed_problem(plan[current], words, self.windows()) if closing
                                          else wrong_app_problem(part.app, words, p.window))
                    # a named folder / file: the disk and the window titles decide, not the screenshot.
                    # Measured (accept fc50438, A14 r3): "the folder 项目归档_9039 already exists" - it did not
                    problem = problem or (f"there is no folder {folder!r} yet (the program checked the disk) - "
                                          f"it is not created. Create it and give it that name" if folder else
                                          file_goal_problem(plan[current], goal_files(plan[current], part.file),
                                                            p.window, self.windows()))
                if d.ok and d.terminal == "done":       # "done" skips the later subtasks: a "closed" one is checked
                    problem = problem or self._later_closed(plan, current)
                if proof and not problem:
                    self.out(f"         (accepted on the program's evidence: {proof})")
                d.note = (browser_adjust(d, p) or "") if d.ok and not problem else ""   # the user's pages stay
                refused = adapter.check(d, p) if d.ok and not problem else None    # layer 2 (app)
                refused = refused or (self._resend(d, adapter, p, typed_last) if d.ok and not problem else None)
                if refused:
                    problem, d.blocked = refused, True
                # recorded only after a click meant for TYPING opened a window - so clicks on it are
                # refused too (measured: "click 曰 to focus the input" reopened 选择文件 4 times)
                if d.ok and (d.kind in ("type", "fill") or d.kind in CLICKS) and d.target in (not_fields or {}):
                    problem = (f"{d.target!r} is not a text field: clicking it opens {not_fields[d.target]!r}. "
                               f"After closing that window the cursor is usually back in the text box: "
                               f"type with mark 0. Or use x/y on the empty input area")
                if problem:
                    d.ok, d.error, d.actions = False, problem, []
            replies.append({"attempt": attempt, "reply": text, "seconds": round(time.perf_counter() - t0, 2),
                            "decision": d.to_dict()})
            if d.ok:
                break
            user = sp.user + retry_note(d)
        return d, sp, replies

    def run(self, task: str, chosen_files: list[str] | None = None) -> AgentResult:
        """chosen_files: files the user picked after "several files match - which one?" (the run is
        started again with them; attach_file of that name then takes the chosen one)."""
        if self.system is not None:            # always set: a choice never carries over to the NEXT task
            self.system = {**self.system, "chosen": list(chosen_files or [])}
        return self._run(task)

    def _run(self, task: str) -> AgentResult:
        t_start = time.perf_counter()
        self._started = time.time()
        self._seen_windows = set()
        res = AgentResult("running", task=task, session_dir=getattr(self.session, "dir", None))
        warm_s = self._warm()
        parts, res.must_act, err = plan_parts(self.vlm, task, self.app_names)
        self.parts = res.parts = self._settle(parts)
        res.plan = [x.goal for x in parts]
        self.out("plan (" + ("do it now" if res.must_act else "make sure - already done counts") + "):"
                 + (f"  (planner fallback: {err})" if err else ""))
        for i, x in enumerate(parts, 1):
            self.out(f"  {i}. {x.label()}")
        self._log("agent_start", task=task, plan=res.plan, parts=[x.__dict__ for x in parts],
                  must_act=res.must_act, plan_error=err, model_warm_s=warm_s)
        if err and self._unreachable():
            return self._end(res, t_start, "model_unreachable", self._unreachable())
        wx = self._wechat()
        for adapter in {id(a): a for a in self.adapters.values()}.values():
            why = getattr(adapter, "out_of_scope", lambda *_: None)(task, res.plan)
            for x in parts:
                if not why and x.type == "send_file":
                    why = wx.chat_problem(x.chat) if wx else "sending a file needs WeChat (config apps.<name>.adapter: wechat)"
            if why:
                self.out(f"NOT STARTED: {why}")
                return self._end(res, t_start, "needs_user", why)
        current, pending = 0, None
        self.done, self._attached = [], None
        refusals = failures = 0
        typed_last, not_fields = None, {}
        try:
            subtask_start = 1                             # first step of the current subtask
            for n in range(1, self.max_steps + 1):
                res.steps = n
                if self.steps_per_subtask and n - subtask_start >= self.steps_per_subtask:
                    res.status, res.message = "no_progress", (
                        f"subtask {current + 1} ({res.plan[current]}) not reached after {self.steps_per_subtask} steps")
                    break
                t0 = time.perf_counter()
                p = self.perceive(f"agent_{n:02d}", self.focus())
                t_perceive = time.perf_counter() - t0
                wins = self.windows()                     # CLOSED windows: compared with the next step
                # written BEFORE the model call: if a run ever hangs, the log shows on which side
                self._log("agent_perceived", n=n, image=p.image_path, ui_stats=p.ui_stats,
                          ocr_items=len(p.ocr_items), perceive_s=round(t_perceive, 2))
                if pending is not None:                                       # effect of the previous step
                    result, chat = observe(pending, p, self.change_threshold, wins), None
                    if pending.sent_text and not result.startswith(("FAILED", "BLOCKED")):
                        adapter = for_process(self.adapters, (pending.before.window or {}).get("process"))
                        line, chat = verify_send(adapter, pending.before, p, pending.sent_text)
                        result = line or result
                    res.history.append(StepLog(pending.desc, pending.expected, result))
                    self.out(f"         -> {result}")
                    d0 = pending.decision
                    if (d0.kind == "open_app" and result.startswith("OK:") and current < len(res.plan) - 1
                            and only_open(res.plan[current], self._app_words(d0.actions[0].get("app")))):
                        current, subtask_start = current + 1, n          # reached: the program saw it
                        res.history.append(StepLog("subtask_done", "", f"the program saw the app open and in front "
                                                                       f"- now on subtask {current + 1}: {res.plan[current]}"))
                        self.out(f"         -> {res.history[-1].result}")
                    if chat:                          # confirmed send: remembered, plan moves on
                        before_sent = current
                        current = self._sent(res, current, pending.sent_text, chat, n - 1)
                        subtask_start = n if current != before_sent else subtask_start
                        typed_last = None             # delivered: "done" need not find it on this screen
                    failures = failures + 1 if result.startswith(("FAILED", "BLOCKED")) else 0
                    pending = None
                    if failures >= 3:
                        res.status, res.message = "action_errors", "3 actions in a row failed"
                        break
                    repeated = self._stuck(res.history)
                    if repeated:
                        res.status, res.message = "stuck", f"the same step 3 times without progress: {repeated}"
                        break

                note = self._fresh_tab(p, task, current)
                if note:                                  # a blank tab instead of a left-over one: look again
                    res.history.append(StepLog("(program) new tab", "", note))
                    self.out(f"         (program) {note}")
                    self._log("program_new_tab", n=n, note=note)
                    p = self.perceive(f"agent_{n:02d}b", self.focus())

                if self.parts[current].by_program:        # the program does this part - no model step
                    self.out(f"step {n:>2} [{current + 1}/{len(res.plan)}] (program) {self.parts[current].label()}")
                    current, stop = self._program_part(res, task, p, n, current)
                    if stop:
                        break
                    subtask_start, typed_last = n + 1, None
                    continue

                t1 = time.perf_counter()
                d, sp, replies = self._decide(task, res.plan, current, p, res.history, res.must_act,
                                              typed_last, not_fields)
                adapter_now = for_process(self.adapters, (p.window or {}).get("process"))
                t_model = time.perf_counter() - t1
                if self.session:                                              # what the model really saw
                    sp.image.save(f"{self.session.dir}/step_{n:02d}_marks.png")
                self._log("agent_step", n=n, current=current, subtask=res.plan[current], image=p.image_path,
                          ui_stats=p.ui_stats, perceive_s=round(t_perceive, 2), model_s=round(t_model, 2),
                          marks=len(sp.marks), prompt=sp.user, replies=replies)
                head = f"step {n:>2} [{current + 1}/{len(res.plan)}] ({t_perceive:.1f}s see, {t_model:.1f}s think)"
                if not d.ok and (d.error or "").startswith("model call failed") and self._unreachable():
                    res.status, res.message = "model_unreachable", self._unreachable()
                    break
                if not d.ok:
                    refusals += 1
                    res.history.append(StepLog("(invalid answer)", "", f"REFUSED: {d.error}"))
                    self.out(f"{head} REFUSED: {d.error}")
                    if refusals >= 3:
                        res.status, res.message = "model_errors", f"3 invalid answers in a row; last: {d.error}"
                        break
                    continue
                refusals = 0
                if getattr(d, "note", ""):
                    self.out(f"{head} {describe(d)} ({d.note})   | {d.thought}")
                else:
                    self.out(f"{head} {describe(d)}   | {d.thought}")

                if d.terminal == "done" and current < len(res.plan) - 1:
                    d.terminal = "subtask_done"           # later parts are still to do (a program part too)
                if d.terminal == "subtask_done":
                    if current < len(res.plan) - 1:
                        current += 1
                        subtask_start = n + 1                 # a new subtask: a new step budget
                        res.history.append(StepLog("subtask_done", "", f"now on subtask {current + 1}: {res.plan[current]}"))
                        continue
                    d.terminal = "done"                                       # the last one = the whole task
                if d.terminal == "done":
                    res.status, res.message = "done", d.message
                    break
                if d.terminal == "ask_user":
                    res.status, res.message, res.choices = "needs_user", d.message, list(d.choices)
                    break
                if d.kind == "attach_file" and self._wechat() is not None:
                    # the whole send by the program (WeChat to the front, the chat, paste, Enter, checks) -
                    # never a paste into whatever window is in front (measured: into Chrome, twice)
                    before_file = current
                    current, stop = self._model_file(res, task, d.target, p, n, current)
                    if stop:
                        break
                    if current != before_file:
                        subtask_start = n + 1
                    typed_last = None
                    continue

                if d.kind in ("type", "fill"):
                    typed_last = typed_key(next((a["text"] for a in d.actions if a.get("action") == "type"), "")) or None
                results = []
                for i, a in enumerate(d.actions):
                    # click, THEN keys: did the click open another window? Then the keys must not run
                    # (measured: "type into 曰" clicked WeChat's file icon, the text went into the
                    # 选择文件 dialog - and the next WeChat tasks all started in that dialog)
                    other = self._other_window_in_front(p) if i and a.get("action") in ("type", "hotkey", "key") else None
                    if other:
                        not_fields[d.target] = other
                        results.append(ActionResult(a, False, error=(
                            f"clicking {d.target!r} opened the window {other!r} - it is not a text field, the "
                            f"text was NOT typed. Close {other!r} with ONE esc, then type with mark 0 (the "
                            f"cursor is usually back in the text box)")))
                        break
                    r = self.execute(a, p)
                    results.append(r)
                    if not r.success:
                        break
                self._log("agent_act", n=n, actions=d.actions, results=[r.to_dict() for r in results])
                if any("FailSafe" in (r.error or "") for r in results):
                    res.status, res.message = "user_stopped", "mouse moved into a screen corner (fail-safe)"
                    break
                if d.kind == "attach_file" and d.target and all(r.success for r in results):
                    self._attached = ntpath.basename(d.target)
                pending = _Pending(describe(d) + (f" ({d.note})" if getattr(d, "note", "") else ""), d.expected, d, p, results,
                                   sent_text=send_text(d, adapter_now, p, typed_last, self._attached), windows=wins)
                self.sleep(self.settle)
            else:
                res.status, res.message = "max_steps", f"not finished after {self.max_steps} steps"
        except KeyboardInterrupt:
            res.status, res.message = "user_stopped", "Ctrl+C"
        return self._end(res, t_start, res.status, res.message)

    def _fresh_tab(self, p, task: str, current: int) -> str | None:
        """The FIRST time this run sees a window: its adapter may put a blank document in front
        (Notepad reopens the last session's tabs - adapters/notepad.py). Not for a program part and not
        for a part that only closes the app. Only once per window, so the tab the model types into
        later is never replaced."""
        w = p.window or {}
        hwnd = w.get("hwnd")
        if not hwnd or hwnd in self._seen_windows or current >= len(self.parts):
            return None
        self._seen_windows.add(hwnd)
        fresh = getattr(for_process(self.adapters, w.get("process")), "fresh_tab", None)
        part = self.parts[current]
        if not fresh or part.by_program or (part.app and only_closed(part.goal, self._app_words(part.app))):
            return None
        # only an app the task is about. Measured (accept fc50438, A13 "打开文件资源管理器"): the test's own
        # Notepad file was in front and got a new tab it did not need
        if not any(app_in_front([n, *al], w) and any(x and x.lower() in task.lower() for x in (n, *al))
                   for n, al in self.apps):
            return None
        return fresh(hwnd, w.get("title", ""), task)

    def _file_roots(self) -> list[str]:
        """Where a saved file is looked for: the known folders (Desktop ...) and the open_file roots."""
        return [*self.folders.values(), *((self.system or {}).get("roots") or [])]

    def _later_closed(self, plan: list[str], current: int) -> str | None:
        """A final "done" given before the last subtask: a later "<app> is closed" subtask is still checked
        against the open windows (it would otherwise pass unchecked with the earlier one)."""
        for j in range(current + 1, min(len(plan), len(self.parts))):
            words = self._app_words(self.parts[j].app)
            if self.parts[j].app and only_closed(plan[j], words):
                problem = closed_problem(plan[j], words, self.windows())
                if problem:
                    return problem
        return None

    def _file_again(self, d) -> str | None:
        """attach_file of a file THIS run already sent: refused. "再发一次" means once more than before
        the task, not once more per step. Measured: sent by the program at step 1, the model sent it
        again at step 2 ("the task requires sending it again")."""
        if d.kind != "attach_file" or d.terminal:
            return None
        name = ntpath.basename(d.target or "").lower()
        prev = next((x for x in self.done if x["kind"] == "sent" and x["text"].lower() == name), None)
        if prev:
            return (f"refused: {prev['text']!r} was already sent in this run at step {prev['step']} (checked by the "
                    f"program) - the task's \"send it again\" is done. Continue with the next part of the task")
        return None

    def _app_words(self, app: str | None) -> list[str]:
        """An allowed app's name and aliases."""
        return next(([n, *aliases] for n, aliases in self.apps if n == app), [app or ""])

    # ------------------------------------------------------------------ sending a file in WeChat
    def _wechat(self):
        """The WeChat adapter (it can read chats and file cards), or None if WeChat is not configured."""
        return next((a for a in self.adapters.values() if hasattr(a, "file_count")), None)

    def _look(self, n: int, tag: str):
        self.sleep(self.settle)
        return self.perceive(f"agent_{n:02d}{tag}", self.focus())

    def _settle(self, parts: list[Part]) -> list[Part]:
        """The app of every part, as an allowed app name (or ""): the one the model gave, else the one
        its goal names; a send_file happens in the chat app."""
        wx = self._wechat()
        for x in parts:
            app = _resolve_app(x.app, self.apps) if x.app else None
            if not app and x.type == "send_file" and wx:
                app = next((a for a in (_resolve_app(c, self.apps) for c in wx.app_names()) if a), None)
            if not app and x.type == "generic":
                app = next((n for n, aliases in self.apps
                            if any(w and w.lower() in x.goal.lower() for w in [n, *aliases])), None)
            x.app = app or ""
        return parts

    def _next_part(self, res, current, why) -> tuple[int, bool]:
        """The current part is done: the next one, or - after the last - the whole task."""
        if current >= len(res.plan) - 1:
            res.status, res.message = "done", why
            return current, True
        current += 1
        res.history.append(StepLog("subtask_done", "", f"{why} - now on subtask {current + 1}: {res.plan[current]}"))
        self.out(f"         -> now on part {current + 1}: {res.plan[current]}")
        return current, False

    def _program_part(self, res, task, p, n, current) -> tuple[int, bool]:
        """Run a program part. Done -> the next part; a question (which file?) or a failure STOPS the
        run with the reason (the model never improvises it)."""
        part = self.parts[current]
        if part.type == "send_file":
            wx = self._wechat()
            again = part.again or bool(wx and wx.resend_asked(task))
            kind, msg, choices, name = self._file(res, task, part.file, p, n, part.chat, again)
            if kind == "ask":
                res.status, res.message, res.choices = "needs_user", msg, list(choices)
                return current, True
            if kind == "failed":
                res.status, res.message = "send_failed", msg
                return current, True
            return self._next_part(res, current, "the program confirmed the file")
        if part.type == "summarize":
            self.summary_check = {}
            kind, msg, path = self._summarize(part, p, n)
            self._log("summarize", n=n, query=part.query, outcome=kind, file=path, message=msg, **self.summary_check)
            res.history.append(StepLog(f"summarize {part.query!r} (by the program)", "", msg))
            self.out(f"         -> {msg}")
            if kind == "failed":
                res.status, res.message = "summary_failed", msg
                return current, True
            self.done.append({"kind": "summary", "text": part.query, "chat": "", "step": n,
                              "line": f"summarized the results for {part.query!r} into {path} (step {n})"})
            return self._next_part(res, current, "the program saved the summary")
        kind, msg, app = self._web_search(part, p, n)
        self._log("web_search", n=n, query=part.query, engine=part.engine, outcome=kind, message=msg)
        res.history.append(StepLog(f"web_search {part.query!r} (by the program)", "", msg))
        self.out(f"         -> {msg}")
        if kind == "verify":
            res.status, res.message = "needs_user", msg
            return current, True
        if kind == "failed":
            res.status, res.message = "search_failed", msg
            return current, True
        part.app = app
        self.done.append({"kind": "search", "text": part.query, "chat": "", "step": n,
                          "line": f"searched for {part.query!r} - its results page is open in a new tab (step {n})"})
        if current + 1 < len(self.parts) and self.parts[current + 1].type == "generic" and not self.parts[current + 1].app:
            self.parts[current + 1].app = app      # "open the results" happens in that browser
        return self._next_part(res, current, "the program confirmed the search")

    def _model_file(self, res, task, target, p, n, current) -> tuple[int, bool]:
        """attach_file answered by the model inside a generic part: the same checked send; the part
        moves on only if its goal is about this file (its own result)."""
        chat = self._wechat().chat_for(task)
        kind, msg, choices, name = self._file(res, task, target, p, n, chat, self._wechat().resend_asked(task))
        if kind == "ask":
            res.status, res.message, res.choices = "needs_user", msg, list(choices)
            return current, True
        if kind == "failed":
            res.status, res.message = "send_failed", msg
            return current, True
        goal = _nospace(res.plan[current])
        if _nospace(name) in goal or _nospace(name.rsplit(".", 1)[0]) in goal:
            return self._next_part(res, current, "the program confirmed the file")
        return current, False

    def _file(self, res, task, target, p, n, chat, again):
        """Send one file (adapter.send_file) and record it. -> (kind, message, choices, name)."""
        kind, msg, choices, name, chat = self._send_file(task, target, p, n, chat, again)
        self._log("file_send", n=n, target=target, outcome=kind, message=msg, name=name, chat=chat)
        res.history.append(StepLog(f"send_file {name or target!r} (by the program)", "", msg))
        self.out(f"         -> {msg}")
        if kind in ("sent", "already"):
            line = (f"sent the file {name!r} in the chat {chat!r} (step {n})" if kind == "sent" else
                    f"the file {name!r} was already in the chat {chat!r} - not sent again (step {n})")
            self.done.append({"kind": "sent", "text": name, "chat": chat, "step": n, "line": line})
        return kind, msg, choices, name

    SEARCH_URLS = {"google": "https://www.google.com/search?q={q}", "bing": "https://www.bing.com/search?q={q}",
                   "baidu": "https://www.baidu.com/s?wd={q}"}

    def _web_search(self, part: Part, p, n) -> tuple[str, str, str]:
        """The search page opened as a web address (a NEW tab of the default browser - the user's pages
        stay; no address bar, no search box, no default engine: measured, the address bar searched with
        Yahoo, a click on a suggestion changed the words). Checked: a window of an allowed app comes to
        the front showing the query (title) or the search address; a verification page (captcha) -> verify:
        only the user can pass it. -> (done | verify | failed, message, app)."""
        from urllib.parse import quote_plus

        engine = part.engine if part.engine in self.SEARCH_URLS else (self.system or {}).get("search_engine", "google")
        url = self.SEARCH_URLS.get(engine, self.SEARCH_URLS["google"]).format(q=quote_plus(part.query))
        r = self.execute({"action": "open_path", "text": url}, p)
        if not r.success:
            if "FailSafe" in (r.error or ""):
                raise KeyboardInterrupt
            return "failed", f"NOT searched: could not open the search page - {r.error}", ""
        host = url.split("/")[2].replace("www.", "")
        q = p
        for i in range(4):
            self.sleep(1.0)
            q = self._look(n, f"s{i}")
            title, addr = (q.window or {}).get("title", ""), (page_address(q) or "").lower()
            if _nospace(part.query) in _nospace(title) or (host in addr and ("q=" in addr or "wd=" in addr)):
                app = next((nm for nm, aliases in self.apps if app_in_front([nm, *aliases], q.window)), "")
                return "done", (f"SEARCHED: {engine} for {part.query!r} - the results page is open in a NEW tab "
                                f"(checked by the program)"), app
            if _VERIFY_PAGE.search(title):
                return "verify", (f"NOT searched: {engine} asks for a human check (window {title!r}) - please pass "
                                  f"it in the browser, then run the task again"), ""
        why = for_process(self.adapters, (q.window or {}).get("process")).blocked(q.window)
        if why:      # only the user can get past it (e.g. choose a Chrome profile = an account)
            return "verify", f"NOT searched: {why}", ""
        return "failed", (f"NOT searched: opened the {engine} search for {part.query!r}, but no results page came "
                          f"to the front (window {(q.window or {}).get('title')!r})"), ""

    def _summarize(self, part: Part, p, n) -> tuple[str, str, str]:
        """The results page in front -> its text (OCR + UIA) -> the model writes the summary (text only,
        no screenshot) -> saved as a NEW .txt (never over an existing file) in system.summary_folder or
        the Desktop -> opened. Checked: the file holds the summary; its window comes to the front.
        -> (done | failed, message, path)."""
        import os

        from .planning.summarize import MIN_CHARS, SUMMARY_PROMPT, clean_summary, file_name, grounded, page_text

        text = page_text(p)
        if len(text) < MIN_CHARS:                      # the page may still be loading: one more look
            p = self._look(n, "r")
            text = page_text(p)
        if len(text) < MIN_CHARS:
            return "failed", (f"NOT summarized: the page in front ({(p.window or {}).get('title')!r}) shows "
                              f"almost no text ({len(text)} characters)"), ""
        try:
            r = self.vlm.ask(SUMMARY_PROMPT.format(query=part.query, text=text), num_predict=600)
        except Exception as e:  # noqa: BLE001  Ollama down, timeout - the run stops with the reason
            return "failed", f"NOT summarized: model call failed - {type(e).__name__}: {e}", ""
        summary = clean_summary(r.text)
        if not summary:
            return "failed", "NOT summarized: the model's answer was empty", ""
        # what the model got, kept next to the log: the summary can be checked against it afterwards
        self.summary_check = {"page_chars": len(text), "grounded": grounded(summary, text)}
        if getattr(self.session, "dir", None):
            page_file = os.path.join(self.session.dir, f"summary_page_{n:02d}.txt")
            with open(page_file, "w", encoding="utf-8") as f:
                f.write(text)
            self.summary_check["page_file"] = page_file
        folder = (self.system or {}).get("summary_folder") or self.folders.get("Desktop")
        if not folder or not os.path.isdir(folder):
            return "failed", f"NOT summarized: no folder to save into ({folder!r})", ""
        name = file_name(part.file, part.query)
        path, i = os.path.join(folder, name), 2
        while os.path.exists(path):                    # the user's file stays as it is
            path, i = os.path.join(folder, f"{name[:-4]} ({i}).txt"), i + 1
        body = f"搜索：{part.query}\n\n{summary}\n"
        with open(path, "w", encoding="utf-8") as f:
            f.write(body)
        with open(path, encoding="utf-8") as f:
            if f.read() != body:
                return "failed", f"NOT summarized: {os.path.basename(path)} does not hold what was written", path
        lines, base = summary.count("\n") + 1, os.path.basename(path)
        r2 = self.execute({"action": "open_path", "text": path}, p)
        if r2.success:
            stem = _nospace(base[:-4])
            for i in range(4):
                self.sleep(1.0)
                q = self._look(n, f"o{i}")
                if stem in _nospace((q.window or {}).get("title", "")):
                    return "done", (f"SUMMARIZED: {lines} lines about {part.query!r} saved to {base} and opened "
                                    f"(checked by the program)"), path
        return "done", (f"SUMMARIZED: {lines} lines about {part.query!r} saved to {base} - but its window was not "
                        f"seen in front ({r2.error or 'not found'})"), path

    def _send_file(self, task, target, p, n, chat=None, again=False):
        """Which chat, which file (the user chooses between several), then the chat adapter sends it
        (adapter.send_file: every step checked on the screen). -> (kind, message, choices, name, chat),
        kind one of sent / already / ask / failed."""
        wx = self._wechat()
        chat = chat or wx.chat_for(task)
        if not chat:
            return "failed", (f"which chat? the task names none of the allowed chats "
                              f"({' / '.join(wx.send_to) or 'config apps.微信.send_to is empty'})"), [], None, None
        from .action.system import file_variants

        for name in file_variants(target, (self.system or {}).get("attach_extensions", [])):
            path, why, cands = resolve_attach(name, self.system or {})
            if path or cands:
                target = name
                break
        if cands:
            return "ask", which_file_question(target, cands), cands, None, chat
        if why:
            return "failed", f"NOT sent: {why}", [], None, chat
        name = ntpath.basename(path)

        def act(a, q):
            r = self.execute(a, q)
            if not r.success and "FailSafe" in (r.error or ""):
                raise KeyboardInterrupt
            return r

        app = next((a for a in (_resolve_app(c, self.apps) for c in wx.app_names()) if a), None)
        if app is None:
            return "failed", "NOT sent: the chat app is not among the allowed apps", [], name, chat
        kind, msg = wx.send_file(path, chat, again, app, p, act, lambda tag: self._look(n, tag),
                                 lambda line: self.out(f"         -> {line}"))
        return kind, msg, [], name, chat

    def _resend(self, d, adapter, p, typed_last) -> str | None:
        """Refuse sending a message this run already sent to this chat (confirmed): "send X" means once.
        Measured: '今晚要交paper' sent at step 3 and typed + sent again at step 13."""
        text = send_text(d, adapter, p, typed_last, self._attached)
        if not text:
            return None
        chat, key = "".join(adapter.chat_title(p)), "".join(text.split())
        prev = next((x for x in self.done if x["kind"] == "sent" and "".join(x["text"].split()) == key
                     and x["chat"] == chat), None)
        if prev:
            return (f"refused: {text!r} was already sent in the chat {chat!r} at step {prev['step']} (checked by the "
                    f"program) - do not send it again. Continue with what the task still needs, or answer done")
        return None

    def _sent(self, res, current, text, chat, step) -> int:
        """A CONFIRMED send: remember it for the rest of the run (shown in every prompt, a second send
        of it is refused); if the CURRENT part is about this message, it is done - measured: the model
        never said subtask_done, stayed on "1. 微信已打开" for 15 steps. Only the current part: another
        part with the same text (the same message to another chat) is its own part."""
        self.done.append({"kind": "sent", "text": text, "chat": chat, "step": step})
        self._log("program_confirmed", what="sent", text=text, chat=chat, step=step)
        if "".join(text.split()) in "".join(res.plan[current].split()) and current < len(res.plan) - 1:
            current, _ = self._next_part(res, current, "the program confirmed the message was sent")
        return current

    def _end(self, res, t_start, status, message):
        res.status, res.message = status, message
        res.seconds = round(time.perf_counter() - t_start, 1)
        self._log("agent_end", status=res.status, message=res.message, steps=res.steps, seconds=res.seconds,
                  history=[s.__dict__ for s in res.history])
        return res

    def _unreachable(self) -> str | None:
        """After a failed model call: is it the model SERVER (not running / model missing)? Then stop at
        once - retrying cannot help and every further step only wastes time."""
        check = getattr(self.vlm, "check", None)
        return check() if check else None

    def _other_window_in_front(self, p) -> str | None:
        """Title of another (allow-listed) window that is now in front of the one this step looked at."""
        hwnd = (p.window or {}).get("hwnd")
        if not hwnd:
            return None
        self.sleep(0.4)                                   # a dialog needs a moment to appear
        fg = next((w for w in self.windows() if w.get("foreground")), None)
        return fg.get("title") or "?" if fg and fg.get("hwnd") != hwnd else None

    @staticmethod
    def _stuck(history: list[StepLog], repeat: int = 3, window: int = 8) -> str | None:
        """The repeated step (str) if the run goes in circles, else None:
        - the same action 3x in a row without effect (no change / failed / blocked)
        - the same action with the very same result 3x within the last 8 steps, in a row or not
          (measured: 13 x open_app 微信 each "OK" with a dialog in front; and a 3-step circle
          type 曰 -> close dialog -> click 发送, repeated 4 times until max_steps)"""
        steps = [s for s in history if s.action not in ("subtask_done", "(invalid answer)")]
        last = steps[-repeat:]
        if (len(last) == repeat and len({s.action for s in last}) == 1
                and all(s.result.startswith(("NO visible change", "FAILED", "BLOCKED")) for s in last)):
            return last[-1].action
        seen: dict = {}
        for s in steps[-window:]:
            seen[(s.action, s.result)] = seen.get((s.action, s.result), 0) + 1
            if seen[(s.action, s.result)] >= repeat:
                return s.action
        return None


def system_limits(cfg: dict) -> dict:
    """config `system:` -> the limits validate_reply checks open_file / open_url against."""
    from .action.apps import known_folders
    from .action.system import roots_from_config
    from .config import ROOT

    sys_cfg = cfg.get("system", {}) or {}
    folders = known_folders()
    return {"roots": roots_from_config(sys_cfg, folders, str(ROOT)),
            "extensions": list(sys_cfg.get("open_extensions") or []),
            "schemes": list(sys_cfg.get("url_schemes") or ["http", "https"]),
            "attach_roots": roots_from_config(sys_cfg, folders, str(ROOT), "attach_roots"),
            "attach_extensions": list(sys_cfg.get("attach_extensions") or sys_cfg.get("open_extensions") or []),
            "search_depth": int(sys_cfg.get("search_depth", 4)),
            "search_seconds": float(sys_cfg.get("search_seconds", 2.0)),
            "search_engine": str(sys_cfg.get("search_engine") or "google").lower(),
            "summary_folder": str(sys_cfg.get("summary_folder") or "")}       # "" = the Desktop


def build_agent(cfg: dict, out=print) -> Agent:
    """Wire the real modules (Windows): perception of the window in front, the week-1 executor,
    the local model, the allow-listed apps that exist on this PC."""
    import sys

    from .action.apps import known_folders
    from .action.safety import SafetyGuard
    from .cli import _apps_for_model
    from .pipeline import build_runner
    from .planning.vlm import build_vlm

    runner = build_runner(cfg)
    cap = runner.perceiver.capturer
    launcher = runner.executor.launcher
    app_names, apps = _apps_for_model(cfg, launcher)
    adapters = build_adapters(cfg.get("apps", {}))
    allowed = {p.lower() for s in (launcher.specs.values() if launcher else []) for p in s.processes}
    state = {"hwnd": None, "window": {}}       # the window the current step looked at

    def windows():
        """Open windows of allow-listed apps only - other apps are neither shown nor touched."""
        if sys.platform != "win32":
            return []
        from .perception.window import open_windows

        return [w for w in open_windows() if (w.get("process") or "").lower() in allowed]

    def focus():
        """The allow-listed window to work on (see pick_window), brought to the front.
        None = no allow-listed window is open (the model then sees an empty screen)."""
        state["hwnd"], state["window"] = None, {}
        if sys.platform != "win32":
            return None
        from .perception.layout import scale_of
        from .perception.window import activate_window, window_info

        w = pick_window(windows(), allowed)
        if w is None:
            return None
        if not w["foreground"]:
            activate_window(w["hwnd"])
            time.sleep(0.3)
        adapter = for_process(adapters, w.get("process"))
        if adapter.prepare(w["hwnd"]):          # e.g. maximise WeChat, confirm Notepad's notices
            time.sleep(0.5)
        for note in getattr(adapter, "dismissed", None) or []:
            out(f"         (confirmed automatically: {note[:80]!r})")
            if runner.session:
                runner.session.write("adapter_prepare", app=adapter.name, confirmed=note)
        info = window_info(w["hwnd"])
        if not info:
            return None
        state["hwnd"], state["window"] = w["hwnd"], {"title": info.get("title", w["title"]),
                                                     "process": w.get("process", ""), "hwnd": w["hwnd"],
                                                     "scale": scale_of(w["hwnd"])}   # layout.py
        return {**cap.clip_region(info), "hwnd": w["hwnd"]}

    from .channels import perception_mode

    limits = cfg.get("channels", {})

    def perceive(prefix, region):
        """Perception routed by the app's UI channel (channels.py): uia -> UIA first, OCR only if
        this step's UIA read is poor; hybrid / vision -> UIA + OCR (vision apps add their adapter)."""
        if not region:
            return no_window_perception()
        channel, ocr = perception_mode(cfg.get("apps", {}), state["window"].get("process"), limits)
        p = runner.perceiver.perceive(prefix, region=region, ocr=ocr)
        p.window = dict(state["window"])
        p.ui_stats["channel"] = channel
        return p

    def execute(action, p):
        if state["hwnd"] and action.get("action") not in ("open_app", "wait"):
            from .perception.window import activate_window, is_foreground

            problem = focus_problem(state["hwnd"], is_foreground, activate_window)
            if problem:
                return ActionResult(action, False, error=problem)
        return runner.executor.execute(action, p.screen, p.ocr_items)

    a = cfg.get("agent", {})
    agent = Agent(build_vlm(cfg["vlm"]), perceive, execute, focus, windows,
                 apps, app_names, SafetyGuard(cfg["executor"].get("max_text_len", 500)),
                 coords=cfg["vlm"].get("coords", "norm1000"), max_steps=a.get("max_steps", 15),
                 steps_per_subtask=a.get("steps_per_subtask"),
                 max_marks=a.get("max_marks", 120), max_side=cfg["vlm"].get("max_side", 1280),
                 settle=cfg["verify"].get("settle_seconds", 0.6),
                 change_threshold=cfg["verify"].get("change_threshold", 0.002), session=runner.session, out=out,
                 folders=known_folders(), adapters=adapters, system=system_limits(cfg))
    agent.runner = runner                    # for test tools: same perception / OCR (one GPU model, not two)
    for adapter in agent.adapters.values():  # adapters re-read small strips enlarged with the same OCR
        adapter.ocr = runner.perceiver.ocr
    return agent
