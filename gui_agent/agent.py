"""The agent loop (Week 2, task e / FR-204): instruction -> plan -> [perceive -> model -> check -> act]*.

    agent = build_agent(cfg)
    result = agent.run("打开记事本，输入你好，然后保存")
    result.status   # done | needs_user | max_steps | stuck | model_errors | model_unreachable |
                    #   action_errors | user_stopped

One perception per step: the effect of step N is checked at the start of step N+1 with that step's
fresh perception (text typed now visible? window changed? anything changed?), written into the
history, and the model sees it as "result" - feedback without a second screenshot or model call.

Progress through the plan is explicit: the model answers `subtask_done` when the CURRENT subtask is
visible on the screen, and only then gets the next one (never advanced before an action ran).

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
from .action.verify import change_ratio
from .perception.types import PerceptionResult, ScreenInfo
from .planning.planner import plan_task_full
from .planning.prompt import CLICKS, StepLog, build_step_prompt
from .planning.validate import Decision, retry_note, validate_reply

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


def _occurrences(texts: list[str], s: str) -> int:
    s = "".join(s.split()).lower()
    return sum("".join(t.split()).lower().count(s) for t in texts) if s else 0


def observe(pending: _Pending, after, change_threshold: float = 0.002) -> str:
    """What the last step visibly did - checked by the program, not claimed by the model."""
    bad = [r for r in pending.results if not r.success]
    if bad:
        r = bad[0]
        return ("BLOCKED: " if r.blocked else "FAILED: ") + (r.error or "unknown error")
    d, before = pending.decision, pending.before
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
        win = [e for e in _evidence(before, after) if not e.startswith("new on screen")]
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
    evidence = _evidence(before, after)
    if evidence:
        return "; ".join(evidence)
    if before.image.size != after.image.size:
        return "the window changed (different size or another window is in front)"
    ratio = change_ratio(before.image, after.image)
    return "the screen changed (no new text, same window title)" if ratio >= change_threshold else "NO visible change"


def _evidence(before, after, max_new: int = 3) -> list[str]:
    """Concrete changes the program can state: another program's window is now in front, the window
    title changed, new text appeared (OCR + UIA, texts that were not there before)."""
    out = []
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


def no_window_perception() -> PerceptionResult:
    """When no allow-listed app window is open: an empty screen (no marks), so the model's only
    sensible move is open_app - instead of capturing other apps the agent must not touch."""
    return PerceptionResult(Image.new("RGB", (640, 400), (40, 40, 40)), ScreenInfo(0, 0, 640, 400, 640, 400))


class Agent:
    def __init__(self, vlm, perceive, execute, focus, windows, apps, app_names, guard=None, coords="norm1000",
                 max_steps=15, max_marks=120, max_side=1280, settle=0.6, change_threshold=0.002,
                 session=None, sleep=time.sleep, out=print, folders=None, adapters=None):
        """perceive(prefix, region) -> PerceptionResult; execute(action_dict, perception) -> ActionResult;
        focus() -> capture region of the window to work on (with hwnd) or None; windows() -> open windows.
        Injected so the whole loop runs in tests without a screen, Ollama or a mouse."""
        self.vlm, self.perceive, self.execute, self.focus, self.windows = vlm, perceive, execute, focus, windows
        self.apps, self.app_names, self.guard, self.coords = apps, app_names, guard, coords
        self.max_steps, self.max_marks, self.max_side = max_steps, max_marks, max_side
        self.settle, self.change_threshold = settle, change_threshold
        self.session, self.sleep, self.out = session, sleep, out
        self.folders = folders or {}                  # known folders (Desktop ...) shown to the model
        self.adapters = adapters or {}                # process -> its Application Adapter (adapters/)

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
                               must_act=must_act, folders=self.folders, hints=adapter.hints(p))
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
                d = validate_reply(text, sp.marks, p, self.apps, self.guard, self.coords)
                final = d.terminal == "done" or (d.terminal == "subtask_done" and current >= len(plan) - 1)
                problem = claim_problem(p, typed_last, task, must_act) if d.ok and final else None
                problem = problem or (document_problem(task, d, p, sp.marks) if d.ok else None)
                refused = adapter.check(d, p) if d.ok and not problem else None    # layer 2 (app)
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

    def run(self, task: str) -> AgentResult:
        t_start = time.perf_counter()
        res = AgentResult("running", task=task, session_dir=getattr(self.session, "dir", None))
        res.plan, res.must_act, err = plan_task_full(self.vlm, task, self.app_names)
        self.out("plan (" + ("do it now" if res.must_act else "make sure - already done counts") + "):"
                 + (f"  (planner fallback: {err})" if err else ""))
        for i, s in enumerate(res.plan, 1):
            self.out(f"  {i}. {s}")
        self._log("agent_start", task=task, plan=res.plan, must_act=res.must_act, plan_error=err)
        if err and self._unreachable():
            return self._end(res, t_start, "model_unreachable", self._unreachable())
        current, pending = 0, None
        refusals = failures = 0
        typed_last, not_fields = None, {}
        try:
            for n in range(1, self.max_steps + 1):
                res.steps = n
                t0 = time.perf_counter()
                p = self.perceive(f"agent_{n:02d}", self.focus())
                t_perceive = time.perf_counter() - t0
                # written BEFORE the model call: if a run ever hangs, the log shows on which side
                self._log("agent_perceived", n=n, image=p.image_path, ui_stats=p.ui_stats,
                          ocr_items=len(p.ocr_items), perceive_s=round(t_perceive, 2))
                if pending is not None:                                       # effect of the previous step
                    result = observe(pending, p, self.change_threshold)
                    res.history.append(StepLog(pending.desc, pending.expected, result))
                    self.out(f"         -> {result}")
                    failures = failures + 1 if result.startswith(("FAILED", "BLOCKED")) else 0
                    pending = None
                    if failures >= 3:
                        res.status, res.message = "action_errors", "3 actions in a row failed"
                        break
                    repeated = self._stuck(res.history)
                    if repeated:
                        res.status, res.message = "stuck", f"the same step 3 times without progress: {repeated}"
                        break

                t1 = time.perf_counter()
                d, sp, replies = self._decide(task, res.plan, current, p, res.history, res.must_act,
                                              typed_last, not_fields)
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
                self.out(f"{head} {describe(d)}   | {d.thought}")

                if d.terminal == "subtask_done":
                    if current < len(res.plan) - 1:
                        current += 1
                        res.history.append(StepLog("subtask_done", "", f"now on subtask {current + 1}: {res.plan[current]}"))
                        continue
                    d.terminal = "done"                                       # the last one = the whole task
                if d.terminal == "done":
                    res.status, res.message = "done", d.message
                    break
                if d.terminal == "ask_user":
                    res.status, res.message = "needs_user", d.message
                    break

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
                pending = _Pending(describe(d), d.expected, d, p, results)
                self.sleep(self.settle)
            else:
                res.status, res.message = "max_steps", f"not finished after {self.max_steps} steps"
        except KeyboardInterrupt:
            res.status, res.message = "user_stopped", "Ctrl+C"
        return self._end(res, t_start, res.status, res.message)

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

    def perceive(prefix, region):
        if not region:
            return no_window_perception()
        p = runner.perceiver.perceive(prefix, region=region)
        p.window = dict(state["window"])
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
                 max_marks=a.get("max_marks", 120), max_side=cfg["vlm"].get("max_side", 1280),
                 settle=cfg["verify"].get("settle_seconds", 0.6),
                 change_threshold=cfg["verify"].get("change_threshold", 0.002), session=runner.session, out=out,
                 folders=known_folders(), adapters=adapters)
    agent.runner = runner                    # for test tools: same perception / OCR (one GPU model, not two)
    for adapter in agent.adapters.values():  # adapters re-read small strips enlarged with the same OCR
        adapter.ocr = runner.perceiver.ocr
    return agent
