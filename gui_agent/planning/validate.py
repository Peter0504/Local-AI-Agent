"""Model reply -> safe executor actions (Week 2, task d). Nothing the model says runs unchecked.

    d = validate_reply(reply_text, prompt.marks, perception, apps, guard)
    d.ok -> d.actions are executor Action dicts (screenshot pixels), already schema- and safety-checked
    not d.ok -> d.error is a sentence for the model ("mark 41 does not exist ..."), it may retry once

Checks, in order: JSON object -> known action -> the fields that action needs -> mark exists / point
inside the screenshot -> for an x/y click: is the element UNDER that point the one the model named
("target")? -> app allow-list -> Action schema (week 1) -> SafetyGuard (week 1).

Why the x/y check instead of "snapping" to the nearest element: in run vlm-check the near misses of
qwen3.5:4b were already INSIDE a neighbour (asked for 最大化, the point was on 关闭). Snapping would
have clicked 关闭; looking at what is under the point and comparing names refuses it.
"""
from __future__ import annotations

import ntpath
import re

from dataclasses import dataclass, field

from ..action.safety import SafetyGuard, SafetyViolation
from ..action.schema import Action, ActionValidationError
from ..perception.perceiver import match_score
from ..perception.som import Mark, is_container
from ..perception.types import PerceptionResult
from .parse import extract_json, to_pixel
from .prompt import CLICKS, MODEL_ACTIONS

SCROLL_NOTCHES = 3


@dataclass
class Decision:
    ok: bool
    kind: str = ""                                   # the model's action name
    actions: list[dict] = field(default_factory=list)
    error: str | None = None                         # why it was refused - shown to the model on retry
    blocked: bool = False                            # refused by the safety guard / allow-list
    thought: str = ""
    expected: str = ""
    target: str = ""                                 # what a click is meant to hit
    mark: int | None = None
    point: tuple[int, int] | None = None             # click point, screenshot pixels
    under: str | None = None                         # what is really at that point, e.g. "[Button] 关闭"
    verified: bool | None = None                     # x/y click: target confirmed (True) / not checkable (None)
    single_line: bool = False                        # type/fill target is a one-line text field
    terminal: str | None = None                      # "done" | "ask_user" | "subtask_done" (no action to run)
    message: str = ""                                # done summary / question for the user
    choices: list[str] = field(default_factory=list)  # ask_user with a fixed list (e.g. files): the answers
    note: str = ""                                   # how the program changed the step (agent.browser_adjust)

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}


def allowed_apps(apps_cfg: dict) -> list[tuple[str, list[str]]]:
    """config `apps:` -> [(name, aliases)], skipping plain settings such as wechat_path."""
    return [(n, list(d.get("aliases", []))) for n, d in (apps_cfg or {}).items() if isinstance(d, dict)]


def _resolve_app(name: str, apps: list[tuple[str, list[str]]]) -> str | None:
    """Allow-listed app for a name the model wrote. Tolerates decoration around a real name -
    measured: it copied "Chrome (Google Chrome)" from a list; also "<记事本>", quotes - but every
    candidate must still be an allow-listed name or alias: nothing new can get through."""
    raw = (name or "").strip().strip("<>\"'「」“” ")
    cands = [raw]
    if "(" in raw and raw.endswith(")"):                       # "Chrome (Google Chrome/谷歌浏览器)"
        head, inner = raw[:-1].split("(", 1)
        cands += [head.strip()] + [p.strip() for p in inner.split("/")]
    for c in cands:
        n = c.lower()
        for app, aliases in apps:
            if n and (n == app.lower() or n in (a.lower() for a in aliases)):
                return app
    return None


def _names_match(a: str, b: str) -> bool:
    """Same element name? Exact, one contains the other ("关闭" / "关闭 button"), or a close typo."""
    a, b = (a or "").strip(), (b or "").strip()
    if not a or not b:
        return False
    return max(match_score(a, b, 0.75), match_score(b, a, 0.75)) >= 0.75


def what_is_at(p: PerceptionResult, pt) -> list[str]:
    """Names at a screenshot point, smallest element first: UIA controls (not containers / huge
    areas), then OCR text boxes. The same data perception already has - no extra screen read."""
    x, y = pt
    area = p.screen.pixel_width * p.screen.pixel_height
    hits = [e for e in p.ui_elements
            if not is_container(e, area) and e.bbox.x1 <= x < e.bbox.x2 and e.bbox.y1 <= y < e.bbox.y2]
    out = [f"[{e.control_type.replace('Control', '')}] {e.name}" if e.name else f"[{e.control_type.replace('Control', '')}]"
           for e in sorted(hits, key=lambda e: e.bbox.area)]
    out += [f"[text] {it.text}" for it in p.ocr_items if it.bbox.x1 <= x < it.bbox.x2 and it.bbox.y1 <= y < it.bbox.y2]
    return out


def _mark_of(obj: dict) -> int | None:
    """The mark number, or None when the model left it out / wrote 0 (= "no mark")."""
    try:
        m = int(obj.get("mark") or 0)
    except (TypeError, ValueError):
        return -1                                     # present but not a number -> reported as invalid
    return m if m != 0 else None


def _xy_of(obj: dict):
    """(x, y), or None when absent or 0,0 (= "unused" in the all-fields answer format)."""
    x, y = obj.get("x"), obj.get("y")
    if not (isinstance(x, (int, float)) and isinstance(y, (int, float))) or isinstance(x, bool):
        return None
    return None if x == 0 and y == 0 else (x, y)


# Text fields. A single-line one (file name, address bar, search box) is REPLACED by type, not
# appended to: measured, the Save dialog's file name box held "你好.txt", type "note_3803.txt" made
# "你好.txtnote_3803.txt". A document (Notepad's text area) keeps its text: no Ctrl+A there.
FIELD_ROLES = {"Edit", "ComboBox"}
SINGLE_LINE_MAX_H = 80                                # screenshot px; a text area is far taller
# A file name the OCR read, typed on = the Save dialog's name box: measured (accept A02/A19, 4 runs) the
# box came as OCR text "季度报告初稿.txt", no UIA field in the marks -> click + type inserted the new
# name in the middle: "季度报告报告_2453初稿.txt". Replaced like a field.
_FILE_NAME = re.compile(r"^[^\\/:*?\"<>|\s][^\\/:*?\"<>|]*\.[A-Za-z][A-Za-z0-9]{0,4}$")


def _in_document(m: Mark, marks: list[Mark]) -> bool:
    """OCR text inside a document (Notepad's text area): a line of it, never replaced (Ctrl+A would
    select the whole document)."""
    x, y = m.center
    return any(k.role == "Document" and k.bbox.x1 <= x < k.bbox.x2 and k.bbox.y1 <= y < k.bbox.y2 for k in marks)


def _key(name: str) -> str:
    return "".join((name or "").split()).rstrip(":：").lower()


def field_for(m: Mark, marks: list[Mark]) -> Mark:
    """The mark text should really go to. A label and its field often have the SAME name
    ("File name:" = [Text] label and [ComboBox] field) - measured: the model picked the label,
    the click did not reach the field, typing went nowhere (twice). Label -> nearest field of that name."""
    if m.role in FIELD_ROLES or m.role == "Document":
        return m
    same = [k for k in marks if k.role in FIELD_ROLES and _key(k.text) and _key(k.text) == _key(m.text)]
    cx, cy = m.center
    return min(same, key=lambda k: abs(k.center[0] - cx) + abs(k.center[1] - cy)) if same else m


def _label(entry: str) -> str:
    return entry.split("] ", 1)[1] if "] " in entry else ""


def _fail(d: Decision, msg: str, blocked: bool = False) -> Decision:
    d.ok, d.error, d.blocked, d.actions = False, msg, blocked, []
    return d


def resolve_attach(target: str, system: dict) -> tuple[str | None, str | None, list[str]]:
    """The file a name means, within the system channel's attach limits: (path, None, []) |
    (None, why, []) | (None, why, candidates). A file the user already chose for this name (the run is
    started again after "which one?") is taken - and still checked like any other."""
    from ..action.system import find_file

    low = (target or "").lower().strip("\"'")
    chosen = next((c for c in system.get("chosen") or []
                   if low in (ntpath.basename(c).lower(), ntpath.splitext(ntpath.basename(c))[0].lower())), None)
    return find_file(chosen or target, system.get("attach_roots") or [], system.get("attach_extensions", []),
                     system.get("search_depth", 4), system.get("search_seconds", 2.0))


def which_file_question(target: str, candidates: list[str]) -> str:
    return (f"有多个文件叫 {target!r}，请说明要发送哪一个（写完整路径）：\n"
            + "\n".join(f"  {i}. {c}" for i, c in enumerate(candidates, 1)))


def validate_reply(text: str, marks: list[Mark], perception: PerceptionResult, apps: list[tuple[str, list[str]]],
                   guard: SafetyGuard | None = None, coords: str = "norm1000", system: dict | None = None) -> Decision:
    """system: the system channel's limits {"roots": [folders], "extensions": [...], "schemes": [...]}
    (agent.build_agent from config `system:`); None = open_file / open_url are not available."""
    d = Decision(ok=False)
    obj = extract_json(text)
    if not isinstance(obj, dict):
        return _fail(d, "the reply was not one JSON object")
    d.kind = str(obj.get("action", "")).strip().lower()
    d.thought, d.expected = str(obj.get("thought", "")).strip(), str(obj.get("expected", "")).strip()
    if d.kind not in MODEL_ACTIONS:
        return _fail(d, f"unknown action {d.kind!r}; use one of {', '.join(MODEL_ACTIONS)}")
    w, h = perception.image.size
    txt = obj.get("text")

    if d.kind in ("done", "ask_user", "subtask_done"):
        d.terminal, d.message, d.ok = d.kind, str(txt or d.thought).strip(), True
        return d

    mark_no, xy = _mark_of(obj), _xy_of(obj)
    if (d.kind in CLICKS or d.kind == "fill"
            or (d.kind in ("scroll", "type") and (mark_no is not None or (d.kind == "type" and xy is not None)))):
        by_id = {m.id: m for m in marks}
        if mark_no is not None:
            if mark_no not in by_id:
                return _fail(d, f"mark {obj.get('mark')!r} does not exist; valid marks are 1..{len(marks)}")
            m = by_id[mark_no]
            if d.kind in ("type", "fill"):
                m = field_for(m, marks)
            d.mark, d.target, d.point = m.id, m.text, m.center
            d.single_line = ((m.role in FIELD_ROLES or (m.kind == "ocr" and _FILE_NAME.match(m.text.strip())
                                                         and not _in_document(m, marks)))
                             and m.bbox.height <= SINGLE_LINE_MAX_H)
            d.under, d.verified = f"[{m.role}] {m.text}".strip(), True
        elif xy is not None:
            d.target = str(obj.get("target") or "").strip()
            if not d.target:
                return _fail(d, "with x/y also say which element you mean in 'target' (or use its mark number)")
            px, py = to_pixel(xy, coords, (w, h))
            if not (0 <= px < w and 0 <= py < h):
                return _fail(d, f"x/y ({xy[0]}, {xy[1]}) is outside the screenshot; use 0..1000")
            d.point = (px, py)
            at = what_is_at(perception, d.point)
            d.under = at[0] if at else None
            if at and not any(_names_match(_label(a), d.target) for a in at):
                return _fail(d, f"the point ({xy[0]}, {xy[1]}) is on {at[0]!r}, not on {d.target!r}. "
                                f"Use the mark number of {d.target!r} if it is listed")
            d.verified = True if at else None          # nothing known there (no UIA/OCR): cannot check
        elif d.kind not in ("scroll", "type"):
            return _fail(d, f"{d.kind} needs a 'mark' number (or x, y and target)")

    acts: list[dict] = []
    reason = d.thought[:200] or None
    if d.kind in CLICKS:
        acts = [{"action": d.kind, "x": d.point[0], "y": d.point[1], "reason": reason}]
    elif d.kind == "fill":
        if not isinstance(txt, str) or not txt:
            return _fail(d, "fill needs a non-empty 'text'")
        acts = [{"action": "click", "x": d.point[0], "y": d.point[1], "reason": reason},
                {"action": "hotkey", "keys": ["ctrl", "a"]}, {"action": "type", "text": txt}]
    elif d.kind == "type":
        if not isinstance(txt, str) or not txt:
            return _fail(d, "type needs a non-empty 'text'")
        # with a mark: click it first so the text goes THERE - but no Ctrl+A (fill replaces content,
        # in a document that would wipe what is already written)
        click = [{"action": "click", "x": d.point[0], "y": d.point[1], "reason": reason}] if d.point else []
        if click and d.single_line:                    # one-line field: replace its content (see FIELD_ROLES)
            click.append({"action": "hotkey", "keys": ["ctrl", "a"]})
        acts = click + [{"action": "type", "text": txt, "reason": None if click else reason}]
    elif d.kind == "hotkey":
        keys = [k.strip().lower() for k in str(obj.get("keys") or "").split("+") if k.strip()]
        if not keys:
            return _fail(d, "hotkey needs 'keys', e.g. \"ctrl+s\" or \"enter\"")
        acts = [{"action": "key", "key": keys[0]} if len(keys) == 1 else {"action": "hotkey", "keys": keys}]
    elif d.kind == "scroll":
        direction = obj.get("direction")
        if direction not in ("up", "down"):
            return _fail(d, "scroll needs 'direction': \"up\" or \"down\"")
        x, y = d.point or (w // 2, h // 2)
        acts = [{"action": "scroll", "amount": SCROLL_NOTCHES if direction == "up" else -SCROLL_NOTCHES, "x": x, "y": y}]
    elif d.kind == "open_app":
        app = _resolve_app(str(obj.get("app") or ""), apps)
        if app is None:
            return _fail(d, f"app {obj.get('app')!r} is not allowed; allowed: {', '.join(a for a, _ in apps)}",
                         blocked=True)
        acts = [{"action": "open_app", "app": app}]
    elif d.kind in ("open_file", "open_url"):
        if not system:
            return _fail(d, f"{d.kind} is not available here - do it on the screen")
        from ..action.system import EXECUTABLE_EXTENSIONS, check_url, resolve_file

        target = str(txt or "").strip()
        if d.kind == "open_file":
            path, why = resolve_file(target, system.get("roots", []), system.get("extensions", []))
            if why:
                blocked = target.lower().endswith(tuple(EXECUTABLE_EXTENSIONS))
                return _fail(d, why, blocked=blocked)
            d.target, acts = path, [{"action": "open_path", "text": path}]
        else:
            why = check_url(target, system.get("schemes", ["http", "https"]))
            if why:
                return _fail(d, why, blocked=True)
            d.target, acts = target, [{"action": "open_path", "text": target}]
    elif d.kind == "attach_file":
        if not system or not system.get("attach_roots"):
            return _fail(d, "attach_file is not available here")
        target = d.target = str(txt or "").strip()
        path, why, candidates = resolve_attach(target, system)
        if candidates:                        # never guess which file leaves the machine: the user says
            d.terminal, d.ok, d.choices = "ask_user", True, candidates
            d.message = which_file_question(target, candidates)
            return d
        if why:
            return _fail(d, why, blocked="programs" in why)
        d.target, acts = path, [{"action": "attach_path", "text": path}]
    elif d.kind == "close_app":
        app = _resolve_app(str(obj.get("app") or ""), apps)
        if app is None:
            return _fail(d, f"app {obj.get('app')!r} is not allowed; allowed: {', '.join(a for a, _ in apps)}",
                         blocked=True)
        d.target, acts = app, [{"action": "close_app", "app": app}]
    elif d.kind == "wait":
        acts = [{"action": "wait", "seconds": 1.5}]

    guard = guard or SafetyGuard()
    try:
        for a in acts:
            guard.check(Action.from_dict(a))
    except ActionValidationError as e:
        return _fail(d, str(e))
    except SafetyViolation as e:
        return _fail(d, f"refused by the safety guard: {e}", blocked=True)
    d.actions, d.ok = [{k: v for k, v in a.items() if v is not None} for a in acts], True
    return d


def retry_note(d: Decision) -> str:
    """Appended to the prompt when the first reply is refused (one retry)."""
    return f"\n\nYour previous reply was refused: {d.error}. Reply again with ONE valid JSON action."
