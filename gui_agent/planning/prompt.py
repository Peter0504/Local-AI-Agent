"""Prompt for ONE agent step (Week 2, task b / FR-304): what the model sees and how it must answer.

Message = system prompt (role, rules, action list - fixed) + one user turn:
    task, plan with the CURRENT subtask marked, open windows (real OS state), recent steps,
    the numbered element list - plus the screenshot with the same numbers drawn on it.

Borrowed (see docs/WEEK2_PLAN.md): goal-state plan + "only the current subtask" + compact step log +
real window list (local-computer-use-agent); a short "thought" before the action and an
"ask_user" exit (UI-TARS). Ours: marks come from UI Automation + OCR, a coordinate fallback
with a stated "target" that is checked before clicking (validate.py), and a JSON schema.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from PIL import Image

from ..perception.som import Mark, collect_marks, marks_prompt_text, render_som
from ..perception.types import PerceptionResult

# What the model may answer. Mapped to executor Actions by validate.py.
CLICKS = ("click", "double_click", "right_click")
# system channel (Week 3, action/system.py): open_file / open_url / close_app need no screen reading
SYSTEM_ACTIONS = ("open_file", "open_url", "close_app", "attach_file")
MODEL_ACTIONS = CLICKS + ("fill", "type", "hotkey", "scroll", "open_app") + SYSTEM_ACTIONS + (
    "wait", "subtask_done", "done", "ask_user")

# Structured output (Ollama turns it into a grammar): keys, ORDER and types are fixed.
# EVERY field is required: with optional fields the grammar lets the model stop after
# thought/action/expected - measured: qwen3.5:4b answered "type" without "text" twice in a row.
# Unused fields are 0 / "" (validate.py treats them as absent). Costs ~40 tokens per answer.
ACTION_FIELDS = {
    "thought": {"type": "string"},
    "action": {"type": "string", "enum": list(MODEL_ACTIONS)},
    "mark": {"type": "integer"},
    "target": {"type": "string"},
    "x": {"type": "number"},
    "y": {"type": "number"},
    "text": {"type": "string"},
    "keys": {"type": "string"},
    "direction": {"type": "string", "enum": ["up", "down", ""]},
    "app": {"type": "string"},
    "expected": {"type": "string"},
}
ACTION_SCHEMA = {"type": "object", "properties": ACTION_FIELDS, "required": list(ACTION_FIELDS)}

SYSTEM = """You operate a Windows computer for the user, ONE action per turn.
Each turn you get: the task, a plan with the CURRENT subtask, the open windows, your recent steps,
and a screenshot of the active window. Every interactive element on the screenshot has a numbered
badge; the same numbers are listed as "N: [Role] name".

Reply with ONE JSON object with ALL these fields; a field the action does not use is 0 or "":
{"thought": "<one short sentence: what you see and what you do next>", "action": "<see below>",
 "mark": 0, "target": "", "x": 0, "y": 0, "text": "", "keys": "", "direction": "", "app": "",
 "expected": "<what should be visible after it>"}
Example: {"thought": "The title field is focused, I type the title.", "action": "type", "mark": 0,
 "target": "", "x": 0, "y": 0, "text": "Quarterly report", "keys": "", "direction": "", "app": "",
 "expected": "Quarterly report appears in the title field"}

Actions:
- click / double_click / right_click: {"mark": N}. Only if no number fits: {"x": X, "y": Y,
  "target": "<label of the element>"} with X, Y from 0 to 1000 across the screenshot (0,0 = top-left).
- fill: {"mark": N, "text": "..."} - clicks the field, replaces its content with text.
- type: {"text": "...", "mark": N} - clicks mark N (where the text goes), then types; mark 0 = type
  into whatever has the cursor. A one-line field (file name, address, search box) gets ONLY the new
  text; a document keeps its text. Add "\\n" at the end ONLY to submit
  (a search box, sending a chat message); never just to finish typing.
- hotkey: {"keys": "ctrl+s"} - also single keys: "enter", "esc", "tab", "f2".
- scroll: {"direction": "up" | "down", "mark": N (optional, where to scroll)}.
- open_app: {"app": "<one of: {apps}>"} - opens it or brings it to the front.
- open_file: {"text": "<file name, e.g. 项目说明.txt>"} - opens a document with its default program,
  found by name on the Desktop, in Documents and in the test folder - no need to find it on screen.
- open_url: {"text": "https://..."} - opens a web address in the default browser.
- close_app: {"app": "<one of: {apps}>"} - closes that app like its X button (a "save?" question may appear).
- attach_file: {"text": "<file name, with or without extension, or full path>"} - SENDS that local file
  in the chat app, from any window: the program opens the app and the chat, pastes the file, presses
  Enter and checks that it arrived - all in this ONE step (found by name on the Desktop, in Documents,
  Downloads and the test folder, also in subfolders).
- wait: {} - the screen is still changing (loading).
- subtask_done: {"text": "<what on the screenshot shows it>"} - the CURRENT subtask is already visibly
  reached; you then get the next subtask. Nothing is clicked.
- done: {"text": "<what was achieved>"} - ONLY when the whole task is visibly complete.
- ask_user: {"text": "<what you need>"} - login, password, captcha, a choice only the user can
  make, or if you are stuck.

Rules:
- Work only on the CURRENT subtask. Prefer marks over x/y. Use the element names exactly as listed.
- If the task names an application that is not the one in "The screenshot shows", open_app it FIRST -
  never type or click in another application for it.
- A window in "Open windows" without "<- in front" is NOT on the screenshot: clicking cannot reach
  it - bring it to the front with open_app. "Browser" / "浏览器" means the app marked (default browser).
- A dialog the task does not need (file picker, settings, a popup) is in front: close it with
  hotkey "esc" or its Cancel / 取消 / 关闭 button, do not work inside it.
- To write NEW content in an editor that already shows a document, open a new one first (hotkey
  "ctrl+n" or the New tab button). Never type into or save over an existing document the task does
  not name.
- Prefer open_file / open_url / close_app when they do the job: they do not depend on reading the
  screen. Typing, menus and dialogs inside an app still happen on the screen.
- To save into a folder listed under "Folders", type its FULL path plus the file name into the Save
  dialog's file name field (e.g. C:\\Users\\me\\Desktop\\note_1) and press Save - no clicking through folders.
- In File Explorer and on the desktop, open a file or folder with double_click; a single click only
  selects it.
- To send a FILE in a chat: attach_file, nothing before or after it. Never click a file message
  in the chat, never look for the file in a file dialog or in File Explorer.
- Text typed into a chat or search box is NOT sent yet: end it with "\\n" (Enter) or click the send /
  search button. A message is sent only when it shows up in the conversation, not in the input box.
- For type, give the mark of the field unless the last result proves the cursor is already in it.
- "Task type" says how to treat results that were already there before you started:
  DO IT NOW  - it must happen in THIS run: an old message with the same text or an existing file does
               not count; there must be a step of yours whose result shows it.
  MAKE SURE  - only the end state matters: if it is already so, answer done WITHOUT doing it again
               (no duplicate message, no second file).
- The LAST subtask done = the whole Task done: judge it against the Task line at the top, not
  against the wording of the plan (a plan can stop too early, e.g. at "text typed"). What is listed
  under "Done in this run" IS done, even when it is not on this screenshot (another app is in front).
- Say subtask_done / done ONLY with evidence you can point to: in the screenshot, in "The screenshot
  shows" or in "Open windows" (e.g. a newly opened file is a window in that list). The result of your
  last step tells you what really changed; never assume an effect it does not show.
- Never delete files, never empty the recycle bin, never enter passwords, never send anything
  except what the task asks for.
- If your last action did not have the expected effect, do something different."""


@dataclass
class StepLog:
    """One finished step, as the model sees it next turn (compact: no transcript, no old images)."""
    action: str      # e.g. 'click mark 7 ("保存")'
    expected: str
    result: str      # what verification observed, e.g. 'OK: "新建" appeared' / 'no visible change'


@dataclass
class StepPrompt:
    system: str
    user: str
    image: Image.Image                  # screenshot with numbered badges (whole window, only scaled)
    marks: list[Mark]
    schema: dict = field(default_factory=lambda: ACTION_SCHEMA)


def plan_text(plan: list[str], current: int) -> str:
    lines = []
    for i, s in enumerate(plan):
        tag = "done" if i < current else ("CURRENT" if i == current else "todo")
        lines.append(f"{i + 1}. [{tag}] {s}")
    return "\n".join(lines) if lines else "(no plan)"


def history_text(steps: list[StepLog], last_n: int = 5) -> str:
    if not steps:
        return "(none yet)"
    first = len(steps) - min(len(steps), last_n) + 1
    return "\n".join(f"{first + i}. {s.action} | expected: {s.expected} | result: {s.result}"
                     for i, s in enumerate(steps[-last_n:]))


def windows_text(windows: list[dict]) -> str:
    """[{"title": .., "foreground": bool}] -> one line each; the foreground one first."""
    if not windows:
        return "(none)"
    ws = sorted(windows, key=lambda w: not w.get("foreground"))
    return "\n".join(f"- {w['title']}" + ("  <- in front" if w.get("foreground") else "") for w in ws[:12])


def screen_text(perception: PerceptionResult, address: str | None = None) -> str:
    """Which window the screenshot shows (title, program) and, in a browser, the page address -
    read by the program, so the model does not have to guess them from pixels."""
    w = perception.window or {}
    if not w:
        return "No window of an allowed app is open (the screenshot is empty) - use open_app."
    line = f"{w.get('title', '')} ({w.get('process', '?')})"
    return line + (f"\nAddress bar: {address}" if address else "")


def context_text(context: dict | None) -> str:
    """What the app's adapter read (the program, not the model): e.g. which WeChat chat is open.
    Measured: without it the model said "I'm in <name>'s chat window" 3 times while another chat
    (or 文件传输助手) was open, and typed into the wrong chats."""
    if not context or "chat" not in context:
        return ""
    chat = context.get("chat")
    return ("\nOpen chat (its title, read by the program): " + repr(chat)) if chat else \
        "\nOpen chat: none (no chat title readable)"


def build_step_prompt(task: str, plan: list[str], current: int, perception: PerceptionResult,
                      apps: list[str], windows: list[dict] | None = None, steps: list[StepLog] | None = None,
                      max_marks: int = 120, max_side: int = 1280, address: str | None = None,
                      must_act: bool | None = None, folders: dict | None = None,
                      hints: str | None = None, done: list[str] | None = None,
                      context: dict | None = None) -> StepPrompt:
    """Everything for one model call. The badge image covers the WHOLE captured window (no crop), so
    an x/y answer in 0..1000 maps straight to screenshot pixels (planning.parse.to_pixel)."""
    marks = collect_marks(perception, max_marks=max_marks)
    w, h = perception.image.size
    view = render_som(perception.image, marks, roi=(0, 0, w, h), max_side=max_side)
    user = "\n\n".join([
        f"Task: {task}" + ("" if must_act is None else "\nTask type: " + (
            "DO IT NOW (results that already existed do not count)" if must_act
            else "MAKE SURE (if it is already so, just answer done - do not repeat it)")),
        "Plan:\n" + plan_text(plan, current),
        *(["Done in this run (checked by the program - never do these again):\n"
            + "\n".join(f"- {x}" for x in done)] if done else []),
        "Open windows:\n" + windows_text(windows or []),
        *(["Folders:\n" + "\n".join(f"- {k}: {v}" for k, v in folders.items())] if folders else []),
        "The screenshot shows:\n" + screen_text(perception, address) + context_text(context),
        *([f"How to use {(perception.window or {}).get('title') or 'this app'}:\n{hints}"] if hints else []),
        "Your recent steps:\n" + history_text(steps or []),
        "Elements on the screenshot (number: [role] name):\n" + marks_prompt_text(marks),
        "Reply with ONE JSON action for the CURRENT subtask.",
    ])
    return StepPrompt(SYSTEM.replace("{apps}", ", ".join(apps) or "(none)"), user, view.image, marks)
