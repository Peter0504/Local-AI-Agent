"""Notepad (记事本) adapter: confirm Notepad's "file not found" notices before the window is read.

Win11 Notepad restores the tabs of the last session. A restored tab whose file is gone shows, inside
the Notepad window, a notice "Cannot find the <path> file." with one button, OK - and it blocks typing
and Ctrl+N until confirmed. Measured in run eval: after the test files were deleted, every save_file
run started with 1-3 of them (one per missing tab, the next appears when the previous is confirmed);
the model spent 2-3 steps clicking OK, pressed esc (no effect), or typed while it was open.

prepare(hwnd) runs before every read of a Notepad window (agent.build_agent -> focus) and confirms
them through UI Automation (Invoke on the button = a click without the mouse; Enter as fallback).
Only a NOTICE is confirmed: the message must match `messages` and every button of the dialog must be
an acknowledgement (`buttons`). A choice such as "Do you want to save?" (Save / Don't save / Cancel)
is never touched - deciding that is not the program's job.

Restored tabs whose file still exists (or unsaved tabs) open in front as well. Measured in run accept
9be5a79: A02 opened Notepad on the previous task's unsaved "*产品手册目录" and saved both texts into the
new file; A19 opened on A04's unsaved "*会议记录_1169.txt" and spent its step budget getting out of it.
fresh_tab() is the program's answer: the first time a run sees a Notepad window, if the tab in front
is neither blank nor a document the task names, the program presses Ctrl+N and checks that a blank
tab is now in front. The old tab is left exactly as it was (it may be the user's own unsaved work) -
the program only opens a new tab, never closes or discards one.

Config (apps: 记事本:):
    adapter: notepad
    dismiss_missing_file: {messages: ["Cannot find", "找不到"], buttons: [OK, 确定]}
"""
from __future__ import annotations

import logging
import ntpath
import re
import time

from .base import AppAdapter

log = logging.getLogger(__name__)

# a dialog with any of these buttons asks for a DECISION - never confirmed automatically
CHOICE_WORDS = ("save", "保存", "don't", "不保存", "cancel", "取消", "yes", "no", "是", "否")


def choose_button(items: list[tuple[str, str]], messages, buttons) -> str | None:
    """The acknowledgement button to press in one dialog, or None.
    items: (control type, name) of the dialog's elements, e.g. ("TextControl", "Cannot find ...")."""
    texts = [n for t, n in items if t != "ButtonControl" and n]
    names = [n.strip() for t, n in items if t == "ButtonControl" and n and n.strip()]
    if not any(m.lower() in t.lower() for t in texts for m in messages):
        return None
    if any(w in n.lower() for n in names for w in CHOICE_WORDS):
        return None                                   # a choice, not a notice
    return next((n for n in names if n in buttons), None)


def _dialog_of(ctrl, buttons, auto):
    """(items, button control) of the smallest ancestor of `ctrl` that contains an ack button."""
    anc = ctrl
    for _ in range(4):
        anc = anc.GetParentControl()
        if anc is None:
            return None
        found = [(c, c.ControlTypeName, c.Name or "") for c, _d in auto.WalkControl(anc, maxDepth=4)]
        btn = next((c for c, t, n in found if t == "ButtonControl" and (n or "").strip() in buttons), None)
        if btn is not None:
            return [(t, n) for _c, t, n in found], btn
    return None


def dismiss_dialogs(hwnd, messages, buttons, max_dialogs: int = 10, wait: float = 0.5) -> list[str]:
    """Confirm "file not found" notices in the window `hwnd`, one after the other (each restored tab
    whose file is gone shows its own). Returns the messages confirmed (empty: there was none)."""
    import uiautomation as auto

    done: list[str] = []
    root = auto.ControlFromHandle(hwnd)
    for _ in range(max_dialogs):
        msg_ctrl = next((c for c, _d in auto.WalkControl(root, maxDepth=15)
                         if c.ControlTypeName != "ButtonControl" and c.Name
                         and any(m.lower() in c.Name.lower() for m in messages)), None)
        if msg_ctrl is None:
            break
        dialog = _dialog_of(msg_ctrl, buttons, auto)
        if dialog is None or choose_button(dialog[0], messages, buttons) is None:
            log.info("notepad: %r is not a plain notice - left for the model", msg_ctrl.Name)
            break
        btn = dialog[1]
        try:
            btn.GetInvokePattern().Invoke()
        except Exception:  # noqa: BLE001  no Invoke pattern -> a real click, then Enter
            try:
                btn.Click(simulateMove=False)
            except Exception:  # noqa: BLE001
                auto.SendKeys("{Enter}")
        done.append(msg_ctrl.Name)
        time.sleep(wait)                          # the next missing tab's notice appears after this one
    return done


_MAIN = re.compile(r"\s-\s(?:Notepad|记事本)$")                  # the main window, not "Save as" & co.
_BLANK = re.compile(r"^(?:Untitled|无标题)\s-\s(?:Notepad|记事本)$")   # an empty new tab ("*" = typed in)
_FILE_TAB = re.compile(r"^\*?\s*(.+?\.[A-Za-z0-9]{1,5})\s-\s")       # a tab with a file: "<name>.<ext> - "


def tab_to_leave(title: str, task: str) -> str | None:
    """The tab in front, by name, when the task should NOT be typed into it (the program then opens a
    new tab); None = blank already, a document the task names, or not the main Notepad window.
    An unsaved tab without a file is titled by its first line ("*产品手册目录") - never the task's."""
    t = (title or "").strip()
    if not _MAIN.search(t) or _BLANK.match(t):
        return None
    m = _FILE_TAB.match(t)
    if m and ntpath.splitext(m.group(1))[0].lower() in task.lower():
        return None
    return _MAIN.sub("", t).lstrip("*").strip() or t


def _ctrl_n(hwnd) -> bool:
    """Ctrl+N into Notepad - only if it is (or can be brought) in front."""
    import pyautogui

    from ..perception.window import activate_window, is_foreground

    if not is_foreground(hwnd):
        activate_window(hwnd)
        time.sleep(0.3)
    if not is_foreground(hwnd):
        return False
    pyautogui.hotkey("ctrl", "n")
    return True


def _title_of(hwnd) -> str:
    from ..perception.window import window_info

    return (window_info(hwnd) or {}).get("title", "")


class NotepadAdapter(AppAdapter):
    name = "notepad"
    MESSAGES = ("Cannot find", "找不到")
    BUTTONS = ("OK", "确定")
    MAX_DIALOGS = 10

    def __init__(self, cfg: dict | None = None):
        super().__init__(cfg)
        d = self.cfg.get("dismiss_missing_file") or {}
        self.messages = tuple(d.get("messages") or self.MESSAGES)
        self.buttons = tuple(d.get("buttons") or self.BUTTONS)
        self.dismissed: list[str] = []            # notices confirmed by the last prepare() (for the log)

    def prepare(self, hwnd) -> bool:
        """Base preparation (maximise if configured), then confirm "file not found" notices.
        True = the window changed (the caller waits a moment before capturing)."""
        changed = super().prepare(hwnd)
        self.dismissed = dismiss_dialogs(hwnd, self.messages, self.buttons, self.MAX_DIALOGS) if hwnd else []
        return changed or bool(self.dismissed)

    def fresh_tab(self, hwnd, title: str, task: str, press=None, title_of=None, sleep=time.sleep) -> str | None:
        """A blank tab in front instead of a left-over one (see the module doc). Returns the sentence
        for the agent's history when the program opened one, else None."""
        press, title_of = press or _ctrl_n, title_of or _title_of
        old = tab_to_leave(title, task)
        if not old or not press(hwnd):
            return None
        for _ in range(4):                        # the new tab takes a moment
            sleep(0.25)
            if _BLANK.match(title_of(hwnd).strip()):
                # measured (accept fc50438, A20 r2): "opened a NEW blank tab" read as an instruction - the model
                # clicked "Add New Tab" and landed on the old tab again; the note says it is already done
                return (f"the program opened a NEW blank tab (ctrl+n), it is in front now: Notepad had opened on "
                        f"{old!r}, left from an earlier session and not named by the task - that tab is left "
                        f"unchanged. Type into the blank tab in front; do not open or switch tabs")
        log.info("notepad: ctrl+n did not bring a blank tab to the front (was %r)", old)
        return None
