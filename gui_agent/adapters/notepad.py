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

Config (apps: 记事本:):
    adapter: notepad
    dismiss_missing_file: {messages: ["Cannot find", "找不到"], buttons: [OK, 确定]}
"""
from __future__ import annotations

import logging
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
