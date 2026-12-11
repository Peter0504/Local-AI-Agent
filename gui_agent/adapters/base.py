"""Application Adapter: what the agent knows about ONE application, behind one interface.

The agent loop (agent.py) is application-independent. Everything specific to an app comes in here:

    prepare(h)  before reading the window (e.g. maximise it - config `maximize: true`)
    hints(p)    layer 1 - how to operate the app (keyboard shortcuts ...), shown to the model
    context(p)  what the app is showing, read by the program (e.g. {"chat": "文件传输助手"})
    check(d, p) layer 2 - verify an action BEFORE it runs; a sentence = refused (layer 3, deciding,
                stays with the model)

Data lives in config (`apps: <name>:` - hints, send_to, layout numbers): editable without code.
Behaviour lives in an adapter class (how to read a chat title differs per app: WeChat has no UI
Automation -> OCR + layout; an app with UIA could read the control names directly).
An app without its own adapter gets this generic one: only its config hints, no checks.
"""
from __future__ import annotations

from ..planning.prompt import CLICKS


class AppAdapter:
    name = "generic"
    processes: tuple[str, ...] = ()        # filled from config by adapters.build_adapters
    ocr = None                             # the agent's OCR engine (build_agent), for zoomed re-reads

    def __init__(self, cfg: dict | None = None):
        self.cfg = dict(cfg or {})

    def hints(self, p=None) -> str | None:
        """Layer 1: how to use the app (config `hints`)."""
        return self.cfg.get("hints") or None

    def prepare(self, hwnd) -> bool:
        """Before the window is read. Config `maximize: true` -> the main window is maximised.
        Measured (WeChat, 100 %): maximised, the whole-window OCR found 37 texts instead of 19 and
        read the title "文件传输助手" with confidence 0.41 instead of 0.16. True = something changed
        (the caller waits a moment before capturing)."""
        if not (self.cfg.get("maximize") and hwnd):
            return False
        from ..perception import window

        return window.maximize_window(hwnd) == "maximised"

    def context(self, p) -> dict:
        """What the app shows, read by the program - empty for apps nothing is known about."""
        return {}

    def check(self, d, p) -> str | None:
        """Layer 2: None = the action may run; a sentence = refused, shown to the model."""
        return None

    def blocked(self, window: dict | None) -> str | None:
        """Why this window cannot show what the program opened (config `blocked_titles`: exact window
        title -> reason). Measured (accept 9be5a79): Chrome stayed on its profile picker, window title
        exactly "Google Chrome"; 8 searches ended as "no results page came to the front"."""
        return (self.cfg.get("blocked_titles") or {}).get(((window or {}).get("title") or "").strip())


def is_send(d) -> bool:
    """Would this action SEND what is in a chat box? Enter (also at the end of typed text, also
    Ctrl+Enter) or a click on a 发送 / Send button. Shared by all chat adapters."""
    for a in d.actions:
        if a.get("action") == "type" and a.get("text", "").endswith("\n"):
            return True
        if a.get("key") == "enter" or "enter" in (a.get("keys") or []):
            return True
    return d.kind in CLICKS and any(w in (d.target or "") for w in ("发送", "Send"))
