"""Action schema: the contract between the planner (week 2 VLM) and the executor.

The VLM will emit JSON like:
    {"action": "click", "x": 812, "y": 344}
    {"action": "click", "element_id": 17}          # refer to an OCR box
    {"action": "type", "text": "下午三点开会"}
    {"action": "hotkey", "keys": ["ctrl", "s"]}
    {"action": "scroll", "amount": -5, "x": 600, "y": 400}
    {"action": "drag", "x": 100, "y": 100, "x2": 400, "y2": 300}
    {"action": "wait", "seconds": 1.0}
    {"action": "open_app", "app": "微信"}           # allow-listed apps only (config apps:)
    {"action": "open_path", "text": "C:/.../a.txt"} # system channel: a checked document path or http(s) URL
    {"action": "close_app", "app": "记事本"}        # system channel: close the app's windows normally
    {"action": "attach_path", "text": "C:/.../a.pdf"}  # system channel: file onto the clipboard + Ctrl+V
    {"action": "done"}

Coordinates are screenshot pixels (see perception/types.py).
`Action.from_dict` does structural validation; week 2 adds a tolerant JSON parser
in front of it for messy LLM output.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

POINT_ACTIONS = {"click", "double_click", "right_click", "move"}
ALL_ACTIONS = POINT_ACTIONS | {"drag", "scroll", "type", "key", "hotkey", "wait", "open_app", "done",
                               "open_path", "close_app", "attach_path"}


class ActionValidationError(ValueError):
    pass


@dataclass
class Action:
    action: str
    x: float | None = None
    y: float | None = None
    x2: float | None = None
    y2: float | None = None
    element_id: int | None = None
    button: str = "left"
    text: str | None = None
    key: str | None = None
    keys: list[str] = field(default_factory=list)
    amount: int = 0
    seconds: float = 0.0
    app: str | None = None
    reason: str | None = None  # model's rationale; logged, never executed

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Action":
        if not isinstance(d, dict):
            raise ActionValidationError(f"action must be an object, got {type(d).__name__}")
        name = str(d.get("action", "")).strip().lower()
        if name not in ALL_ACTIONS:
            raise ActionValidationError(f"unknown action '{name}', expected one of {sorted(ALL_ACTIONS)}")
        known = set(cls.__dataclass_fields__)
        a = cls(**{k: v for k, v in d.items() if k in known})
        a.action = name
        a.validate()
        return a

    def validate(self) -> None:
        def num(v, n):
            if not isinstance(v, (int, float)) or isinstance(v, bool):
                raise ActionValidationError(f"{self.action}: '{n}' must be a number, got {v!r}")

        if self.action in POINT_ACTIONS:
            if self.element_id is None:
                if self.x is None or self.y is None:
                    raise ActionValidationError(f"{self.action}: needs x,y or element_id")
                num(self.x, "x"), num(self.y, "y")
            if self.button not in ("left", "right", "middle"):
                raise ActionValidationError(f"bad button {self.button!r}")
        elif self.action == "drag":
            for n in ("x", "y", "x2", "y2"):
                num(getattr(self, n), n)
        elif self.action == "scroll":
            if not isinstance(self.amount, int) or self.amount == 0:
                raise ActionValidationError("scroll: 'amount' must be a non-zero int (+up / -down)")
        elif self.action == "type":
            if not isinstance(self.text, str) or not self.text:
                raise ActionValidationError("type: 'text' must be a non-empty string")
        elif self.action == "key":
            if not self.key:
                raise ActionValidationError("key: 'key' required, e.g. 'enter'")
        elif self.action == "hotkey":
            if not self.keys or not all(isinstance(k, str) for k in self.keys):
                raise ActionValidationError("hotkey: 'keys' must be a list of key names")
            self.keys = [k.lower() for k in self.keys]
        elif self.action in ("open_app", "close_app"):
            if not isinstance(self.app, str) or not self.app.strip():
                raise ActionValidationError(f"{self.action}: 'app' must be a non-empty app name")
        elif self.action in ("open_path", "attach_path"):
            if not isinstance(self.text, str) or not self.text.strip():
                raise ActionValidationError(f"{self.action}: 'text' must be a file path" +
                                            (" or URL" if self.action == "open_path" else ""))
        elif self.action == "wait":
            num(self.seconds, "seconds")
            if not 0 <= self.seconds <= 30:
                raise ActionValidationError("wait: seconds must be in [0, 30]")

    def to_dict(self) -> dict[str, Any]:
        """Only non-default fields, so logs stay readable."""
        default = Action(action=self.action)
        return {k: v for k, v in asdict(self).items() if k == "action" or v != getattr(default, k)}


@dataclass
class ActionResult:
    action: dict[str, Any]
    success: bool
    error: str | None = None
    screen_point: tuple[int, int] | None = None  # where the OS cursor actually went
    duration: float = 0.0
    screen_changed: bool | None = None           # filled by verify step
    change_ratio: float | None = None
    blocked: bool = False                        # rejected by safety guard
    info: dict | None = None                     # extra outcome data (e.g. open_app window/state)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
