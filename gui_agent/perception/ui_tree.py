"""UI element detection from the OS accessibility tree (Windows UI Automation).

Two jobs:
  1. Ground truth for evaluating OCR: every control's name + exact box, no hand labelling.
  2. A perception input in its own right (PRD §3 "UI element detection"): buttons, edits,
     icons without text, with their control type — things OCR cannot see.

Limits (be honest about these in the report):
  * Apps that draw their own UI (WeChat, games, some Qt/Electron apps) expose little or nothing.
  * `Name` is the accessible name, not always the visible text: icon buttons are named
    "Bold" / "粗体" but show no text. `text_visible` is a heuristic that flags those.
  * Big trees (Excel grid, long web pages) are slow to walk; max_elements / time_budget cap it.

Windows only (pip install uiautomation). macOS AX / Linux AT-SPI: not implemented (the agent targets Windows).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from .types import BBox, ScreenInfo


def clean_name(name: str | None) -> str:
    """A control name as text: drop invisible FORMAT characters (Unicode category Cf: zero-width
    space U+200B, joiners, direction marks, BOM...) that apps leave in names - Explorer's "复制" is
    "复制\u200b\u200b". They break text matching and end up in the model's prompt."""
    import unicodedata

    return "".join(ch for ch in (name or "") if unicodedata.category(ch) != "Cf").strip()

# Control types whose Name is normally rendered as visible text.
TEXT_TYPES = {
    "ButtonControl", "MenuItemControl", "TextControl", "TabItemControl", "ListItemControl",
    "TreeItemControl", "HyperlinkControl", "HeaderItemControl", "DataItemControl",
    "CheckBoxControl", "RadioButtonControl", "SplitButtonControl", "TitleBarControl",
}
# Types whose Name is usually a label/description, not text drawn inside the box.
NON_TEXT_TYPES = {"EditControl", "DocumentControl", "PaneControl", "WindowControl", "GroupControl",
                  "ToolBarControl", "MenuBarControl", "ScrollBarControl", "ImageControl", "CustomControl",
                  "ComboBoxControl", "ListControl", "TreeControl", "TableControl", "DataGridControl",
                  "TabControl", "StatusBarControl", "SeparatorControl", "ThumbControl", "AppBarControl"}
CLICKABLE_TYPES = {"ButtonControl", "MenuItemControl", "TabItemControl", "ListItemControl", "TreeItemControl",
                   "HyperlinkControl", "CheckBoxControl", "RadioButtonControl", "SplitButtonControl",
                   "ComboBoxControl", "EditControl", "DataItemControl", "HeaderItemControl"}


@dataclass
class UIElement:
    id: int
    name: str
    control_type: str
    bbox: BBox                 # screenshot pixel space (same convention as OCR boxes)
    depth: int
    automation_id: str = ""
    class_name: str = ""
    enabled: bool = True
    text_visible: bool = True  # heuristic: is `name` actually drawn as text inside bbox?
    value: str | None = None   # text CONTENT of edit/document controls (Notepad's text, a rename box)
    # live-only (not serialised): the UIA control and its rect in OS coordinates at read time
    ctrl: object = field(default=None, repr=False, compare=False)
    screen_rect: tuple | None = field(default=None, repr=False, compare=False)

    @property
    def clickable(self) -> bool:
        return self.control_type in CLICKABLE_TYPES

    def to_dict(self) -> dict:
        return {"id": self.id, "name": self.name, "type": self.control_type, "bbox": self.bbox.to_list(),
                "center": list(self.bbox.center), "depth": self.depth, "automation_id": self.automation_id,
                "class_name": self.class_name, "enabled": self.enabled, "text_visible": self.text_visible,
                "clickable": self.clickable, "value": self.value}

    @classmethod
    def from_dict(cls, d: dict) -> "UIElement":
        return cls(d["id"], d["name"], d["type"], BBox(*d["bbox"]), d.get("depth", 0), d.get("automation_id", ""),
                   d.get("class_name", ""), d.get("enabled", True), d.get("text_visible", True), d.get("value"))


def _is_cjk(ch: str) -> bool:
    return "⺀" <= ch <= "鿿" or "豈" <= ch <= "﫿" or "＀" <= ch <= "￯"


def estimate_text_width(text: str, height: float) -> float:
    """Rough rendered width: CJK glyph ~ font size, Latin ~ 0.55 font size; font ~ 0.6 box height."""
    font = max(8.0, min(height * 0.6, 24.0))
    return sum(font if _is_cjk(c) else font * 0.55 for c in text)


def guess_text_visible(name: str, control_type: str, bbox: BBox) -> bool:
    """Heuristic: would this element's name be visibly printed inside its box?"""
    name = name.strip()
    if not name or control_type in NON_TEXT_TYPES:
        return False
    if len(name) > 60 or "\n" in name:          # tooltips / descriptions, not labels
        return False
    if len(name) > 1 and bbox.width <= 40 and bbox.width <= 1.3 * bbox.height:
        return False                             # small square box with a word for a name -> icon
    if bbox.width < 0.9 * estimate_text_width(name, bbox.height):
        return False                             # box too narrow for the text -> icon / truncated
    return control_type in TEXT_TYPES


VALUE_TYPES = {"EditControl", "DocumentControl"}
MAX_VALUE_CHARS = 2000


def read_value(ctrl, limit: int = MAX_VALUE_CHARS) -> str | None:
    """Text content of an edit/document control: ValuePattern first, TextPattern as fallback."""
    try:
        v = ctrl.GetValuePattern().Value
        if v is not None:
            return v[:limit]
    except Exception:  # noqa: BLE001  pattern not supported
        pass
    try:
        return ctrl.GetTextPattern().DocumentRange.GetText(limit)
    except Exception:  # noqa: BLE001
        return None


def read_ui_tree(screen: ScreenInfo, hwnd: int | None = None, max_depth: int = 30,
                 max_elements: int = 3000, time_budget: float = 5.0,
                 keep_controls: bool = False, read_values: bool = True) -> tuple[list[UIElement], dict]:
    """Walk the UIA tree of a window (default: the foreground window).

    Returns (elements, stats). Elements are limited to those visible inside the captured area
    described by `screen`, with boxes converted to that screenshot's pixel space.
    """
    import uiautomation as auto  # Windows only; importing it makes the process per-monitor DPI aware

    root = auto.ControlFromHandle(hwnd) if hwnd else auto.GetForegroundControl()
    if root is None:
        raise RuntimeError("no UI Automation element for that window")
    t0 = time.perf_counter()
    elements: list[UIElement] = []
    visited = truncated = 0
    for ctrl, depth in auto.WalkControl(root, includeTop=True, maxDepth=max_depth):
        visited += 1
        if len(elements) >= max_elements or time.perf_counter() - t0 > time_budget:
            truncated = 1
            break
        try:
            if ctrl.IsOffscreen:
                continue
            r = ctrl.BoundingRectangle
            if r.right - r.left <= 1 or r.bottom - r.top <= 1:
                continue
            x1, y1 = screen.from_screen(r.left, r.top)
            x2, y2 = screen.from_screen(r.right, r.bottom)
            # clip to the screenshot; skip if nothing left
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(screen.pixel_width, x2), min(screen.pixel_height, y2)
            if x2 - x1 <= 1 or y2 - y1 <= 1:
                continue
            name = clean_name(ctrl.Name)
            ctype = ctrl.ControlTypeName
            bbox = BBox(x1, y1, x2, y2)
            value = read_value(ctrl) if read_values and ctype in VALUE_TYPES else None
            elements.append(UIElement(
                id=len(elements), name=name, control_type=ctype, bbox=bbox, depth=depth,
                automation_id=ctrl.AutomationId or "", class_name=ctrl.ClassName or "",
                enabled=bool(ctrl.IsEnabled), text_visible=guess_text_visible(name, ctype, bbox), value=value,
                ctrl=ctrl if keep_controls else None,
                screen_rect=(r.left, r.top, r.right, r.bottom) if keep_controls else None))
        except Exception:  # noqa: BLE001  elements can vanish mid-walk (COMError); skip them
            continue
    stats = {"seconds": time.perf_counter() - t0, "visited": visited, "kept": len(elements),
             "truncated": bool(truncated), "root_name": root.Name, "root_type": root.ControlTypeName}
    return elements, stats
