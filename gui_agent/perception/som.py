"""Set-of-Marks: number every actionable element on the screenshot, so a (small) VLM answers
"7" instead of guessing pixel coordinates.  Idea from local-agent projects (OmniParser-style).

  marks = collect_marks(perception)          # UIA controls + OCR text (+ optional shape boxes), de-duplicated
  view  = render_som(perception.image, marks)  # crop to the marks, resize for the model, draw numbered badges
  marks_prompt_text(marks)                    # "7: [Button] 保存"  - matches the numbers on the image
  mark_action(marks, 7, "click")              # -> {"action": "click", "x": .., "y": ..} in screenshot pixels

Coordinates: marks live in SCREENSHOT pixels (like OCR boxes); ActionExecutor + ScreenInfo map them
to the screen (DPI handled). The rendered view is only for the model's eyes; a chosen mark is
always resolved from its own bbox, never from the resized image.
"""
from __future__ import annotations

from dataclasses import dataclass

from PIL import Image, ImageDraw

from .types import BBox, PerceptionResult
from .ui_tree import CLICKABLE_TYPES
from .visualize import _font

COLORS = [(230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180),
          (0, 128, 128), (240, 50, 230), (170, 110, 40), (128, 0, 0), (0, 0, 128)]
# UIA types that are containers / chrome, not targets (their names are often the window title)
SKIP_TYPES = {"WindowControl", "TitleBarControl", "PaneControl", "GroupControl", "CustomControl",
              "ToolBarControl", "MenuBarControl", "ScrollBarControl", "ThumbControl", "StatusBarControl",
              "SeparatorControl", "AppBarControl", "TabControl", "ListControl", "TreeControl", "TableControl",
              "DataGridControl"}
PRIORITY = {"uia": 0, "ocr": 1, "shape": 2}
# Text areas are often the biggest control in the window (Notepad's editor) - and the main target
# for "click into the text" / fill. The "more than half the window = container" rule must not drop them.
EDITABLE_TYPES = {"EditControl", "DocumentControl"}


def is_container(e, window_area: int) -> bool:
    """A UIA element that is chrome / a container, not something to act on."""
    return (e.depth == 0 or e.control_type in SKIP_TYPES
            or (e.bbox.area > 0.5 * window_area and e.control_type not in EDITABLE_TYPES))
CLICKABLE_ROLES = {t.replace("Control", "") for t in CLICKABLE_TYPES}


@dataclass
class Mark:
    id: int          # number drawn on the image (1-based, reading order)
    kind: str        # "uia" | "ocr" | "shape"
    text: str        # control name / OCR text / "" for shape boxes
    role: str        # UIA control type without "Control", "text", or "box"
    bbox: BBox       # screenshot pixels
    value: str = ""  # a text field's content (UIA Edit / ComboBox), listed as  = "..."

    @property
    def center(self) -> tuple[int, int]:
        return self.bbox.center

    def to_dict(self) -> dict:
        return {"id": self.id, "kind": self.kind, "text": self.text, "role": self.role,
                "bbox": self.bbox.to_list(), "center": list(self.center)}


# ------------------------------------------------------------------ collecting
def _iou(a: BBox, b: BBox) -> float:
    ix = max(0, min(a.x2, b.x2) - max(a.x1, b.x1))
    iy = max(0, min(a.y2, b.y2) - max(a.y1, b.y1))
    inter = ix * iy
    return inter / (a.area + b.area - inter) if inter else 0.0


def _inside(pt, b: BBox) -> bool:
    return b.x1 <= pt[0] < b.x2 and b.y1 <= pt[1] < b.y2


def _same_text(a: str, b: str) -> bool:
    a, b = "".join(a.split()).lower(), "".join(b.split()).lower()
    return bool(a and b) and (a in b or b in a)


def _duplicate(c: Mark, k: Mark) -> bool:
    """Is candidate `c` the same thing as already-kept mark `k`?"""
    if _iou(c.bbox, k.bbox) >= 0.5:
        return True
    if not _inside(c.center, k.bbox):
        return False
    # - text drawn inside a control with the same name (OCR of a UIA button)
    # - a shape box around something already marked
    # - any text inside a CLICKABLE control (e.g. the date/type columns of an Explorer row): it is
    #   part of that target, not a target of its own
    return _same_text(c.text, k.text) or c.kind == "shape" or (k.kind == "uia" and k.role in CLICKABLE_ROLES)


def detect_shapes(image: Image.Image, min_w: int = 24, min_h: int = 14, max_h: int = 90) -> list[BBox]:
    """Rectangular widgets (input boxes, buttons, checkboxes) from edges - for apps without UIA.
    No positions or labels are hard-coded: only size limits relative to typical controls."""
    import cv2
    import numpy as np

    grey = np.asarray(image.convert("L"))
    edges = cv2.Canny(grey, 30, 120)
    edges = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    h_img, w_img = grey.shape
    boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w >= min_w and min_h <= h <= max_h and w <= 0.9 * w_img:
            boxes.append(BBox(x, y, x + w, y + h))
    # keep the outer box of nested ones (the input field, not the text inside it)
    return [b for b in boxes if not any(o is not b and o.x1 <= b.x1 and o.y1 <= b.y1 and o.x2 >= b.x2
                                        and o.y2 >= b.y2 for o in boxes)]


def collect_marks(p: PerceptionResult, shapes: bool | None = None, max_marks: int = 80) -> list[Mark]:
    """UIA targets first (exact names, icons included), then OCR text, then (optional) shape boxes;
    duplicates removed in that priority. shapes=None -> only when the window has no UIA (e.g. WeChat)."""
    area = p.screen.pixel_width * p.screen.pixel_height
    cands = []
    for e in p.ui_elements:
        if is_container(e, area):
            continue
        if not e.name and not e.clickable:
            continue
        role = e.control_type.replace("Control", "")
        value = (e.value or "").strip() if role in ("Edit", "ComboBox") else ""
        cands.append(Mark(0, "uia", e.name, role, e.bbox, value))
    cands += [Mark(0, "ocr", it.text, "text", it.bbox) for it in p.ocr_items]
    if shapes or (shapes is None and not p.ui_elements):
        cands += [Mark(0, "shape", "", "box", b) for b in detect_shapes(p.image)]

    kept: list[Mark] = []
    for c in sorted(cands, key=lambda m: PRIORITY[m.kind]):      # stable: keeps tree/reading order
        if not any(_duplicate(c, k) for k in kept):
            kept.append(c)
    kept = kept[:max_marks]
    kept.sort(key=lambda m: (m.bbox.y1 // 12, m.bbox.x1))         # reading order for the numbers
    for i, m in enumerate(kept, 1):
        m.id = i
    return kept


# ------------------------------------------------------------------ rendering
@dataclass
class SomView:
    image: Image.Image          # what the model sees
    origin: tuple[int, int]     # crop top-left, screenshot pixels
    sx: float                   # view pixels per screenshot pixel (x)
    sy: float
    marks: dict[int, Mark]

    def to_view(self, x: float, y: float) -> tuple[float, float]:
        return (x - self.origin[0]) * self.sx, (y - self.origin[1]) * self.sy

    def to_pixel(self, vx: float, vy: float) -> tuple[int, int]:
        """A point on the view (if a model ever answers with coordinates) -> screenshot pixel."""
        return round(self.origin[0] + vx / self.sx), round(self.origin[1] + vy / self.sy)


def _roi(marks: list[Mark], w: int, h: int, margin: int = 24, min_w: int = 320, min_h: int = 200):
    if not marks:
        return 0, 0, w, h
    x1 = max(0, min(m.bbox.x1 for m in marks) - margin)
    y1 = max(0, min(m.bbox.y1 for m in marks) - margin)
    x2 = min(w, max(m.bbox.x2 for m in marks) + margin)
    y2 = min(h, max(m.bbox.y2 for m in marks) + margin)
    if x2 - x1 < min_w:                                   # don't zoom into a sliver
        cx = (x1 + x2) // 2
        x1, x2 = max(0, cx - min_w // 2), min(w, cx + min_w // 2)
    if y2 - y1 < min_h:
        cy = (y1 + y2) // 2
        y1, y2 = max(0, cy - min_h // 2), min(h, cy + min_h // 2)
    return x1, y1, x2, y2


def render_som(image: Image.Image, marks: list[Mark], roi: tuple | None = None, max_side: int = 1280,
               max_zoom: float = 2.0) -> SomView:
    """Crop to the marks, resize so the long side is <= max_side (zooming small regions up to
    max_zoom), draw a numbered badge per mark. The image is ALWAYS resized to the scale used
    for drawing, so badges sit exactly on their elements at any zoom (the reference
    implementation drew with a scale < 1 on an image it had not shrunk)."""
    x1, y1, x2, y2 = roi or _roi(marks, image.width, image.height)
    crop = image.convert("RGB").crop((x1, y1, x2, y2))
    scale = min(max_side / max(crop.width, crop.height), max_zoom)
    vw, vh = max(1, round(crop.width * scale)), max(1, round(crop.height * scale))
    if (vw, vh) != crop.size:
        crop = crop.resize((vw, vh), Image.BICUBIC if scale > 1 else Image.LANCZOS)
    view = SomView(crop, (x1, y1), vw / (x2 - x1), vh / (y2 - y1), {m.id: m for m in marks})

    draw = ImageDraw.Draw(view.image)
    font = _font(14)
    for m in marks:
        c = COLORS[(m.id - 1) % len(COLORS)]
        bx1, by1 = view.to_view(m.bbox.x1, m.bbox.y1)
        bx2, by2 = view.to_view(m.bbox.x2, m.bbox.y2)
        draw.rectangle([bx1, by1, bx2 - 1, by2 - 1], outline=c, width=2)
        label = str(m.id)
        tb = draw.textbbox((0, 0), label, font=font)
        tw, th = tb[2] - tb[0] + 6, tb[3] - tb[1] + 4
        tx, ty = bx1, by1 - th if by1 - th >= 0 else by1      # badge above the box if there is room
        draw.rectangle([tx, ty, tx + tw, ty + th], fill=c)
        draw.text((tx + 3, ty + 1 - tb[1]), label, fill="white", font=font)
    return view


# ------------------------------------------------------------------ model I/O
def marks_prompt_text(marks: list[Mark]) -> str:
    """One line per mark, numbers identical to the badges: 7: [Button] 保存"""
    if not marks:
        return "(no elements detected)"
    # a field's content says WHICH field it is (measured: the file name was typed into "Save as type:"
    # 3x; listed as  = "Text documents (*.txt)"  that box is clearly not the name field)
    def line(m):
        head = f"{m.id}: [{m.role}] {m.text}" if m.text else f"{m.id}: [{m.role}] (no text)"
        return head + (f' = "{m.value[:60]}"' if m.value else "")

    return "\n".join(line(m) for m in marks)


def mark_action(marks, mark_id, action: str = "click") -> dict:
    """The model said "7" -> an executor action at mark 7's centre (screenshot pixels)."""
    by_id = marks if isinstance(marks, dict) else {m.id: m for m in marks}
    try:
        m = by_id[int(mark_id)]
    except (KeyError, TypeError, ValueError):
        raise ValueError(f"no mark {mark_id!r}; valid: 1..{len(by_id)}") from None
    x, y = m.center
    return {"action": action, "x": x, "y": y, "reason": f"mark {m.id} [{m.role}] {m.text}".strip()}
