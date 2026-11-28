"""Standard data types passed between modules (FR-004).

Coordinate convention (IMPORTANT, read this before writing actions):
  * Every box / point stored here is in *screenshot pixel space* of the captured
    monitor: (0, 0) is the top-left pixel of the image you see in runs/*.png.
  * The executor converts pixel space -> OS "logical" space using
    `ScreenInfo.to_screen()`. On Retina macOS / scaled Windows the two differ
    (e.g. a 2880x1800 screenshot of a 1440x900-point screen => scale 0.5).
  * Keeping ONE convention end-to-end is what lets the VLM in week 2 answer
    "click (812, 344)" in image pixels and still hit the right spot.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any

from PIL import Image


@dataclass(frozen=True)
class BBox:
    """Axis-aligned box in screenshot pixels. x2/y2 are exclusive."""

    x1: int
    y1: int
    x2: int
    y2: int

    @classmethod
    def from_polygon(cls, poly) -> "BBox":
        """OCR engines return 4-point polygons; collapse to an axis-aligned box."""
        xs = [float(p[0]) for p in poly]
        ys = [float(p[1]) for p in poly]
        return cls(int(min(xs)), int(min(ys)), int(round(max(xs))), int(round(max(ys))))

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    @property
    def center(self) -> tuple[int, int]:
        return ((self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2)

    @property
    def area(self) -> int:
        return max(0, self.width) * max(0, self.height)

    def scaled(self, factor: float) -> "BBox":
        return BBox(*(int(round(v * factor)) for v in (self.x1, self.y1, self.x2, self.y2)))

    def to_list(self) -> list[int]:
        return [self.x1, self.y1, self.x2, self.y2]


@dataclass
class OCRItem:
    """One recognised text block. `id` is what the planner will reference later."""

    id: int
    text: str
    bbox: BBox
    confidence: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "text": self.text,
            "bbox": self.bbox.to_list(),
            "center": list(self.bbox.center),
            "confidence": round(float(self.confidence), 4),
        }


@dataclass
class ScreenInfo:
    """Geometry of the captured monitor, needed to map pixels -> OS coordinates."""

    left: int            # monitor origin in OS logical coords (multi-monitor offset)
    top: int
    logical_width: int   # monitor size in OS logical coords (what pyautogui uses)
    logical_height: int
    pixel_width: int     # screenshot size in pixels
    pixel_height: int

    @property
    def scale_x(self) -> float:
        return self.logical_width / self.pixel_width

    @property
    def scale_y(self) -> float:
        return self.logical_height / self.pixel_height

    def to_screen(self, x: float, y: float) -> tuple[int, int]:
        """Screenshot pixel (x, y) -> absolute OS logical coordinate."""
        return (int(round(self.left + x * self.scale_x)), int(round(self.top + y * self.scale_y)))

    def from_screen(self, sx: float, sy: float) -> tuple[int, int]:
        """Absolute OS logical coordinate -> screenshot pixel. Inverse of to_screen().

        Used to draw where the OS cursor is (pyautogui.position()) onto a screenshot.
        """
        return (int(round((sx - self.left) / self.scale_x)), int(round((sy - self.top) / self.scale_y)))

    def contains_pixel(self, x: float, y: float) -> bool:
        return 0 <= x < self.pixel_width and 0 <= y < self.pixel_height


@dataclass
class PerceptionResult:
    """Output of one perception round: image + OCR text list + UI boxes (FR-004).

    ui_elements: UI Automation controls of the captured window (ui_tree.UIElement), in the same
    pixel space as the OCR boxes. Empty for full-screen captures or apps without UIA (WeChat)."""

    image: Image.Image
    screen: ScreenInfo
    ocr_items: list[OCRItem] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)
    timings: dict[str, float] = field(default_factory=dict)  # seconds per stage
    image_path: str | None = None
    ui_elements: list = field(default_factory=list)
    ui_error: str | None = None      # why UIA reading failed, if it did (perception then = OCR only)
    ui_stats: dict = field(default_factory=dict)  # UIA read: kept, visited, truncated (time/size limit), seconds
    window: dict = field(default_factory=dict)    # which window this is: {"title", "process", "hwnd"} (agent)

    def all_text(self) -> list[str]:
        """Every piece of text perception knows about: OCR boxes + UIA names + UIA text content.
        Used to verify an action's effect ("did X newly appear?") from BOTH sources."""
        out = [it.text for it in self.ocr_items]
        for e in self.ui_elements:
            if e.name:
                out.append(e.name)
            if e.value:
                out.append(e.value)
        return out

    def to_dict(self, include_image: bool = False) -> dict[str, Any]:
        """JSON-serialisable form; this is what gets logged and (week 2) fed to the prompt."""
        d = {
            "timestamp": self.timestamp,
            "image_path": self.image_path,
            "image_size": [self.screen.pixel_width, self.screen.pixel_height],
            "screen": asdict(self.screen),
            "timings": {k: round(v, 4) for k, v in self.timings.items()},
            "ocr_items": [it.to_dict() for it in self.ocr_items],
            "ui_elements": [e.to_dict() for e in self.ui_elements],
            "ui_error": self.ui_error,
            "ui_stats": self.ui_stats,
            "window": self.window,
        }
        if include_image:
            d["image"] = self.image
        return d

    def to_prompt_text(self, max_items: int = 150) -> str:
        """Compact text listing for an LLM prompt (draft; finalised in week 2/3, FR-304)."""
        lines = [f"Screen size: {self.screen.pixel_width}x{self.screen.pixel_height} px"]
        for it in self.ocr_items[:max_items]:
            cx, cy = it.bbox.center
            lines.append(f"[{it.id}] \"{it.text}\" center=({cx},{cy}) box={it.bbox.to_list()} conf={it.confidence:.2f}")
        return "\n".join(lines)
