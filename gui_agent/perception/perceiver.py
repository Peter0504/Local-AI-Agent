"""Perceiver = capture + OCR + (optional) save/overlay. One call = one perception round."""
from __future__ import annotations

import difflib
import time
from dataclasses import dataclass

from .ocr import OCREngine
from .screen import ScreenCapturer
from .types import BBox, OCRItem, PerceptionResult
from .visualize import draw_ocr_boxes


class Perceiver:
    def __init__(self, capturer: ScreenCapturer, ocr: OCREngine, save: bool = True, ui_reader=None):
        """ui_reader(screen: ScreenInfo, hwnd) -> (elements, stats): reads a window's UI Automation
        tree (ui_tree.read_ui_tree on Windows). None = OCR-only perception."""
        self.capturer = capturer
        self.ocr = ocr
        self.save = save
        self.ui_reader = ui_reader

    def perceive(self, prefix: str = "perceive", overlay: bool = False, region: dict | None = None,
                 ocr=True) -> PerceptionResult:
        """region: {left, top, width, height[, hwnd]} in OS coordinates (e.g. one app window);
        None = whole monitor. With an hwnd, that window's UIA controls are read too.
        Coordinates in the result are pixels of THAT capture; ScreenInfo maps them back to the screen.
        ocr: True = always (default); False = never; a function (elements, ui_stats) -> bool = read UIA
        FIRST and run OCR only if it says so (channels.py: a 'uia' app whose UIA read is poor)."""
        hwnd = (region or {}).get("hwnd")
        rect = {k: v for k, v in region.items() if k != "hwnd"} if region else None
        t0 = time.perf_counter()
        img, info = self.capturer.capture(rect) if rect else self.capturer.capture()
        t1 = time.perf_counter()
        elements, ui_error, ui_stats = [], None, {}
        if self.ui_reader is not None and hwnd:
            try:
                elements, ui_stats = self.ui_reader(info, hwnd)
            except Exception as e:  # noqa: BLE001  UIA is an extra source: never let it break perception
                ui_error = f"{type(e).__name__}: {e}"
        t2 = time.perf_counter()
        run_ocr = ocr(elements, ui_stats) or bool(ui_error) if callable(ocr) else bool(ocr)
        items = self.ocr.recognize(img) if run_ocr else []
        t3 = time.perf_counter()
        ui_stats = {**dict(ui_stats or {}), "ocr_ran": run_ocr}
        res = PerceptionResult(
            image=img,
            screen=info,
            ocr_items=items,
            timings={"capture": t1 - t0, "uia": t2 - t1, "ocr": t3 - t2, "total": t3 - t0},
            ui_elements=elements,
            ui_error=ui_error,
            ui_stats=ui_stats,
        )
        if self.save:
            res.image_path = self.capturer.save(img, prefix)
            if overlay:
                self.capturer.save(draw_ocr_boxes(img, items, show_text=True), prefix + "_ocr")
        return res


def match_score(text: str, query: str, min_ratio: float = 0.6) -> float:
    """How well one OCR box text matches a query: 3 = exact, 2..3 = contains it (tighter is
    better), min_ratio..1 = fuzzy (OCR typos), 0 = no match. Case- and edge-space-insensitive."""
    q, t = query.strip().lower(), text.strip().lower()
    if not q:
        return 0.0
    if t == q:
        return 3.0
    if q in t:
        return 2.0 + len(q) / max(len(t), 1)  # prefer tighter containment
    r = difflib.SequenceMatcher(None, q, t).ratio()
    return r if r >= min_ratio else 0.0


def find_text(items: list[OCRItem], query: str, min_ratio: float = 0.6) -> OCRItem | None:
    """Locate the OCR block that best matches `query`.

    Priority: exact match > substring > fuzzy (difflib ratio). Ties -> higher confidence.
    """
    item, _ = find_any(items, [query], min_ratio)
    return item


def find_any(items: list[OCRItem], queries, min_ratio: float = 0.6) -> tuple[OCRItem | None, str | None]:
    """Best match for ANY of several alternative labels, e.g. ["File", "文件"] for an app whose UI
    language we don't know. Returns (item, the query it matched). The same scoring as find_text, so
    an exact "File" beats a box that merely contains "文件"; ties go to the higher OCR confidence."""
    if isinstance(queries, str):
        queries = [queries]
    best, best_q, best_score = None, None, 0.0
    for q in queries:
        for it in items:
            score = match_score(it.text, q, min_ratio)
            if score == 0.0:
                continue
            score += it.confidence * 1e-3  # tie-breaker only
            if score > best_score:
                best, best_q, best_score = it, q, score
    return best, best_q


@dataclass
class Target:
    """Where to act, and which perception source found it."""

    source: str                 # "uia" | "ocr"
    text: str                   # the element name / OCR text that matched
    query: str                  # which of the requested labels matched
    bbox: BBox                  # pixel space of the capture
    ocr_id: int | None = None   # for source == "ocr": OCRItem.id
    control_type: str | None = None

    @property
    def center(self) -> tuple[int, int]:
        return self.bbox.center

    def to_dict(self) -> dict:
        return {"source": self.source, "text": self.text, "query": self.query, "bbox": self.bbox.to_list(),
                "center": list(self.center), "ocr_id": self.ocr_id, "control_type": self.control_type}


UIA_SKIP_TYPES = {"WindowControl", "TitleBarControl"}  # their name is the window title, not a target


def locate(perception: PerceptionResult, queries, min_ratio: float = 0.6) -> Target | None:
    """Find a label on screen. UI Automation first (real control names: no OCR misreads, works
    for icons too), OCR as the fallback (apps without UIA, menus drawn outside the window tree).

    UIA match = exact or 'contains' (score >= 2): names are exact text, so fuzzy matching is not
    needed and would only add false hits. Ties prefer clickable controls, then deeper (more
    specific) ones.
    """
    queries = [queries] if isinstance(queries, str) else list(queries)
    best, best_q, best_score = None, None, 0.0
    for e in perception.ui_elements:
        if not e.name or e.depth == 0 or e.control_type in UIA_SKIP_TYPES:
            continue
        for q in queries:
            sc = match_score(e.name, q, min_ratio)
            if sc < 2.0:
                continue
            sc += (0.5 if e.clickable else 0.0) + e.depth * 1e-3
            if sc > best_score:
                best, best_q, best_score = e, q, sc
    if best is not None:
        return Target("uia", best.name, best_q, best.bbox, control_type=best.control_type)
    item, q = find_any(perception.ocr_items, queries, min_ratio)
    if item is not None:
        return Target("ocr", item.text, q, item.bbox, ocr_id=item.id)
    return None
