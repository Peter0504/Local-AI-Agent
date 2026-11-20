"""Feedback after an action: did the screen react as expected?

Three levels (from the overview doc, item 2):
  1. pixel diff  -> cheap "something changed" signal           (week 1, here)
  2. OCR check   -> expected text appeared / disappeared         (week 1, here)
  3. VLM judge   -> "does this screen show the file opened?"     (week 2)
  + programmatic checks (file exists, window title...)           (task-specific)
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from ..perception.perceiver import find_text
from ..perception.types import BBox, OCRItem


def change_ratio(before: Image.Image, after: Image.Image, region: BBox | None = None, pixel_tol: int = 25) -> float:
    """Fraction of pixels whose max channel difference exceeds `pixel_tol`."""
    if before.size != after.size:
        return 1.0  # resolution change counts as a change
    a = np.asarray(before.convert("RGB"), dtype=np.int16)
    b = np.asarray(after.convert("RGB"), dtype=np.int16)
    if region is not None:
        a = a[region.y1:region.y2, region.x1:region.x2]
        b = b[region.y1:region.y2, region.x1:region.x2]
    if a.size == 0:
        return 0.0
    diff = np.abs(a - b).max(axis=2) > pixel_tol
    return float(diff.mean())


def screen_changed(before: Image.Image, after: Image.Image, threshold: float = 0.002, region: BBox | None = None) -> tuple[bool, float]:
    r = change_ratio(before, after, region)
    return r >= threshold, r


def text_present(items: list[OCRItem], expected: str, min_ratio: float = 0.75) -> bool:
    return find_text(items, expected, min_ratio=min_ratio) is not None


def count_text(items, expected: str, min_ratio: float = 0.75) -> int:
    """How many texts show `expected` (contained, or a close fuzzy match).
    `items`: OCR boxes or plain strings (e.g. PerceptionResult.all_text(): OCR + UIA names/contents)."""
    import difflib

    q = "".join(expected.split()).lower()
    n = 0
    for it in items:
        t = "".join((it if isinstance(it, str) else it.text).split()).lower()
        if q and (q in t or difflib.SequenceMatcher(None, q, t).ratio() >= min_ratio):
            n += 1
    return n


def text_appeared(before, after, expected, min_ratio: float = 0.75) -> bool:
    """True only if `expected` shows up MORE often after the action than before.

    Plain "is it on screen?" gives false positives: the word may already be visible elsewhere -
    e.g. in the terminal where you typed `--expect "新建"`. An action's effect is what CHANGED.
    `expected` may be a list of alternatives (["New", "新建"]): any one of them appearing counts.
    """
    alternatives = [expected] if isinstance(expected, str) else list(expected)
    return any(count_text(after, e, min_ratio) > count_text(before, e, min_ratio) for e in alternatives)
