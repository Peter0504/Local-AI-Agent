"""Read structured answers out of model text (Week 2, task d starts here).

Small local models wrap JSON in prose, ```json fences or <think> blocks, and use different
keys / formats for a point. These helpers are tolerant on input and strict on output:
they return a clean dict / point, or None - never a guess.
"""
from __future__ import annotations

import json
import re

_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)
_NUM = r"-?\d+(?:\.\d+)?"
_POINT_PATTERNS = [
    re.compile(rf"<point>\s*({_NUM})[\s,]+({_NUM})\s*</point>", re.I),   # <point>x y</point>
    re.compile(rf"\(\s*({_NUM})\s*,\s*({_NUM})\s*\)"),                    # (x, y)
    re.compile(rf"\[\s*({_NUM})\s*,\s*({_NUM})\s*\]"),                    # [x, y]
]


def extract_json(text: str):
    """First JSON object or array in the text, or None. Ignores <think>...</think> and code fences."""
    text = _THINK.sub("", text or "")
    dec = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch in "{[":
            try:
                obj, _ = dec.raw_decode(text, i)
                return obj
            except json.JSONDecodeError:
                continue
    return None


def _xy(v):
    if isinstance(v, (list, tuple)) and len(v) == 2 and all(isinstance(n, (int, float)) for n in v):
        return float(v[0]), float(v[1])
    if isinstance(v, (list, tuple)) and len(v) == 4 and all(isinstance(n, (int, float)) for n in v):
        return (v[0] + v[2]) / 2, (v[1] + v[3]) / 2              # a box -> its centre
    return None


def parse_point(text: str) -> tuple[float, float] | None:
    """A point the model answered, in the MODEL's units (not yet pixels). Accepts
    {"x":..,"y":..}, {"point"|"point_2d"|"coordinate"|"click"|"position":[x,y]} (point_2d / bbox_2d =
    Qwen's native grounding keys), {"bbox"|"box"|"bbox_2d":[x1,y1,x2,y2]},
    a bare [x, y] / [[x, y]], <point>x y</point> or (x, y)."""
    obj = extract_json(text)
    if isinstance(obj, list) and len(obj) == 1:
        obj = obj[0]
    if isinstance(obj, dict):
        if isinstance(obj.get("x"), (int, float)) and isinstance(obj.get("y"), (int, float)):
            return float(obj["x"]), float(obj["y"])
        for k in ("point", "point_2d", "coordinate", "coordinates", "click", "position", "bbox", "box", "bbox_2d"):
            if k in obj and (p := _xy(obj[k])):
                return p
    elif (p := _xy(obj)):
        return p
    clean = _THINK.sub("", text or "")
    for pat in _POINT_PATTERNS:
        if m := pat.search(clean):
            return float(m.group(1)), float(m.group(2))
    return None


def to_pixel(pt, convention: str, image_size: tuple[int, int], sent_size: tuple[int, int] | None = None):
    """Model point -> screenshot pixel.
    norm1000: 0..1000 of the image (Qwen3-VL / Qwen3.5 style), independent of any resize.
              A model now and then answers in 0..1 instead ({"x": 0.9219, "y": 0.1048}): both values
              <= 1 with a fraction can only mean that (as 0..1000 it would be the top-left pixel).
    pixels:   pixels of the image the model RECEIVED (sent_size), scaled back to the screenshot."""
    x, y = pt
    w, h = image_size
    if convention == "norm1000":
        if 0 <= x <= 1 and 0 <= y <= 1 and not (float(x).is_integer() and float(y).is_integer()):
            x, y = x * 1000, y * 1000
        return round(x / 1000 * w), round(y / 1000 * h)
    if convention == "pixels":
        sw, sh = sent_size or image_size
        return round(x * w / sw), round(y * h / sh)
    raise ValueError(f"unknown coordinate convention {convention!r} (norm1000 | pixels)")
