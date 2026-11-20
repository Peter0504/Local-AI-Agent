"""Debug overlays (FR-003): draw OCR boxes, ids, confidence, and click targets."""
from __future__ import annotations

from PIL import Image, ImageDraw, ImageFont

from .types import OCRItem


def _font(size: int = 14):
    # Try a CJK-capable font first so Chinese labels don't render as boxes.
    for name in ("msyh.ttc", "PingFang.ttc", "NotoSansCJK-Regular.ttc", "DejaVuSans.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _color(conf: float) -> tuple[int, int, int]:
    """Green = confident, yellow = medium, red = low."""
    if conf >= 0.8:
        return (0, 200, 0)
    if conf >= 0.5:
        return (230, 180, 0)
    return (230, 0, 0)


def draw_ocr_boxes(image: Image.Image, items: list[OCRItem], show_text: bool = False) -> Image.Image:
    out = image.convert("RGB").copy()
    d = ImageDraw.Draw(out)
    font = _font(max(12, out.width // 140))
    for it in items:
        c = _color(it.confidence)
        d.rectangle(it.bbox.to_list(), outline=c, width=2)
        label = f"{it.id}:{it.confidence:.2f}" + (f" {it.text[:20]}" if show_text else "")
        tx, ty = it.bbox.x1, max(0, it.bbox.y1 - getattr(font, "size", 12) - 4)
        tb = d.textbbox((tx, ty), label, font=font)
        d.rectangle(tb, fill=c)
        d.text((tx, ty), label, fill=(255, 255, 255), font=font)
    return out


def draw_point(image: Image.Image, x: int, y: int, label: str = "click", radius: int = 12) -> Image.Image:
    out = image.convert("RGB").copy()
    d = ImageDraw.Draw(out)
    d.ellipse([x - radius, y - radius, x + radius, y + radius], outline=(255, 0, 255), width=3)
    d.line([x - radius * 2, y, x + radius * 2, y], fill=(255, 0, 255), width=2)
    d.line([x, y - radius * 2, x, y + radius * 2], fill=(255, 0, 255), width=2)
    d.text((x + radius + 4, y - radius), label, fill=(255, 0, 255), font=_font(16))
    return out


def draw_grid(image: Image.Image, step: int = 100, label_every: int = 1) -> Image.Image:
    """Overlay a pixel-coordinate grid. Lets you read coordinates straight off a screenshot,
    and later check whether a VLM's "click (812, 344)" points at the right thing."""
    out = image.convert("RGB").copy()
    d = ImageDraw.Draw(out, "RGBA")
    font = _font(12)
    for i, x in enumerate(range(0, out.width, step)):
        d.line([(x, 0), (x, out.height)], fill=(255, 0, 0, 90), width=1)
        if i % label_every == 0:
            d.text((x + 2, 2), str(x), fill=(255, 0, 0, 255), font=font)
    for i, y in enumerate(range(0, out.height, step)):
        d.line([(0, y), (out.width, y)], fill=(0, 0, 255, 90), width=1)
        if i % label_every == 0 and y:
            d.text((2, y + 2), str(y), fill=(0, 0, 255, 255), font=font)
    return out


def draw_ui_elements(image: Image.Image, elements, results: dict | None = None, label: bool = True) -> Image.Image:
    """Draw UIA element boxes. Without results: blue = text element, grey = other.
    With results from score_ocr_against_uia: green = click hit, orange = read but click would miss,
    red = OCR missed it, purple = long text not read."""
    out = image.convert("RGB").copy()
    d = ImageDraw.Draw(out)
    font = _font(12)
    status = {r["id"]: r for r in (results or {}).get("details", [])}
    for e in elements:
        if e.id in status:
            r = status[e.id]
            if r.get("long"):
                c = (0, 180, 0) if r["read"] else (180, 0, 180)  # long text: green read / purple missed
            else:
                c = (0, 180, 0) if r["click_hit"] else (240, 140, 0) if r["read"] else (230, 0, 0)
        elif e.text_visible:
            c = (30, 90, 255)
        else:
            if results is not None:
                continue
            c = (160, 160, 160)
        d.rectangle(e.bbox.to_list(), outline=c, width=2 if e.text_visible else 1)
        if label and e.text_visible:
            d.text((e.bbox.x1 + 2, max(0, e.bbox.y1 - 14)), e.name[:16], fill=c, font=font)
    return out
