"""OCR behind one interface (FR-002): RapidOCR, or none.

An engine returns list[OCRItem] in *original screenshot pixel space* with a confidence score,
regardless of internal resizing.

Week 1 compared EasyOCR and PaddleOCR; Week 3 moved to RapidOCR (the same PP-OCR models on ONNX
Runtime): the Paddle framework crashed on Windows, EasyOCR needed 8-12 s per window on the CPU, and
RapidOCR reads a window in 0.2-1.1 s on the GPU (DirectML) with its models inside the wheel - nothing
is downloaded (NFR-001). The other two engines were removed in the Week 4 clean-up.
"""
from __future__ import annotations

import re
import time
from abc import ABC, abstractmethod

import numpy as np
from PIL import Image

from .types import BBox, OCRItem

_PUNCT_ONLY = re.compile(r"^[\W_]+$", re.UNICODE)


def pad_to_ratio(rgb: np.ndarray, max_ratio: float) -> tuple[np.ndarray, int]:
    """Pad a wide strip above and below with its OWN background colour (the median pixel) until
    width / height < max_ratio. Returns (image, rows added on top) - boxes found move up by that much."""
    h, w = rgb.shape[:2]
    if w < max_ratio * h:
        return rgb, 0
    need = int(np.ceil(w / max_ratio)) - h                  # + 1 row each side: strictly below max_ratio
    top, bottom = need // 2 + 1, need - need // 2 + 1
    out = np.empty((h + top + bottom, w, 3), dtype=rgb.dtype)
    out[:] = np.median(rgb.reshape(-1, 3), axis=0).astype(rgb.dtype)
    out[top:top + h] = rgb
    return out, top


class OCREngine(ABC):
    name = "base"
    # how much recognize_region enlarges a small region by default - what suits THIS engine (measured:
    # EasyOCR read the WeChat title only enlarged x2; RapidOCR reads it at x1 and garbles it x2)
    region_zoom = 2.0
    # widest strip (width / height) recognize_region hands the engine; wider ones are padded with their
    # own background first (see RapidOCREngine). None = any shape.
    region_max_ratio: float | None = None

    def __init__(self, min_confidence: float = 0.4, min_text_len: int = 1, max_side: int = 1920):
        self.min_confidence = min_confidence
        self.min_text_len = min_text_len
        self.max_side = max_side
        self.last_elapsed = 0.0

    # ---- subclasses implement this: (image RGB ndarray) -> [(polygon, text, conf), ...]
    @abstractmethod
    def _recognize(self, rgb: np.ndarray) -> list[tuple[list, str, float]]:
        ...

    def recognize(self, image: Image.Image) -> list[OCRItem]:
        t0 = time.perf_counter()
        img, factor = self._downscale(image)
        raw = self._recognize(np.asarray(img.convert("RGB")))
        items = []
        for poly, text, conf in raw:
            bbox = BBox.from_polygon(poly)
            if factor != 1.0:
                bbox = bbox.scaled(1.0 / factor)  # back to original pixel space
            items.append((text, bbox, float(conf)))
        items = self.filter(items)
        # Reading order: top-to-bottom, then left-to-right (row bucket of 10 px).
        items.sort(key=lambda t: (t[1].y1 // 10, t[1].x1))
        self.last_elapsed = time.perf_counter() - t0
        return [OCRItem(id=i, text=t, bbox=b, confidence=c) for i, (t, b, c) in enumerate(items)]

    def recognize_region(self, image: Image.Image, box, zoom: float | None = None,
                         min_confidence: float | None = None, margin: int = 16) -> list[OCRItem]:
        """OCR of ONE small region, enlarged `zoom` times first; boxes come back in `image` pixels.
        Small UI text is read far better enlarged (zoom-in technique of local-computer-use-agent).
        Measured: the whole-window pass read only 17 texts of a WeChat window and missed the chat
        title "文件传输助手" (14 px) completely. A 1600 x 50 strip x2 costs a fraction of a full pass.
        margin: the crop is `margin` px of REAL image larger on every side; only texts whose centre
        lies in `box` are returned. Measured (RapidOCR): a strip starting 8 px left of the title lost
        its first word ("UCSB Math Crusader" -> "3 Math Crusader") - detection needs room around text."""
        zoom = self.region_zoom if zoom is None else zoom
        bx1, by1, bx2, by2 = (int(round(v)) for v in box)
        if bx2 - bx1 < 4 or by2 - by1 < 4:
            return []
        x1, y1 = max(0, bx1 - margin), max(0, by1 - margin)
        x2, y2 = min(image.width, bx2 + margin), min(image.height, by2 + margin)
        crop = image.crop((x1, y1, x2, y2))
        if zoom != 1.0:
            crop = crop.resize((int(crop.width * zoom), int(crop.height * zoom)), Image.LANCZOS)
        threshold = self.min_confidence if min_confidence is None else min_confidence
        rgb, top = np.asarray(crop.convert("RGB")), 0
        if self.region_max_ratio:
            rgb, top = pad_to_ratio(rgb, self.region_max_ratio)
        out = []
        for poly, text, conf in self._recognize(rgb):
            text = text.strip()
            if conf < threshold or not text or _PUNCT_ONLY.match(text):
                continue
            b = BBox.from_polygon([[x, y - top] for x, y in poly]).scaled(1.0 / zoom)
            b = BBox(b.x1 + x1, b.y1 + y1, b.x2 + x1, b.y2 + y1)
            cx, cy = b.center
            if not (bx1 <= cx < bx2 and by1 <= cy < by2):
                continue                                    # read in the margin only: not in the region
            out.append(OCRItem(id=len(out), text=text, bbox=b, confidence=float(conf)))
        return out

    def _downscale(self, image: Image.Image) -> tuple[Image.Image, float]:
        long_side = max(image.size)
        if not self.max_side or long_side <= self.max_side:
            return image, 1.0
        factor = self.max_side / long_side
        new = image.resize((int(image.width * factor), int(image.height * factor)), Image.BILINEAR)
        return new, factor

    def filter(self, items: list[tuple[str, BBox, float]]) -> list[tuple[str, BBox, float]]:
        """Basic noise filter. Week 3 (FR-403) will extend this (wallpaper, icons, dedupe)."""
        out = []
        for text, bbox, conf in items:
            text = text.strip()
            if conf < self.min_confidence:
                continue
            if len(text) < self.min_text_len:
                continue
            if _PUNCT_ONLY.match(text):
                continue
            if bbox.area <= 0:
                continue
            out.append((text, bbox, conf))
        return out


class RapidOCREngine(OCREngine):
    """RapidOCR (Week 3): PaddleOCR's PP-OCR models run on ONNX Runtime - no Paddle framework.

    Idea from MaaAssistantArknights, which runs PP-OCR models through FastDeploy + onnxruntime.
    Measured on Windows: the Paddle framework itself crashed (oneDNN, "ConvertPirAttribute2Runtime-
    Attribute"); here the same kind of models run without it. The models ship INSIDE the rapidocr
    wheel (3.10: PP-OCRv6 small det + rec), so it works offline with nothing to download, and it
    uses opencv-python-headless (no cv2 clash).
    """

    name = "rapidocr"
    # Measured on real WeChat screenshots (1275 and 1920 wide): the title strip read x1 = right at
    # confidence 0.99-1.00; x2 = empty or garbled. RapidOCR shrinks images longer than 2000 px again
    # (Global.max_side_len), so a 1600 px strip enlarged to 3200 px is squeezed back and distorted.
    region_zoom = 1.0
    # RapidOCR pads any image wider than 8 x its height (Global.width_height_ratio) with BLACK above and
    # below. Measured on WeChat-like strips: the 1631 x 82 title strip of a maximised window -> "text
    # detection result is empty" in 9 of 16 cases (light / dark theme, 14 / 17 px text); padded with the
    # strip's own background instead: read in every strip case. A 986 px strip (1275 px window) was
    # mostly fine - why the title was read before WeChat was maximised.
    region_max_ratio = 8

    def __init__(self, version=None, model_type=None, dml=False, **kw):
        super().__init__(**kw)
        from rapidocr import RapidOCR

        # use_cls (rotated text) is for photos, not screenshots: off = faster. RapidOCR's own score
        # filter is opened up (text_score 0); OCREngine.filter applies config min_confidence instead,
        # so every engine is filtered the same way and recognize_region can ask for low scores.
        # "error": an empty region (no text in a strip) is a normal answer, not a WARNING line in the terminal
        params = {"Global.log_level": "error", "Global.use_cls": False}
        # version / model_type: e.g. PP-OCRv4 + mobile instead of the bundled PP-OCRv6 small (models
        # other than the bundled ones are downloaded ONCE, on first use). dml: DirectML = any DX12 GPU,
        # needs the onnxruntime-directml package instead of onnxruntime (no CUDA version to match).
        # RapidOCR checks these two are ITS enum types (measured: a plain string -> "TypeError: The value
        # of Det.ocr_version must be Enum Type"); OCRVersion("PP-OCRv9") raises ValueError = a clear message
        from rapidocr import ModelType, OCRVersion

        for part in ("Det", "Rec"):
            if version:
                params[f"{part}.ocr_version"] = OCRVersion(version)
            if model_type:
                params[f"{part}.model_type"] = ModelType(model_type)
        if dml:
            params["EngineConfig.onnxruntime.use_dml"] = True
        self.ocr = RapidOCR(params=params)
        self._asked = "gpu (DirectML)" if dml else "cpu"
        self.last_split = None                    # (detect s, recognise s) of the last call

    @property
    def device(self) -> str:
        """What onnxruntime REALLY uses (known after the first call: RapidOCR loads models lazily).
        Measured: with DirectML asked but unavailable RapidOCR silently falls back to the CPU - a
        label saying "gpu" would make a speed comparison wrong."""
        try:
            providers = self.ocr.text_det.session.session.get_providers()
        except AttributeError:
            return f"{self._asked} (asked; not loaded yet)"
        return "gpu (DirectML)" if "DmlExecutionProvider" in providers else "cpu"

    def _recognize(self, rgb):
        r = self.ocr(rgb[:, :, ::-1].copy(), use_cls=False, text_score=0.0)       # BGR, like cv2
        el = list(getattr(r, "elapse_list", None) or [])
        self.last_split = (float(el[0] or 0), float(el[2] or 0)) if len(el) >= 3 else None
        if r is None or getattr(r, "boxes", None) is None:
            return []
        return [(np.asarray(box).tolist(), str(text), float(score))
                for box, text, score in zip(r.boxes, r.txts or (), r.scores or ())]


class NullOCREngine(OCREngine):
    """No-op engine: lets the pipeline run without OCR installed (degraded mode)."""

    name = "none"

    def _recognize(self, rgb):
        return []


def build_ocr_engine(cfg: dict) -> OCREngine:
    engine = (cfg.get("engine") or "none").lower()
    common = dict(
        min_confidence=cfg.get("min_confidence", 0.4),
        min_text_len=cfg.get("min_text_len", 1),
        max_side=cfg.get("max_side", 1920),
    )
    if engine == "rapidocr":
        return RapidOCREngine(version=cfg.get("rapid_version"),
                              model_type=cfg.get("rapid_model_type"), dml=cfg.get("rapid_dml", False), **common)
    if engine == "none":
        return NullOCREngine(**common)
    raise ValueError(f"Unknown OCR engine: {engine}")
