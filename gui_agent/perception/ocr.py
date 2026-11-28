"""OCR engines behind one interface (FR-002).

All engines return list[OCRItem] in *original screenshot pixel space* with a
confidence score, regardless of internal resizing.

PRIVACY (NFR-001): both EasyOCR and PaddleOCR try to download weights from the
internet on first use. On an intranet machine:
  1. download the weights once on a connected machine,
  2. copy them into `ocr.model_dir`,
  3. keep `ocr.allow_download: false`.
See docs/OFFLINE_MODELS.md.
"""
from __future__ import annotations

import os
import re
import time
from abc import ABC, abstractmethod

import numpy as np
from PIL import Image

from .types import BBox, OCRItem

_PUNCT_ONLY = re.compile(r"^[\W_]+$", re.UNICODE)


def rgb_to_grey(rgb: np.ndarray) -> np.ndarray:
    """ITU-R BT.601 luma, the same weights as OpenCV's RGB2GRAY: 0.299 R + 0.587 G + 0.114 B."""
    return np.asarray(Image.fromarray(np.ascontiguousarray(rgb, dtype=np.uint8), "RGB").convert("L"))


class OCREngine(ABC):
    name = "base"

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

    def recognize_region(self, image: Image.Image, box, zoom: float = 2.0,
                         min_confidence: float | None = None) -> list[OCRItem]:
        """OCR of ONE small region, enlarged `zoom` times first; boxes come back in `image` pixels.
        Small UI text is read far better enlarged (zoom-in technique of local-computer-use-agent).
        Measured: the whole-window pass read only 17 texts of a WeChat window and missed the chat
        title "文件传输助手" (14 px) completely. A 1600 x 50 strip x2 costs a fraction of a full pass."""
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(image.width, x2), min(image.height, y2)
        if x2 - x1 < 4 or y2 - y1 < 4:
            return []
        crop = image.crop((x1, y1, x2, y2))
        if zoom != 1.0:
            crop = crop.resize((int(crop.width * zoom), int(crop.height * zoom)), Image.LANCZOS)
        threshold = self.min_confidence if min_confidence is None else min_confidence
        out = []
        for poly, text, conf in self._recognize(np.asarray(crop.convert("RGB"))):
            text = text.strip()
            if conf < threshold or not text or _PUNCT_ONLY.match(text):
                continue
            b = BBox.from_polygon(poly).scaled(1.0 / zoom)
            out.append(OCRItem(id=len(out), text=text, bbox=BBox(b.x1 + x1, b.y1 + y1, b.x2 + x1, b.y2 + y1),
                               confidence=float(conf)))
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


class EasyOCREngine(OCREngine):
    name = "easyocr"

    def __init__(self, languages=("ch_sim", "en"), use_gpu=False, model_dir=None, allow_download=False,
                 batch_size=1, **kw):
        super().__init__(**kw)
        import easyocr

        self.batch_size = batch_size  # >1 batches the recognizer: big win on GPU

        self.reader = easyocr.Reader(
            list(languages),
            gpu=use_gpu,
            model_storage_directory=model_dir,
            download_enabled=allow_download,
            verbose=False,
        )

    def _recognize(self, rgb):
        # Same as reader.readtext(), but split in two so we can time each stage (stage timing):
        #   detect    (CRAFT)  -> cost grows with image size  -> tune max_side / capture area
        #   recognize (CRNN)   -> cost grows with box count   -> tune batch_size
        t0 = time.perf_counter()
        horizontal, free = self.reader.detect(rgb)          # detection: RGB, as for image files
        t1 = time.perf_counter()
        # Recognition works on a GREYSCALE image. Given a 3-channel array, EasyOCR converts it with
        # COLOR_BGR2GRAY (it assumes BGR) - with our RGB that swaps the red/blue weights (red counted
        # at 11% instead of 30%). No effect on black/white text, but it changes contrast for coloured
        # text or highlights. So we compute the grey image correctly ourselves and pass it in
        # (a 2-D array is used as-is by EasyOCR).
        grey = rgb_to_grey(rgb)
        res = self.reader.recognize(grey, horizontal[0], free[0], batch_size=self.batch_size)
        t2 = time.perf_counter()
        self.last_stage_times = {"detect": t1 - t0, "recognize": t2 - t1}
        return [(poly, text, conf) for poly, text, conf in res]

    @property
    def device(self) -> str:
        return str(getattr(self.reader, "device", "unknown"))


class PaddleOCREngine(OCREngine):
    """PaddleOCR 3.x (`.predict()`), with a fallback for 2.x (`.ocr(cls=True)`).

    Offline (intranet): models are looked up in  <model_dir>/paddle/<model name>/ .
    Copy them there from ~/.paddlex/official_models/ after one online run
    (see docs/OFFLINE_MODELS.md).
    """

    name = "paddleocr"

    def __init__(self, languages=("ch",), use_gpu=False, model_dir=None, allow_download=False,
                 det_model="PP-OCRv5_mobile_det", rec_model="PP-OCRv5_mobile_rec", **kw):
        super().__init__(**kw)
        if not allow_download:
            # Skip PaddleX's "can I reach the model servers?" check (slow / fails offline).
            os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        from paddleocr import PaddleOCR

        lang = "ch" if any(l.startswith("ch") for l in languages) else languages[0]
        self._v3 = int(getattr(__import__("paddleocr"), "__version__", "3").split(".")[0]) >= 3
        if self._v3:
            args = dict(
                device="gpu:0" if use_gpu else "cpu",
                # These three are for photos of paper documents; useless on screenshots and slow.
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
                text_detection_model_name=det_model,
                text_recognition_model_name=rec_model,
            )
            for kind, model in (("text_detection", det_model), ("text_recognition", rec_model)):
                local = os.path.join(model_dir or "", "paddle", model)
                if model_dir and os.path.isdir(local):
                    args[f"{kind}_model_dir"] = local
                elif not allow_download:
                    raise FileNotFoundError(
                        f"PaddleOCR model {model!r} not found at {local} and allow_download=false. "
                        "See docs/OFFLINE_MODELS.md")
            self.ocr = PaddleOCR(**args)
        else:  # 2.x
            self.ocr = PaddleOCR(lang=lang, use_angle_cls=False, use_gpu=use_gpu, show_log=False)
        self.device = "gpu:0" if use_gpu else "cpu"

    def _recognize(self, rgb):
        bgr = rgb[:, :, ::-1].copy()  # paddle expects BGR like cv2
        out = []
        if self._v3:
            for r in self.ocr.predict(bgr):  # one result per input image; dict-like
                for poly, text, score in zip(r["rec_polys"], r["rec_texts"], r["rec_scores"]):
                    out.append((np.asarray(poly).tolist(), text, float(score)))
        else:
            for page in self.ocr.ocr(bgr, cls=False) or []:
                for poly, (text, score) in page or []:
                    out.append((poly, text, score))
        return out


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
    backend = dict(
        languages=cfg.get("languages", ["ch_sim", "en"]),
        use_gpu=cfg.get("use_gpu", False),
        model_dir=cfg.get("model_dir"),
        allow_download=cfg.get("allow_download", False),
    )
    if engine == "easyocr":
        return EasyOCREngine(**backend, batch_size=cfg.get("batch_size", 1), **common)
    if engine == "paddleocr":
        backend["languages"] = cfg.get("paddle_lang", ["ch"])
        return PaddleOCREngine(**backend, det_model=cfg.get("paddle_det_model", "PP-OCRv5_mobile_det"),
                               rec_model=cfg.get("paddle_rec_model", "PP-OCRv5_mobile_rec"), **common)
    if engine == "none":
        return NullOCREngine(**common)
    raise ValueError(f"Unknown OCR engine: {engine}")
