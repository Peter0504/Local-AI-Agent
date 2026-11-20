"""One-time OCR model download (run ONLINE), so the agent can then run fully offline.

    python scripts/download_ocr_models.py                      # every installed engine
    python scripts/download_ocr_models.py --engines paddleocr --paddle server

Result:
    models/ocr/craft_mlt_25k.pth, zh_sim_g2.pth                (EasyOCR)
    models/ocr/paddle/PP-OCRv5_mobile_det/, ..._rec/            (PaddleOCR)
For an intranet machine, copy the whole models/ folder over. After this, keep
`ocr.allow_download: false` (default) — nothing will be downloaded again.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gui_agent.config import load_config  # noqa: E402


def easyocr_models(model_dir, langs):
    import easyocr

    easyocr.Reader(langs, gpu=False, model_storage_directory=model_dir, download_enabled=True, verbose=True)
    print("EasyOCR models:", sorted(f for f in os.listdir(model_dir) if f.endswith(".pth")))


def paddle_models(model_dir, variants):
    cache = os.path.join(model_dir, "_paddlex_cache")
    os.environ["PADDLE_PDX_CACHE_HOME"] = cache  # download into the project, not ~/.paddlex
    from paddleocr import PaddleOCR

    for v in variants:
        det, rec = f"PP-OCRv5_{v}_det", f"PP-OCRv5_{v}_rec"
        PaddleOCR(text_detection_model_name=det, text_recognition_model_name=rec,
                  use_doc_orientation_classify=False, use_doc_unwarping=False,
                  use_textline_orientation=False, device="cpu")
        for name in (det, rec):
            src = os.path.join(cache, "official_models", name)
            dst = os.path.join(model_dir, "paddle", name)
            if os.path.isdir(dst):
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
            print(f"PaddleOCR model -> {dst}")
    shutil.rmtree(cache, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engines", default="easyocr,paddleocr")
    ap.add_argument("--paddle", default="mobile", choices=["mobile", "server", "both"])
    args = ap.parse_args()
    cfg = load_config()["ocr"]
    model_dir = cfg["model_dir"]
    os.makedirs(model_dir, exist_ok=True)
    for engine in args.engines.split(","):
        try:
            if engine == "easyocr":
                easyocr_models(model_dir, cfg["languages"])
            elif engine == "paddleocr":
                paddle_models(model_dir, ["mobile", "server"] if args.paddle == "both" else [args.paddle])
        except ImportError:
            print(f"skip {engine}: not installed in this environment")


if __name__ == "__main__":
    main()
