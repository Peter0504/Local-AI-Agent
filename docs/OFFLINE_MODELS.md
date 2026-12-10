# Offline OCR weights (intranet deployment, NFR-001)

OCR libraries download weights on first use. On an intranet machine that must
fail closed, so we pre-stage weights and disable downloads.

**RapidOCR (the default engine since Week 3) needs nothing here**: its models are inside the
`rapidocr` wheel. This page is only for the EasyOCR / PaddleOCR engines of the Week 1 comparison.

## One command (run once, online)
```bash
python scripts/download_ocr_models.py                 # every installed engine
python scripts/download_ocr_models.py --paddle both   # Paddle mobile + server models
```

Result:
```
models/ocr/
├── craft_mlt_25k.pth            EasyOCR text detection (where is text?)      ~80 MB
├── zh_sim_g2.pth                EasyOCR recognition, Chinese + English          ~20 MB
└── paddle/
    ├── PP-OCRv5_mobile_det/     PaddleOCR detection  (fast)
    ├── PP-OCRv5_mobile_rec/     PaddleOCR recognition (fast)
    ├── PP-OCRv5_server_det/     (optional, more accurate, slower)
    └── PP-OCRv5_server_rec/
```

For an intranet machine, copy the whole `models/` folder next to the code.
Keep `ocr.allow_download: false` (the default). With that setting:
- EasyOCR raises an error instead of downloading;
- PaddleOCR raises `FileNotFoundError` naming the missing folder, and skips its
  "check model server" network probe (`PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK`).

To switch Paddle to the server models, set in `config/local.yaml`:
```yaml
ocr:
  paddle_det_model: PP-OCRv5_server_det
  paddle_rec_model: PP-OCRv5_server_rec
```

## Verify it is really offline
Disconnect the network (turn off Wi-Fi) and run:
```bash
python -m gui_agent.cli ocr
```
It must load and produce results. Record the result in ENV_SETUP.md.
