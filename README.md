# Private Desktop GUI Agent (local, intranet-only)

A GUI agent that sees the screen (screenshot + OCR) and operates the computer
(mouse/keyboard), running fully on local hardware — no cloud model APIs, no
screenshots leave the machine.

**Status: Week 1 — perception + execution layers.**

| Week | Scope |
|---|---|
| 1 | Screen capture, OCR + boxes, mouse/keyboard executor, perceive→act→verify loop |
| 2 | Local VLM + LangChain, prompt template, task planner, JSON/safety validation, CLI |
| 3 | State mgmt & replanning, OCR denoising, error log, dataset, LoRA/PEFT fine-tune |
| 4 | 20-task benchmark, comparison, report, demo |

## Quick start (Windows)
```bat
py -3.13 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
run scripts\check_env.py
```
OCR models are used offline: see [`docs/OFFLINE_MODELS.md`](docs/OFFLINE_MODELS.md) and `scripts/download_ocr_models.py`.

## CLI (`run cli ...` = `python -m gui_agent.cli ...`)
```bat
run cli capture [--window 记事本]                  :: screenshot of the screen / one window
run cli ocr [--image path.png]                     :: text + boxes
run cli som --app 记事本                           :: numbered marks (Set-of-Marks) the model will see
run cli open-app 记事本                            :: allow-listed apps only
run cli click-text File 文件 --expect New 新建      :: find a label (UIA, then OCR), click, verify
run cli run scripts\example_actions.json [--dry-run]
run cli bench -n 10                                :: perception speed
```
Outputs (screenshots, overlays, `events.jsonl`) go to `runs/` on local disk.

## Layout
| Path | What |
|---|---|
| `gui_agent/perception/` | capture (`screen`), windows, OCR, UI Automation tree, `perceiver` (+ `locate`), Set-of-Marks (`som`) |
| `gui_agent/action/` | action schema, safety guard, executor, Windows mouse/keyboard (`winmouse`, `winput`), verification, app launcher |
| `gui_agent/pipeline.py` | perceive -> act -> verify, one step at a time |
| `gui_agent/cli.py` | command line |
| `config/default.yaml` | settings; personal overrides in `config/local.yaml` (git-ignored) |

## Config
Edit `config/default.yaml`, or put overrides in `config/local.yaml` (git-ignored).
Set `ocr.engine: none` to run without an OCR install.

## Privacy rules (NFR-001/003)
- No network calls in code. OCR weights are pre-staged (`docs/OFFLINE_MODELS.md`), `allow_download: false`.
- Test only on dummy files — never real company data.
- `runs/`, `models/` are git-ignored; don't commit screenshots.
