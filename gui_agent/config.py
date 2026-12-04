"""Load config/default.yaml, overlaid with config/channels.yaml (measured: scripts/channel_probe.py)
and then config/local.yaml (your own settings - they win over measurements)."""
from __future__ import annotations

import copy
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def apply_measured_channels(cfg: dict, measured: dict) -> dict:
    """Take ONLY apps.<name>.channel from config/channels.yaml, and only for apps the config already
    has: a measurement may change how an app is read, never which apps are allowed."""
    out = copy.deepcopy(cfg)
    for name, spec in ((measured or {}).get("apps") or {}).items():
        if isinstance(spec, dict) and "channel" in spec and isinstance(out.get("apps", {}).get(name), dict):
            out["apps"][name]["channel"] = spec["channel"]
    return out


def load_config(path: str | None = None) -> dict:
    with open(ROOT / "config" / "default.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    measured = ROOT / "config" / "channels.yaml"
    if path is None and measured.exists():
        with open(measured, encoding="utf-8") as f:
            cfg = apply_measured_channels(cfg, yaml.safe_load(f) or {})
    local = Path(path) if path else ROOT / "config" / "local.yaml"
    if local.exists():
        with open(local, encoding="utf-8") as f:
            cfg = _merge(cfg, yaml.safe_load(f) or {})
    # Relative paths are relative to the project root, not the CWD.
    for section, key in (("capture", "save_dir"), ("ocr", "model_dir")):
        p = cfg[section].get(key)
        if p and not os.path.isabs(p):
            cfg[section][key] = str(ROOT / p)
    return cfg
