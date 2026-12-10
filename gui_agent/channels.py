"""Operation channels (Week 3): HOW each app is operated - the way with the least OCR risk wins.

    system  no UI at all: open a file / URL with its default program, close an app normally
            (action/system.py; actions open_file, open_url, close_app, open_app). Any app.
    uia     UI Automation reports the window's controls with exact names, positions and contents:
            perceive WITHOUT OCR (no misreads, 0.5-3 s faster per step). OCR is added for a step only
            when that step's UIA read is poor (a dialog without UIA, a truncated tree) - no blind spot.
    hybrid  UIA covers part of the window: UIA + OCR (the Week 2 behaviour, and the default).
    vision  (almost) no UIA - WeChat 4.x: OCR + model + an app adapter (adapters/).

Which UI channel an app gets is MEASURED (scripts/channel_probe.py -> config/channels.yaml) and can be
overridden by hand (apps.<name>.channel in config/local.yaml). Not measured = hybrid = nothing changes.

Measure (one perception that has both UIA and OCR):
    uia_named  named UIA controls - is there a usable tree at all?
    coverage   share of the OCR texts that UIA also knows (a control containing the text's centre
               whose name or content contains that text). High coverage = OCR adds nothing but risk.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

UI_CHANNELS = ("uia", "hybrid", "vision")
DEFAULT_CHANNEL = "hybrid"
THRESHOLDS = {"uia_coverage": 0.85, "uia_min_named": 10, "vision_max_named": 5, "fallback_min_named": 5}


def _norm(s: str) -> str:
    return "".join((s or "").split()).lower()


@dataclass
class ChannelMetrics:
    uia_named: int          # named UIA controls (visible in the capture)
    ocr_texts: int          # OCR texts of >= 2 characters
    ocr_covered: int        # ... of which UIA knows the text
    coverage: float         # ocr_covered / ocr_texts (1.0 when OCR saw nothing)
    uia_seconds: float
    ocr_seconds: float
    truncated: bool         # UIA walk hit its time / size limit
    # OCR texts UIA does NOT know, for a human to judge: (text, x %, y %, UIA control at that spot or "")
    # A control there + a different text = probably an OCR misread of it; nothing there = content
    # UIA cannot see. Measured first run: Notepad 6/9, Explorer 26/57 - which kind they were decides
    # how coverage should be counted, so they are listed instead of guessed.
    uncovered: list = None

    def to_dict(self) -> dict:
        return asdict(self)


def measure(p) -> ChannelMetrics:
    """Channel metrics from ONE perception that read both UIA and OCR."""
    named = [e for e in p.ui_elements if (e.name or "").strip()]
    texts = [it for it in p.ocr_items if len(_norm(it.text)) >= 2]
    covered, uncovered = 0, []
    w, h = p.image.size
    for it in texts:
        t = _norm(it.text)
        cx, cy = it.bbox.center
        under = [e for e in p.ui_elements if e.bbox.x1 <= cx < e.bbox.x2 and e.bbox.y1 <= cy < e.bbox.y2]
        if any(any(t in _norm(s) for s in (e.name, getattr(e, "value", None)) if s) for e in under):
            covered += 1
            continue
        here = sorted((e for e in under if (e.name or "").strip()), key=lambda e: e.bbox.area)   # smallest first
        spot = f"[{here[0].control_type.replace('Control', '')}] {here[0].name}"[:60] if here else ""
        uncovered.append((it.text, round(100 * cx / w), round(100 * cy / h), spot))
    timings = getattr(p, "timings", {}) or {}
    return ChannelMetrics(uia_named=len(named), ocr_texts=len(texts), ocr_covered=covered,
                          coverage=round(covered / len(texts), 3) if texts else 1.0,
                          uia_seconds=round(float(timings.get("uia", 0.0)), 3),
                          ocr_seconds=round(float(timings.get("ocr", 0.0)), 3),
                          truncated=bool((getattr(p, "ui_stats", {}) or {}).get("truncated")),
                          uncovered=uncovered)


def classify(m: ChannelMetrics, thresholds: dict | None = None) -> tuple[str, str]:
    """(channel, reason in one sentence) from measured metrics."""
    t = {**THRESHOLDS, **(thresholds or {})}
    # vision = UIA is (almost) ABSENT. Low coverage with a real tree is hybrid - measured: Chrome had
    # 37 named controls (tabs, address bar, toolbar) but not the page text and was wrongly "vision".
    if m.uia_named <= t["vision_max_named"]:
        return "vision", (f"UIA reports only {m.uia_named} named controls - the window must be read "
                          f"from the image")
    if m.coverage >= t["uia_coverage"] and m.uia_named >= t["uia_min_named"] and not m.truncated:
        return "uia", (f"UIA knows {m.coverage:.0%} of what OCR reads ({m.uia_named} named controls) - "
                       f"OCR adds only misread risk and {m.ocr_seconds:.1f} s")
    why = "the UIA tree was cut off (time / size limit)" if m.truncated else f"UIA knows {m.coverage:.0%} of the OCR text"
    return "hybrid", f"{why} - UIA first, OCR for the rest"


def channel_for(apps_cfg: dict, process: str | None) -> str:
    """The UI channel configured for the app owning `process` (config: apps.<name>.channel, filled by
    config/channels.yaml and overridable in local.yaml); DEFAULT_CHANNEL if none."""
    proc = (process or "").lower()
    for spec in (apps_cfg or {}).values():
        if isinstance(spec, dict) and proc in (p.lower() for p in spec.get("processes", [])):
            ch = spec.get("channel")
            if ch is None:
                return DEFAULT_CHANNEL
            if ch not in UI_CHANNELS:
                raise ValueError(f"channel {ch!r} for {process}: use one of {', '.join(UI_CHANNELS)}")
            return ch
    return DEFAULT_CHANNEL


def perception_mode(apps_cfg: dict, process: str | None, thresholds: dict | None = None):
    """(channel, ocr argument for Perceiver.perceive) for the window of `process`:
    uia -> a function: OCR only when this step's UIA read is poor; hybrid / vision -> True (always)."""
    channel = channel_for(apps_cfg, process)
    if channel == "uia":
        return channel, (lambda elements, stats: uia_is_poor(elements, stats, thresholds))
    return channel, True


def uia_is_poor(elements, stats: dict | None, thresholds: dict | None = None) -> bool:
    """A 'uia' app's read of THIS step is not enough to act on -> add OCR for this step (e.g. a
    dialog without UIA, an empty tree, a walk cut off by its time limit)."""
    t = {**THRESHOLDS, **(thresholds or {})}
    named = sum(1 for e in elements if (e.name or "").strip())
    return named < t["fallback_min_named"] or bool((stats or {}).get("truncated"))
