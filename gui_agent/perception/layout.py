"""Where things are inside a window - in 96-DPI pixels measured from the window's EDGES.

Why not fractions of the window: app layouts are fixed sizes, not shares. WeChat's chat list is a
fixed number of pixels wide; measured on a 1275 x 673 window it ends at x 24 %, on a 1920-wide
window the same list ends at 16 %. A "x > 30 %" rule dropped the chat title (at 25-32 %).
Why 96-DPI pixels: at 150 % Windows scaling everything is 1.5x as many screenshot pixels
(dpi.window_scale_percent reads the scaling of the window's monitor). So a layout is written once,
at 100 %, and holds for every window size and every scaling:

    px = dip * scale        (scale = 1.0 at 100 %, 1.5 at 150 %)
"""
from __future__ import annotations


def ui_scale(p) -> float:
    """Windows scaling of the perceived window (1.0 = 100 %); set by whoever perceives the window
    (agent.build_agent, evals/library.perceive_window) as p.window["scale"]."""
    s = (getattr(p, "window", None) or {}).get("scale")
    return float(s) if s else 1.0


def scale_of(hwnd) -> float:
    """1.0 / 1.25 / 1.5 ... for a window handle; 1.0 if Windows cannot tell."""
    from ..dpi import window_scale_percent

    pct = window_scale_percent(hwnd) if hwnd else None
    return pct / 100 if pct else 1.0
