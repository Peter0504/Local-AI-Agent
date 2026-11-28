"""What does the agent read as the open WeChat chat's TITLE and message box? (the send check uses it)

    python scripts\\wechat_title.py

Brings WeChat's main window to the front, reads it once (same perception as the agent) and prints:
the window size and Windows scaling, the title found by the WeChat adapter, the message box text, and
the texts at the top of the chat pane with their position in 96-DPI px from the window's left / top
edge (perception/layout.py) - the unit of the layout in gui_agent/adapters/wechat.py.
Only texts right of the chat list are printed (not the chat names, not the message history).
"""
from __future__ import annotations

import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "evals"))


def main() -> int:
    if sys.platform != "win32":
        print("Windows only")
        return 1
    import library
    from gui_agent.adapters import WeChatAdapter
    from gui_agent.config import load_config
    from gui_agent.perception.layout import scale_of
    from gui_agent.perception.window import activate_window, open_windows, window_info
    from gui_agent.pipeline import build_runner

    cfg = load_config()
    wx = WeChatAdapter(cfg["apps"].get("微信", {}))          # the agent's adapter, with your config
    area = wx.title_area
    ws = [w for w in open_windows() if (w.get("process") or "").lower() in library.WECHAT and w["title"]]
    if not ws:
        print("no WeChat window - open WeChat (not minimised to the tray) and run again")
        return 1
    w = max(ws, key=lambda w: w.get("width", 0) * w.get("height", 0))
    activate_window(w["hwnd"])
    time.sleep(0.8)
    if wx.prepare(w["hwnd"]):                                 # config maximize: true -> as the agent does
        print("WeChat maximised (config apps.微信.maximize)")
        time.sleep(0.5)
    runner = build_runner(cfg)
    cap = runner.perceiver.capturer
    p = runner.perceiver.perceive("wechat_title", region={**cap.clip_region(window_info(w["hwnd"])), "hwnd": w["hwnd"]})
    s = scale_of(w["hwnd"])
    p.window = {"title": w["title"], "process": w.get("process", ""), "hwnd": w["hwnd"], "scale": s}
    wx.ocr = runner.perceiver.ocr                         # as in build_agent: strips are read enlarged
    W, H = p.image.size
    print(f"window {W} x {H} px (screenshot), used scaling {s:.0%} -> {W / s:.0f} x {H / s:.0f} at 96 DPI")
    print("DPI as Windows reports it:", dpi_report(w["hwnd"]))
    band = (area["left"] * s, area["top"] * s, W, area["bottom"] * s)
    print(f"title strip: x {area['left']}..right edge, y {area['top']}..{area['bottom']} (96-DPI px), "
          f"read x{wx.TITLE_ZOOM:g}")
    t0 = time.perf_counter()
    title = wx.chat_title(p)
    print(f"chat title read:  {title or 'NOTHING'}   ({time.perf_counter() - t0:.2f} s)")
    allowed = wx.send_to or ["文件传输助手"]
    print(f"  sending allowed here (title exactly {' / '.join(allowed)}): {wx.is_chat(p, allowed)}")
    raw = runner.perceiver.ocr.recognize_region(p.image, band, zoom=wx.TITLE_ZOOM, min_confidence=0.0)
    print("  everything OCR saw in the strip (confidence):",
          ", ".join(f"{it.text!r} {it.confidence:.2f}" for it in raw) or "nothing")
    print(f"  {wx.send_to[0] if wx.send_to else '文件传输助手'} in the chat list at: "
          f"{wx.find_in_list(p, wx.send_to[0] if wx.send_to else '文件传输助手')}")
    print(f"message box text: {wx.input_box_text(p) or '(empty)'}")
    print(f"OCR: {len(p.ocr_items)} texts in the whole window")
    # ALL texts of the top band, chat list included: shows whether OCR read the title at all, and where
    print("\nevery text in the top 200 (x = left edge, y = centre; screenshot px | 96-DPI px):")
    for it in sorted(p.ocr_items, key=lambda it: (it.bbox.y1, it.bbox.x1)):
        if it.bbox.center[1] / s < 200:
            print(f"  px x {it.bbox.x1:5d} y {it.bbox.center[1]:4d} | dip x {it.bbox.x1 / s:5.0f} y "
                  f"{it.bbox.center[1] / s:4.0f}  {it.text!r}")
    print("\ntexts in the bottom 200 (message box area; y = distance ABOVE the bottom):")
    for it in sorted(p.ocr_items, key=lambda it: it.bbox.y1):
        up = H - it.bbox.center[1]
        if up / s < 200 and it.bbox.x1 / s >= wx.PANE_LEFT:
            print(f"  px x {it.bbox.x1:5d} up {up:4d} | dip x {it.bbox.x1 / s:5.0f} up {up / s:4.0f}  {it.text!r}")
    print(f"\nscreenshot: {p.image_path}")
    return 0


def dpi_report(hwnd) -> str:
    """Three views of the scaling. GetDpiForWindow answers for the WINDOW's own DPI mode: for an app
    that is not DPI-aware it says 96 even on a 150 % monitor (Windows then stretches its pixels) -
    the monitor's effective DPI is what the screenshot really shows."""
    import ctypes
    from ctypes import wintypes

    u, out = ctypes.windll.user32, []
    try:
        out.append(f"window {u.GetDpiForWindow(hwnd)}")
    except (AttributeError, OSError):
        out.append("window ?")
    try:
        mon = u.MonitorFromWindow(wintypes.HWND(hwnd), 2)
        x, y = ctypes.c_uint(), ctypes.c_uint()
        ctypes.windll.shcore.GetDpiForMonitor(mon, 0, ctypes.byref(x), ctypes.byref(y))
        out.append(f"monitor {x.value}")
    except (AttributeError, OSError):
        out.append("monitor ?")
    try:
        u.GetWindowDpiAwarenessContext.restype = ctypes.c_void_p
        u.GetAwarenessFromDpiAwarenessContext.argtypes = [ctypes.c_void_p]
        ctx = u.GetWindowDpiAwarenessContext(wintypes.HWND(hwnd))
        mode = {0: "unaware", 1: "system", 2: "per-monitor"}.get(u.GetAwarenessFromDpiAwarenessContext(ctx), "?")
        out.append(f"WeChat is DPI-{mode}")
    except (AttributeError, OSError):
        out.append("awareness ?")
    return ", ".join(out) + "   (96 = 100 %, 120 = 125 %, 144 = 150 %)"


if __name__ == "__main__":
    sys.exit(main())
