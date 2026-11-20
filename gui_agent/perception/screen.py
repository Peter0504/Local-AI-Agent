"""Cross-platform screen capture with mss (FR-001, NFR-201/202).

Notes:
  * mss is ~10x faster than PIL.ImageGrab / pyautogui.screenshot.
  * mss returns BGRA bytes; we convert to an RGB PIL image once, here.
  * mss monitor dicts are in OS logical coordinates while the grabbed image is in
    physical pixels. On Retina mac they differ by 2x; ScreenInfo records both.
  * Windows: gui_agent/dpi.py makes the process per-monitor DPI-aware at import, so
    logical == physical there.
  * macOS: grant "Screen Recording" permission to your terminal/IDE or you will
    get a black / wallpaper-only image (PRD risk #1).
"""
from __future__ import annotations

import os
import threading
import time
from datetime import datetime

from PIL import Image

from .types import ScreenInfo


class ScreenCapturer:
    def __init__(self, monitor: int = 1, save_dir: str | None = None):
        self.monitor_index = monitor
        self.save_dir = save_dir
        # mss handles are not thread-safe; keep one per thread.
        self._local = threading.local()

    def _sct(self):
        if not hasattr(self._local, "sct"):
            import mss  # imported lazily so unit tests run without a display

            self._local.sct = (getattr(mss, "MSS", None) or mss.mss)()  # mss>=10 renamed it
        return self._local.sct

    def list_monitors(self) -> list[dict]:
        return list(self._sct().monitors)

    def capture(self, region: dict | None = None) -> tuple[Image.Image, ScreenInfo]:
        """Grab the configured monitor (or a sub-region in logical coords).

        Returns (RGB image, ScreenInfo).
        """
        sct = self._sct()
        monitors = sct.monitors
        if self.monitor_index >= len(monitors):
            raise ValueError(
                f"monitor={self.monitor_index} but only {len(monitors) - 1} monitor(s) found: {monitors}"
            )
        mon = region or monitors[self.monitor_index]
        shot = sct.grab(mon)
        img = Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
        info = ScreenInfo(
            left=int(mon["left"]),
            top=int(mon["top"]),
            logical_width=int(mon["width"]),
            logical_height=int(mon["height"]),
            pixel_width=img.width,
            pixel_height=img.height,
        )
        return img, info

    def clip_region(self, region: dict) -> dict:
        """Intersect a {left, top, width, height} region (logical coords) with the virtual screen.

        Windows report rects partly off-screen (maximised windows overhang by ~8 px,
        minimised ones sit at -32000). mss errors or returns black for those parts.
        """
        allmon = self._sct().monitors[0]  # bounding box of all monitors
        x1 = max(region["left"], allmon["left"])
        y1 = max(region["top"], allmon["top"])
        x2 = min(region["left"] + region["width"], allmon["left"] + allmon["width"])
        y2 = min(region["top"] + region["height"], allmon["top"] + allmon["height"])
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"region {region} is outside the screen {allmon}")
        return {"left": int(x1), "top": int(y1), "width": int(x2 - x1), "height": int(y2 - y1)}

    def capture_region(self, left: int, top: int, width: int, height: int) -> tuple[Image.Image, ScreenInfo]:
        return self.capture(self.clip_region({"left": left, "top": top, "width": width, "height": height}))

    def capture_active_window(self) -> tuple[Image.Image, ScreenInfo, str]:
        """Capture only the foreground window. Returns (image, info, window title).

        Smaller image -> much faster OCR and less irrelevant text for the VLM.
        """
        from .window import get_active_window

        win = get_active_window()
        if win is None:
            raise RuntimeError("no active window found")
        img, info = self.capture(self.clip_region(win))
        return img, info, win["title"]

    def capture_window(self, title_contains: str, timeout: float = 10.0, settle: float = 0.8):
        """Wait for a window whose title contains `title_contains`, bring it to the front,
        capture it. Returns (image, info, window dict) or raises TimeoutError. Windows only."""
        from .window import activate_window, find_windows

        deadline = time.time() + timeout
        while True:
            wins = find_windows(title_contains)
            if wins:
                break
            if time.time() > deadline:
                raise TimeoutError(f"no window with {title_contains!r} in its title after {timeout:.0f}s")
            time.sleep(0.3)
        win = max(wins, key=lambda w: w["width"] * w["height"])  # biggest match = main window
        activate_window(win["hwnd"])
        time.sleep(settle)  # let it repaint after coming to the front
        win = next((w for w in find_windows(title_contains) if w["hwnd"] == win["hwnd"]), win)  # fresh rect
        img, info = self.capture(self.clip_region(win))
        return img, info, win

    def save(self, img: Image.Image, prefix: str = "shot", directory: str | None = None) -> str:
        directory = directory or self.save_dir or "runs"
        os.makedirs(directory, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        path = os.path.join(directory, f"{prefix}_{stamp}.png")
        img.save(path)
        return path
