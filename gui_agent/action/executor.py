"""ActionExecutor: validated Action (pixel coords) -> OS input events (FR-101/102)."""
from __future__ import annotations

import logging
import time
from typing import Any

from ..perception.types import OCRItem, ScreenInfo
from .backends import InputBackend
from .safety import SafetyGuard, SafetyViolation
from .schema import Action, ActionResult, ActionValidationError

log = logging.getLogger(__name__)

HOVER_SECONDS = 0.05  # pause on the target between the jump and the button press


class ActionExecutor:
    def __init__(
        self,
        backend: InputBackend,
        guard: SafetyGuard | None = None,
        move_duration: float = 0.15,
        dry_run: bool = False,
        launcher=None,  # action.apps.AppLauncher, needed for open_app / close_app
        system=None,    # action.system.SystemOps (system channel); created on first use
    ):
        self.backend = backend
        self.guard = guard or SafetyGuard()
        self.move_duration = move_duration
        self.dry_run = dry_run
        self.launcher = launcher
        self.system = system

    # ------------------------------------------------------------------ helpers
    def _resolve_point(self, a: Action, screen: ScreenInfo, items: list[OCRItem] | None) -> tuple[float, float]:
        if a.element_id is not None:
            match = next((it for it in (items or []) if it.id == a.element_id), None)
            if match is None:
                raise ActionValidationError(f"element_id {a.element_id} not in current OCR result")
            return match.bbox.center
        return a.x, a.y

    def _to_screen(self, x: float, y: float, screen: ScreenInfo) -> tuple[int, int]:
        if not screen.contains_pixel(x, y):
            raise ActionValidationError(
                f"point ({x},{y}) outside screenshot {screen.pixel_width}x{screen.pixel_height}"
            )
        return screen.to_screen(x, y)

    # --------------------------------------------------------------------- main
    def execute(
        self,
        action: Action | dict[str, Any],
        screen: ScreenInfo,
        ocr_items: list[OCRItem] | None = None,
    ) -> ActionResult:
        """Execute one action. Never raises: failures come back as ActionResult(success=False)."""
        t0 = time.perf_counter()
        raw = action if isinstance(action, dict) else action.to_dict()
        try:
            a = action if isinstance(action, Action) else Action.from_dict(action)
            a.validate()
            raw = a.to_dict()
            self.guard.check(a)
            if a.action == "open_app":
                return self._open_app(a, raw, t0)
            if a.action in ("open_path", "close_app", "attach_path"):
                return self._system(a, raw, t0)
            point = self._dispatch(a, screen, ocr_items)
            return ActionResult(raw, True, screen_point=point, duration=time.perf_counter() - t0)
        except SafetyViolation as e:
            log.warning("BLOCKED %s: %s", raw, e)
            return ActionResult(raw, False, error=str(e), blocked=True, duration=time.perf_counter() - t0)
        except Exception as e:  # pyautogui.FailSafeException lands here too
            log.error("action failed %s: %s", raw, e)
            return ActionResult(raw, False, error=f"{type(e).__name__}: {e}", duration=time.perf_counter() - t0)

    def _open_app(self, a: Action, raw: dict, t0: float) -> ActionResult:
        if self.launcher is None:
            return ActionResult(raw, False, error="open_app: no app launcher configured")
        try:
            spec = self.launcher.resolve(a.app)  # allow-list check, also in dry-run
        except SafetyViolation as e:
            return ActionResult(raw, False, error=str(e), blocked=True, duration=time.perf_counter() - t0)
        if self.dry_run:
            log.info("[dry-run] open_app %s", spec.name)
            return ActionResult(raw, True, duration=time.perf_counter() - t0)
        r = self.launcher.open(a.app)
        return ActionResult(raw, r.success, error=r.error, info=r.to_dict(), duration=time.perf_counter() - t0)

    def _system(self, a: Action, raw: dict, t0: float) -> ActionResult:
        """System channel (action/system.py): no screen, no coordinates. close_app goes through the
        launcher's allow-list (the app name -> its processes), exactly like open_app."""
        if self.system is None:
            from .system import SystemOps

            self.system = SystemOps()
        if a.action == "close_app":
            if self.launcher is None:
                return ActionResult(raw, False, error="close_app: no app launcher configured")
            try:
                spec = self.launcher.resolve(a.app)
            except SafetyViolation as e:
                return ActionResult(raw, False, error=str(e), blocked=True, duration=time.perf_counter() - t0)
            if self.dry_run:
                log.info("[dry-run] close_app %s", spec.name)
                return ActionResult(raw, True, duration=time.perf_counter() - t0)
            n = self.system.close_app(spec.processes)
            return ActionResult(raw, n > 0, error=None if n else f"no window of {spec.name} is open",
                                info={"app": spec.name, "closed_windows": n}, duration=time.perf_counter() - t0)
        if a.action == "attach_path":
            if not self.dry_run:
                self.system.copy_file(a.text.strip())
                time.sleep(0.15)                  # clipboard listeners (Win+V history) read it first
                self.backend.hotkey(["ctrl", "v"])
            return ActionResult(raw, True, info={"attached": a.text.strip()}, duration=time.perf_counter() - t0)
        if not self.dry_run:
            self.system.open(a.text.strip())
        return ActionResult(raw, True, info={"opened": a.text.strip()}, duration=time.perf_counter() - t0)

    def _dispatch(self, a: Action, screen: ScreenInfo, items) -> tuple[int, int] | None:
        b, dur = self.backend, self.move_duration
        if a.action in ("click", "double_click", "right_click", "move"):
            sx, sy = self._to_screen(*self._resolve_point(a, screen, items), screen)
            if self.dry_run:
                log.info("[dry-run] %s at %s", a.action, (sx, sy))
                return sx, sy
            # JUMP straight to the target (duration 0). A glide hovers everything on its way: with a
            # menu open, passing over another menu-bar item switches to that menu, so the click then
            # lands in the wrong menu (integration test new_tab: File -> Edit, clicked a disabled Undo).
            # Only drag glides (move_duration), because drop targets need the moves in between.
            b.move(sx, sy, 0)
            if a.action != "move":
                time.sleep(HOVER_SECONDS)  # let the target see the pointer before the press
                button = "right" if a.action == "right_click" else a.button
                b.click(sx, sy, button, 2 if a.action == "double_click" else 1)
            return sx, sy
        if a.action == "drag":
            p1 = self._to_screen(a.x, a.y, screen)
            p2 = self._to_screen(a.x2, a.y2, screen)
            if not self.dry_run:
                b.drag(*p1, *p2, dur)
            return p2
        if a.action == "scroll":
            p = self._to_screen(a.x, a.y, screen) if a.x is not None and a.y is not None else (None, None)
            if not self.dry_run:
                b.scroll(a.amount, *p)
            return None if p[0] is None else p
        if self.dry_run:
            log.info("[dry-run] %s", a.to_dict())
            return None
        if a.action == "type":
            b.type_text(a.text)
        elif a.action == "key":
            b.press(a.key)
        elif a.action == "hotkey":
            b.hotkey(a.keys)
        elif a.action == "wait":
            time.sleep(a.seconds)
        # "done" is a no-op signal for the agent loop
        return None
