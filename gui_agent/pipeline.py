"""Perception <-> action integration (Week 1, task e).

    perceive -> act -> wait -> perceive again -> verify -> log

`StepRunner.step()` is exactly the inner loop the week-2 agent will call, with
the action coming from the VLM instead of from a script / `click_text`.
"""
from __future__ import annotations

import logging
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Any

from .action import Action, ActionExecutor, ActionResult, PyAutoGUIBackend, SafetyGuard, screen_changed
from .action.verify import text_appeared
from .config import load_config
from .perception import Perceiver, PerceptionResult, ScreenCapturer, Target, build_ocr_engine, draw_point, locate
from .session_log import SessionLog

log = logging.getLogger(__name__)


@dataclass
class StepRecord:
    before: PerceptionResult
    result: ActionResult
    after: PerceptionResult | None = None
    expectation_met: bool | None = None
    notes: list[str] = field(default_factory=list)
    target: Target | None = None   # for click_text: what was clicked and which source (uia/ocr) found it


class StepRunner:
    def __init__(self, perceiver: Perceiver, executor: ActionExecutor, session: SessionLog | None = None,
                 settle_seconds: float = 0.6, change_threshold: float = 0.002):
        self.perceiver = perceiver
        self.executor = executor
        self.session = session
        self.settle = settle_seconds
        self.change_threshold = change_threshold

    def step(self, action: Action | dict[str, Any], before: PerceptionResult | None = None,
             expect_text: str | None = None, verify: bool = True, region_fn=None,
             log_extra: dict | None = None) -> StepRecord:
        """region_fn: returns the capture region (e.g. the target app's window) or None for full screen."""
        region = region_fn() if region_fn else None
        before = before or self.perceiver.perceive("before", region=region)
        result = self.executor.execute(action, before.screen, before.ocr_items)
        rec = StepRecord(before=before, result=result)

        if self.session and before.image_path and result.screen_point is not None:
            # Save "where did we click" overlay in pixel space for debugging.
            px = (result.screen_point[0] - before.screen.left) / before.screen.scale_x
            py = (result.screen_point[1] - before.screen.top) / before.screen.scale_y
            draw_point(before.image, int(px), int(py), result.action["action"]).save(
                os.path.join(self.session.dir, f"target_{int(time.time() * 1000)}.png"))

        if verify and result.success and result.action["action"] not in ("wait", "done", "open_app"):
            time.sleep(self.settle)
            after = self.perceiver.perceive("after", region=region_fn() if region_fn else None)
            rec.after = after
            changed, ratio = screen_changed(before.image, after.image, self.change_threshold)
            result.screen_changed, result.change_ratio = changed, round(ratio, 5)
            if expect_text is not None:
                # must NEWLY appear: the word may already be on screen elsewhere (e.g. in the terminal).
                # Counted over OCR text AND UI Automation names/contents: either source can confirm it.
                rec.expectation_met = text_appeared(before.all_text(), after.all_text(), expect_text)
            elif not changed and result.action["action"] != "move":  # cursor isn't in screenshots
                rec.notes.append("screen did not visibly change - action may have missed")

        if self.session:
            self.session.write(
                "step",
                action=result.to_dict(),
                before=before.to_dict(),
                after=rec.after.to_dict() if rec.after else None,
                expect_text=expect_text,
                expectation_met=rec.expectation_met,
                notes=rec.notes,
                **(log_extra or {}),
            )
        return rec

    def click_text(self, query, expect_text=None, double: bool = False,
                   region_fn=None) -> StepRecord | None:
        """Find `query` via OCR and click its center. Week-1 'mini agent'.

        With region_fn (e.g. the target app's window) only that window is searched, so the same word
        elsewhere on screen - like in the terminal you typed the command into - can't be clicked by mistake.
        query / expect_text may be lists of alternatives for different UI languages, e.g.
        ["File", "文件"] and ["New", "新建"]: the best match among all of them is used."""
        before = self.perceiver.perceive("before", region=region_fn() if region_fn else None)
        queries = [query] if isinstance(query, str) else list(query)
        target = locate(before, queries)
        if target is None:
            log.warning("text %r not found (%d OCR boxes, %d UIA elements)", queries, len(before.ocr_items),
                        len(before.ui_elements))
            if self.session:
                self.session.write("not_found", query=queries, ocr=[i.text for i in before.ocr_items],
                                   uia=[e.name for e in before.ui_elements if e.name][:200],
                                   image=before.image_path)  # screenshot, so it can be re-examined later
            return None
        log.info("matched %r (of %s) via %s -> %r at %s", target.query, queries, target.source.upper(),
                 target.text, target.center)
        kind = "double_click" if double else "click"
        if target.source == "ocr":
            act = {"action": kind, "element_id": target.ocr_id, "reason": f"click OCR text '{target.text}'"}
        else:
            x, y = target.center
            act = {"action": kind, "x": x, "y": y,
                   "reason": f"click UIA {target.control_type} '{target.text}'"}
        rec = self.step(act, before=before, expect_text=expect_text, region_fn=region_fn,
                        log_extra={"target": target.to_dict()})
        rec.target = target
        return rec


def _make_ui_reader(ui_cfg: dict):
    """UI Automation reader for Perceiver (Windows, unless `uia.enabled: false`); None = OCR only."""
    if sys.platform != "win32" or not ui_cfg.get("enabled", True):
        return None
    from .perception.ui_tree import read_ui_tree

    def read(screen, hwnd):
        return read_ui_tree(screen, hwnd=hwnd, max_elements=ui_cfg.get("max_elements", 1500),
                            time_budget=ui_cfg.get("time_budget", 2.0))
    return read


def build_runner(cfg: dict | None = None, dry_run: bool | None = None) -> StepRunner:
    """Wire real modules from config."""
    cfg = cfg or load_config()
    cap_cfg, ex_cfg, v_cfg = cfg["capture"], cfg["executor"], cfg["verify"]
    capturer = ScreenCapturer(monitor=cap_cfg["monitor"], save_dir=cap_cfg["save_dir"])
    ocr = build_ocr_engine(cfg["ocr"])
    perceiver = Perceiver(capturer, ocr, ui_reader=_make_ui_reader(cfg.get("uia", {})))
    backend = PyAutoGUIBackend(pause=ex_cfg["pause"], failsafe=ex_cfg["failsafe"],
                               type_method=ex_cfg.get("type_method", "unicode"),
                               char_delay=ex_cfg.get("char_delay", 0.02))
    launcher = None
    if sys.platform == "win32" and cfg.get("apps"):
        from .action.apps import build_launcher

        launcher = build_launcher(cfg, capturer, ocr, backend)
    executor = ActionExecutor(
        backend,
        guard=SafetyGuard(max_text_len=ex_cfg["max_text_len"]),
        move_duration=ex_cfg["move_duration"],
        dry_run=ex_cfg["dry_run"] if dry_run is None else dry_run,
        launcher=launcher,
    )
    return StepRunner(perceiver, executor, SessionLog(cap_cfg["save_dir"]),
                      settle_seconds=v_cfg["settle_seconds"], change_threshold=v_cfg["change_threshold"])
