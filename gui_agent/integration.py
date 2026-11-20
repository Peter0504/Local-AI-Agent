"""Perception <-> action integration test: result records + summary (display-free, unit-tested).

A task run is a sequence of pipeline steps (perceive -> act -> perceive -> verify), plus "ground
truth" checks that do NOT rely on OCR: the file on disk, the UI Automation tree, the window title.
A task passes only if every step succeeded AND every ground-truth check holds - so "the pipeline
said it worked" and "it really worked" are reported separately.
"""
from __future__ import annotations

import statistics
from dataclasses import asdict, dataclass, field


@dataclass
class StepLog:
    desc: str
    ok: bool                       # action executed (and its --expect check, if any, held)
    expectation_met: bool | None   # OCR: did the expected text newly appear?
    perceive_ms: float             # before + after perception (capture + OCR) for this step
    total_ms: float                # whole step incl. settle time
    detail: str = ""
    # None = fine | "not_found" (couldn't find the label -> nothing done) | "action" (the
    # executor failed) | "verify" (action done, but perception didn't see the expected text appear)
    failure: str | None = None
    source: str | None = None      # for label clicks: which perception source found the target


@dataclass
class Check:
    name: str
    ok: bool
    detail: str = ""
    required: bool = True   # False = informational (e.g. test cleanup); shown, but doesn't decide pass/fail


@dataclass
class TaskRun:
    task: str
    round: int
    steps: list[StepLog] = field(default_factory=list)
    checks: list[Check] = field(default_factory=list)
    seconds: float = 0.0
    error: str | None = None

    @property
    def passed(self) -> bool:
        return self.error is None and all(s.ok for s in self.steps) \
            and all(c.ok for c in self.checks if c.required) and bool(self.steps)

    def first_failure(self) -> str:
        if self.error:
            return self.error
        for s in self.steps:
            if not s.ok:
                return f"step '{s.desc}': {s.detail}"
        for c in self.checks:
            if c.required and not c.ok:
                return f"check '{c.name}': {c.detail}"
        return ""

    def to_dict(self) -> dict:
        d = asdict(self)
        d["passed"] = self.passed
        return d


def summarize(runs: list[TaskRun]) -> dict:
    """Per task: success rate over rounds, mean/max duration, mean perception time per step,
    and how often the OCR expectation agreed with the ground truth."""
    out = {}
    for name in dict.fromkeys(r.task for r in runs):           # keep first-seen order
        rs = [r for r in runs if r.task == name]
        steps = [s for r in rs for s in r.steps]
        perc = [s.perceive_ms for s in steps if s.perceive_ms > 0]
        out[name] = {
            "rounds": len(rs),
            "passed": sum(r.passed for r in rs),
            "success_rate": sum(r.passed for r in rs) / len(rs),
            "mean_s": round(statistics.mean(r.seconds for r in rs), 2),
            "max_s": round(max(r.seconds for r in rs), 2),
            "steps_per_run": round(statistics.mean(len(r.steps) for r in rs), 1),
            "mean_perceive_ms": round(statistics.mean(perc), 0) if perc else None,
            "not_found": sum(s.failure == "not_found" for s in steps),
            "action_failures": sum(s.failure == "action" for s in steps),
            "verify_failures": sum(s.failure == "verify" for s in steps),
            "truth_failures": sum(not c.ok for r in rs for c in r.checks if c.required),
            # perception said "didn't happen" but every ground-truth check says it did -> a
            # PERCEPTION problem, the action itself worked
            "ocr_disagrees_with_truth": sum(1 for r in rs if any(c.required for c in r.checks)
                                            and all(c.ok for c in r.checks if c.required)
                                            and any(s.failure == "verify" for s in r.steps)),
            "uia_targets": sum(1 for s in steps if s.source == "uia"),
            "ocr_targets": sum(1 for s in steps if s.source == "ocr"),
            "failures": [f"round {r.round}: {r.first_failure()}" for r in rs if not r.passed],
        }
    total = len(runs)
    out["_overall"] = {"runs": total, "passed": sum(r.passed for r in runs),
                       "success_rate": sum(r.passed for r in runs) / total if total else 0.0}
    return out
