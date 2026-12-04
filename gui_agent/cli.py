"""Week-1 developer CLI.  python -m gui_agent.cli <command> ...

  capture [--monitor N] [--region l,t,w,h] [--window] [--grid [100]] [--delay s]
  ocr [--image f.png]         OCR the screen (or a file), save overlay, print items
  click-text File 文件 [--expect New 新建] [--app 记事本 | --window 标题] [--dry-run]
  run actions.json [--dry-run]  execute a JSON list of actions with verification
  bench [-n 10]               perception latency (NFR-102 target < 2 s)
  open-app 微信 [--no-state]   open/focus an allow-listed app, report window + login state
  som --app 记事本 [--shapes]   numbered marks (what the model will see) -> runs/som_*.png

The full natural-language CLI (FR-205) is week 2; this one drives modules directly.
"""
from __future__ import annotations

import argparse
import json
import logging
import statistics
import sys
import time

from .config import load_config


def _print_items(items, limit=60):
    for it in items[:limit]:
        print(f"  [{it.id:>3}] conf={it.confidence:.2f} center={it.bbox.center} {it.text!r}")
    if len(items) > limit:
        print(f"  ... {len(items) - limit} more")


def cmd_capture(cfg, args):
    from .perception import ScreenCapturer, draw_grid

    monitor = cfg["capture"]["monitor"] if args.monitor is None else args.monitor
    cap = ScreenCapturer(monitor, cfg["capture"]["save_dir"])
    for i, m in enumerate(cap.list_monitors()):
        print(f"  monitor {i}{' (all)' if i == 0 else ''}: {m}")
    if args.window and args.delay == 0:
        args.delay = 3
    if args.delay:
        print(f"capturing in {args.delay}s - switch to the window/screen you want...")
        time.sleep(args.delay)
    t0 = time.perf_counter()
    title = None
    if args.region:
        left, top, w, h = (int(v) for v in args.region.split(","))
        img, info = cap.capture_region(left, top, w, h)
    elif args.window:
        try:
            img, info, title = cap.capture_active_window()
        except (NotImplementedError, RuntimeError) as e:
            print("active-window capture failed:", e)
            return 1
    else:
        img, info = cap.capture()
    dt = time.perf_counter() - t0
    path = cap.save(img, "shot")
    print(f"saved {path}  pixels={img.size}  logical={info.logical_width}x{info.logical_height} "
          f"origin=({info.left},{info.top}) scale=({info.scale_x:.3f},{info.scale_y:.3f}) "
          f"capture={dt * 1000:.1f} ms" + (f"  window={title!r}" if title else ""))
    if args.grid:
        print("grid:", cap.save(draw_grid(img, step=args.grid), "shot_grid"))


def cmd_ocr(cfg, args):
    from PIL import Image

    from .perception import ScreenCapturer, build_ocr_engine, draw_ocr_boxes

    cap = ScreenCapturer(cfg["capture"]["monitor"], cfg["capture"]["save_dir"])
    t0 = time.perf_counter()
    engine = build_ocr_engine(cfg["ocr"])
    print(f"engine={engine.name} loaded in {time.perf_counter() - t0:.1f}s")
    img = Image.open(args.image).convert("RGB") if args.image else cap.capture()[0]
    items = engine.recognize(img)
    print(f"{len(items)} items in {engine.last_elapsed * 1000:.0f} ms")
    _print_items(items)
    print("overlay:", cap.save(draw_ocr_boxes(img, items, show_text=True), "ocr_overlay"))


def _focus_target(runner, args):
    """--app NAME: open/focus an allow-listed app.  --window TITLE: focus an existing window.
    Returns a region_fn (the window's current rectangle) or None for the whole screen."""
    if not (args.app or args.window):
        return None
    import time

    from .perception.window import (SHELL_CLASSES, activate_window, find_windows, is_foreground,
                                    window_class, window_info)

    if args.app:
        launcher = runner.executor.launcher
        if launcher is None:
            raise SystemExit("--app needs Windows and an `apps:` allow-list in the config")
        r = launcher.open(args.app)
        if not r.success:
            raise SystemExit(f"could not open {args.app!r}: {r.error}")
        if r.state == "login_required":
            raise SystemExit(f"{args.app!r} is open but needs a human to log in first")
        hwnd = r.window["hwnd"]
        print(f"app {r.app!r}: {r.method}, window {r.window['title']!r}")
    else:
        wins = [w for w in find_windows(args.window) if window_class(w["hwnd"]) not in SHELL_CLASSES
                and "click-text" not in w["title"]]
        if not wins:
            raise SystemExit(f"no window with {args.window!r} in its title")
        hwnd = max(wins, key=lambda w: w["width"] * w["height"])["hwnd"]
        activate_window(hwnd)
    time.sleep(0.6)
    if not is_foreground(hwnd):
        activate_window(hwnd)
        time.sleep(0.4)
    if not is_foreground(hwnd):
        raise SystemExit("could not bring the target window to the front")
    cap = runner.perceiver.capturer
    # rectangle to capture + the window handle, so perception can also read its UI Automation tree
    return lambda: {**cap.clip_region(window_info(hwnd)), "hwnd": hwnd}


def cmd_som(cfg, args):
    """Show what the model will see: numbered marks (UIA + OCR [+ shapes]) on the target window."""
    import os

    from .perception.som import collect_marks, marks_prompt_text, render_som
    from .pipeline import build_runner

    runner = build_runner(cfg)
    region_fn = _focus_target(runner, args)
    p = runner.perceiver.perceive("som", region=region_fn() if region_fn else None)
    marks = collect_marks(p, shapes=True if args.shapes else None)
    view = render_som(p.image, marks, max_side=args.max_side)
    out = os.path.join(cfg["capture"]["save_dir"], f"som_{time.strftime('%Y%m%d_%H%M%S')}.png")
    view.image.save(out)
    kinds = {k: sum(m.kind == k for m in marks) for k in ("uia", "ocr", "shape")}
    print(f"{len(marks)} marks {kinds}; view {view.image.width}x{view.image.height} "
          f"(scale {view.sx:.2f}); perception {p.timings.get('total', 0):.2f}s"
          + (f"; UIA error: {p.ui_error}" if p.ui_error else ""))
    print(marks_prompt_text(marks))
    print("image:", out)
    return 0


def cmd_click_text(cfg, args):
    from .pipeline import build_runner

    runner = build_runner(cfg, dry_run=args.dry_run or None)
    region_fn = _focus_target(runner, args)
    print("searching:", "the target window only" if region_fn else "the WHOLE screen (use --app / --window to target one app)")
    rec = runner.click_text(args.text, expect_text=args.expect, double=args.double, region_fn=region_fn)
    if rec is None:
        print("NOT FOUND"); return 1
    t = rec.target
    print(f"target: {t.text!r} found via {t.source.upper()}" + (f" ({t.control_type})" if t.control_type else ""))
    print(json.dumps(rec.result.to_dict(), ensure_ascii=False, indent=2))
    if rec.expectation_met is not None:
        print("expectation met:", rec.expectation_met, f"(one of {args.expect} newly appeared after the click)")
    for n in rec.notes:
        print("note:", n)
    print("log:", runner.session.path)
    ok = rec.result.success and rec.expectation_met is not False
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def cmd_run(cfg, args):
    from .pipeline import build_runner

    with open(args.file, encoding="utf-8") as f:
        steps = json.load(f)
    runner = build_runner(cfg, dry_run=args.dry_run or None)
    ok = True
    for i, s in enumerate(steps):
        expect = s.pop("expect_text", None)
        rec = runner.step(s, expect_text=expect)
        r = rec.result
        print(f"step {i}: {r.action} -> success={r.success} changed={r.screen_changed} "
              f"ratio={r.change_ratio} expect={rec.expectation_met} {r.error or ''} {rec.notes or ''}")
        if not r.success or rec.expectation_met is False:
            ok = False
            break
    print("log:", runner.session.path)
    return 0 if ok else 1


def cmd_bench(cfg, args):
    from .perception import Perceiver, ScreenCapturer, build_ocr_engine

    eng = build_ocr_engine(cfg["ocr"])
    print(f"engine={eng.name} device={getattr(eng, 'device', 'n/a')} max_side={eng.max_side} "
          f"batch_size={getattr(eng, 'batch_size', '-')}")
    p = Perceiver(ScreenCapturer(cfg["capture"]["monitor"]), eng, save=False)
    n_items = len(p.perceive().ocr_items)  # warm-up (model load / first-call overhead)
    print(f"text boxes on screen: {n_items}")
    runs = [p.perceive().timings for _ in range(args.n)]
    for k in ("capture", "ocr", "total"):
        v = [r[k] * 1000 for r in runs]
        print(f"{k:>8}: mean {statistics.mean(v):7.1f} ms  p95 {sorted(v)[int(0.95 * (len(v) - 1))]:7.1f} ms")
    print("NFR-102 (<2000 ms):", "PASS" if statistics.mean(r["total"] for r in runs) < 2 else "FAIL")


def _apps_for_model(cfg, launcher=None) -> tuple[list[str], list[tuple[str, list[str]]]]:
    """(names shown to the model, (name, aliases) the reply is validated against).
    With a launcher (Windows): only apps that can be opened on THIS PC, and the default browser
    also answers to 浏览器 / browser. Plain names only - with "Chrome (Google Chrome)" in the list
    the model copied the whole string as the app name."""
    from .planning.validate import allowed_apps

    if launcher is None:
        apps = allowed_apps(cfg.get("apps", {}))
        return [n for n, _ in apps], apps
    specs = launcher.available_specs()
    names = [s.name + (" (default browser)" if s.name == launcher.default_browser else "") for s in specs]
    return names, [(s.name, list(s.aliases)) for s in specs]


def cmd_plan(cfg, args):
    """Task decomposition only (FR-203): instruction -> parts. Text only, nothing on screen."""
    from .planning.planner import looks_conditional, plan_parts
    from .planning.vlm import build_vlm

    launcher = None
    if sys.platform == "win32":
        from .action.apps import build_launcher

        launcher = build_launcher(cfg)
    t0 = time.perf_counter()
    parts, must_act, err = plan_parts(build_vlm(cfg["vlm"]), " ".join(args.task), _apps_for_model(cfg, launcher)[0])
    print("task type:", "DO IT NOW" if must_act else "MAKE SURE (an existing result counts)",
          "- by rule (conditional phrasing)" if looks_conditional(" ".join(args.task)) else "- by the model")
    for i, x in enumerate(parts, 1):
        print(f"{i}. {x.label()}")
    print(f"({time.perf_counter() - t0:.1f}s)" + (f"  planner fallback: {err}" if err else ""))
    return 0 if not err else 1


def cmd_step(cfg, args):
    """ONE agent step, NOT executed: perception -> prompt -> model -> validation. Shows and saves
    everything the model saw and answered, so the prompt can be checked on real screens."""
    import os

    from .action.safety import SafetyGuard
    from .perception.window import open_windows
    from .pipeline import build_runner
    from .planning.planner import plan_parts
    from .planning.prompt import build_step_prompt
    from .planning.validate import retry_note, validate_reply
    from .planning.vlm import build_vlm

    task = " ".join(args.task)
    runner = build_runner(cfg, dry_run=True)
    region_fn = _focus_target(runner, args)
    vlm = build_vlm(cfg["vlm"])
    app_names, apps = _apps_for_model(cfg, getattr(getattr(runner, "executor", None), "launcher", None))
    if args.subtasks:
        plan, err = list(args.subtasks), None
    else:
        parts, _, err = plan_parts(vlm, task, app_names)
        plan = [x.goal for x in parts]
    p = runner.perceiver.perceive("step", region=region_fn() if region_fn else None)
    wins = open_windows() if sys.platform == "win32" else []
    agent_cfg = cfg.get("agent", {})
    sp = build_step_prompt(task, plan, args.current - 1, p, app_names, wins,
                           max_marks=agent_cfg.get("max_marks", 120), max_side=cfg["vlm"].get("max_side", 1280))
    guard = SafetyGuard(cfg["executor"].get("max_text_len", 500))
    replies, user = [], sp.user
    for attempt in (1, 2):                                  # one retry with the refusal reason
        r = vlm.ask(user, image=sp.image, system=sp.system, schema=sp.schema)
        from .agent import system_limits

        d = validate_reply(r.text, sp.marks, p, apps, guard, cfg["vlm"].get("coords", "norm1000"), system_limits(cfg))
        replies.append({"attempt": attempt, "reply": r.text, "seconds": round(r.seconds, 2), "decision": d.to_dict()})
        if d.ok:                     # refused - blocked ones too - get ONE retry with the reason:
            break                    # the model may choose a safe / allowed action instead
        user = sp.user + retry_note(d)

    out = os.path.join(cfg["capture"]["save_dir"], f"step_{time.strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(out, exist_ok=True)
    sp.image.save(os.path.join(out, "marks.png"))
    with open(os.path.join(out, "prompt.txt"), "w", encoding="utf-8") as f:
        f.write("=== SYSTEM\n" + sp.system + "\n\n=== USER\n" + sp.user + "\n")
    with open(os.path.join(out, "step.json"), "w", encoding="utf-8") as f:
        json.dump({"task": task, "plan": plan, "plan_error": err, "current": args.current,
                   "perception_s": round(p.timings.get("total", 0), 2), "ui_stats": p.ui_stats,
                   "windows": wins, "marks": [m.to_dict() for m in sp.marks], "replies": replies},
                  f, ensure_ascii=False, indent=1, default=str)

    print("plan:" + (f"  (fallback: {err})" if err else ""))
    for i, s in enumerate(plan, 1):
        print(f"  {'>' if i == args.current else ' '} {i}. {s}")
    print(f"perception {p.timings.get('total', 0):.1f}s, {len(sp.marks)} marks, {len(wins)} windows")
    for x in replies:
        d = x["decision"]
        print(f"\nattempt {x['attempt']} ({x['seconds']}s): {' '.join(x['reply'].split())[:600]}")
        print(f"  thought : {d['thought']}")
        if d["ok"]:
            where = f" mark {d['mark']}" if d["mark"] else (f" at {d['point']} on {d['under']!r} "
                                                           f"(verified: {d['verified']})" if d["point"] else "")
            print(f"  VALID   : {d['kind']}{where}" + (f" -> {d['terminal']}: {d['message']}" if d["terminal"] else ""))
            for a in d["actions"]:
                print(f"            {a}")
            print(f"  expected: {d['expected']}")
        else:
            print(f"  REFUSED : {d['error']}" + ("  [blocked]" if d["blocked"] else ""))
    print("\nNOT executed (dry run).  saved:", out)
    return 0 if replies[-1]["decision"]["ok"] else 1


def cmd_agent(cfg, args):
    """FR-205: one natural-language instruction -> the whole agent runs (and really acts).
    Without a task: interactive - type tasks one after another (models loaded once), judge each."""
    from .agent import build_agent
    from .notify import remember_terminal

    if args.max_steps:
        cfg.setdefault("agent", {})["max_steps"] = args.max_steps
    terminal = remember_terminal()          # NOW, while the user's terminal is still in front
    agent = build_agent(cfg)
    if args.task:
        r, _ = _run_with_answers(agent, " ".join(args.task), cfg, args, terminal)
        return 0 if r.ok else 1
    return _interactive(agent, cfg, args, terminal)


def _run_with_answers(agent, task, cfg, args, terminal, new_log=None, max_questions=3):
    """Run; when the agent stops to ASK (needs_user), ask the user here and run the task again with
    the answer - instead of going straight to "did it work?". Measured: "several files are called
    'Guide SOP.pdf' - which one?" was printed and the next prompt was the verdict, no way to choose.
    A numbered choice (files) is passed to the agent as data; any other answer is added to the task.
    Returns (last result, all log folders)."""
    chosen, asked, logs = [], 0, []
    while True:
        if new_log:
            new_log()
        r = _run_task(agent, task, cfg, args, terminal, chosen or None)
        logs.append(r.session_dir or "")
        if r.status != "needs_user" or asked >= max_questions:
            return r, logs
        asked += 1
        try:
            if r.choices:
                ans = input(f"choose 1-{len(r.choices)} (Enter = none, stop here)> ").strip()
            else:
                ans = input("your answer for the agent (Enter = none, stop here)> ").strip()
        except (EOFError, KeyboardInterrupt):
            return r, logs
        if not ans:
            return r, logs
        if r.choices:
            if not ans.isdigit() or not 1 <= int(ans) <= len(r.choices):
                print(f"not a number from 1 to {len(r.choices)} - stopped here")
                return r, logs
            chosen.append(r.choices[int(ans) - 1])
            print(f"-> {chosen[-1]}  (the task runs again with this file)")
        else:
            task = f"{task}（用户补充：{ans}）"
            print(f"-> the task runs again: {task}")


def _run_task(agent, task, cfg, args, terminal, chosen_files=None):
    from .agent import AgentResult
    from .notify import notify_finished

    print(f"task: {task}\nHands off keyboard and mouse. To stop: move the mouse into a screen corner, or Ctrl+C.")
    time.sleep(2)
    try:
        r = agent.run(task, chosen_files=chosen_files) if chosen_files else agent.run(task)
    except KeyboardInterrupt:                # interactive: Ctrl+C stops THIS task, not the session
        r = AgentResult("interrupted", message="Ctrl+C", task=task, session_dir=getattr(agent.session, "dir", None))
    except Exception as e:  # noqa: BLE001  e.g. pyautogui fail-safe (mouse in a corner) = stopped by the user
        r = AgentResult("crashed", message=f"{type(e).__name__}: {e}", task=task,
                        session_dir=getattr(agent.session, "dir", None))
    bar = "=" * 70
    print(f"\n{bar}\n  {'FINISHED' if r.ok else 'STOPPED'}: {r.status.upper()} after {r.steps} step(s), {r.seconds}s"
          + (f"\n  {r.message}" if r.message else "") + f"\n  log: {r.session_dir}\n{bar}")
    if cfg.get("agent", {}).get("notify", True) and not args.no_notify:
        notify_finished(terminal, r.ok)     # sound + this terminal back in front + taskbar flash
    return r


def _warn_if_hidden(terminal) -> None:
    """Windows may refuse to bring the terminal back to the front (the taskbar button only flashes) -
    then what the user types goes into the window in front, e.g. WeChat's message box."""
    if sys.platform != "win32" or not terminal:
        return
    import ctypes

    if int(ctypes.windll.user32.GetForegroundWindow() or 0) != int(terminal):
        print("!! this terminal is NOT in front - click into it before typing (else the keys go to another window)")


RESULTS_HEADER = ["time", "task", "run", "verdict", "note", "agent_status", "steps", "seconds", "log"]


def _interactive(agent, cfg, args, terminal):
    """Type a task, Enter = run it. r = the last task again. q = quit. An EMPTY line does nothing (a
    stray Enter must never re-run a task that sends a message). After every run YOU
    say whether it worked (the agent's own "done" is not the verdict); one row per run is appended to
    runs/manual/results.csv right away (Excel opens it: utf-8 with BOM)."""
    import csv
    import os

    from .session_log import SessionLog

    path = os.path.join(cfg["capture"]["save_dir"], "manual", "results.csv")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    rows = []
    if os.path.exists(path):
        with open(path, encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
    print(f"interactive agent - models loaded once. Results: {path}\n"
          "  type a task + Enter = run it | r = the last task again | q = quit\n"
          "  Ctrl+C or the mouse in a screen corner stops the RUNNING task only")
    last = None
    while True:
        _warn_if_hidden(terminal)
        # the prompt never shows a task: measured, "task [Enter = <last task>]>" right after the verdict
        # looked like the window was LOCKED to that task - it only waits for the next one
        if last:
            print(f"\n--- next: type ANY new task | r = run again: {last} | q = quit ---")
        try:
            line = input("task> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if line.lower() in ("q", "quit", "exit"):
            break
        if not line:
            continue                                   # a stray Enter runs nothing
        task = last if line.lower() == "r" and last else line
        if line.lower() == "r" and not last:
            continue
        last = task
        # the model SERVER first: without Ollama nothing can be planned - that is not the agent failing
        # and must not become a "fail" row (measured: 2 runs recorded as fail, 0 steps, Ollama not started)
        problem = getattr(getattr(agent, "vlm", None), "check", lambda: None)()
        if problem:
            print(f"NOT RUN, not recorded: {problem}\n  then press Enter to run the task.")
            continue
        def new_log():                                 # one log folder per run: `run explain` shows only it
            agent.session = agent.runner.session = SessionLog(cfg["capture"]["save_dir"])

        r, logs = _run_with_answers(agent, task, cfg, args, terminal, new_log)
        if r.status == "model_unreachable":           # Ollama stopped during the run
            print("not recorded: the model server stopped answering - start Ollama, then press Enter to run again")
            continue
        run_no = sum(row["task"] == task for row in rows) + 1
        try:
            answer = input(f"run {run_no} of this task - did it work? y / n, then a note (e.g. 'n typed hello twice')> ").strip()
        except (EOFError, KeyboardInterrupt):
            answer = ""
        verdict, _, note = answer.partition(" ")
        verdict = {"y": "pass", "n": "fail"}.get(verdict.lower(), "?")
        row = dict(zip(RESULTS_HEADER, [time.strftime("%Y-%m-%d %H:%M:%S"), task, run_no, verdict, note.strip(),
                                        r.status, r.steps, r.seconds, " ; ".join(x for x in logs if x)]))
        new_file = not os.path.exists(path)
        with open(path, "a", encoding="utf-8-sig" if new_file else "utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=RESULTS_HEADER)
            if new_file:
                w.writeheader()
            w.writerow(row)
        rows.append(row)
        done = [x for x in rows if x["verdict"] in ("pass", "fail")]
        print(f"saved: {verdict}. All runs so far: {sum(x['verdict'] == 'pass' for x in done)}/{len(done)} passed")
    return 0


def cmd_open_app(cfg, args):
    if sys.platform != "win32":
        print("open-app is Windows-only"); return 1
    from .action.apps import build_launcher
    from .action.backends import PyAutoGUIBackend
    from .perception import ScreenCapturer, build_ocr_engine

    ocr = build_ocr_engine(cfg["ocr"]) if not args.no_state else None
    launcher = build_launcher(cfg, ScreenCapturer(cfg["capture"]["monitor"]), ocr, PyAutoGUIBackend())
    r = launcher.open(args.app, timeout=args.timeout)
    print(json.dumps(r.to_dict(), ensure_ascii=False, indent=2))
    if r.state == "login_required":
        print("-> app is open but logged out: a human must log in (e.g. confirm on phone), then re-run.")
    return 0 if r.success else 1


def main(argv=None):
    ap = argparse.ArgumentParser(prog="gui_agent")
    ap.add_argument("--config")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)
    cp = sub.add_parser("capture")
    cp.add_argument("--monitor", type=int, help="mss index: 0=all monitors, 1=primary, 2=second...")
    cp.add_argument("--region", help="left,top,width,height in OS coordinates")
    cp.add_argument("--window", action="store_true", help="capture only the active window (Windows)")
    cp.add_argument("--grid", type=int, nargs="?", const=100, help="also save a coordinate-grid overlay")
    cp.add_argument("--delay", type=float, default=0, help="seconds to wait before capturing")
    o = sub.add_parser("ocr"); o.add_argument("--image")
    c = sub.add_parser("click-text")
    c.add_argument("text", nargs="+", help="label to click; give several for different UI languages: File 文件")
    c.add_argument("--expect", nargs="+", help="text that must newly appear (any of them): New 新建")
    c.add_argument("--double", action="store_true"); c.add_argument("--dry-run", action="store_true")
    c.add_argument("--app", help="open/focus this allow-listed app first and search only its window, e.g. 记事本")
    c.add_argument("--window", help="focus the window whose title contains this and search only it")
    r = sub.add_parser("run"); r.add_argument("file"); r.add_argument("--dry-run", action="store_true")
    b = sub.add_parser("bench"); b.add_argument("-n", type=int, default=10)
    sm = sub.add_parser("som", help="numbered marks the model will see, for one app window")
    sm.add_argument("--app"); sm.add_argument("--window")
    sm.add_argument("--shapes", action="store_true", help="also add edge-detected boxes (default: only without UIA)")
    sm.add_argument("--max-side", type=int, default=1280)
    ag = sub.add_parser("agent", help="run the agent on a natural-language task (really acts)")
    ag.add_argument("task", nargs="*", help="empty = interactive: type tasks one after another")
    ag.add_argument("--max-steps", type=int, help="override agent.max_steps")
    ag.add_argument("--no-notify", action="store_true", help="no sound / no terminal to front at the end")
    pl = sub.add_parser("plan", help="break a task into goal states (local model, text only)")
    pl.add_argument("task", nargs="+")
    st = sub.add_parser("step", help="one agent step on the real screen, NOT executed: shows prompt, reply, check")
    st.add_argument("task", nargs="+")
    st.add_argument("--app"); st.add_argument("--window")
    st.add_argument("--subtasks", nargs="+", help="use this plan instead of asking the planner")
    st.add_argument("--current", type=int, default=1, help="which subtask (1-based) is the current one")
    oa = sub.add_parser("open-app"); oa.add_argument("app"); oa.add_argument("--timeout", type=float, default=20)
    oa.add_argument("--no-state", action="store_true", help="skip OCR login-state check (faster)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if not args.verbose:   # one line per model call / COM cache: noise between the results
        for noisy in ("httpx", "comtypes"):
            logging.getLogger(noisy).setLevel(logging.WARNING)
    cfg = load_config(args.config)
    fn = {"capture": cmd_capture, "ocr": cmd_ocr, "click-text": cmd_click_text,
          "run": cmd_run, "bench": cmd_bench, "open-app": cmd_open_app, "som": cmd_som,
          "plan": cmd_plan, "step": cmd_step, "agent": cmd_agent}[args.cmd]
    return fn(cfg, args) or 0


if __name__ == "__main__":
    sys.exit(main())
