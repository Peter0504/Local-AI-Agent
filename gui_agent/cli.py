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
    oa = sub.add_parser("open-app"); oa.add_argument("app"); oa.add_argument("--timeout", type=float, default=20)
    oa.add_argument("--no-state", action="store_true", help="skip OCR login-state check (faster)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config)
    fn = {"capture": cmd_capture, "ocr": cmd_ocr, "click-text": cmd_click_text,
          "run": cmd_run, "bench": cmd_bench, "open-app": cmd_open_app, "som": cmd_som}[args.cmd]
    return fn(cfg, args) or 0


if __name__ == "__main__":
    sys.exit(main())
