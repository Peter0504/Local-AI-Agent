"""Check, on the REAL Mind2Web steps, which ones the step parser cannot read - before changing it.

    python lora/check_steps.py            (same HF_ENDPOINT / --source-dir as prepare_mind2web.py)

Reads the text columns only, writes nothing but data/lora/step_check.txt. For every step:
    old   the first parser (any word after the first "->")
    new   the changed parser (the first "->" followed by a known action; HOVER / ENTER allowed)
Prints how many steps each one cannot read, what comes after the last "->" (the real action names),
and examples of every kind.
"""
from __future__ import annotations

import argparse
import collections
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prepare_mind2web import SPLITS, read_split  # noqa: E402

OLD = re.compile(r"^\[(?P<role>[^\]]*)\]\s*(?P<elem>.*?)\s*->\s*(?P<op>[A-Za-z]+)\s*(?::\s*(?P<value>.*))?$")
OLD_OPS = ("CLICK", "TYPE", "SELECT")
NEW_OPS = ("CLICK", "TYPE", "SELECT", "HOVER", "ENTER")
NEW = re.compile(r"^\[(?P<role>[^\]]*)\]\s*(?P<elem>.*?)\s*->\s*(?P<op>" + "|".join(NEW_OPS)
                 + r")\b\s*(?::\s*(?P<value>.*))?$", re.IGNORECASE)


def reads(rx, ops, step: str) -> bool:
    m = rx.match(step)
    return bool(m) and m["op"].upper() in ops


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", default="osunlp/Multimodal-Mind2Web")
    ap.add_argument("--source-dir")
    ap.add_argument("--out", default="data/lora/step_check.txt")
    args = ap.parse_args(argv)

    total = 0
    after_arrow = collections.Counter()
    kinds = {"old_no_new_no": [], "old_no_new_yes": [], "old_yes_new_no": []}
    counts = collections.Counter()
    for split in SPLITS:
        for t in read_split(args.dataset, split, args.source_dir):
            for s in t["steps"]:
                total += 1
                tail = s.rsplit("->", 1)[-1].strip() if "->" in s else "(no ->)"
                after_arrow[tail.split(":")[0].strip()[:20]] += 1
                o, n = reads(OLD, OLD_OPS, s), reads(NEW, NEW_OPS, s)
                if o and n:
                    continue
                key = f"old_{'yes' if o else 'no'}_new_{'yes' if n else 'no'}"
                counts[key] += 1
                if len(kinds[key]) < 15:
                    kinds[key].append(f"{split}: {s!r}")
    lines = [f"steps: {total}",
             f"old parser cannot read: {counts['old_no_new_no'] + counts['old_no_new_yes']}",
             f"new parser cannot read: {counts['old_no_new_no'] + counts['old_yes_new_no']}",
             f"  read by new only: {counts['old_no_new_yes']}   by old only: {counts['old_yes_new_no']}   "
             f"by neither: {counts['old_no_new_no']}",
             "", "after the last '->' (action names as written in the data):"]
    lines += [f"  {k!r}: {v}" for k, v in after_arrow.most_common(15)]
    for key, ex in kinds.items():
        lines += ["", f"{key} (examples):"] + ([f"  {x}" for x in ex] or ["  (none)"])
    text = "\n".join(lines)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print("\n" + text + f"\n\nsaved: {args.out}")


if __name__ == "__main__":
    main()
