"""FR-201 / FR-301: the public Mind2Web dataset -> train / val / test sets for the LoRA experiment.

    python lora/prepare_mind2web.py                          # from the Hugging Face hub
    set HF_ENDPOINT=https://hf-mirror.com                    # if huggingface.co is slow / blocked
    python lora/prepare_mind2web.py --source-dir D:/m2w      # from parquet files already downloaded

Source: osunlp/Multimodal-Mind2Web (parquet; one row per ACTION, with screenshots and HTML). Only the
text columns are read - parquet is read by column over HTTP ranges, so the screenshots and pages
(tens of GB) are never downloaded. Rows -> one example per TASK:
    {"id", "website", "domain", "task", "steps": ["[button] Search -> CLICK", ...]}
Splits: Mind2Web train -> train + val (val = 10 % of the tasks, by a fixed seed); the official test
sets test_task (new tasks, seen websites) and test_website (unseen websites) are kept as they are.
Output: data/lora/{train,val,test_task,test_website}.jsonl + stats.json (numbers for the report).
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import MAX_STEPS, clean_step, parse_steps, write_jsonl  # noqa: E402

COLUMNS = ["annotation_id", "website", "domain", "confirmed_task", "action_reprs"]
SPLITS = ("train", "test_task", "test_website")


def split_files(dataset: str, split: str, source_dir: str | None):
    """(file system, parquet paths) of one split."""
    if source_dir:
        import fsspec

        fs = fsspec.filesystem("file")
        paths = sorted(fs.glob(os.path.join(source_dir, f"{split}-*.parquet").replace("\\", "/")))
    else:
        from huggingface_hub import HfFileSystem

        fs = HfFileSystem()
        paths = sorted(fs.glob(f"datasets/{dataset}/data/{split}-*.parquet"))
    if not paths:
        where = source_dir or f"datasets/{dataset}/data"
        listing = fs.ls(where, detail=False)[:20] if fs.exists(where) else "(does not exist)"
        raise SystemExit(f"no {split}-*.parquet in {where}; it holds: {listing}")
    return fs, paths


def read_split(dataset: str, split: str, source_dir: str | None) -> list[dict]:
    """Rows (one per action) -> tasks (one per annotation_id), text columns only."""
    import pyarrow.parquet as pq

    fs, paths = split_files(dataset, split, source_dir)
    tasks: dict[str, dict] = {}
    for i, path in enumerate(paths, 1):
        with fs.open(path, "rb") as f:
            pf = pq.ParquetFile(f)
            missing = [c for c in COLUMNS if c not in pf.schema_arrow.names]
            if missing:
                raise SystemExit(f"{path}: no column {missing}; columns: {pf.schema_arrow.names}")
            table = pf.read(columns=COLUMNS)
        for row in table.to_pylist():
            tasks.setdefault(row["annotation_id"], {
                "id": row["annotation_id"], "website": row["website"], "domain": row["domain"],
                "task": " ".join(str(row["confirmed_task"]).split()),
                "steps": [clean_step(s) for s in row["action_reprs"] or []]})
        print(f"  {split}: file {i}/{len(paths)} read, {len(tasks)} tasks so far", flush=True)
    return list(tasks.values())


def usable(t: dict, examples: list | None = None) -> str | None:
    """Why a task is left out, or None. examples: collects the steps that could not be read."""
    if not t["task"] or not t["steps"]:
        return "empty"
    if len(t["steps"]) > MAX_STEPS:
        return f"more than {MAX_STEPS} steps"
    unread = [s for s in t["steps"] if parse_steps(s)[1]]
    if unread:
        if examples is not None and len(examples) < 30:
            examples.append(unread[0])
        return "a step not in the [type] text -> ACTION form"
    return None


def stats(rows: list[dict]) -> dict:
    ops = collections.Counter(x["op"] for r in rows for x in parse_steps("\n".join(r["steps"]))[0])
    n = [len(r["steps"]) for r in rows]
    return {"tasks": len(rows), "websites": len({r["website"] for r in rows}),
            "domains": dict(collections.Counter(r["domain"] for r in rows).most_common()),
            "steps_total": sum(n), "steps_mean": round(sum(n) / len(n), 2) if n else None,
            "steps_max": max(n) if n else None, "ops": dict(ops.most_common())}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", default="osunlp/Multimodal-Mind2Web")
    ap.add_argument("--source-dir", help="folder with already downloaded <split>-*.parquet files")
    ap.add_argument("--out", default="data/lora")
    ap.add_argument("--val-share", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args(argv)

    os.makedirs(args.out, exist_ok=True)
    report = {"source": args.source_dir or f"huggingface.co/datasets/{args.dataset}", "seed": args.seed,
              "dropped": {}, "unread_examples": [], "sets": {}}
    for split in SPLITS:
        rows = read_split(args.dataset, split, args.source_dir)
        kept = []
        for t in rows:
            why = usable(t, report["unread_examples"])
            if why:
                report["dropped"].setdefault(split, collections.Counter())[why] += 1
            else:
                kept.append(t)
        if split == "train":
            kept.sort(key=lambda t: t["id"])                         # the same split on every machine
            random.Random(args.seed).shuffle(kept)
            n_val = round(len(kept) * args.val_share)
            sets = {"val": kept[:n_val], "train": kept[n_val:]}
        else:
            sets = {split: kept}
        for name, part in sets.items():
            write_jsonl(os.path.join(args.out, f"{name}.jsonl"), part)
            report["sets"][name] = stats(part)
            print(f"{name}: {len(part)} tasks -> {os.path.join(args.out, name + '.jsonl')}")
    report["dropped"] = {k: dict(v) for k, v in report["dropped"].items()}
    with open(os.path.join(args.out, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: v["tasks"] for k, v in report["sets"].items()}), "| dropped:", report["dropped"])
    for s in report["unread_examples"][:10]:
        print("  not read:", repr(s))


if __name__ == "__main__":
    main()
