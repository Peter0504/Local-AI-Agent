"""FR-303: the base model vs the same model with the LoRA weights, on tasks neither saw in training.

    python lora/eval_lora.py --model models/Qwen2.5-1.5B-Instruct --adapter models/lora/qwen2.5-1.5b-mind2web

The base model is loaded ONCE; "before" = the LoRA switched off (peft disable_adapter), "after" = on -
the same weights, prompt, decoding (greedy) and tasks, so only the fine-tuning differs.
Sets: val (held-out Mind2Web train tasks), test_task (official: new tasks), test_website (official:
websites never seen). Output in <adapter>/eval_<time>/: metrics.json, report.md, predictions.jsonl.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_model, mean_scores, prompt_ids, read_jsonl, score, write_jsonl  # noqa: E402

LABELS = {"format_ok": "格式正确", "op_seq": "动作序列完全一致", "step_p": "步骤精确率", "step_r": "步骤召回率",
          "step_f1": "步骤 F1", "value_f1": "输入值 F1", "all_steps": "全部步骤正确", "steps_error": "步数误差（越小越好）"}


def generate(model, tok, rows, batch, max_new) -> tuple[list[str], float]:
    """Greedy answers (left padding for batched generation) and seconds per task."""
    import torch

    tok.padding_side = "left"
    out, t0 = [], time.time()
    device = next(model.parameters()).device
    for i in range(0, len(rows), batch):
        prompts = [prompt_ids(tok, r["website"], r["task"]) for r in rows[i:i + batch]]
        n = max(len(p) for p in prompts)
        ids = torch.tensor([[tok.pad_token_id] * (n - len(p)) + p for p in prompts], device=device)
        mask = torch.tensor([[0] * (n - len(p)) + [1] * len(p) for p in prompts], device=device)
        with torch.no_grad():
            gen = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=max_new, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        out += tok.batch_decode(gen[:, n:], skip_special_tokens=True)
        print(f"    {min(i + batch, len(rows))}/{len(rows)}", flush=True)
    return out, (time.time() - t0) / max(1, len(rows))


def report_md(metrics: dict, info: dict) -> str:
    lines = [f"# LoRA 微调前后对比 — {info['time']}", "",
             f"基础模型 `{info['model']}` · LoRA `{info['adapter']}` · 贪心解码 · 每个集合最多 {info['limit']} 个任务", ""]
    for name, m in metrics.items():
        b, a = m["before"], m["after"]
        lines += [f"## {name}（{b['n']} 个任务）", "", "| 指标 | 微调前 | 微调后 | 变化 |", "|---|---|---|---|"]
        for k, label in LABELS.items():
            if b.get(k) is None or a.get(k) is None:
                continue
            d = a[k] - b[k]
            if k == "steps_error":
                lines.append(f"| {label} | {b[k]:.2f} | {a[k]:.2f} | {d:+.2f} |")
            else:
                lines.append(f"| {label} | {b[k]:.1%} | {a[k]:.1%} | {d * 100:+.1f} 个百分点 |")
        lines += [f"| 每个任务耗时 | {m['before_s']:.1f} s | {m['after_s']:.1f} s | |", ""]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", required=True, help="folder with the LoRA weights (train_lora.py --out)")
    ap.add_argument("--data", default="data/lora")
    ap.add_argument("--sets", default="val,test_task,test_website")
    ap.add_argument("--limit", type=int, default=150, help="tasks per set (the same first N for both)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--no-4bit", action="store_true")
    args = ap.parse_args(argv)

    from peft import PeftModel

    tok, base = load_model(args.model, four_bit=not args.no_4bit)
    model = PeftModel.from_pretrained(base, args.adapter)
    model.eval()
    info = {"time": time.strftime("%Y-%m-%d %H:%M"), "model": args.model, "adapter": args.adapter, "limit": args.limit}
    out = os.path.join(args.adapter, "eval_" + time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(out, exist_ok=True)
    metrics, preds = {}, []
    for name in [s.strip() for s in args.sets.split(",") if s.strip()]:
        path = os.path.join(args.data, f"{name}.jsonl")
        if not os.path.exists(path):
            print(f"skip {name}: no {path}")
            continue
        rows = read_jsonl(path)[:args.limit]
        print(f"{name}: {len(rows)} tasks - before (LoRA off)")
        with model.disable_adapter():
            before, s_before = generate(model, tok, rows, args.batch, args.max_new)
        print(f"{name}: after (LoRA on)")
        after, s_after = generate(model, tok, rows, args.batch, args.max_new)
        sb = [score(p, r["steps"]) for p, r in zip(before, rows)]
        sa = [score(p, r["steps"]) for p, r in zip(after, rows)]
        metrics[name] = {"before": mean_scores(sb), "after": mean_scores(sa), "before_s": s_before, "after_s": s_after}
        preds += [{"set": name, "id": r["id"], "website": r["website"], "task": r["task"], "gold": r["steps"],
                   "before": b, "after": a, "before_score": x, "after_score": y}
                  for r, b, a, x, y in zip(rows, before, after, sb, sa)]
        print(json.dumps({k: (metrics[name]["before"][k], metrics[name]["after"][k]) for k in ("step_f1", "op_seq")}))
    write_jsonl(os.path.join(out, "predictions.jsonl"), preds)
    with open(os.path.join(out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"info": info, "metrics": metrics}, f, ensure_ascii=False, indent=1)
    md = report_md(metrics, info)
    with open(os.path.join(out, "report.md"), "w", encoding="utf-8") as f:
        f.write(md + "\n")
    print("\n" + md + f"\n\nresults: {out}")


if __name__ == "__main__":
    main()
