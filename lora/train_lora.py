"""FR-302: LoRA fine-tuning (PEFT) of a small open model on the Mind2Web step plans, 4-bit (QLoRA) so
it fits an 8 GB GPU next to nothing else (stop Ollama first: `ollama stop qwen3.5:4b`).

    python lora/train_lora.py --model models/Qwen2.5-1.5B-Instruct
    python lora/train_lora.py --model ... --limit 50 --epochs 1        # a 2-minute try first

Loss on the ANSWER tokens only (the prompt is given, not learned). Output in --out:
    adapter_model.safetensors + adapter_config.json   the LoRA weights (FR-303), a few MB
    train_log.csv                                     step, loss, learning rate (the loss curve)
    train_info.json                                   settings, data sizes, time, peak GPU memory
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_model, prompt_ids, read_jsonl  # noqa: E402

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def encode(tok, rows: list[dict], max_len: int) -> tuple[list[dict], int]:
    """(examples, how many were cut). input = prompt + answer + end token; labels = -100 on the prompt."""
    out, cut = [], 0
    for r in rows:
        p = prompt_ids(tok, r["website"], r["task"])
        a = tok("\n".join(r["steps"]), add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        ids = (p + a)[:max_len]
        if len(p) >= max_len:
            continue
        cut += len(p) + len(a) > max_len
        out.append({"input_ids": ids, "labels": ([-100] * len(p) + a)[:max_len]})
    return out, cut


def batches(examples, size, pad_id, shuffle, rng):
    order = list(range(len(examples)))
    if shuffle:
        rng.shuffle(order)
    import torch

    for i in range(0, len(order), size):
        part = [examples[j] for j in order[i:i + size]]
        n = max(len(e["input_ids"]) for e in part)
        pad = lambda xs, v: [x + [v] * (n - len(x)) for x in xs]          # noqa: E731  right padding
        ids = torch.tensor(pad([e["input_ids"] for e in part], pad_id))
        yield (ids, torch.tensor(pad([e["labels"] for e in part], -100)),
               torch.tensor(pad([[1] * len(e["input_ids"]) for e in part], 0)))


def mean_loss(model, examples, size, pad_id, device) -> float:
    import torch

    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for ids, labels, mask in batches(examples, size, pad_id, False, None):
            loss = model(input_ids=ids.to(device), attention_mask=mask.to(device), labels=labels.to(device)).loss
            total, n = total + loss.item() * len(ids), n + len(ids)
    model.train()
    return total / max(1, n)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, help="local folder (or hub id) of the base model")
    ap.add_argument("--data", default="data/lora")
    ap.add_argument("--out", default="models/lora/qwen2.5-1.5b-mind2web")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4, help="effective batch = batch x grad-accum")
    ap.add_argument("--max-len", type=int, default=768)
    ap.add_argument("--limit", type=int, help="only the first N training tasks (a quick try)")
    ap.add_argument("--no-4bit", action="store_true", help="full precision (CPU test only)")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args(argv)

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    tok, model = load_model(args.model, four_bit=not args.no_4bit)
    device = next(model.parameters()).device
    if not args.no_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    names = {n.split(".")[-1] for n, _ in model.named_modules()}
    lora = LoraConfig(r=args.r, lora_alpha=args.alpha, lora_dropout=args.dropout, task_type="CAUSAL_LM",
                      target_modules=[t for t in TARGETS if t in names])
    model.config.use_cache = False                     # no generation cache while training (checkpointing)
    model = get_peft_model(model, lora)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"LoRA r={args.r}: {trainable:,} trainable of {total:,} parameters ({100 * trainable / total:.2f} %)")

    train_rows = read_jsonl(os.path.join(args.data, "train.jsonl"))[:args.limit]
    val_rows = read_jsonl(os.path.join(args.data, "val.jsonl"))[:max(20, (args.limit or 10**9) // 5)]
    train, cut = encode(tok, train_rows, args.max_len)
    val, _ = encode(tok, val_rows, args.max_len)
    # whole optimizer steps per pass; the last < grad-accum batches of a pass are not carried over
    steps_per_epoch = max(1, math.ceil(len(train) / args.batch) // args.grad_accum)
    total_steps = max(1, math.ceil(steps_per_epoch * args.epochs))
    warmup = max(1, total_steps // 20)
    print(f"train {len(train)} tasks ({cut} cut at {args.max_len} tokens), val {len(val)}, "
          f"{total_steps} optimizer steps")

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warmup) * max(
        0.0, 0.5 * (1 + math.cos(math.pi * min(1.0, s / total_steps)))))      # warmup, then cosine to 0
    os.makedirs(args.out, exist_ok=True)
    log = open(os.path.join(args.out, "train_log.csv"), "w", newline="", encoding="utf-8")
    w = csv.writer(log)
    w.writerow(["step", "epoch", "train_loss", "val_loss", "lr", "seconds"])
    val_before = mean_loss(model, val, args.batch, tok.pad_token_id, device)
    w.writerow([0, 0, "", round(val_before, 4), 0, 0])
    print(f"val loss before training: {val_before:.4f}")

    model.train()
    t0, step, micro, running = time.time(), 0, 0, []
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    epoch = 0
    while step < total_steps:
        epoch += 1
        for ids, labels, mask in batches(train, args.batch, tok.pad_token_id, True, rng):
            loss = model(input_ids=ids.to(device), attention_mask=mask.to(device), labels=labels.to(device)).loss
            (loss / args.grad_accum).backward()
            running.append(loss.item())
            micro += 1
            if micro % args.grad_accum:
                continue
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 10 == 0 or step == total_steps:
                tl = sum(running) / len(running)
                running = []
                w.writerow([step, round(step / steps_per_epoch, 2), round(tl, 4), "", f"{sched.get_last_lr()[0]:.2e}",
                            round(time.time() - t0)])
                log.flush()
                print(f"step {step}/{total_steps}  loss {tl:.4f}  {time.time() - t0:.0f}s", flush=True)
            if step >= total_steps:
                break
        opt.zero_grad(set_to_none=True)
        micro = 0
        vl = mean_loss(model, val, args.batch, tok.pad_token_id, device)
        w.writerow([step, round(step / steps_per_epoch, 2), "", round(vl, 4), "", round(time.time() - t0)])
        log.flush()
        print(f"epoch {epoch}: val loss {vl:.4f}")
    log.close()

    model.save_pretrained(args.out)
    info = {"base_model": args.model, "settings": {k: v for k, v in vars(args).items() if k not in ("model", "out")},
            "lora_targets": lora.target_modules if isinstance(lora.target_modules, list) else sorted(lora.target_modules),
            "trainable_params": trainable, "total_params": total, "train_tasks": len(train),
            "train_tasks_cut": cut, "val_tasks": len(val), "optimizer_steps": total_steps,
            "val_loss_before": round(val_before, 4), "val_loss_after": round(vl, 4),
            "minutes": round((time.time() - t0) / 60, 1),
            "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    with open(os.path.join(args.out, "train_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=1, default=str)
    print(f"LoRA weights: {args.out}  (val loss {val_before:.4f} -> {vl:.4f}, {info['minutes']} min)")


if __name__ == "__main__":
    main()
