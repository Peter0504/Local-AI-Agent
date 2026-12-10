"""LoRA experiment (FR-301..303): what the model is asked, how its answer is read, how it is scored.
Shared by prepare / train / eval so the three can never disagree.

Task (text only, from the public Mind2Web dataset, FR-201): a website + a user task -> the steps to do
it, one per line, in Mind2Web's own action form
    [textbox] From -> TYPE: New York
    [button] Search -> CLICK
This is the same skill as the agent's planner (FR-203: break a task into steps) - without a screen.
"""
from __future__ import annotations

import json
import os
import re

# Mind2Web's actions (TYPE / SELECT carry a value). Measured (lora/check_steps.py, all 10,133 steps of
# train + test_task + test_website): CLICK 8240, TYPE 1214, SELECT 457, HOVER 207, ENTER 15. With
# CLICK / TYPE / SELECT only, the 222 HOVER / ENTER steps dropped 186 tasks; with all five: 0 unread.
OPS = ("CLICK", "TYPE", "SELECT", "HOVER", "ENTER")
VALUE_OPS = ("TYPE", "SELECT")
MAX_STEPS = 20                      # longer tasks are dropped (0.x % of Mind2Web; keeps sequences short)

# One fixed, hand-written example (not from the data): the base model gets the format too, so the
# comparison measures what fine-tuning adds, not whether the base model can guess the format.
SYSTEM = """You plan tasks on websites. Given a website and a task, list the steps to do it, one per line:
[element type] element text -> ACTION: value
ACTION is CLICK, TYPE or SELECT (rarely HOVER or ENTER); only TYPE and SELECT have a value. Write only the steps.

Example
Website: example-shop
Task: Search for blue running shoes and open the first result
[textbox] Search -> TYPE: blue running shoes
[button] Search -> CLICK
[link] Blue Running Shoes -> CLICK"""


def messages(website: str, task: str) -> list[dict]:
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Website: {website}\nTask: {task}"}]


def clean_step(s: str) -> str:
    """Mind2Web's action_reprs have runs of spaces ("[svg]   -> CLICK"): one space."""
    return " ".join(str(s).split())


# The arrow that counts is the first one followed by a known action (element text may hold "->").
STEP_RE = re.compile(r"^\[(?P<role>[^\]]*)\]\s*(?P<elem>.*?)\s*->\s*(?P<op>" + "|".join(OPS)
                     + r")\b\s*(?::\s*(?P<value>.*))?$", re.IGNORECASE)


def parse_steps(text: str) -> tuple[list[dict], int]:
    """(steps, lines that are not a step). Bullets / numbering a model adds are tolerated."""
    steps, bad = [], 0
    for line in (text or "").splitlines():
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip()
        if not line:
            continue
        m = STEP_RE.match(line)
        if not m:
            bad += 1
            continue
        steps.append({"role": m["role"].strip().lower(), "elem": m["elem"].strip(), "op": m["op"].upper(),
                      "value": (m["value"] or "").strip()})
    return steps, bad


def _tokens(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+|[一-鿿]", (s or "").lower())


def token_f1(a: str, b: str) -> float:
    ta, tb = _tokens(a), _tokens(b)
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    common = sum(min(ta.count(t), tb.count(t)) for t in set(ta))
    if not common:
        return 0.0
    p, r = common / len(ta), common / len(tb)
    return 2 * p * r / (p + r)


def step_match(p: dict, g: dict) -> bool:
    """Same action, the element named alike (token F1 >= 0.5) and, for TYPE / SELECT, the value too."""
    if p["op"] != g["op"] or token_f1(p["elem"], g["elem"]) < 0.5:
        return False
    return g["op"] not in VALUE_OPS or token_f1(p["value"], g["value"]) >= 0.5


def _lcs(pred: list[dict], gold: list[dict]) -> int:
    """Matched steps IN ORDER (longest common subsequence under step_match)."""
    d = [[0] * (len(gold) + 1) for _ in range(len(pred) + 1)]
    for i, p in enumerate(pred, 1):
        for j, g in enumerate(gold, 1):
            d[i][j] = d[i - 1][j - 1] + 1 if step_match(p, g) else max(d[i - 1][j], d[i][j - 1])
    return d[-1][-1]


def score(pred_text: str, gold_steps: list[str]) -> dict:
    """One answer against the reference steps.
    format_ok    every line is a step and there is at least one
    op_seq       the CLICK/TYPE/SELECT sequence is exactly the reference's
    step_p/r/f1  steps matched in order (step_match) / predicted, / reference
    value_f1     TYPE/SELECT values: best token F1 of a predicted value of the same action
    all_steps    every reference step matched, in order, nothing extra (strict task success)"""
    pred, bad = parse_steps(pred_text)
    gold, _ = parse_steps("\n".join(gold_steps))
    m = _lcs(pred, gold)
    p = m / len(pred) if pred else 0.0
    r = m / len(gold) if gold else 0.0
    vals = [max([token_f1(x["value"], g["value"]) for x in pred if x["op"] == g["op"]] or [0.0])
            for g in gold if g["op"] in VALUE_OPS]
    return {"format_ok": bool(pred) and not bad, "op_seq": [x["op"] for x in pred] == [g["op"] for g in gold],
            "step_p": p, "step_r": r, "step_f1": 2 * p * r / (p + r) if p + r else 0.0,
            "value_f1": sum(vals) / len(vals) if vals else None, "all_steps": m == len(gold) == len(pred),
            "n_pred": len(pred), "n_gold": len(gold)}


def mean_scores(rows: list[dict]) -> dict:
    out = {"n": len(rows)}
    for k in ("format_ok", "op_seq", "step_p", "step_r", "step_f1", "value_f1", "all_steps"):
        xs = [float(r[k]) for r in rows if r.get(k) is not None]
        out[k] = round(sum(xs) / len(xs), 4) if xs else None
    out["steps_error"] = round(sum(abs(r["n_pred"] - r["n_gold"]) for r in rows) / len(rows), 2) if rows else None
    return out


def read_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def write_jsonl(path: str, rows) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def looks_local(model_path: str) -> bool:
    """A folder on disk, not a hub id ("Qwen/Qwen2.5-1.5B-Instruct" = exactly one "/", no "\\").
    Measured: a missing local folder was read as a hub id -> "Repo id must use alphanumeric chars"."""
    p = model_path.replace("\\", "/")
    return "\\" in model_path or p.startswith((".", "/")) or ":" in p or p.count("/") != 1 or p.startswith("models/")


def load_model(model_path: str, four_bit: bool = True):
    """(tokenizer, model). 4-bit NF4 (QLoRA, FR-302) on the GPU; four_bit False = full precision
    (CPU tests). bf16 where the GPU has it (RTX 30xx: yes), else fp16."""
    if looks_local(model_path) and not os.path.isdir(model_path):
        parent = os.path.dirname(os.path.abspath(model_path))
        here = sorted(os.listdir(parent)) if os.path.isdir(parent) else "(does not exist)"
        raise SystemExit(f"model folder not found: {os.path.abspath(model_path)}\n{parent} holds: {here}\n"
                         f"download it first (lora/README.md, step 2)")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    # use_kernels=False: transformers 5.x turns hub kernels on by default and downloads liger-kernels,
    # which imports triton - not on Windows (measured: "No module named 'triton'"). 4.56 default: False.
    if not four_bit:
        return tok, AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.float32, use_kernels=False)
    from transformers import BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise SystemExit("4-bit needs a CUDA GPU and the CUDA build of torch (see lora/README.md); "
                         "torch.cuda.is_available() is False")
    compute = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                           bnb_4bit_compute_dtype=compute)
    return tok, AutoModelForCausalLM.from_pretrained(model_path, quantization_config=q, device_map={"": 0},
                                                     dtype=compute, use_kernels=False)


def prompt_ids(tok, website: str, task: str) -> list[int]:
    ids = tok.apply_chat_template(messages(website, task), add_generation_prompt=True, tokenize=True)
    return list(ids["input_ids"] if isinstance(ids, dict) or hasattr(ids, "keys") else ids)
