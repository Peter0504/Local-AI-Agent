"""Read eval_lora.py's predictions.jsonl (no GPU, no model): why outputs are too long, and the scores
with a stop rule.

Measured on the first full run (2026-12-10): with the LoRA on, 57 of 389 answers repeat one step 4+
times ("[button] Next month -> CLICK" ...) until max_new_tokens cuts them mid-line. They make the
step-count error and, in batched decoding (a batch runs until its longest answer ends), the time
per task. The stop rule ends an answer at the 4th identical line in a row or after 20 steps (the
data's maximum) and drops an unfinished last line. Decoding is greedy, so stopping early gives a
prefix of the same answer: these numbers equal a stop rule applied while generating.

    python lora/analyze_preds.py models/lora/<name>/eval_<time>/predictions.jsonl
"""
import argparse
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import mean_scores, parse_steps, read_jsonl, score  # noqa: E402

RUN, CAP = 3, 20          # 3 identical lines in a row may stay (real date pickers), the 4th ends it


def lines(text: str) -> list[str]:
    return [x.strip() for x in text.splitlines() if x.strip()]


def looping(text: str) -> bool:
    ls = lines(text)
    return any(ls.count(x) > RUN for x in set(ls))


def unfinished(text: str) -> bool:
    ls = lines(text)
    if not ls:
        return False
    steps, bad = parse_steps(ls[-1])
    return bool(bad) or not steps


def stop_rule(text: str) -> str:
    out = []
    for x in lines(text):
        if len(out) >= RUN and all(o == x for o in out[-RUN:]):
            break
        out.append(x)
        if len(out) >= CAP:
            break
    if len(out) > 1 and unfinished(out[-1]):
        out = out[:-1]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("predictions")
    rows = read_jsonl(ap.parse_args().predictions)
    print("| 集合 | 模型 | 预测步数 | 参考步数 | 循环重复 | 末行不是步骤 | 平均字符 | 步骤 F1 | 加停止规则 | 步数误差 | 加停止规则 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for name in dict.fromkeys(r["set"] for r in rows):
        rs = [r for r in rows if r["set"] == name]
        for side, label in (("before", "微调前"), ("after", "微调后")):
            raw = mean_scores([score(r[side], r["gold"]) for r in rs])
            cut = mean_scores([score(stop_rule(r[side]), r["gold"]) for r in rs])
            n_pred = st.mean(r[side + "_score"]["n_pred"] for r in rs)
            n_gold = st.mean(r[side + "_score"]["n_gold"] for r in rs)
            print(f"| {name} | {label} | {n_pred:.2f} | {n_gold:.2f} | {sum(looping(r[side]) for r in rs)}/{len(rs)} "
                  f"| {sum(unfinished(r[side]) for r in rs)} | {st.mean(len(r[side]) for r in rs):.0f} "
                  f"| {raw['step_f1']:.1%} | {cut['step_f1']:.1%} | {raw['steps_error']} | {cut['steps_error']} |")


if __name__ == "__main__":
    main()
