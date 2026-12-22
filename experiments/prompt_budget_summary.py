"""8 prompts vs 96 prompts, fixed RF, pooled CV and held-out transfer.

    python experiments/prompt_budget_summary.py
"""
import json
import os
DATA_ROOT = os.environ.get("HPLEAK_DATA_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root")))

import numpy as np

L = DATA_ROOT
OUT = f"{L}/experiments/prompt_budget"
HEADS = ["lora_rank", "lora_alpha", "learning_rate", "fine_tune_steps", "batch_size", "lora_dropout"]
REPS = range(20)


def load(p):
    return json.load(open(p)) if os.path.isfile(p) else None


def cv(path, head, best=False):
    r = load(path)
    if r is None:
        return None
    cells = {m: v.get(head, {}).get("acc_mean") for m, v in r["cv"].items()}
    cells = {m: a for m, a in cells.items() if a is not None}
    return max(cells.values()) if best else cells.get("rf")


def tr(path, head, key="acc_mean"):
    r = load(path)
    return None if r is None else (r.get("transfer", {}).get("rf", {}).get(head) or {}).get(key)


def ms(xs):
    xs = [x for x in xs if x is not None]
    return (float(np.mean(xs)), float(np.std(xs)), len(xs)) if xs else (None, None, 0)


def main():
    rows = {}
    for h in HEADS:
        q8 = [f"{L}/features/dinov2_q8_r{r}" for r in REPS]
        rows[h] = {
            "cv_best_q8": ms([cv(f"{d}/results.json", h, best=True) for d in q8]),
            "cv_rf_q8": ms([cv(f"{d}/results.json", h) for d in q8]),
            "cv_rf_q96": cv(f"{L}/features/dinov2/results.json", h),
            "tr_rf_q8": ms([tr(f"{OUT}/transfer_q8_r{r}.json", h) for r in REPS]),
            "tr_rf_q8_p_max": max([p for p in (tr(f"{OUT}/transfer_q8_r{r}.json", h, "p_value") for r in REPS)
                                   if p is not None], default=None),
            "tr_rf_q96": tr(f"{OUT}/transfer_q96.json", h),
            "tr_rf_q96_p": tr(f"{OUT}/transfer_q96.json", h, "p_value"),
        }

    pct = lambda x: "n/a" if x is None else f"{100 * x:.1f}"
    msf = lambda t: "n/a" if t[0] is None else f"{100 * t[0]:.1f} ± {100 * t[1]:.1f} (n={t[2]})"
    print("| head | CV best-of-5, Q=8 (paper) | CV fixed RF, Q=8 | CV fixed RF, Q=96 | "
          "transfer fixed RF, Q=8 | max p over reps | transfer fixed RF, Q=96 | p |")
    print("|---|---|---|---|---|---|---|---|")
    for h, r in rows.items():
        print(f"| {h} | {msf(r['cv_best_q8'])} | {msf(r['cv_rf_q8'])} | {pct(r['cv_rf_q96'])} | "
              f"{msf(r['tr_rf_q8'])} | {r['tr_rf_q8_p_max']} | {pct(r['tr_rf_q96'])} | {r['tr_rf_q96_p']} |")
    json.dump(rows, open(f"{OUT}/summary.json", "w"), indent=2)


if __name__ == "__main__":
    main()
