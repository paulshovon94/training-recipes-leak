"""Is the full fingerprint more robust than colour-only under perturbation?

Feature sets: colour v7 (12) | full (78) | no-v7 (66). Fixed 300-tree RF, 5 seeded fits,
train bank0+bank1 -> test the 135 held-out bank3 victims, 1000-permutation test (existing
transfer protocol). Conditions: clean, and the four strongest perturbations under two regimes:
  non-adaptive -- clean shadows, perturbed victims (paper App. E; E13 dataloaders)
  adaptive     -- perturbed shadows, perturbed victims ( dataloaders)
Paired comparison colour vs full per condition: per-victim correctness rate over the 5 fits,
bootstrap over victims (10,000) -> mean gap, 95% CI, two-sided p. DINOv2 (the perturbed trees
exist for DINOv2 only; v7 is encoder-independent anyway).

    python experiments/colour_vs_full_perturbation.py
"""
import json
import os
DATA_ROOT = os.environ.get("HPLEAK_DATA_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root")))
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
import attack_eval as ae  # noqa: E402
from experiment import make_rf  # noqa: E402

L = DATA_ROOT
OUT = f"{L}/experiments/analysis"
SEED, N_FITS, N_PERMS, N_BOOT = 42, 5, 1000, 10000
SETS = {"colour_v7": ["v7"], "full_78": None, "no_v7": ["v1", "v2", "v3", "v4", "v5", "v6"]}
HEADS = ["lora_rank", "lora_alpha"]
TAGS = ["downscale_0.875", "quantize_6.0", "jpeg_90.0", "gaussian_32.0"]


def conditions():
    yield "clean", "-", f"{L}/features/dinov2"
    for t in TAGS:
        k = t.rsplit("_", 1)[0]
        yield t, "non-adaptive", f"{L}/features_def/dinov2/curve_{k}/dl_{t}"
        yield t, "adaptive", f"{L}/experiments/adaptive_defence/results/dl_{t}"


def run(train, test):
    hc = {h: train.head_info[h]["n_classes"] for h in HEADS}
    fits = [make_rf(SEED + r, hc) for r in range(N_FITS)]
    res, preds = ae.transfer_eval(fits, train, test, HEADS, N_PERMS, SEED, return_predictions=True)
    return res, preds


def per_victim_correct(preds, test, head):
    hard = [ae.Predictions.coerce(p).hard[head] for p in preds]
    return np.mean([h == test.Y[head] for h in hard], axis=0)


def paired(a, b, rng):
    d = a - b
    boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(N_BOOT)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p = min(1.0, 2 * min(np.mean(boots <= 0), np.mean(boots >= 0)))
    return float(d.mean()), [float(lo), float(hi)], float(p)


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(SEED)
    rows = []
    for cond, regime, d in conditions():
        ds = ae.load_dataset(f"{d}/dataloader.csv", f"{d}/label_mappings.json")
        tr_full = ae.subset_rows(ds, ae.bank_rows(ds, ["bank0", "bank1"]))
        te_full = ae.subset_rows(ds, ae.bank_rows(ds, ["bank3"]))
        assert te_full.n == 135 and tr_full.n == 162, (tr_full.n, te_full.n)
        rec = {"condition": cond, "regime": regime, "sets": {}}
        corr = {}
        for name, blocks in SETS.items():
            tr = ae.select_blocks(tr_full, blocks) if blocks else tr_full
            te = ae.select_blocks(te_full, blocks) if blocks else te_full
            res, preds = run(tr, te)
            rec["sets"][name] = {h: {"acc": res[h]["acc_mean"], "sd": res[h]["acc_std"],
                                     "p": res[h]["p_value"]} for h in HEADS}
            corr[name] = {h: per_victim_correct(preds, te, h) for h in HEADS}
        rec["colour_minus_full"] = {h: dict(zip(("gap", "ci95", "p"),
                                                paired(corr["colour_v7"][h], corr["full_78"][h], rng)))
                                    for h in HEADS}
        rows.append(rec)
        s = rec["sets"]
        g = rec["colour_minus_full"]["lora_rank"]
        print(f"[q3r] {cond:16s} {regime:12s} rank: colour {100*s['colour_v7']['lora_rank']['acc']:.1f} | "
              f"full {100*s['full_78']['lora_rank']['acc']:.1f} | no-v7 {100*s['no_v7']['lora_rank']['acc']:.1f} | "
              f"gap {100*g['gap']:+.1f} [{100*g['ci95'][0]:+.1f},{100*g['ci95'][1]:+.1f}] p={g['p']:.3f} || alpha: "
              f"colour {100*s['colour_v7']['lora_alpha']['acc']:.1f} full {100*s['full_78']['lora_alpha']['acc']:.1f} "
              f"no-v7 {100*s['no_v7']['lora_alpha']['acc']:.1f}", flush=True)
    json.dump(rows, open(f"{OUT}/q3_robustness.json", "w"), indent=2)

    # in-distribution context from the existing E4 ablation (CV, all heads): solo v7 vs all
    b = json.load(open(f"{L}/features/dinov2/results_blocks.json"))
    print("\n[E4 CV context] head: all -> solo:v7 -> drop:v7 (fixed RF)")
    cfg = b.get("configs", b)
    for h in ["lora_rank", "lora_alpha", "learning_rate", "fine_tune_steps", "batch_size", "lora_dropout"]:
        def acc(c):
            try:
                return 100 * cfg[c]["cv"]["rf"][h]["acc_mean"]
            except (KeyError, TypeError):
                return float("nan")
        print(f"  {h:16s} {acc('all'):.1f} -> {acc('solo:v7'):.1f} -> {acc('drop:v7'):.1f}")


if __name__ == "__main__":
    main()
