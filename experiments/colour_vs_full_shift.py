"""Colour-only vs full fingerprint under the paper's distribution shifts.

Same arms and protocol as  section 2 (train bank0+1+3, fixed 300-tree RF, 5 seeded fits,
1000-permutation test on held-out victims): SD 2.1 aware / blind, changed base weights, Naruto
corpus, disjoint corpus. Feature sets: colour v7 (12) vs full (78). Paired comparison per arm:
per-victim correctness averaged over the 5 fits, bootstrap over victims (10,000) -> gap, 95% CI, p.
lora_rank and lora_alpha.

    python experiments/colour_vs_full_shift.py --encoder dinov2
"""
import argparse
import json
import os
DATA_ROOT = os.environ.get("HPLEAK_DATA_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root")))
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "code"))
import attack_eval as ae  # noqa: E402
from experiment import make_rf  # noqa: E402
from shift_feature_blocks import ARMS, TRAIN  # noqa: E402

L = DATA_ROOT
OUT = f"{L}/experiments/analysis"
HEADS = ["lora_rank", "lora_alpha"]
SEED, N_FITS, N_PERMS, N_BOOT = 42, 5, 1000, 10000


def run(tr, te):
    hc = {h: tr.head_info[h]["n_classes"] for h in HEADS}
    res, preds = ae.transfer_eval([make_rf(SEED + r, hc) for r in range(N_FITS)], tr, te, HEADS,
                                  N_PERMS, SEED, return_predictions=True)
    corr = {}
    for h in HEADS:
        m = ae._masked(h, te)
        corr[h] = np.mean([ae.Predictions.coerce(p).hard[h][m] == te.Y[h][m] for p in preds], axis=0)
    return res, corr


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--encoder", default="dinov2")
    enc = a.parse_args().encoder
    rng = np.random.default_rng(SEED)
    out = {}
    for arm, (d, test_bank) in ARMS.items():
        d = f"{L}/{d.format(e=enc)}"
        ds = ae.load_dataset(f"{d}/dataloader.csv", f"{d}/label_mappings.json")
        tr = ae.subset_rows(ds, ae.bank_rows(ds, TRAIN))
        te = ae.subset_rows(ds, ae.bank_rows(ds, [test_bank]))
        r_full, c_full = run(tr, te)
        r_col, c_col = run(ae.select_blocks(tr, ["v7"]), ae.select_blocks(te, ["v7"]))
        out[arm] = {}
        for h in HEADS:
            dlt = c_col[h] - c_full[h]
            boots = np.array([dlt[rng.integers(0, len(dlt), len(dlt))].mean() for _ in range(N_BOOT)])
            lo, hi = np.percentile(boots, [2.5, 97.5])
            p = min(1.0, 2 * min(np.mean(boots <= 0), np.mean(boots >= 0)))
            out[arm][h] = {"full": r_full[h]["acc_mean"], "full_p": r_full[h]["p_value"],
                           "colour": r_col[h]["acc_mean"], "colour_p": r_col[h]["p_value"],
                           "gap_colour_minus_full": float(dlt.mean()), "ci95": [float(lo), float(hi)],
                           "p_paired": float(p), "n_victims": int(len(dlt))}
            o = out[arm][h]
            print(f"[q3s] {enc} {arm:15s} {h:10s} full {100*o['full']:.1f} | colour {100*o['colour']:.1f} "
                  f"(p={o['colour_p']:.3f}) | gap {100*o['gap_colour_minus_full']:+.1f} "
                  f"[{100*lo:+.1f},{100*hi:+.1f}] p={p:.3f} n={o['n_victims']}", flush=True)
    json.dump(out, open(f"{OUT}/q3_shifts_{enc}.json", "w"), indent=2)


if __name__ == "__main__":
    main()
