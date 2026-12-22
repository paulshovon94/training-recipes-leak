import os
DATA_ROOT = os.environ.get("HPLEAK_DATA_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root")))
"""Per-rank error distribution of the off-grid rank regressor (paper E14).

Reads the per-victim predicted/true log2(rank) already saved in
features/<enc>/results_offgrid.json (bank11: 48 victims at ranks 6/8/12/24/32/48, regressor
trained on the 297 on-grid shadows) and reports, per true rank and overall:
  signed bias, and quantiles of the absolute error |pred - true| in log2 units, plus the
  equivalent multiplicative error 2^|e|. No refit -- these are the paper's predictions.

    python experiments/offgrid_error_quantiles.py
"""
import json

import numpy as np

L = DATA_ROOT + "/features"
ENCODERS = ["dinov2", "clip", "deit"]
QS = (50, 75, 90, 95, 100)


def table(true_log2, pred_log2):
    t, p = np.asarray(true_log2), np.asarray(pred_log2)
    err = p - t
    rows = []
    for r in sorted(set(t.tolist())) + ["all"]:
        m = np.ones_like(t, bool) if r == "all" else t == r
        a = np.abs(err[m])
        rows.append({"rank": "all" if r == "all" else int(round(2 ** r)), "n": int(m.sum()),
                     "bias_log2": float(err[m].mean()), "mae_log2": float(a.mean()),
                     **{f"q{q}": float(np.percentile(a, q)) for q in QS},
                     "within_1_octave": float(np.mean(a <= 1.0))})
    return rows


def main():
    out = {}
    for enc in ENCODERS:
        reg = json.load(open(f"{L}/{enc}/results_offgrid.json"))["bank11"]["regressor"]
        rows = table(reg["true_log2"], reg["predicted_log2"])
        out[enc] = {"spearman": reg["spearman"], "mae_log2": reg["mae_log2"], "rows": rows}
        print(f"\n### {enc}  (Spearman {reg['spearman']:.3f}, MAE {reg['mae_log2']:.3f} log2)")
        print("| true rank | n | bias (log2) | median |e| | 75% | 90% | 95% | max | "
              "90% as x-factor | within 1 octave |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in rows:
            print(f"| {r['rank']} | {r['n']} | {r['bias_log2']:+.2f} | {r['q50']:.2f} | "
                  f"{r['q75']:.2f} | {r['q90']:.2f} | {r['q95']:.2f} | {r['q100']:.2f} | "
                  f"{2 ** r['q90']:.2f}x | {100 * r['within_1_octave']:.0f}% |")
    json.dump(out, open(DATA_ROOT + "/experiments/offgrid_error_quantiles.json", "w"), indent=2)


if __name__ == "__main__":
    main()
