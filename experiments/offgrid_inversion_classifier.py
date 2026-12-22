"""Does LoRA alpha explain the dip in the CLASSIFIER's P(rank=64) (Fig. 2)?

The earlier analysis used the off-grid log2-rank regressor. Fig. 2 plots the rank classifier's
probabilities. This rebuilds exactly that classifier (E14: fixed 300-tree RF, seed 42, the first
seeded fit, trained on the 297 on-grid shadows, scored via ae.transfer_eval) for the 48 bank11
victims, verifies the per-rank mean probabilities reproduce results_offgrid.json, then tests
within-rank association of P(64) with log2(alpha) [and lr, steps, log||dW||] using
  * a rank-fixed-effects OLS slope (P64 ~ rank dummies + x), and
  * a permutation test shuffling x WITHIN each rank group (10,000), which respects the centering.
Also re-tests the regressor-error association the same way. Post-hoc diagnostic on 48 victims.

    python experiments/offgrid_inversion_classifier.py
"""
import json
import os
DATA_ROOT = os.environ.get("HPLEAK_DATA_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root")))
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SD = os.path.join(HERE, "..", "code")
sys.path.insert(0, SD)
import attack_eval as ae  # noqa: E402
from experiment import make_rf  # noqa: E402

L = DATA_ROOT
OUT = f"{L}/experiments/analysis"
H, SEED, N_PERM = "lora_rank", 42, 10000


def fe_slope(y, x, g):
    """OLS slope of y on x with group fixed effects (= slope after within-group centering)."""
    yc = y - pd.Series(y).groupby(g).transform("mean").to_numpy()
    xc = x - pd.Series(x).groupby(g).transform("mean").to_numpy()
    return float((xc @ yc) / (xc @ xc)), float(np.corrcoef(xc, yc)[0, 1])


def within_perm_p(y, x, g, rng):
    obs = abs(fe_slope(y, x, g)[0])
    idx_by_g = [np.where(g == k)[0] for k in np.unique(g)]
    ge = 0
    for _ in range(N_PERM):
        xp = x.copy()
        for ix in idx_by_g:
            xp[ix] = x[rng.permutation(ix)]
        ge += abs(fe_slope(y, xp, g)[0]) >= obs
    return (ge + 1) / (N_PERM + 1)


def main():
    norms = pd.read_csv(f"{OUT}/q1_bank11_norms.csv").set_index("model_index")
    out = {}
    for enc in ("dinov2", "clip", "deit"):
        d = f"{L}/features/{enc}"
        maps = f"{d}/label_mappings.json"
        train = ae.load_dataset(f"{d}/dataloader.csv", maps)
        og = ae.load_dataset(f"{d}/offgrid/dataloader.csv", maps)
        test = ae.subset_rows(og, np.where(og.bank.astype(str) == "bank11")[0])
        classes = [float(c) for c in train.head_info[H]["classes"]]
        fp = make_rf(SEED, {H: len(classes)})
        _, preds = ae.transfer_eval([fp], train, test, [H], 0, SEED, return_predictions=True)
        proba = ae.Predictions.coerce(preds[0]).proba[H]
        df = norms.loc[test.model_index].copy()
        df["P4"], df["P16"], df["P64"] = proba[:, classes.index(4.0)], proba[:, classes.index(16.0)], proba[:, classes.index(64.0)]
        df["exp_log2"] = proba @ np.log2(classes)
        df["cls_err"] = df.exp_log2 - np.log2(df.lora_rank)

        # 1. reproduction check against the stored Fig. 2 values
        stored = json.load(open(f"{d}/results_offgrid.json"))["bank11"]["interpolation"]["by_value"]
        repro = df.groupby("lora_rank").P64.mean()
        st = {float(k): v for k, v in (stored.items() if isinstance(stored, dict) else
                                      ((x["value"], x) for x in stored))}
        diffs = []
        for r, m in repro.items():
            s = st.get(float(r))
            sv = s.get("mean_proba", s.get("proba"))[classes.index(64.0)] if isinstance(s, dict) else None
            if sv is not None:
                diffs.append(abs(sv - m))
        print(f"[q1c] {enc}: P64 by rank {repro.round(3).to_dict()} | max |diff| vs stored = "
              f"{max(diffs) if diffs else 'n/a'}", flush=True)

        g = df.lora_rank.to_numpy()
        rng = np.random.default_rng(SEED)
        rec = {"p64_by_rank": repro.round(4).to_dict(), "repro_max_abs_diff": max(diffs) if diffs else None,
               "p64_by_rank_alpha": df.groupby(["lora_rank", "lora_alpha"]).P64.agg(["mean", "count"]).round(3)
                                    .reset_index().to_dict("records"),
               "assoc": {}}
        xs = {"log2_alpha": np.log2(df.lora_alpha.to_numpy()), "log10_lr": np.log10(df.learning_rate.to_numpy()),
              "log10_steps": np.log10(df.fine_tune_steps.to_numpy()), "log10_dW": df.log_dw.to_numpy()}
        for yname in ("P64", "cls_err", f"err_{enc}"):
            y = df[yname].to_numpy()
            rec["assoc"][yname] = {}
            for xname, x in xs.items():
                b, r = fe_slope(y, x, g)
                p = within_perm_p(y, x, g, rng)
                rec["assoc"][yname][xname] = {"slope": round(b, 3), "r_within": round(r, 2), "p_within_perm": round(p, 4)}
            a = rec["assoc"][yname]
            print(f"[q1c] {enc} {yname:12s} " + " | ".join(
                f"{k}: r={v['r_within']:+.2f} p={v['p_within_perm']:.4f}" for k, v in a.items()), flush=True)
        # alpha-adjusted P64 by rank
        b = rec["assoc"]["P64"]["log2_alpha"]["slope"]
        la = xs["log2_alpha"]
        df["P64_adj"] = df.P64 - b * (la - la.mean())
        rec["p64_alpha_adjusted_by_rank"] = df.groupby("lora_rank").P64_adj.mean().round(3).to_dict()
        print(f"[q1c] {enc} P64 raw {rec['p64_by_rank']} -> alpha-adjusted {rec['p64_alpha_adjusted_by_rank']}", flush=True)
        for r in (24, 32):
            sub = df[df.lora_rank == r].groupby("lora_alpha").P64.agg(["mean", "count"]).round(3)
            print(f"[q1c] {enc} rank {r}: P64 by alpha {sub.to_dict('index')}", flush=True)
        out[enc] = rec
    json.dump(out, open(f"{OUT}/q1_classifier.json", "w"), indent=2, default=str)


if __name__ == "__main__":
    main()
