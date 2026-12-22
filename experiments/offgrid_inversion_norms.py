"""Why does P(rank=64) dip at true rank 32 (off-grid ladder, bank11)?

Hypothesis from at a fixed recipe, larger effective update ||(alpha/r)BA|| reads as a
LOWER rank. If bank11's rank-32 victims happen to have larger updates (or different alpha / lr /
steps) than its rank-24 victims, the dip is a property of which recipes were drawn, not of rank.

For the 48 bank11 victims: compute ||dW|| (matched_norm_rank.compute_norms), join recipe labels and
the E14 regressor's per-victim prediction (results_offgrid.json, bank11 rows in dataloader order).
Report per true rank: median log10||dW||, recipe composition, mean prediction error; and the
partial correlation of prediction error with log||dW|| within rank.

    python experiments/offgrid_inversion_norms.py
"""
import json
import os
DATA_ROOT = os.environ.get("HPLEAK_DATA_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root")))
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import matched_norm_rank as mnr  # noqa: E402

L = DATA_ROOT
OUT = f"{L}/experiments/analysis"


def main():
    summ = pd.read_csv(mnr.CODE_DIR + "/config_summary.csv")
    b11 = summ[summ.bank == "bank11"].copy()
    assert len(b11) == 48, len(b11)
    norms = mnr.compute_norms(b11, DATA_ROOT + "/shadows")
    df = b11.merge(norms, on="model_index")
    df["log_dw"] = np.log10(df.dw_fro)

    og = pd.read_csv(f"{L}/features/dinov2/offgrid/dataloader.csv")
    order = og[og.bank == "bank11"].model_index.to_numpy()
    out = {}
    for enc in ("dinov2", "clip", "deit"):
        reg = json.load(open(f"{L}/features/{enc}/results_offgrid.json"))["bank11"]["regressor"]
        assert len(reg["predicted_log2"]) == len(order)
        pred = pd.Series(reg["predicted_log2"], index=order)
        df[f"err_{enc}"] = df.model_index.map(pred) - np.log2(df.lora_rank)
    # sanity: the regressor's true values agree with the joined ranks
    tl = pd.Series(reg["true_log2"], index=order)
    assert np.allclose(df.model_index.map(tl), np.log2(df.lora_rank))

    rows = []
    for r, g in df.groupby("lora_rank"):
        rows.append({"rank": int(r), "n": len(g),
                     "median_log10_dW": round(float(g.log_dw.median()), 3),
                     "mean_alpha": round(float(g.lora_alpha.mean()), 1),
                     "alpha_counts": g.lora_alpha.value_counts().sort_index().to_dict(),
                     "steps_counts": g.fine_tune_steps.value_counts().sort_index().to_dict(),
                     "lr_counts": g.learning_rate.value_counts().sort_index().to_dict(),
                     **{f"bias_{e}": round(float(g[f'err_{e}'].mean()), 2) for e in ("dinov2", "clip", "deit")}})
    tab = pd.DataFrame(rows)
    print(tab.to_string(index=False))

    # within-rank (partial) association of prediction error with update magnitude
    df["log_dw_c"] = df.log_dw - df.groupby("lora_rank").log_dw.transform("mean")
    for e in ("dinov2", "clip", "deit"):
        ec = df[f"err_{e}"] - df.groupby("lora_rank")[f"err_{e}"].transform("mean")
        rho = float(np.corrcoef(df.log_dw_c, ec)[0, 1])
        slope = float(np.polyfit(df.log_dw_c, ec, 1)[0])
        out[e] = {"within_rank_corr_err_vs_logdW": rho, "slope_log2_per_decade": slope}
        print(f"[{e}] within-rank corr(prediction error, log||dW||) = {rho:+.2f}; slope {slope:+.2f} log2 per decade")
    df.to_csv(f"{OUT}/q1_bank11_norms.csv", index=False)
    json.dump({"per_rank": rows, "within_rank": out}, open(f"{OUT}/q1_rank32.json", "w"), indent=2, default=str)


if __name__ == "__main__":
    main()
