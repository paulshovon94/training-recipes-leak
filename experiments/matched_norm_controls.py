"""Control -- how much rank information do the nuisance hyperparameters carry in the
norm-matched cohort?

Matching on ||(alpha/r)BA|| made alpha, lr and steps differ across ranks (SMD 0.37-0.64). On the
SAME 192 matched models (triplets saved by matched_norm_rank.py), predict rank from:
  nuisance-only      : log2 alpha, log10 lr, log10 steps, batch size
  nuisance + norm    : the above + log10 ||dW||
with the identical protocol (fixed 300-tree RF, 3x10 model-level CV stratified by rank,
1000-permutation test, Wilson CI) via matched_norm_rank.evaluate. Compare with the fingerprint (85.2%)
and norm-only (44.4%) results already in results.json.

    python experiments/matched_norm_controls.py
"""
import dataclasses
import json
import os
DATA_ROOT = os.environ.get("HPLEAK_DATA_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root")))
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import matched_norm_rank as mnr  # noqa: E402
import attack_eval as ae  # noqa: E402

OUT = DATA_ROOT + "/experiments/matched_norm"


def main():
    res = json.load(open(f"{OUT}/results.json"))
    ids = [m for t in res["triplets"] for m in t]
    assert len(ids) == res["n_models"] == 192
    summ = pd.read_csv(f"{mnr.CODE_DIR}/config_summary.csv").set_index("model_index")
    norms = pd.read_csv(f"{OUT}/effective_update.csv").set_index("model_index")
    ds = ae.load_dataset(DATA_ROOT + "/features/dinov2/dataloader.csv",
                         DATA_ROOT + "/features/dinov2/label_mappings.json")
    pos = {int(m): i for i, m in enumerate(ds.model_index)}
    sub = ae.subset_rows(ds, np.array([pos[m] for m in ids]))
    r = summ.loc[ids]
    nuis = np.column_stack([np.log2(r.lora_alpha), np.log10(r.learning_rate),
                            np.log10(r.fine_tune_steps), r.batch_size.astype(float)])
    lognorm = np.log10(norms.loc[ids, "dw_fro"].to_numpy())[:, None]
    arms = {"nuisance_only": (nuis, ["log2_alpha", "log10_lr", "log10_steps", "batch"]),
            "nuisance_plus_norm": (np.hstack([nuis, lognorm]),
                                   ["log2_alpha", "log10_lr", "log10_steps", "batch", "log10_dW"])}
    out = {"n_models": len(ids), "reference": {"fingerprint_rf": res["fingerprint_rf"]["acc_mean"],
                                               "norm_only_rf": res["norm_only_rf"]["acc_mean"]}}
    for name, (X, fn) in arms.items():
        d = dataclasses.replace(sub, X=X, feature_names=fn)
        e = mnr.evaluate(d, seed=42, n_splits=3, n_repeats=10, n_perms=1000)
        out[name] = {k: e[k] for k in ("acc_mean", "acc_std", "chance", "n", "p_value", "wilson95",
                                       "confusion", "adjacent_acc_mean")}
        print(f"[q1n] {name:20s} acc {100*e['acc_mean']:.1f} ± {100*e['acc_std']:.1f} "
              f"Wilson [{100*e['wilson95'][0]:.1f}, {100*e['wilson95'][1]:.1f}] p={e['p_value']:.4f} "
              f"confusion {e['confusion']}", flush=True)
    json.dump(out, open(f"{OUT}/nuisance_control.json", "w"), indent=2)


if __name__ == "__main__":
    main()
