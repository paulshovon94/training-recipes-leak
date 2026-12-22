"""Paired comparison of the fingerprint against each control on the 192 matched models.

Recomputes OOF predictions with the identical deterministic protocol used by matched_norm_rank.evaluate
(fixed 300-tree RF seed 42, make_folds(Y_rank, 3, 10, 42) on the matched subset), checks the four
accuracies reproduce the reported ones, then bootstraps the accuracy GAP:
  * model-level: each model's correctness averaged over the 10 repeats first, then 10,000 resamples of the
    192 models (models are the independent units, never repeated predictions);
  * triplet-level (robustness): resample the 64 matched triplets, since a triplet's models were chosen
    together.
No permutation refits are needed (they were already run).

    python experiments/matched_norm_bootstrap.py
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
from experiment import make_rf  # noqa: E402

OUT = DATA_ROOT + "/experiments/matched_norm"
H, SEED, N_BOOT = "lora_rank", 42, 10000


def oof_correct(ds):
    fp = make_rf(SEED, {H: ds.head_info[H]["n_classes"]})
    folds = ae.make_folds(ds.Y[H], 3, 10, SEED)
    reps = ae.cross_val_oof(fp, ds, folds, 10, [H])
    hard = [ae.Predictions.coerce(r).hard[H] for r in reps]
    return np.mean([h == ds.Y[H] for h in hard], axis=0), float(np.mean([np.mean(h == ds.Y[H]) for h in hard]))


def boot(d, groups, rng):
    """Mean of d; 95% CI and two-sided p from resampling either models (groups=None) or groups."""
    if groups is None:
        bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(N_BOOT)])
    else:
        g = np.unique(groups)
        idx = {k: np.where(groups == k)[0] for k in g}
        bs = np.array([d[np.concatenate([idx[k] for k in rng.choice(g, len(g))])].mean() for _ in range(N_BOOT)])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    p = min(1.0, 2 * min(np.mean(bs <= 0), np.mean(bs >= 0)))
    return {"gap": float(d.mean()), "ci95": [float(lo), float(hi)], "p": max(p, 1 / N_BOOT), "p_floor": 1 / N_BOOT}


def main():
    res = json.load(open(f"{OUT}/results.json"))
    trip = res["triplets"]
    ids = [m for t in trip for m in t]
    group = np.repeat(np.arange(len(trip)), 3)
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
    arms = {"fingerprint": sub,
            "norm_only": dataclasses.replace(sub, X=lognorm, feature_names=["n"]),
            "nuisance_only": dataclasses.replace(sub, X=nuis, feature_names=["a", "l", "s", "b"]),
            "nuisance_plus_norm": dataclasses.replace(sub, X=np.hstack([nuis, lognorm]),
                                                      feature_names=["a", "l", "s", "b", "n"])}
    reported = {"fingerprint": 0.852, "norm_only": 0.444, "nuisance_only": 0.317, "nuisance_plus_norm": 0.529}
    corr, out = {}, {"n_models": len(ids), "n_triplets": len(trip), "arms": {}, "paired": {}}
    for k, d in arms.items():
        corr[k], acc = oof_correct(d)
        out["arms"][k] = {"acc": acc, "reported": reported[k], "reproduced": abs(acc - reported[k]) < 0.0015}
        print(f"[q1p] {k:20s} acc {100*acc:.1f} (reported {100*reported[k]:.1f}) reproduced={out['arms'][k]['reproduced']}")
    for k in ("norm_only", "nuisance_only", "nuisance_plus_norm"):
        d = corr["fingerprint"] - corr[k]
        out["paired"][f"fingerprint_minus_{k}"] = {"model_level": boot(d, None, np.random.default_rng(SEED)),
                                                   "triplet_level": boot(d, group, np.random.default_rng(SEED))}
        m, t = out["paired"][f"fingerprint_minus_{k}"]["model_level"], out["paired"][f"fingerprint_minus_{k}"]["triplet_level"]
        print(f"[q1p] fingerprint − {k:18s} gap {100*m['gap']:+.1f} | model CI [{100*m['ci95'][0]:+.1f},{100*m['ci95'][1]:+.1f}] "
              f"p={m['p']:.4f} | triplet CI [{100*t['ci95'][0]:+.1f},{100*t['ci95'][1]:+.1f}] p={t['p']:.4f}")
    json.dump(out, open(f"{OUT}/paired.json", "w"), indent=2)


if __name__ == "__main__":
    main()
