"""Exact joint training-recipe recovery (paper Table 2, Appendix C.4).

Out-of-fold predictions of the fixed 300-tree random forest (seed 42) on the 297-model bank, 3-fold x 10-repeat
model-level CV stratified by LoRA rank (the protocol of Table 1). A model counts as exactly recovered when all six
hyperparameters (rank, alpha, learning rate, batch size, steps, dropout) are predicted correctly. Reports the mean and
standard deviation over the 10 repeats and the lift over uniform chance (1 / (3^5 * 2) = 0.21%). The per-model OOF
predictions are also written to features/<encoder>/predictions_fixed_rf_oof.csv.

    python experiments/joint_recipe_recovery.py --encoder dinov2
"""
import argparse
import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
DATA_ROOT = os.environ.get("HPLEAK_DATA_ROOT", os.path.abspath(os.path.join(HERE, "..", "data_root")))
import attack_eval as ae  # noqa: E402
from experiment import make_rf  # noqa: E402

HEADS = ["lora_rank", "lora_alpha", "learning_rate", "batch_size", "fine_tune_steps", "lora_dropout"]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--encoder", default="dinov2")
    a.add_argument("--features-root", default=os.path.join(DATA_ROOT, "features"))
    args = a.parse_args()
    d = os.path.join(args.features_root, args.encoder)
    mappings = os.path.join(d, "label_mappings.json")
    ds = ae.load_dataset(os.path.join(d, "dataloader.csv"), mappings)
    heads = [h for h in HEADS if h in ds.eval_heads()]
    fp = make_rf(42, {h: ds.head_info[h]["n_classes"] for h in heads})
    reps = ae.cross_val_oof(fp, ds, ae.make_folds(ds.Y["lora_rank"], 3, 10, 42), 10, heads, with_proba=True)
    out_csv = os.path.join(d, "predictions_fixed_rf_oof.csv")
    ae.write_predictions_csv(out_csv, ds, json.load(open(mappings))["heads"], reps, heads)

    p = pd.read_csv(out_csv)
    p["ok"] = p.y_true_idx == p.y_pred_idx
    wide = p.pivot_table(index=["repeat", "model_index"], columns="head", values="ok", aggfunc="first")
    per_rep = wide.all(axis=1).groupby(level=0).mean() * 100
    chance = 100.0
    for h in heads:
        chance /= ds.head_info[h]["n_classes"]
    res = {"encoder": args.encoder, "n_models": int(ds.n), "heads": heads,
           "exact_mean": round(float(per_rep.mean()), 2), "exact_sd": round(float(per_rep.std(ddof=0)), 2),
           "chance": round(chance, 3), "lift": round(float(per_rep.mean()) / chance, 1)}
    json.dump(res, open(os.path.join(d, "results_joint.json"), "w"), indent=1)
    print(f"{args.encoder}: exact recipe {res['exact_mean']:.2f} +- {res['exact_sd']:.2f} % "
          f"(chance {res['chance']:.2f} %, {res['lift']:.0f}x)")


if __name__ == "__main__":
    main()
