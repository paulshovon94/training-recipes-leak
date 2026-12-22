"""Does the attack recover LoRA rank on SDXL when the shadows are SDXL too (architecture-matched)?

Same 27 bank14 SDXL LoRAs (rank 4/16/64 x lr x steps, one model per cell), same fingerprints, NO new training.
Model-level evaluation only; a model's 768 images never straddle train and test.

  primary    full 78-dim fingerprint (v1 vs the SDXL base, as in the main paper), DINOv2;
             fixed 300-tree RF, stratified 3-fold x 10-repeat model-level CV (18 train / 9 test per fold),
             standardisation fit inside each training fold, permutation p (paper protocol, 1000 perms).
  secondary  CLIP, DeiT (identical folds: same model order + same seed);
             v1-free fingerprint (to compare with the SD 1.5 -> SDXL transfer arm);
             leave-one-recipe-out: 9 folds, each tests all 3 ranks of ONE (lr, steps) recipe that is absent
             from training (24 train / 3 test), so the predictor cannot rely on having seen the test recipe.
             Permutation p re-runs the whole CV on rank labels shuffled across models (1000 perms).

    python code/sdxl/within_sdxl_cv.py --encoder dinov2
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
DATA_ROOT = os.environ.get("HPLEAK_DATA_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data_root")))
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
from eval_sdxl import BLOCKS, HEAD, NO_V1, confusion, wilson  # noqa: E402

L = DATA_ROOT
OUT = f"{L}/experiments/sdxl"
SEED, N_SPLITS, N_REPEATS, N_PERMS = 42, 3, 10, 1000


def recipe_folds(lr: np.ndarray, steps: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    key = lr.astype(int) * 1000 + steps.astype(int)
    out = []
    for k in sorted(set(key.tolist())):
        te = np.where(key == k)[0]
        out.append((np.where(key != k)[0], te))
    return out


def _cv_acc(ae, fp, ds, folds, y):
    pred = ae.cross_val_oof(fp, ae_replace_y(ds, y), folds, 1, [HEAD])[0][HEAD]
    return pred, float(np.mean(pred == y))


def ae_replace_y(ds, y):
    import dataclasses
    return dataclasses.replace(ds, Y={**ds.Y, HEAD: y})


def run_arm(ae, make_rf, ds, blocks):
    d = ae.select_blocks(ds, blocks)
    k = d.head_info[HEAD]["n_classes"]
    y = d.Y[HEAD]
    fp = make_rf(SEED, {HEAD: k})
    # stratified 3x10 model-level CV
    folds = ae.make_folds(y, N_SPLITS, N_REPEATS, SEED)
    reps = ae.cross_val_oof(fp, d, folds, N_REPEATS, [HEAD])
    sc = ae.score(reps, d, [HEAD])[HEAD]
    per_rep = [float(np.mean(r[HEAD] == y)) for r in reps]
    conf = sum(confusion(y, r[HEAD], k) for r in reps)
    mean_k = float(np.mean(per_rep)) * len(y)
    lo, hi = wilson(int(round(mean_k)), len(y))
    p = ae.permutation_pvalue(fp, d, HEAD, N_SPLITS, N_PERMS, SEED, [HEAD])[HEAD]["p_value"]
    cv = {"acc_mean": float(np.mean(per_rep)), "acc_sd_over_repeats": float(np.std(per_rep)),
          "mean_k_of_27": mean_k, "repeat_acc_min": min(per_rep), "repeat_acc_max": max(per_rep),
          "wilson95_on_mean_k": [lo, hi], "p_value": p, "adjacent_acc": sc.get("adjacent_acc"),
          "confusion_rows_true_summed_10_repeats": conf.tolist(), "n_features": len(d.feature_names),
          "fold_hash": hashlib.sha256(np.concatenate([te for _, te in folds]).tobytes()).hexdigest()[:12]}
    # leave-one-recipe-out
    rf = recipe_folds(d.Y["learning_rate"], d.Y["fine_tune_steps"])
    pred, acc = _cv_acc(ae, fp, d, rf, y)
    rng = np.random.default_rng(SEED)
    ge = sum(_cv_acc(ae, fp, d, rf, rng.permutation(y))[1] >= acc for _ in range(N_PERMS))
    lo, hi = wilson(int((pred == y).sum()), len(y))
    loro = {"k": int((pred == y).sum()), "n": len(y), "acc": acc, "wilson95": [lo, hi],
            "p_value": (1 + ge) / (1 + N_PERMS), "n_folds": len(rf),
            "confusion_rows_true": confusion(y, pred, k).tolist()}
    return {"cv_3x10": cv, "leave_one_recipe_out": loro}


def main() -> None:
    import attack_eval as ae
    from experiment import make_rf
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="dinov2")
    ap.add_argument("--n-perms", type=int, default=N_PERMS, help="lower only for a smoke run")
    a = ap.parse_args()
    globals()["N_PERMS"] = a.n_perms   # read by run_arm
    os.makedirs(OUT, exist_ok=True)
    g = f"{L}/features_sdxl/{a.encoder}/gen"
    ds = ae.load_dataset(f"{g}/dataloader.csv", f"{g}/label_mappings.json")
    rows = ae.bank_rows(ds, ["bank14"])
    rows = rows[np.argsort(ds.model_index[rows])]          # fixed model order -> identical folds across encoders
    ds = ae.subset_rows(ds, rows)
    assert ds.n == 27 and np.bincount(ds.Y[HEAD]).tolist() == [9, 9, 9], (ds.n, np.bincount(ds.Y[HEAD]))
    out = {"encoder": a.encoder, "n_models": ds.n, "model_index": ds.model_index.tolist(),
           "full_78": run_arm(ae, make_rf, ds, BLOCKS), "v1_free": run_arm(ae, make_rf, ds, NO_V1)}
    for arm in ("full_78", "v1_free"):
        c, r = out[arm]["cv_3x10"], out[arm]["leave_one_recipe_out"]
        print(f"[{a.encoder}] {arm:8s} CV3x10 {100 * c['acc_mean']:.1f}+-{100 * c['acc_sd_over_repeats']:.1f} "
              f"(mean k {c['mean_k_of_27']:.1f}/27, CI [{100 * c['wilson95_on_mean_k'][0]:.1f}, "
              f"{100 * c['wilson95_on_mean_k'][1]:.1f}], p={c['p_value']:.4f}, folds {c['fold_hash']}) "
              f"conf {c['confusion_rows_true_summed_10_repeats']} | LORO {r['k']}/27 = {100 * r['acc']:.1f} "
              f"p={r['p_value']:.4f} conf {r['confusion_rows_true']}", flush=True)
    out["n_perms"] = a.n_perms
    tag = "" if a.n_perms >= 1000 else f"_smoke{a.n_perms}"
    json.dump(out, open(f"{OUT}/within_{a.encoder}{tag}.json", "w"), indent=2)


if __name__ == "__main__":
    main()
