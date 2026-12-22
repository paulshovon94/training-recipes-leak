"""Does a rank predictor trained ONLY on SD 1.5 shadows recover rank on SDXL LoRA victims?

Cross-architecture transfer under SDXL's native generation pipeline (architecture, text encoders, and 1024 px
generation change together; images are stored at 512 px like every other bank).

Predictor: the fixed 300-tree RF (experiment.make_rf, seed 42), trained once on the 297 clean SD 1.5 AdamW shadows
(bank0+1+3), standardisation fit on train only. Victims: the 27 bank14 SDXL LoRAs (9 per rank 4/16/64).
  primary   v1-free fingerprint (blocks v2-v7, 70 dims): no base reference enters these features
            (feature_extraction.py computes the base only for v1), checked empirically below on bank8.
  secondary full 78-dim with v1 measured against the SDXL base.
Reported per arm: k/27, 3x3 confusion (rows = truth), Wilson 95% CI, permutation p conditional on 9 per rank
(test labels shuffled against the fixed predictions), and the mean over 5 RF seeds as a stability check.
Reference rows with the SAME v1-free fingerprint and the same statistics:
  SD 2.1 victims  bank8 (138), predictor trained on bank0+1+3 (as in the feature-block transfer analysis)
  SD 1.5 held-out bank3 (135), predictor trained on bank0+1 only (bank3 would otherwise be in training)

    python code/sdxl/eval_sdxl.py --encoder dinov2
"""
from __future__ import annotations

import argparse
import json
import math
import os
DATA_ROOT = os.environ.get("HPLEAK_DATA_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data_root")))
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

L = DATA_ROOT
OUT = f"{L}/experiments/sdxl"
HEAD, SEED, N_FITS, N_PERM = "lora_rank", 42, 5, 10000
BLOCKS = ["v1", "v2", "v3", "v4", "v5", "v6", "v7"]
NO_V1 = [b for b in BLOCKS if b != "v1"]


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def confusion(y: np.ndarray, p: np.ndarray, k: int) -> np.ndarray:
    return np.bincount(y * k + p, minlength=k * k).reshape(k, k)


def perm_p(y: np.ndarray, pred: np.ndarray, n_perm: int = N_PERM, seed: int = SEED) -> float:
    """P(#correct >= observed) when the true labels (fixed class counts) are shuffled against fixed predictions."""
    rng = np.random.default_rng(seed)
    obs = int((y == pred).sum())
    ge = sum(int((rng.permutation(y) == pred).sum()) >= obs for _ in range(n_perm))
    return (1 + ge) / (1 + n_perm)


def summarise(y, pred, k, n_perm=N_PERM, seed=SEED) -> dict:
    hits = int((y == pred).sum())
    lo, hi = wilson(hits, len(y))
    return {"k": hits, "n": int(len(y)), "acc": hits / len(y), "wilson95": [lo, hi],
            "perm_p_conditional": perm_p(y, pred, n_perm, seed), "chance": 1 / k,
            "class_counts": np.bincount(y, minlength=k).tolist(),
            "confusion_rows_true": confusion(y, pred, k).tolist()}


def fit_predict(train, test, seed):
    import attack_eval as ae
    from experiment import make_rf
    a, b = ae._scale(np.vstack([train.X, test.X]), np.arange(train.n), np.arange(train.n, train.n + test.n))
    fp = make_rf(seed, {HEAD: train.head_info[HEAD]["n_classes"]})
    return ae.Predictions.coerce(fp(a, {HEAD: train.Y[HEAD]}, b)).hard[HEAD]


def arm(train, test, blocks) -> dict:
    import attack_eval as ae
    tr, te = ae.select_blocks(train, blocks), ae.select_blocks(test, blocks)
    assert tr.feature_names == te.feature_names
    assert tr.head_info[HEAD]["classes"] == te.head_info[HEAD]["classes"]
    k, y = tr.head_info[HEAD]["n_classes"], te.Y[HEAD]
    res = summarise(y, fit_predict(tr, te, SEED), k)
    accs = [float(np.mean(fit_predict(tr, te, SEED + r) == y)) for r in range(N_FITS)]
    res.update({"n_features": len(tr.feature_names), "acc_seed_mean": float(np.mean(accs)),
                "acc_seed_sd": float(np.std(accs)), "classes": [float(c) for c in tr.head_info[HEAD]["classes"]]})
    return res


def line(name, r):
    lo, hi = r["wilson95"]
    return (f"{name:28s} {r['k']:3d}/{r['n']:<3d} = {100 * r['acc']:5.1f}%  CI [{100 * lo:.1f}, {100 * hi:.1f}]  "
            f"p={r['perm_p_conditional']:.4f}  seeds {100 * r['acc_seed_mean']:.1f}+-{100 * r['acc_seed_sd']:.1f}  "
            f"conf {r['confusion_rows_true']}")


def main() -> None:
    import attack_eval as ae
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="dinov2")
    ap.add_argument("--sdxl-gen", default=None, help="default: <L>/features_sdxl/<enc>/gen")
    a = ap.parse_args()
    enc = a.encoder
    os.makedirs(OUT, exist_ok=True)
    gen = f"{L}/features/{enc}/gen"
    sdxl = a.sdxl_gen or f"{L}/features_sdxl/{enc}/gen"
    full = ae.load_dataset(f"{gen}/dataloader.csv", f"{gen}/label_mappings.json")
    xl = ae.load_dataset(f"{sdxl}/dataloader.csv", f"{sdxl}/label_mappings.json")
    train297 = ae.subset_rows(full, ae.bank_rows(full, ["bank0", "bank1", "bank3"]))
    train01 = ae.subset_rows(full, ae.bank_rows(full, ["bank0", "bank1"]))
    victims = ae.subset_rows(xl, ae.bank_rows(xl, ["bank14"]))
    assert train297.n == 297 and victims.n == 27, (train297.n, victims.n)
    assert victims.feature_names == train297.feature_names
    out = {"encoder": enc, "n_train": train297.n,
           "sdxl": {"v1_free": arm(train297, victims, NO_V1), "full_v1_vs_sdxl_base": arm(train297, victims, BLOCKS)},
           "reference_v1_free": {
               "sd21_bank8": arm(train297, ae.subset_rows(full, ae.bank_rows(full, ["bank8"])), NO_V1),
               "sd15_heldout_bank3": arm(train01, ae.subset_rows(full, ae.bank_rows(full, ["bank3"])), NO_V1)}}

    # v1-free features must not depend on which base the attacker subtracts: same bank8 images, two references
    blind = f"{L}/features_evalblind/{enc}/gen"
    if os.path.isfile(f"{blind}/dataloader.csv"):
        b = ae.load_dataset(f"{blind}/dataloader.csv", f"{blind}/label_mappings.json")
        aw = ae.select_blocks(ae.subset_rows(full, ae.bank_rows(full, ["bank8"])), NO_V1)
        bl = ae.select_blocks(ae.subset_rows(b, ae.bank_rows(b, ["bank8"])), NO_V1)
        order = [int(np.where(bl.model_index == m)[0][0]) for m in aw.model_index]
        out["check_v1free_base_independent"] = {
            "n_models": int(aw.n), "max_abs_diff": float(np.abs(aw.X - bl.X[order]).max())}
        v1a, v1b = (ae.select_blocks(ae.subset_rows(d, ae.bank_rows(d, ["bank8"])), ["v1"]) for d in (full, b))
        out["check_v1free_base_independent"]["v1_max_abs_diff_for_contrast"] = float(np.abs(v1a.X - v1b.X[order]).max())

    for name, r in [("SDXL v1-free (primary)", out["sdxl"]["v1_free"]),
                    ("SDXL full, v1 vs SDXL base", out["sdxl"]["full_v1_vs_sdxl_base"]),
                    ("SD2.1 bank8 v1-free", out["reference_v1_free"]["sd21_bank8"]),
                    ("SD1.5 held-out v1-free", out["reference_v1_free"]["sd15_heldout_bank3"])]:
        print(f"[{enc}] " + line(name, r), flush=True)
    print(f"[{enc}] base-independence check: {out.get('check_v1free_base_independent')}", flush=True)
    json.dump(out, open(f"{OUT}/eval_{enc}.json", "w"), indent=2)


if __name__ == "__main__":
    main()
