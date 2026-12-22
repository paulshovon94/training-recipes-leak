"""Fingerprint-block tests: fixed RF, the paper's 3x10 model-level CV on the clean 297-model bank.

Encoder-specific dimensions: the three encoders share 40 of 78 dims (v4 texture + v7 colour are raw-pixel stats, v5 is
    CLIP alignment). Re-run with ONLY the encoder-specific blocks (v1 v2 v3 v6 = 38 dims) on
    each encoder, all heads, 200-permutation test (E4's setting).
Colour only: colour-only (v7, 12 dims) vs the full 78 dims on DINOv2 lora_rank. Same folds for both, so
    each model gets a correctness rate under each feature set; a paired bootstrap over models
    gives a 95% CI and p for the accuracy gap.

    python experiments/fingerprint_block_tests.py --part encoder_specific --encoder dinov2
    python experiments/fingerprint_block_tests.py --part colour
"""
import argparse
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
SEED, SPLITS, REPEATS = 42, 3, 10
ENC_SPECIFIC = ["v1", "v2", "v3", "v6"]


def load(enc):
    d = f"{L}/features/{enc}"
    return ae.load_dataset(f"{d}/dataloader.csv", f"{d}/label_mappings.json")


def cv(ds, heads):
    fp = make_rf(SEED, {h: ds.head_info[h]["n_classes"] for h in heads})
    folds = ae.make_folds(ds.Y["lora_rank"], SPLITS, REPEATS, SEED)
    reps = ae.cross_val_oof(fp, ds, folds, REPEATS, heads)
    return fp, reps


def encoder_specific(enc, n_perms):
    ds = load(enc)
    heads = ds.eval_heads()
    out = {}
    for name, blocks in (("all_78", None), ("encoder_specific_38", ENC_SPECIFIC)):
        sub = ae.select_blocks(ds, blocks) if blocks else ds
        fp, reps = cv(sub, heads)
        sc = ae.score(reps, sub, heads)
        perm = ae.permutation_pvalue(fp, sub, "lora_rank", SPLITS, n_perms, SEED, heads)
        out[name] = {"n_features": int(sub.X.shape[1]),
                     **{h: {"acc_mean": sc[h]["acc_mean"], "acc_std": sc[h]["acc_std"],
                            "chance": sc[h]["chance"], "p_value": perm[h]["p_value"]}
                        for h in heads}}
        print(f"[encoder-specific] {enc} {name} ({sub.X.shape[1]} dims): " + ", ".join(
            f"{h} {100 * sc[h]['acc_mean']:.1f} (p={perm[h]['p_value']:.3f})" for h in heads), flush=True)
    json.dump(out, open(f"{OUT}/w4_{enc}.json", "w"), indent=2)


def colour_vs_full(n_boot, h="lora_rank"):
    ds = load("dinov2")
    m = ae._masked(h, ds)
    correct = {}
    for name, blocks in (("all_78", None), ("colour_v7", ["v7"])):
        sub = ae.select_blocks(ds, blocks) if blocks else ds
        _, reps = cv(sub, [h])
        hard = [ae.Predictions.coerce(r).hard[h] for r in reps]
        correct[name] = np.mean([(p == sub.Y[h]) for p in hard], axis=0)[m]   # per-model rate
    diff = correct["colour_v7"] - correct["all_78"]
    rng = np.random.default_rng(SEED)
    n = len(diff)
    boots = np.array([diff[rng.integers(0, n, n)].mean() for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p = 2 * min(np.mean(boots <= 0), np.mean(boots >= 0))
    disagree = int(np.sum(np.abs(diff) > 0))
    res = {"acc_all_78": float(correct["all_78"].mean()), "acc_colour_v7": float(correct["colour_v7"].mean()),
           "gap_colour_minus_all": float(diff.mean()), "ci95": [float(lo), float(hi)],
           "bootstrap_p_two_sided": float(min(p, 1.0)), "n_models": int(n),
           "models_where_they_differ": disagree}
    print("[colour-vs-full]", json.dumps(res), flush=True)
    res["head"] = h
    suffix = "" if h == "lora_rank" else f"_{h}"
    json.dump(res, open(f"{OUT}/q3_colour_vs_all{suffix}.json", "w"), indent=2)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--part", choices=["encoder_specific", "colour"], required=True)
    a.add_argument("--encoder", default="dinov2")
    a.add_argument("--permutations", type=int, default=200)
    a.add_argument("--bootstrap", type=int, default=10000)
    a.add_argument("--head", default="lora_rank")
    args = a.parse_args()
    os.makedirs(OUT, exist_ok=True)
    encoder_specific(args.encoder, args.permutations) if args.part == "encoder_specific" else colour_vs_full(args.bootstrap, args.head)


if __name__ == "__main__":
    main()
