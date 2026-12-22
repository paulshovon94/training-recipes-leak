"""Assemble the Asnani folds and compare E1 / E1 base-free / E2 / E3 on the same 30 folds.

E1   : 78-dim DINOv2 fingerprint, fixed 300-tree RF (recomputed here on the same folds)
E1bf : base-free fingerprint v2 v4 v5 v6 v7 (no base-model queries), same RF and folds
E2   : Asnani FEN+PN, image-averaged softmax per test model (from train_fold outputs)
E3   : Asnani out_512 mean embedding per model + the same fixed RF (fit on the fold's non-test models)

Paired comparison: per-model correctness averaged over repeats, then bootstrap over models (same seed,
hence the same resampled index sets, for every comparison). BH within two pre-defined families,
{E1 vs E2} and {E1 vs E3}. Refuses to score unless every requested fold has DONE.

    python experiments/model_parsing_baseline/evaluate.py --folds all
"""
from __future__ import annotations

import argparse
import json
import os
DATA_ROOT = os.environ.get("HPLEAK_DATA_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data_root")))
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from asnani import model, splits  # noqa: E402
from asnani.splits import ae  # noqa: E402
from experiment import make_rf  # noqa: E402  (code is on sys.path via splits)

HEADS = list(model.HEADS)
BASE_FREE = ["v2", "v4", "v5", "v6", "v7"]
SEED, N_BOOT, N_PERMS = 42, 10000, 1000
DEFAULT_OUT = DATA_ROOT + "/experiments/model_parsing"


def parse_folds(spec: str) -> list[int]:
    if spec == "all":
        return list(range(splits.N_FOLDS))
    if spec == "fallback":
        return list(range(3 * splits.N_SPLITS))            # repeats 1-3 of the identical fold structure
    raise ValueError(f"--folds must be 'all' or 'fallback', got {spec!r}")


def check_done(out_dir: str, folds: list[int]) -> None:
    missing = [f for f in folds if not os.path.isfile(os.path.join(out_dir, f"fold_{f}", "DONE"))]
    if missing:
        raise ValueError(f"folds without DONE: {missing}; refusing to score an incomplete set")


def check_heads(ds) -> None:
    """The label maps must match the PN head sizes E2 was trained with."""
    for h, k in model.HEADS.items():
        if ds.head_info[h]["n_classes"] != k or ds.Y[h].min() < 0 or ds.Y[h].max() >= k:
            raise ValueError(f"{h}: label map has {ds.head_info[h]['n_classes']} classes, PN head expects {k}")


def _canonical_test(ds, f: int) -> set[int]:
    return set(int(m) for m in ds.model_index[splits._folds(ds)[f][1]])


def _rows(ds) -> dict[int, int]:
    return {int(m): r for r, m in enumerate(ds.model_index)}


def _empty(ds) -> dict[str, np.ndarray]:
    return {h: np.full(ds.n, -1, dtype=int) for h in HEADS}


def _check_complete(reps, ds) -> None:
    for i, rep in enumerate(reps):
        for h in HEADS:
            if (rep[h] < 0).any():
                raise ValueError(f"repeat {i}, head {h}: {int((rep[h] < 0).sum())} models without a prediction")


def assemble_e2(out_dir: str, ds, folds: list[int]) -> list[dict[str, np.ndarray]]:
    rows, reps = _rows(ds), [_empty(ds) for _ in range(len(folds) // splits.N_SPLITS)]
    for f in folds:
        p = np.load(os.path.join(out_dir, f"fold_{f}", "pred_proba.npz"))
        if set(int(m) for m in p["test_model_index"]) != _canonical_test(ds, f):
            raise ValueError(f"fold {f}: test models differ from make_folds' canonical test set")
        idx = np.array([rows[int(m)] for m in p["test_model_index"]])
        for h in HEADS:
            reps[f // splits.N_SPLITS][h][idx] = p[h].argmax(1)
    _check_complete(reps, ds)
    return reps


def run_e3(out_dir: str, ds, folds: list[int]) -> list[dict[str, np.ndarray]]:
    rows, reps = _rows(ds), [_empty(ds) for _ in range(len(folds) // splits.N_SPLITS)]
    hc = {h: ds.head_info[h]["n_classes"] for h in HEADS}
    for f in folds:
        e = np.load(os.path.join(out_dir, f"fold_{f}", "emb.npz"))
        if sorted(int(m) for m in e["model_index"]) != sorted(int(m) for m in ds.model_index):
            raise ValueError(f"fold {f}: emb.npz does not cover exactly the {ds.n} models")
        if set(int(m) for m, r in zip(e["model_index"], e["role"]) if r == "test") != _canonical_test(ds, f):
            raise ValueError(f"fold {f}: emb.npz test roles differ from make_folds' canonical test set")
        order = np.array([rows[int(m)] for m in e["model_index"]])
        X = np.zeros((ds.n, 512))
        X[order] = e["emb"]
        role = np.empty(ds.n, dtype=object)
        role[order] = e["role"]
        tr, te = np.where(role != "test")[0], np.where(role == "test")[0]
        Xtr, Xte = ae._scale(X, tr, te)
        pred = ae.Predictions.coerce(make_rf(SEED, hc)(Xtr, {h: ds.Y[h][tr] for h in HEADS}, Xte)).hard
        for h in HEADS:
            reps[f // splits.N_SPLITS][h][te] = pred[h]
    _check_complete(reps, ds)
    return reps


def run_e1(ds, blocks, folds: list[int]) -> list[dict[str, np.ndarray]]:
    sub = ae.select_blocks(ds, blocks) if blocks else ds
    all_folds = splits._folds(ds)
    fp = make_rf(SEED, {h: ds.head_info[h]["n_classes"] for h in HEADS})
    reps = ae.cross_val_oof(fp, sub, [all_folds[f] for f in folds], len(folds) // splits.N_SPLITS, HEADS)
    return [ae.Predictions.coerce(r).hard for r in reps]


def _per_model_correct(reps, ds, head) -> np.ndarray:
    return np.mean([r[head] == ds.Y[head] for r in reps], axis=0)


def paired_compare(rep_a, rep_b, ds, head: str, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    d = _per_model_correct(rep_a, ds, head) - _per_model_correct(rep_b, ds, head)
    rng = np.random.default_rng(seed)
    boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p = min(1.0, 2 * min(np.mean(boots <= 0), np.mean(boots >= 0)))
    return {"gap": float(d.mean()), "ci95": [float(lo), float(hi)], "p": float(p)}


def perm_p_fixed(reps, ds, head: str, n_perms: int = N_PERMS, seed: int = SEED) -> float:
    """Above-chance test against fixed OOF predictions: permute true labels (no refit)."""
    y = ds.Y[head]
    obs = np.mean([np.mean(r[head] == y) for r in reps])
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_perms):
        yp = y[rng.permutation(len(y))]
        ge += np.mean([np.mean(r[head] == yp) for r in reps]) >= obs
    return (ge + 1) / (n_perms + 1)


def family_q(pvals: dict[str, float]) -> dict[str, float]:
    keys = list(pvals)
    return dict(zip(keys, ae.benjamini_hochberg([pvals[k] for k in keys])))


def main(argv=None) -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--folds", default="all", choices=["all", "fallback"])
    a.add_argument("--features-dir", default=DATA_ROOT + "/features/dinov2")
    a.add_argument("--out-dir", default=DEFAULT_OUT)
    args = a.parse_args(argv)
    folds = parse_folds(args.folds)
    fold_root = os.path.join(args.out_dir, "folds")
    check_done(fold_root, folds)
    _, _, ds = splits.load_models(args.features_dir)
    check_heads(ds)
    splits.assert_all_folds_disjoint(ds)
    methods = {"E1": run_e1(ds, None, folds), "E1_base_free": run_e1(ds, BASE_FREE, folds),
               "E2": assemble_e2(fold_root, ds, folds), "E3": run_e3(fold_root, ds, folds)}
    res = {"folds": args.folds, "n_repeats": len(folds) // splits.N_SPLITS, "methods": {}, "compare": {}}
    for name, reps in methods.items():
        sc = ae.score(reps, ds, HEADS)
        res["methods"][name] = {h: {"acc_mean": sc[h]["acc_mean"], "acc_std": sc[h]["acc_std"],
                                    "chance": sc[h]["chance"]} for h in HEADS}
        if name in ("E2", "E3"):
            for h in HEADS:
                res["methods"][name][h]["p_above_chance_fixed_perm"] = perm_p_fixed(reps, ds, h)
    for other in ("E2", "E3"):
        cmp = {h: paired_compare(methods["E1"], methods[other], ds, h) for h in HEADS}
        q = family_q({h: c["p"] for h, c in cmp.items()})
        for h in HEADS:
            cmp[h]["q_bh_family"] = q[h]
        res["compare"][f"E1_minus_{other}"] = cmp
    json.dump(res, open(os.path.join(args.out_dir, "results.json"), "w"), indent=2)
    print("| head | E1 | E1 base-free | E2 FEN+PN | E3 FEN-emb+RF | E1−E2 [CI] q | E1−E3 [CI] q |")
    print("|---|---|---|---|---|---|---|")
    m = res["methods"]
    for h in HEADS:
        c2, c3 = res["compare"]["E1_minus_E2"][h], res["compare"]["E1_minus_E3"][h]
        fmt = lambda c: f"{100*c['gap']:+.1f} [{100*c['ci95'][0]:+.1f},{100*c['ci95'][1]:+.1f}] {c['q_bh_family']:.3f}"
        print(f"| {h} | " + " | ".join(f"{100*m[k][h]['acc_mean']:.1f}" for k in ("E1", "E1_base_free", "E2", "E3"))
              + f" | {fmt(c2)} | {fmt(c3)} |")


if __name__ == "__main__":
    main(sys.argv[1:])
