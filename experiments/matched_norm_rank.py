"""Is LoRA rank still recovered when adapters have matched effective update norm?

The paper's drift control conditioned on ||B||, which is not invariant to B -> cB, A -> A/c.
The deployed update is dW = (alpha/r) * B @ A, and that IS invariant. This script:

  1. computes ||dW|| = sqrt(sum_l ||(alpha/r) B_l A_l||_F^2) for the 297 clean LoRA adapters
     (AdamW rows of bank0/1/3), via the r x r identity ||BA||_F^2 = tr((B^T B)(A A^T));
  2. reports log10 ||dW|| by rank and the common-support range;
  3. greedily matches rank-4/16/64 triplets whose norms lie within a fixed caliper (0.15 in
     log10, E6's value, set in advance), preferring triplets that share alpha / lr / steps;
  4. evaluates rank recovery on the matched models only, with the paper's protocol: DINOv2
     78-dim fingerprint, fixed 300-tree RF, 3x10 model-level CV stratified by rank,
     1000-permutation test -- and the same pipeline with log10 ||dW|| as the only feature.

Usage (the cluster, `single` partition -- see submit_q1.sbatch):
    python experiments/matched_norm_rank.py
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
DATA_ROOT = os.environ.get("HPLEAK_DATA_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root")))
import sys
from itertools import combinations

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
CODE_DIR = os.path.join(REPO, "code")
sys.path.insert(0, CODE_DIR)

from adapter_stats import ADAPTER_NAME, STATS_NAME, classify_key  # noqa: E402

RANKS = (4, 16, 64)
NUISANCE = ("lora_alpha", "learning_rate", "fine_tune_steps")
CLEAN_BANKS = ("bank0", "bank1", "bank3")
CALIPER = 0.15            # log10 units; E6's caliper, fixed before any result is seen
HEAD = "lora_rank"

FACTOR_TOKENS = {"A": ("lora_A", "lora_down"), "B": ("lora_B", "lora_up")}


# --------------------------------------------------------------------------- #
# 1. Effective update norm                                                     #
# --------------------------------------------------------------------------- #

def layer_pairs(state_dict) -> dict[str, dict[str, "torch.Tensor"]]:
    """module key (factor token masked out) -> {'A': tensor, 'B': tensor}."""
    pairs: dict[str, dict] = {}
    for key, tensor in state_dict.items():
        which = classify_key(key)
        if which is None:
            continue
        tok = next(t for t in FACTOR_TOKENS[which] if t in key)
        module = key.replace(tok, "<lora>")
        slot = pairs.setdefault(module, {})
        if which in slot:
            raise ValueError(f"duplicate {which} factor for {module}")
        slot[which] = tensor
    for module, slot in pairs.items():
        if set(slot) != {"A", "B"}:
            raise ValueError(f"missing A/B partner for {module} (have {sorted(slot)})")
    if not pairs:
        raise ValueError("no LoRA factors found in state dict")
    return pairs


def effective_update_norm(state_dict, alpha: float, rank: int) -> dict:
    """Global ||(alpha/r) B A||_F over all LoRA layers, plus ||A||, ||B|| for cross-checks."""
    s = alpha / rank
    dw_sq = a_sq = b_sq = 0.0
    pairs = layer_pairs(state_dict)
    for module, f in pairs.items():
        A, B = f["A"].double(), f["B"].double()
        if A.dim() != 2 or B.dim() != 2:
            raise ValueError(f"{module}: expected 2-D linear LoRA factors")
        if A.shape[0] != rank or B.shape[1] != rank:
            raise ValueError(f"{module}: factor rank {A.shape[0]}/{B.shape[1]} != config rank {rank}")
        # ||BA||_F^2 = tr((B^T B)(A A^T)); both r x r and symmetric, so trace = elementwise sum
        dw_sq += s * s * max(float(((B.T @ B) * (A @ A.T)).sum()), 0.0)
        a_sq += float((A ** 2).sum())
        b_sq += float((B ** 2).sum())
    return {"dw_fro": math.sqrt(dw_sq), "a_norm": math.sqrt(a_sq),
            "b_norm": math.sqrt(b_sq), "n_layers": len(pairs)}


def compute_norms(summary: pd.DataFrame, shadows_root: str) -> pd.DataFrame:
    from safetensors.torch import load_file           # lazy: tests need no safetensors

    rows = []
    for r in summary.itertuples(index=False):
        d = os.path.join(shadows_root, r.bank, r.run_name)
        out = effective_update_norm(load_file(os.path.join(d, ADAPTER_NAME)),
                                    alpha=float(r.lora_alpha), rank=int(r.lora_rank))
        cached = os.path.join(d, STATS_NAME)
        out["b_norm_cached"] = (json.load(open(cached)).get("b_norm")
                                if os.path.isfile(cached) else float("nan"))
        rows.append({"model_index": r.model_index, **out})
        print(f"[norm] {r.model_index:4d} r={r.lora_rank:<2} a={r.lora_alpha:<2} "
              f"||dW||={out['dw_fro']:.4f} ||B||={out['b_norm']:.4f}", flush=True)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 3. Triplet matching                                                          #
# --------------------------------------------------------------------------- #

def _shared(a, b) -> int:
    return sum(a[k] == b[k] for k in NUISANCE)


def match_triplets(df: pd.DataFrame, caliper: float = CALIPER, anchor_rank: int = 16
                   ) -> list[tuple[int, int, int]]:
    """Greedy (rank4, rank16, rank64) triplets, all pairwise |d log10||dW||| <= caliper,
    without replacement. Anchors with the fewest feasible partners go first; among feasible
    partners prefer more shared (alpha, lr, steps), then the tightest norm spread."""
    recs = {int(r["model_index"]): r for r in df.to_dict("records")}
    by_rank = {k: [i for i, r in recs.items() if r["lora_rank"] == k] for k in RANKS}
    others = [k for k in RANKS if k != anchor_rank]
    close = lambda i, j: abs(recs[i]["log_dw"] - recs[j]["log_dw"]) <= caliper + 1e-12

    def feasible(a, used):
        c0 = [i for i in by_rank[others[0]] if i not in used and close(a, i)]
        c1 = [j for j in by_rank[others[1]] if j not in used and close(a, j)]
        return [(i, j) for i in c0 for j in c1 if close(i, j)]

    anchors = sorted(by_rank[anchor_rank], key=lambda a: (len(feasible(a, set())), a))
    used: set[int] = set()
    out = []
    for a in anchors:
        cands = feasible(a, used)
        if not cands:
            continue

        def key(p):
            i, j = p
            share = _shared(recs[i], recs[a]) + _shared(recs[j], recs[a]) + _shared(recs[i], recs[j])
            vals = [recs[x]["log_dw"] for x in (i, a, j)]
            return (-share, max(vals) - min(vals), i, j)

        i, j = min(cands, key=key)
        used.update((a, i, j))
        trip = {anchor_rank: a, others[0]: i, others[1]: j}
        out.append(tuple(trip[k] for k in RANKS))
    return out


# --------------------------------------------------------------------------- #
# Reporting helpers                                                            #
# --------------------------------------------------------------------------- #

def norm_quantiles(df: pd.DataFrame) -> dict:
    q = {}
    for k in RANKS:
        v = df.loc[df.lora_rank == k, "log_dw"]
        q[k] = {f"q{p}": float(np.quantile(v, p / 100)) for p in (0, 5, 25, 50, 75, 95, 100)}
        q[k]["n"] = int(len(v))
    lo = max(q[k]["q0"] for k in RANKS)
    hi = min(q[k]["q100"] for k in RANKS)
    return {"by_rank": q, "common_support": [lo, hi], "support_width_decades": hi - lo}


def balance(df: pd.DataFrame) -> dict:
    """Per-rank means and the largest pairwise standardized mean difference per variable."""
    cols = {"log10 ||dW||": df.log_dw, "log2 alpha": np.log2(df.lora_alpha),
            "log10 lr": np.log10(df.learning_rate), "log10 steps": np.log10(df.fine_tune_steps)}
    out = {}
    for name, v in cols.items():
        means = {k: float(v[df.lora_rank == k].mean()) for k in RANKS}
        smd = 0.0
        for a, b in combinations(RANKS, 2):
            va, vb = v[df.lora_rank == a], v[df.lora_rank == b]
            sd = math.sqrt((va.var(ddof=1) + vb.var(ddof=1)) / 2) if len(va) > 1 and len(vb) > 1 else 0
            if sd > 0:
                smd = max(smd, abs(va.mean() - vb.mean()) / sd)
        out[name] = {"mean_by_rank": means, "max_abs_smd": smd}
    return out


def wilson(p: float, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [float("nan")] * 2
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]


# --------------------------------------------------------------------------- #
# 4. Evaluation (existing protocol)                                           #
# --------------------------------------------------------------------------- #

def evaluate(ds, seed: int, n_splits: int, n_repeats: int, n_perms: int) -> dict:
    import attack_eval as ae
    from experiment import make_rf

    fp = make_rf(seed, {HEAD: ds.head_info[HEAD]["n_classes"]})
    folds = ae.make_folds(ds.Y[HEAD], n_splits, n_repeats, seed)
    reps = ae.cross_val_oof(fp, ds, folds, n_repeats, [HEAD])
    res = ae.score(reps, ds, [HEAD])[HEAD]
    res["p_value"] = ae.permutation_pvalue(fp, ds, HEAD, n_splits, n_perms, seed, [HEAD])[HEAD]["p_value"]
    res["wilson95"] = wilson(res["acc_mean"], res["n"])
    return res


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--config-summary", default=os.path.join(CODE_DIR, "config_summary.csv"))
    p.add_argument("--shadows-root", default=DATA_ROOT + "/shadows")
    p.add_argument("--features-dir", default=DATA_ROOT + "/features/dinov2")
    p.add_argument("--out-dir", default=DATA_ROOT + "/experiments/matched_norm")
    p.add_argument("--caliper", type=float, default=CALIPER)
    p.add_argument("--permutations", type=int, default=1000)
    p.add_argument("--n-splits", type=int, default=3)
    p.add_argument("--n-repeats", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, default=None, help="smoke test: first N adapters only")
    args = p.parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)

    import attack_eval as ae

    summ = pd.read_csv(args.config_summary)
    summ = summ[summ.bank.isin(CLEAN_BANKS) & (summ.optimizer == "adamw")]
    if args.limit:
        summ = summ.head(args.limit)
    elif len(summ) != 297:
        raise SystemExit(f"expected 297 clean models, found {len(summ)}")

    # 1. norms (cached on disk so the eval can be re-run without re-reading 297 adapters)
    norms_csv = os.path.join(args.out_dir, "effective_update.csv")
    if os.path.isfile(norms_csv) and not args.limit:
        norms = pd.read_csv(norms_csv)
    else:
        norms = compute_norms(summ, args.shadows_root)
        if not args.limit:
            norms.to_csv(norms_csv, index=False)
    df = summ.merge(norms, on="model_index", validate="one_to_one")
    df["log_dw"] = np.log10(df.dw_fro)
    gate = df.b_norm < 0.05
    if gate.any():
        raise SystemExit(f"{int(gate.sum())} adapters fail the ||B|| >= 0.05 gate")
    bdiff = float(np.nanmax(np.abs(df.b_norm - df.b_norm_cached))) if df.b_norm_cached.notna().any() else float("nan")
    print(f"[check] max | ||B|| recomputed - cached | = {bdiff:.2e}")
    if args.limit:
        print(df[["model_index", "lora_rank", "lora_alpha", "dw_fro", "b_norm", "b_norm_cached"]])
        return

    # 2-3. distributions, matching, balance
    dist = norm_quantiles(df)
    trip = match_triplets(df, args.caliper)
    matched_ids = [m for t in trip for m in t]
    mdf = df[df.model_index.isin(matched_ids)]
    print(f"[match] {len(trip)} triplets ({len(matched_ids)} models) at caliper {args.caliper}")

    # 4. evaluation on matched models: fingerprint vs norm-only, same folds/protocol
    ds = ae.load_dataset(os.path.join(args.features_dir, "dataloader.csv"),
                         os.path.join(args.features_dir, "label_mappings.json"))
    pos = {int(m): i for i, m in enumerate(ds.model_index)}
    missing = [m for m in matched_ids if m not in pos]
    if missing:
        raise SystemExit(f"{len(missing)} matched models missing from dataloader: {missing[:5]}")
    sub = ae.subset_rows(ds, np.array([pos[m] for m in matched_ids]))
    logdw = df.set_index("model_index").loc[matched_ids, "log_dw"].to_numpy()
    norm_only = dataclasses.replace(sub, X=logdw[:, None], feature_names=["log10_dW"])

    results = {"caliper": args.caliper, "n_triplets": len(trip), "n_models": len(matched_ids),
               "b_norm_max_abs_diff": bdiff, "distribution": dist,
               "balance_before": balance(df), "balance_after": balance(mdf),
               "triplets": trip}
    if len(trip) >= 3:
        kw = dict(seed=args.seed, n_splits=args.n_splits, n_repeats=args.n_repeats,
                  n_perms=args.permutations)
        results["fingerprint_rf"] = evaluate(sub, **kw)
        results["norm_only_rf"] = evaluate(norm_only, **kw)
    else:
        results["note"] = "fewer than 3 triplets: matching insufficient, no evaluation run"

    with open(os.path.join(args.out_dir, "results.json"), "w") as fh:
        json.dump(results, fh, indent=2, default=float)
    print(json.dumps({k: results[k] for k in results if k not in ("triplets",)}, indent=2, default=float))


if __name__ == "__main__":
    main()
