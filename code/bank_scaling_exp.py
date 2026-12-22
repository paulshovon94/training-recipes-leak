"""Shadow-bank-size scaling (E16): how many shadows does the attacker actually need?

Training pool is bank0 + bank1 (162 shadows); the evaluation set is bank3's 135 victims and
is NEVER resampled, so only training resources vary along the curve.

Subsets are NESTED -- one balanced ordering per replicate, then prefixes -- so a rise in
accuracy means "more shadows", not "a different random population". They are class-balanced
rather than uniform, because an unconstrained draw at N=25 can miss a class entirely and the
curve would then measure sampling luck; it would also misrepresent an attacker, who designs
their own bank and would balance it.

Everything learned from features is refit inside the subset: `subset_rows` slices the pool
down to the chosen shadows BEFORE `transfer_eval` ever sees it, and `transfer_eval`'s own
`_scale` standardises on that (already-sliced) train set only. Standardising on the full pool
and training on 25 would quietly leak the other 137 models.

No permutation test per point by default: the question is the curve's shape, not
significance at each of ~140 points. Significance is already established by E1 and E3.

CPU only.
"""
from __future__ import annotations

import argparse
import json
import os
DATA_ROOT = os.environ.get("HPLEAK_DATA_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root")))
from typing import Any, Optional

import numpy as np

import attack_eval as ae
import experiment as ex

DEFAULT_FEATURES_ROOT = DATA_ROOT + "/features"
DEFAULT_SIZES = [25, 50, 75, 100, 125, 150, 162]
TRAIN_BANKS = ["bank0", "bank1"]
TEST_BANKS = ["bank3"]


def balanced_ordering(y_strat: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One ordering of all rows that interleaves classes, so every prefix is balanced."""
    by_class: dict[int, list[int]] = {}
    for i, c in enumerate(y_strat):
        by_class.setdefault(int(c), []).append(i)
    for c in by_class:
        arr = np.asarray(by_class[c])
        rng.shuffle(arr)
        by_class[c] = arr.tolist()

    order: list[int] = []
    classes = sorted(by_class)
    while any(by_class[c] for c in classes):
        for c in classes:
            if by_class[c]:
                order.append(by_class[c].pop())
    return np.asarray(order, dtype=int)


def nested_subsets(order: np.ndarray, sizes: list[int]) -> dict[int, np.ndarray]:
    """Prefixes of one ordering, so S_25 is a subset of S_50 and so on."""
    out: dict[int, np.ndarray] = {}
    for n in sorted(sizes):
        if n > len(order):
            raise ValueError(f"size {n} exceeds pool of {len(order)} shadows")
        out[n] = order[:n].copy()
    return out


def resolve_sizes(requested: list[int], pool_n: int) -> list[int]:
    """Requested sizes, capped to the pool and sorted ASCENDING.

    `curve_stats`/`n90` assume `sizes[-1]` is the full-pool size (`means[-1]` is used as
    `full_acc`), so an unsorted `--sizes` would silently make N90 a different quantity under
    the same label. Sorting here, once, is what makes that assumption safe everywhere else.
    """
    return sorted(n for n in requested if n <= pool_n)


def n90(sizes: list[int], accs: list[float], chance: float, full_acc: float,
        full_ci_lo: Optional[float] = None) -> Optional[int]:
    """Smallest N recovering 90% of the full bank's excess over chance.

    N90 is a statement about how fast a curve approaches its full-pool value, so it is only
    meaningful if that full-pool value is itself above chance. When it is not, the excess is
    a sliver of noise and "90% of it" is reached almost immediately by any wobble -- which is
    exactly what happened to `lora_dropout`, this paper's one genuine negative: it sits at
    chance on DINOv2 (full 0.529 against chance 0.500, 95% CI [0.492, 0.559]) yet reported
    N90=75, a number a reader would reasonably quote as a sample-efficiency result for a head
    that recovers nothing.

    `full_ci_lo` is the lower bound of the full-pool mean's interval across replicates. If it
    does not clear chance, the head has not demonstrably beaten chance here and N90 is
    undefined -- returned as None, which callers render as N/A. Passing it is optional only so
    the arithmetic stays independently testable; `curve_stats` always supplies it.

    Note this is a replicate-spread interval, not a permutation test: it measures which
    shadows were drawn, not label exchangeability. It is the right gate for "is this curve's
    endpoint distinguishable from chance", and E1/E3 remain the authority on per-head
    significance.
    """
    denom = full_acc - chance
    if denom <= 0:
        return None
    if full_ci_lo is not None and full_ci_lo <= chance:
        return None
    for n, a in sorted(zip(sizes, accs)):
        if (a - chance) / denom >= 0.90:
            return int(n)
    return None


def apply_significance_veto(n: Optional[int], q: Optional[float],
                            alpha: float) -> Optional[int]:
    """Drop an N90 for a head that is not significantly above chance at the full pool.

    Separate from `n90` because the two gates answer different questions with different
    instruments. `n90`'s interval check asks whether the endpoint moves when the shadows are
    redrawn; this asks whether the endpoint is distinguishable from chance at all, which only
    a permutation test can answer. `lora_dropout` passes the first on CLIP and DeiT and fails
    the second on every encoder -- so without this veto the paper's one genuine negative would
    carry a sample-efficiency number on two of three encoders.

    `q is None` means no significance pass was run (--significance-perms 0); the veto then
    abstains rather than silently suppressing every head.
    """
    if n is None or q is None:
        return n
    return None if q > alpha else n


def curve_stats(sizes: list[int], values: dict[int, list[Optional[float]]],
                 chance: float) -> Optional[dict[str, Any]]:
    """Mean/CI curve across replicates at each size, then N90 -- one head's whole result.

    `values[n]` can hold `None` entries: `transfer_eval` returns `acc_mean: None` for a head
    with an empty test mask (no on-grid victim rows), and that emptiness is a property of the
    FIXED test set alone, so it is either true at every size and every replicate or never --
    never a mix. `None`s are dropped before averaging rather than fed to `np.mean`, which
    would raise. Returns None (head unscoreable) only when every value at every size is None;
    a size with none of its own is treated as a bug elsewhere and raises loudly instead of
    silently thinning the curve.
    """
    all_vals = [v for n in sizes for v in values[n]]
    if all(v is None for v in all_vals):
        return None
    means, lo, hi = [], [], []
    for n in sizes:
        kept = [v for v in values[n] if v is not None]
        if not kept:
            raise ValueError(
                f"size {n} has no scored replicates but other sizes do -- a head's "
                "on-grid test mask should not vary with the training subset size")
        means.append(float(np.mean(kept)))
        lo.append(float(np.percentile(kept, 2.5)))
        hi.append(float(np.percentile(kept, 97.5)))
    above_chance = lo[-1] > chance
    return {"sizes": sizes, "mean": means, "ci_lo": lo, "ci_hi": hi, "chance": chance,
            "full_excess": means[-1] - chance, "above_chance_at_full": above_chance,
            "n90": n90(sizes, means, chance, means[-1], lo[-1])}


def run(args: argparse.Namespace) -> None:
    if len(args.models) > 1:
        raise SystemExit(
            "[scaling] --models accepts only one model name. ae.transfer_eval's "
            "`fit_predicts` argument is a list of independently seeded instances of ONE "
            "model -- passing several different architectures in it would make acc_std a "
            "cross-architecture spread mislabelled as classifier-seed sensitivity (see "
            "transfer_eval's docstring). Run this script once per model instead.")
    enc_dir = os.path.join(args.features_root, args.encoder)
    ds = ae.load_dataset(os.path.join(enc_dir, "dataloader.csv"),
                         os.path.join(enc_dir, "label_mappings.json"))
    train_pool = ae.subset_rows(ds, ae.bank_rows(ds, TRAIN_BANKS))
    test_ds = ae.subset_rows(ds, ae.bank_rows(ds, TEST_BANKS))
    eval_heads = test_ds.eval_heads()
    sizes = resolve_sizes(args.sizes, train_pool.n)
    if len(sizes) != len(args.sizes):
        print(f"[scaling] pool is {train_pool.n} shadows; using sizes {sizes}")

    print(f"[scaling] pool {train_pool.n} -> victims {test_ds.n} | heads {eval_heads}")

    per_size: dict[str, dict[int, list[Optional[float]]]] = {
        h: {n: [] for n in sizes} for h in eval_heads
    }
    for rep in range(args.replicates):
        rng = np.random.default_rng(args.seed + rep)
        order = balanced_ordering(train_pool.Y[args.stratify_by], rng)
        subsets = nested_subsets(order, sizes)
        for n, idx in subsets.items():
            sub = ae.subset_rows(train_pool, idx)
            models, included = ex.build_models(args.models, sub, args)
            res = ae.transfer_eval([models[m] for m in included], sub, test_ds,
                                   eval_heads, n_perms=args.permutations, seed=args.seed)
            for h in eval_heads:
                per_size[h][n].append(res[h]["acc_mean"])
        print(f"[scaling] replicate {rep + 1}/{args.replicates} done", flush=True)

    # One full-pool significance pass, whose q-values gate N90.
    #
    # The replicate interval below answers "how much does this endpoint move when I redraw the
    # shadows", which is NOT the same question as "is this endpoint distinguishable from
    # chance" -- and the difference is not academic. `lora_dropout` is this paper's one genuine
    # negative, non-significant on every encoder under E1's permutation test, yet its replicate
    # interval clears chance on CLIP (+0.054) and DeiT (+0.043) and would hand both an N90 of
    # 150. Only a permutation test, which shuffles labels against fixed predictions, answers
    # the question the gate needs answered.
    #
    # This is one extra evaluation at the largest size, not a per-point sweep, so it costs a
    # single fit rather than replicates x sizes of them. It mirrors E3 exactly -- same pool,
    # same victims, same test -- so the gate agrees with the log's authority on significance
    # instead of inventing a second, weaker standard.
    sig: dict[str, Optional[float]] = {h: None for h in eval_heads}
    if args.significance_perms > 0:
        print(f"[scaling] full-pool significance pass "
              f"({args.significance_perms} permutations)", flush=True)
        full_models, full_included = ex.build_models(args.models, train_pool, args)
        full_res = ae.transfer_eval([full_models[m] for m in full_included],
                                    train_pool, test_ds, eval_heads,
                                    n_perms=args.significance_perms, seed=args.seed)
        ae.attach_q_values(full_res, eval_heads)
        for h in eval_heads:
            sig[h] = full_res[h].get("q_value")

    out: dict[str, Any] = {
        "meta": {"encoder": args.encoder, "sizes": sizes, "replicates": args.replicates,
                 "train_banks": TRAIN_BANKS, "test_banks": TEST_BANKS,
                 "n_pool": int(train_pool.n), "n_victims": int(test_ds.n),
                 "seed": args.seed, "models": args.models,
                 "note": "no per-point permutation test by default; see E1/E3 for significance"},
        "curves": {}, "n90": {},
    }
    for h in eval_heads:
        chance = 1.0 / test_ds.head_info[h]["n_classes"]
        curve = curve_stats(sizes, per_size[h], chance)
        if curve is None:
            print(f"[scaling] {h}: skipped (no on-grid rows in {TEST_BANKS})")
            out["curves"][h] = {"skipped": "no on-grid rows in test set"}
            out["n90"][h] = None
            continue
        q = sig[h]
        curve["full_pool_q"] = q
        # A head that is not significantly above chance has no sample-efficiency story to
        # tell: 90% of a non-existent excess is reached by whichever size wobbles up first.
        curve["significant_at_full"] = None if q is None else bool(q <= args.alpha)
        out["n90"][h] = apply_significance_veto(curve.pop("n90"), q, args.alpha)
        out["curves"][h] = curve

    out_path = args.out or os.path.join(enc_dir, "results_scaling.json")
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"[scaling] results -> {out_path}")
    for h in eval_heads:
        c = out["curves"][h]
        if "skipped" in c:
            print(f"[scaling] {h}: skipped (no on-grid test rows)")
        elif out["n90"][h] is None:
            # Say WHY, so "N/A" is never read as a failed computation on a real result.
            q = c.get("full_pool_q")
            why = (f"not significant at the full pool (q={q:.3f})" if q is not None
                   and q > args.alpha else
                   f"at chance at the full pool "
                   f"(95% CI [{c['ci_lo'][-1]:.3f}, {c['ci_hi'][-1]:.3f}])")
            print(f"[scaling] {h}: N90=N/A -- {why}; "
                  f"full {c['mean'][-1]:.3f} vs chance {c['chance']:.3f}")
        else:
            q = c.get("full_pool_q")
            qs = "" if q is None else f", q={q:.3f}"
            print(f"[scaling] {h}: N90={out['n90'][h]} (full {c['mean'][-1]:.3f}, "
                  f"excess {c['full_excess']:+.3f}{qs})")


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Shadow-bank-size scaling (E16).")
    p.add_argument("--encoder", default="dinov2")
    p.add_argument("--features-root", default=DEFAULT_FEATURES_ROOT)
    p.add_argument("--sizes", nargs="+", type=int, default=DEFAULT_SIZES)
    p.add_argument("--replicates", type=int, default=20)
    p.add_argument("--models", nargs="+", default=["rf"])
    p.add_argument("--stratify-by", default="lora_rank")
    p.add_argument("--permutations", type=int, default=0)
    p.add_argument("--significance-perms", type=int, default=1000,
                   help="Permutations for the ONE full-pool significance pass that gates N90. "
                        "Per-point permutation stays off (--permutations); this is a single "
                        "extra evaluation at the largest size. 0 disables the gate.")
    p.add_argument("--alpha", type=float, default=0.05,
                   help="q-value threshold for a head to be eligible for an N90.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default=None)
    # frozen E1 attacker configuration -- do not tune
    p.add_argument("--hidden", type=int, default=32)
    p.add_argument("--nn2-hidden", type=int, default=128)
    p.add_argument("--nn2-branch-hidden", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--pcgrad", action="store_true", default=True)
    p.add_argument("--deterministic", action="store_true", default=True)
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    run(parse_args(argv))


if __name__ == "__main__":
    main()
