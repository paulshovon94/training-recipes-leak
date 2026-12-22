"""Off-grid evaluation: does the attack respond to hyperparameter values it never saw?

The attacker is trained on the 297-model clean bank, where rank is a three-class problem
over {4, 16, 64}. The victims (bank11) sit at 6, 8, 12, 24, 32 and 48 -- values absent from
that mapping, so they carry class index -1 and their real value in truth_lora_rank.

Three questions, in increasing strength:

  1. BRACKETING -- does an off-grid victim get predicted into one of its two neighbouring
     classes? Rank 8 landing on 4 or 16 is right; landing on 64 is wrong. Chance is 2/3 for
     an interior value, which is high, so report it beside every number.

  2. INTERPOLATION -- does probability mass move smoothly as true rank rises? A continuous
     fingerprint produces monotone crossovers. Three memorised regimes produce flat or
     erratic curves. This is the headline figure.

  3. ORDERING -- a regressor trained on log2(rank) in {2,4,6} and evaluated on the ladder.
     Spearman rho is the claim-bearing statistic, because "continuous fingerprint" is a
     claim about order, not about absolute error.

CPU only. Reads cached features.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
DATA_ROOT = os.environ.get("HPLEAK_DATA_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root")))
from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

import attack_eval as ae
import experiment as ex

DEFAULT_FEATURES_ROOT = DATA_ROOT + "/features"
OFFGRID_BANKS = ["bank11", "bank12"]


def _bracket_indices(value: float, classes: list) -> list[int]:
    """Class indices adjacent to `value`. Interior values have two; outside the range, one."""
    vals = [float(c) for c in classes]
    below = [i for i, c in enumerate(vals) if c <= value]
    above = [i for i, c in enumerate(vals) if c >= value]
    idx = set()
    if below:
        idx.add(max(below, key=lambda i: vals[i]))
    if above:
        idx.add(min(above, key=lambda i: vals[i]))
    return sorted(idx)


def bracketing_rate(true_values: np.ndarray, proba: np.ndarray,
                    classes: list) -> dict[str, Any]:
    """Fraction of off-grid victims whose argmax lands on a bracketing class.

    Chance is NOT 1/3: for an interior value two of the three classes bracket it, so chance
    is 2/3 (only a value outside the ladder's range has a single bracketing class, chance
    1/3). `chance` is the per-victim mean of `len(brackets)/len(classes)`, carried in the
    output next to `bracketing_rate` so a reader never sees the rate without its baseline.
    """
    hits, chances = 0, []
    for v, p in zip(true_values, proba):
        brackets = _bracket_indices(float(v), classes)
        if int(np.argmax(p)) in brackets:
            hits += 1
        chances.append(len(brackets) / len(classes))
    n = len(true_values)
    return {"n": int(n),
            "bracketing_rate": float(hits / n) if n else float("nan"),
            "chance": float(np.mean(chances)) if n else float("nan")}


def interpolation_curve(true_values: np.ndarray, proba: np.ndarray,
                        classes: list) -> dict[str, Any]:
    """Mean probability per class at each true off-grid value, plus an ordering check.

    `expected` is the probability-weighted mean of log2(class value) -- a single continuous
    read-out per victim. Its Spearman correlation with the true value is the compact summary
    of whether the interpolation is ordered. Degenerate input (a single distinct true value,
    or a constant `expected`) makes scipy return NaN rather than raise; that is reported as
    NaN rather than crashing, since this function's job is to report what the curve looks
    like, not to assert it is well-behaved.
    """
    log_classes = np.log2(np.asarray([float(c) for c in classes]))
    by_value: dict[str, Any] = {}
    for v in sorted(set(float(x) for x in true_values)):
        sel = np.asarray([float(x) == v for x in true_values])
        by_value[str(v if v % 1 else int(v))] = {
            "n": int(sel.sum()),
            "mean_proba": [float(x) for x in proba[sel].mean(axis=0)],
        }
    expected = proba @ log_classes
    true_log2 = np.log2(np.asarray(true_values, dtype=float))
    if len(set(true_log2)) > 1 and len(set(expected)) > 1:
        rho = float(spearmanr(true_log2, expected).statistic)
    else:
        rho = float("nan")
    return {"classes": list(classes), "by_value": by_value,
            "spearman_expected_vs_true": rho}


def rank_regressor_scores(Xtr: np.ndarray, ytr_log2: np.ndarray, Xte: np.ndarray,
                          yte_log2: np.ndarray, seed: int) -> dict[str, Any]:
    """Random-forest regression on log2(rank), fit on shadows, tested on the ladder.

    Standardisation is fit on TRAIN ONLY, like everywhere else in this project.

    "continuous fingerprint" is a claim about ORDER, so Spearman rho of predicted vs true
    log2(rank) is the claim-bearing statistic here, not MAE. If every test value is
    identical, scipy's spearmanr has no variance to correlate against and returns NaN
    (with a warning) rather than raising -- guarded explicitly so this never crashes, and
    the degenerate case is reported honestly as "undefined" rather than as some accidental
    fallback value.
    """
    scaler = StandardScaler().fit(Xtr)
    reg = RandomForestRegressor(n_estimators=300, random_state=seed)
    reg.fit(scaler.transform(Xtr), ytr_log2)
    pred = reg.predict(scaler.transform(Xte))
    rho = spearmanr(yte_log2, pred).statistic if len(set(yte_log2)) > 1 else float("nan")
    return {"n": int(len(yte_log2)),
            "mae_log2": float(np.mean(np.abs(pred - yte_log2))),
            "spearman": float(rho),
            "predicted_log2": [float(x) for x in pred],
            "true_log2": [float(x) for x in yte_log2]}


def _assert_usable_proba(proba: Optional[np.ndarray], classifier_name: str) -> None:
    """Fail loudly, naming the classifier, rather than compute a bracketing rate or an
    interpolation curve from a missing or NaN-contaminated probability matrix.

    Every classifier factory in experiment.py currently populates `.proba`, so this should
    never trigger in practice -- but `cross_val_oof`'s proba path leaves NaN rows behind if
    a classifier ever returns `Predictions(proba=None)`, and `transfer_eval` collects
    whatever the classifier handed back without checking. A silent NaN curve is the worst
    possible failure for THIS experiment specifically, because its entire output is a shape
    a reader interprets by eye -- a flat NaN-smeared curve could be misread either as "no
    fingerprint" or, worse, quietly reproduced as if it were a real result.
    """
    if proba is None:
        raise ValueError(
            f"offgrid_exp: classifier '{classifier_name}' returned no probability matrix "
            "(proba=None) -- bracketing/interpolation cannot be computed from hard labels "
            "alone.")
    arr = np.asarray(proba)
    if not np.all(np.isfinite(arr)):
        n_bad = int(np.sum(~np.isfinite(arr)))
        raise ValueError(
            f"offgrid_exp: classifier '{classifier_name}' returned a probability matrix "
            f"with {n_bad} non-finite (NaN/inf) entr{'y' if n_bad == 1 else 'ies'} -- "
            "refusing to compute a bracketing rate or interpolation curve from it.")


def evaluate_bank(train_ds: ae.Dataset, sub: ae.Dataset, eval_heads: list[str],
                  seeded: dict[str, list], included: list[str], args: argparse.Namespace
                  ) -> tuple[dict[str, dict[str, Any]], dict[str, list]]:
    """Transfer-evaluate one off-grid bank against the shadow bank, ONE model at a time.

    Mirrors inference_shift_exp.evaluate_arm / experiment.py's run_transfer: a SEPARATE
    `ae.transfer_eval` call per model name, each given the SAME model's `--n-repeats`
    independently seeded fits. `transfer_eval`'s docstring is explicit that its `fit_predicts`
    list must be independently seeded instances of ONE model -- "not one callable repeated" --
    because the spread across that list is reported as real classifier-seed sensitivity.
    Passing several different architectures in one call (the bug this replaces) would make
    `acc_std` a cross-architecture spread wearing that label, and would leave the permutation
    p-value, `per_head_preds` and `majority_baseline` driven by whichever architecture happened
    to be built first.

    Returns ({model_name: {head: record}}, {model_name: [Predictions, ...]}) -- the transfer
    table shape used throughout the project, plus per-model predictions so the caller can
    name which model's probability matrix feeds bracketing/interpolation/regressor.
    """
    per_model: dict[str, Any] = {}
    per_model_preds: dict[str, list] = {}
    for name in included:
        res, preds = ae.transfer_eval(seeded[name], train_ds, sub, eval_heads,
                                      args.permutations, args.seed,
                                      return_predictions=True)
        per_model[name] = res
        per_model_preds[name] = preds
    return per_model, per_model_preds


def run(args: argparse.Namespace) -> None:
    enc_dir = os.path.join(args.features_root, args.encoder)
    train_csv = os.path.join(enc_dir, "dataloader.csv")
    train_map = os.path.join(enc_dir, "label_mappings.json")
    if not os.path.isfile(train_csv) or not os.path.isfile(train_map):
        raise SystemExit(
            f"[offgrid] shadow-bank dataloader not found under {enc_dir!r} "
            f"(expected dataloader.csv + label_mappings.json). Run create_dataloader.py "
            f"for encoder '{args.encoder}' first.")

    og_dir = os.path.join(enc_dir, "offgrid")
    og_csv = os.path.join(og_dir, "dataloader.csv")
    if not os.path.isfile(og_csv):
        raise SystemExit(
            f"[offgrid] off-grid victim dataloader not found: {og_csv!r}. Build it with "
            f"e.g.:\n  python create_dataloader.py --encoder {args.encoder} "
            f"--banks bank11 bank12 --reuse-mappings {train_map} --out-dir {og_dir}\n"
            "(bank11/bank12 must be queried and featurised first -- see generate_configs.py.)")

    train_ds = ae.load_dataset(train_csv, train_map)
    test_ds = ae.load_dataset(og_csv, train_map)
    truth = pd.read_csv(og_csv)
    classes = train_ds.head_info["lora_rank"]["classes"]

    results: dict[str, Any] = {"meta": {
        "encoder": args.encoder, "n_train": int(train_ds.n), "n_test": int(test_ds.n),
        "rank_classes": list(classes), "seed": args.seed}}

    if test_ds.bank is None:
        raise SystemExit(
            f"[offgrid] {og_csv!r} has no 'bank' column -- rebuild it with "
            "create_dataloader.py (bank-level filtering needs it).")

    # One independently seeded classifier per repeat, per model -- never one seeded model
    # reused (see evaluate_bank's docstring). head_classes is sourced from train_ds, like
    # inference_shift_exp.evaluate_arm, so align_proba's column count is stable across banks
    # even though the two off-grid banks carry different sets of on-grid heads.
    eval_heads = train_ds.eval_heads()
    head_classes = {h: train_ds.head_info[h]["n_classes"] for h in eval_heads}
    seeded: dict[str, list] = {}
    included: list[str] = []
    for r in range(args.n_repeats):
        rep_args = copy.copy(args)
        rep_args.seed = args.seed + r
        built, included = ex.build_models(args.models, train_ds, rep_args,
                                          head_classes=head_classes)
        for name in included:
            seeded.setdefault(name, []).append(built[name])

    # The model whose probability matrix feeds bracketing/interpolation/regressor -- recorded
    # so a reader of results_offgrid.json knows which classifier produced the headline figure.
    proba_model = included[0]
    results["meta"]["models"] = included
    results["meta"]["proba_model"] = proba_model

    for bank in OFFGRID_BANKS:
        rows = np.where(test_ds.bank.astype(str) == bank)[0]
        if rows.size == 0:
            print(f"[offgrid] no rows for {bank}; skipping")
            continue
        sub = ae.subset_rows(test_ds, rows)
        sub_truth = truth.iloc[rows]

        per_model, per_model_preds = evaluate_bank(train_ds, sub, eval_heads, seeded,
                                                    included, args)
        entry: dict[str, Any] = {"transfer": per_model}

        if bank == "bank11":
            true_rank = sub_truth["truth_lora_rank"].to_numpy(dtype=float)
            preds = per_model_preds[proba_model]
            proba = preds[0].proba["lora_rank"] if preds[0].proba is not None else None
            _assert_usable_proba(proba, proba_model)
            entry["bracketing"] = bracketing_rate(true_rank, proba, classes)
            entry["interpolation"] = interpolation_curve(true_rank, proba, classes)
            # Mask to LoRA-applicable, on-grid rows before regressing -- a non-LoRA row (or
            # any future off-grid row) carries the reserved N/A index and must not enter
            # classes[i] lookups or the log2 transform.
            rank_mask = ae._masked("lora_rank", train_ds)
            entry["regressor"] = rank_regressor_scores(
                train_ds.X[rank_mask],
                np.log2(np.asarray([float(classes[i])
                                    for i in train_ds.Y["lora_rank"][rank_mask]])),
                sub.X, np.log2(true_rank), args.seed)
        results[bank] = entry

    out_path = args.out or os.path.join(enc_dir, "results_offgrid.json")
    with open(out_path, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"[offgrid] results -> {out_path}")
    if "bank11" in results:
        b = results["bank11"]["bracketing"]
        print(f"[offgrid] bank11 bracketing {b['bracketing_rate']:.3f} "
              f"(chance {b['chance']:.3f}, n={b['n']})")
        print(f"[offgrid] bank11 regressor rho="
              f"{results['bank11']['regressor']['spearman']:.3f}")


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Off-grid victim evaluation (E14).")
    p.add_argument("--encoder", default="dinov2")
    p.add_argument("--features-root", default=DEFAULT_FEATURES_ROOT)
    p.add_argument("--models", nargs="+", default=["rf", "logreg", "nn2"])
    p.add_argument("--n-repeats", type=int, default=5,
                   help="independently seeded fits per model, for a real acc_std "
                        "(matches inference_shift_exp.py's default).")
    p.add_argument("--permutations", type=int, default=1000)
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
