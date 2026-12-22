"""Stage 9 shared evaluation engine for the hyperparameter-stealing attack.

Model-agnostic: every classifier (the multi-head NN in experiment.py, plus the RF/XGB/
logreg baselines) is evaluated through the SAME folds, the SAME per-fold fit-on-train
standardization, and the SAME metrics + permutation test here. That makes the comparison
apples-to-apples and keeps the methodology in one tested place.

Deliberately torch-free (sklearn/numpy/pandas only) so the whole eval harness -- including
the signal/noise sanity checks -- runs and is unit-tested on a CPU-only box. A "model" is
just a callable:

    fit_predict(X_train, Y_train, X_test) -> {head: np.ndarray of predicted class indices}

where X_* are standardized feature matrices and Y_train is a {head: labels} dict.

Eval protocol (see the design notes):
RepeatedStratifiedKFold (default 3x10) pooled out-of-fold; per-head accuracy mean+-std over
repeats + macro-F1; a label-permutation test (default 1000) for an empirical p-value vs
chance. Only heads with >1 class are scored; rows where a LoRA head is inapplicable are
masked.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

FitPredict = Callable[..., dict[str, np.ndarray]]


@dataclass
class Predictions:
    """What a classifier returns: hard labels always, class probabilities when available.

    The original contract was a bare {head: labels} dict, and both ordinal metrics work on
    hard labels, so no classifier had to expose probabilities. Off-grid evaluation changed
    that: asking whether rank 8 sits between rank 4 and rank 16 is a question about the
    probability mass, not the argmax.

    `proba` columns are ALWAYS in global class order, aligned by the producing wrapper
    (see align_proba). Downstream code never has to know whether a fold omitted a class.
    """
    hard: dict[str, np.ndarray]
    proba: Optional[dict[str, np.ndarray]] = None

    @classmethod
    def coerce(cls, out: Any) -> "Predictions":
        """Wrap a legacy bare dict; pass a Predictions through unchanged."""
        if isinstance(out, cls):
            return out
        return cls(hard=out, proba=None)


class ClassIndexError(ValueError):
    """A classifier's `.classes_` holds an index outside the global [0, k) class range."""


def align_proba(clf: Any, raw: np.ndarray, k: int) -> np.ndarray:
    """Reindex a predict_proba matrix into global class order, zero-filling absent classes.

    sklearn orders columns by `clf.classes_`, which is the sorted classes present in THAT
    training fold. A fold missing a class returns a narrower matrix with shifted meanings
    and raises nothing. The same hazard is already guarded one layer down, where
    confusion_matrix is passed an explicit `labels=list(range(k))` for exactly this reason.

    `clf.classes_` must lie in [0, k). Two out-of-range values are possible if a caller ever
    fits on unmasked labels: -1, the off-grid sentinel `create_dataloader`'s --reuse-mappings
    path writes (see OFFGRID_CLASS), which would otherwise silently overwrite column k-1;
    and k itself, the reserved LoRA-N/A index, which would otherwise raise a bare IndexError
    from deep inside this function. `_masked` drops both from SCORING but never from
    TRAINING -- `transfer_eval` and `cross_val_oof` both build `Ytr` from unmasked labels --
    so this guard is the actual backstop, not a defensive redundancy.
    """
    out = np.zeros((raw.shape[0], k), dtype=np.float64)
    for j, c in enumerate(np.asarray(clf.classes_)):
        c = int(c)
        if c < 0 or c >= k:
            raise ClassIndexError(
                f"align_proba: classifier class index {c} is outside the valid range "
                f"[0, {k}) for this head (classes_={list(np.asarray(clf.classes_))}). "
                "This means the classifier was fit on off-grid (-1) or out-of-range "
                "labels -- mask Ytr before fitting, not just yt before scoring.")
        out[:, c] = raw[:, j]
    return out


HEADS = [
    "fine_tune_method", "learning_rate", "batch_size", "fine_tune_steps",
    "lora_rank", "lora_alpha", "lora_dropout", "optimizer",
]
LORA_HEADS = {"lora_rank", "lora_alpha", "lora_dropout"}


@dataclass
class Dataset:
    X: np.ndarray                      # (n, 78) raw features, float64
    Y: dict[str, np.ndarray]           # head -> (n,) int labels
    feature_names: list[str]
    head_info: dict[str, dict]         # head -> {n_classes, trivial, is_lora}
    lora_applicable: np.ndarray        # (n,) 0/1
    split: np.ndarray                  # (n,) 'train'/'test'
    model_index: np.ndarray            # (n,)
    # Optional so Datasets built by hand (tests, ad-hoc analysis) stay valid; required only
    # for bank-level train/test transfer, which raises a clear error when it is missing.
    bank: Optional[np.ndarray] = None  # (n,) e.g. 'bank1'

    @property
    def n(self) -> int:
        return self.X.shape[0]

    def eval_heads(self) -> list[str]:
        """Heads worth scoring: more than one observed class."""
        return [h for h in HEADS if not self.head_info[h]["trivial"]]


# --------------------------------------------------------------------------- #
# Loading                                                                      #
# --------------------------------------------------------------------------- #

def _is_ordinal(classes: list) -> bool:
    """True when class *index* order is also value order, so |pred-true| is a real distance.

    create_dataloader._coerce casts NUMERIC_HEADS to float before sorting, so their `classes`
    arrive numerically ascending and the index gap is meaningful. Nominal heads
    (fine_tune_method, optimizer) hold strings and are excluded. Derived from the class values
    rather than a meta list so dataloaders written before `ordinal_heads` existed still work.
    """
    if len(classes) < 2:
        return False
    if not all(isinstance(c, (int, float)) and not isinstance(c, bool) for c in classes):
        return False
    return all(b > a for a, b in zip(classes, classes[1:]))


def load_dataset(dataloader_csv: str, label_mappings_json: str) -> Dataset:
    df = pd.read_csv(dataloader_csv)
    with open(label_mappings_json) as fh:
        mappings = json.load(fh)
    feature_names = mappings["feature_names"]
    missing = [c for c in feature_names if c not in df.columns]
    if missing:
        raise SystemExit(f"dataloader missing feature columns: {missing[:5]}...")

    X = df[feature_names].to_numpy(dtype=np.float64)
    Y = {h: df[f"y_{h}"].to_numpy(dtype=int) for h in HEADS}
    head_info = {
        h: {"n_classes": len(mappings["heads"][h]["classes"]),
            "trivial": len(mappings["heads"][h]["classes"]) <= 1,
            "is_lora": h in LORA_HEADS,
            "ordinal": _is_ordinal(mappings["heads"][h]["classes"]),
            "classes": list(mappings["heads"][h]["classes"])}
        for h in HEADS
    }
    return Dataset(
        X=X, Y=Y, feature_names=feature_names, head_info=head_info,
        lora_applicable=df["lora_applicable"].to_numpy(dtype=int),
        split=df["split"].to_numpy(dtype=object),
        model_index=df["model_index"].to_numpy(dtype=int),
        bank=(df["bank"].to_numpy(dtype=object) if "bank" in df.columns else None),
    )


# --------------------------------------------------------------------------- #
# Feature-block selection (v1-v7 ablation)                                     #
# --------------------------------------------------------------------------- #

def _block_of(feature_name: str) -> str:
    """Block id of a feature column. Slugs are built by create_dataloader._slug as
    block + optional tags + stat, so the block is always the leading segment."""
    return feature_name.split("_", 1)[0]


def feature_blocks(feature_names: list[str]) -> list[str]:
    """Ordered unique block ids present in the feature columns (normally v1..v7)."""
    seen: list[str] = []
    for name in feature_names:
        b = _block_of(name)
        if b not in seen:
            seen.append(b)
    return seen


def block_columns(feature_names: list[str], blocks: Iterable[str]) -> list[int]:
    """Column indices belonging to `blocks`, in original feature order."""
    keep = set(blocks)
    return [i for i, n in enumerate(feature_names) if _block_of(n) in keep]


def select_blocks(ds: Dataset, blocks: Iterable[str]) -> Dataset:
    """Column-subset view of `ds` keeping only the named feature blocks.

    Rows, labels and every other field are untouched, so downstream folds and the
    model-level split are identical to the full-feature run -- only the input width
    changes. Raises on an unknown or empty selection rather than silently training on
    the wrong columns.
    """
    keep = list(blocks)
    known = set(feature_blocks(ds.feature_names))
    unknown = sorted(set(keep) - known)
    if unknown:
        raise SystemExit(f"unknown feature block(s) {unknown}; known: {sorted(known)}")
    cols = block_columns(ds.feature_names, keep)
    if not cols:
        raise SystemExit(f"no feature columns selected for blocks {sorted(set(keep))}")
    return Dataset(
        X=ds.X[:, cols], Y=ds.Y,
        feature_names=[ds.feature_names[i] for i in cols],
        head_info=ds.head_info, lora_applicable=ds.lora_applicable,
        split=ds.split, model_index=ds.model_index, bank=ds.bank,
    )


# --------------------------------------------------------------------------- #
# Row subsets + bank-level transfer                                            #
# --------------------------------------------------------------------------- #

def subset_rows(ds: Dataset, idx: np.ndarray) -> Dataset:
    """Row-subset view. head_info/feature_names are shared by reference, not copied."""
    return Dataset(
        X=ds.X[idx], Y={h: ds.Y[h][idx] for h in HEADS},
        feature_names=ds.feature_names, head_info=ds.head_info,
        lora_applicable=ds.lora_applicable[idx], split=ds.split[idx],
        model_index=ds.model_index[idx],
        bank=(ds.bank[idx] if ds.bank is not None else None),
    )


def bank_rows(ds: Dataset, banks: Iterable[str]) -> np.ndarray:
    """Row indices belonging to the named banks. Raises on an unknown or empty selection."""
    if ds.bank is None:
        raise SystemExit(
            "dataloader has no `bank` column -- rebuild it with create_dataloader.py "
            "(bank-level transfer cannot be done without it).")
    want = set(banks)
    known = set(str(b) for b in ds.bank)
    unknown = sorted(want - known)
    if unknown:
        raise SystemExit(f"unknown bank(s) {unknown}; present: {sorted(known)}")
    idx = np.where(np.isin(ds.bank.astype(str), list(want)))[0]
    if idx.size == 0:
        raise SystemExit(f"no rows for banks {sorted(want)}")
    return idx


def transfer_eval(fit_predicts: list[FitPredict], train_ds: Dataset, test_ds: Dataset,
                  eval_heads: list[str], n_perms: int, seed: int,
                  return_predictions: bool = False
                  ) -> dict[str, dict[str, Any]]:
    """Fit on `train_ds`, predict `test_ds` once -- the attack the threat model describes.

    Cross-validation within one bank estimates generalisation to a held-out model drawn from
    the SAME distribution and sharing the sampler's grid. This instead trains on the shadow
    banks and evaluates on victim models the classifier has never seen, which is the number
    a reader should care about.

    `fit_predicts` is a LIST of independently seeded classifiers, not one callable repeated:
    re-invoking a single seeded model gives byte-identical predictions and an `acc_std` of
    exactly 0, which looks like a suspiciously stable result rather than the no-op it is.
    The spread across this list is real classifier-seed sensitivity, which the tree models
    in particular have.

    Feature standardisation is fit on TRAIN ONLY (`_scale`), so no victim statistics leak.

    The permutation null shuffles the TEST labels against fixed predictions, which asks "is
    this prediction-label alignment better than chance?" -- the right question for a
    held-out evaluation, and it needs no refit. (Permuting train labels and refitting would
    instead test whether anything transferable was learned; far more expensive, same verdict
    in practice.)

    A head can be entirely off-grid in `test_ds` -- every value present in this bank is
    absent from the mapping `train_ds` was labelled against, so `_masked` zeroes out every
    row (e.g. an off-grid victim bank's rank-ladder head, or its other axes when only rank
    was deliberately kept on-grid). That head is still FITTED AND PREDICTED here -- it stays
    in `eval_heads` so `Ytr` includes it and the returned `Predictions` carry its probability
    matrix for every test row -- but it cannot be scored against zero ground-truth rows, so
    it is marked `"skipped"` in `out` instead of being passed through accuracy/F1/confusion/
    permutation, which would otherwise raise on an empty array. It is also left out of the BH
    correction (via the existing `p_value is not None` filter in `attach_q_values`), since a
    q-value is meaningless with no observations behind it.
    """
    if not fit_predicts:
        raise ValueError("transfer_eval needs at least one fit_predict")
    n_tr, n_te = train_ds.n, test_ds.n
    idx_tr = np.arange(n_tr)
    # _scale expects index arrays into one matrix; stack so the scaler sees train only.
    stacked = np.vstack([train_ds.X, test_ds.X])
    Xtr, Xte = _scale(stacked, idx_tr, np.arange(n_tr, n_tr + n_te))

    out: dict[str, dict[str, Any]] = {}
    per_head_preds: dict[str, np.ndarray] = {}
    accs: dict[str, list[float]] = {h: [] for h in eval_heads}
    collected: list[Predictions] = []
    empty_heads = {h for h in eval_heads if _masked(h, test_ds).sum() == 0}

    for r, fit_predict in enumerate(fit_predicts):
        Ytr = {h: train_ds.Y[h] for h in eval_heads}
        preds = Predictions.coerce(fit_predict(Xtr, Ytr, Xte,
                                               lora_applicable_tr=train_ds.lora_applicable))
        collected.append(preds)
        for h in eval_heads:
            if h in empty_heads:
                if r == 0:
                    per_head_preds[h] = preds.hard[h]
                continue
            m = _masked(h, test_ds)
            accs[h].append(accuracy_score(test_ds.Y[h][m], preds.hard[h][m]))
            if r == 0:
                per_head_preds[h] = preds.hard[h]

    rng = np.random.default_rng(seed)
    for h in eval_heads:
        if h in empty_heads:
            out[h] = {
                "skipped": "no on-grid rows in test set",
                "n_test": 0, "n_train": int(train_ds.n), "n_fits": len(fit_predicts),
                "acc_mean": None, "acc_std": None, "chance": None,
                "majority_baseline": None, "macro_f1": None, "confusion": None,
                "p_value": None,
            }
            continue
        m = _masked(h, test_ds)
        yt, yp = test_ds.Y[h][m], per_head_preds[h][m]
        info = test_ds.head_info[h]
        k = info["n_classes"]
        observed = accuracy_score(yt, yp)
        ge = sum(1 for _ in range(n_perms)
                 if accuracy_score(rng.permutation(yt), yp) >= observed) if n_perms else 0
        rec = {
            "acc_mean": float(np.mean(accs[h])), "acc_std": float(np.std(accs[h])),
            "n_fits": len(fit_predicts),
            "chance": 1.0 / k, "n_train": int(train_ds.n), "n_test": int(m.sum()),
            # A held-out victim set need not be class-balanced, so 1/k can flatter the
            # attack; always-predict-the-commonest-class is the honest floor.
            "majority_baseline": float(np.bincount(yt, minlength=k).max() / max(len(yt), 1)),
            "macro_f1": float(f1_score(yt, yp, average="macro", zero_division=0)),
            "confusion": confusion_matrix(yt, yp, labels=list(range(k))).tolist(),
            "p_value": ((ge + 1) / (n_perms + 1)) if n_perms else None,
        }
        if info.get("ordinal"):
            d = np.abs(yt.astype(int) - yp.astype(int))
            rec["adjacent_acc_mean"] = float(np.mean(d <= 1))
            rec["mean_index_dist"] = float(np.mean(d))
            rec["adjacent_chance"] = float((3 * k - 2) / (k * k))
        out[h] = rec
    attach_q_values(out, eval_heads)
    return (out, collected) if return_predictions else out


# --------------------------------------------------------------------------- #
# Folds + standardization                                                      #
# --------------------------------------------------------------------------- #

def make_folds(strat_labels: np.ndarray, n_splits: int, n_repeats: int, seed: int
               ) -> list[tuple[np.ndarray, np.ndarray]]:
    """Shared (train_idx, test_idx) list, stratified on one head, reused by every model."""
    n_splits = _safe_n_splits(strat_labels, n_splits)
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    return list(rskf.split(np.zeros(len(strat_labels)), strat_labels))


def _safe_n_splits(strat_labels: np.ndarray, n_splits: int) -> int:
    """Clamp folds to the smallest class count so StratifiedKFold never errors."""
    min_count = np.min(np.bincount(strat_labels.astype(int)))
    if min_count < n_splits:
        print(f"[warn] smallest stratum={min_count} < n_splits={n_splits}; "
              f"reducing to {min_count}.")
        return max(int(min_count), 2)
    return n_splits


def _scale(X: np.ndarray, tr: np.ndarray, te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """StandardScaler fit on TRAIN only (no leakage)."""
    scaler = StandardScaler().fit(X[tr])
    return scaler.transform(X[tr]), scaler.transform(X[te])


# --------------------------------------------------------------------------- #
# Out-of-fold prediction + scoring                                            #
# --------------------------------------------------------------------------- #

def cross_val_oof(fit_predict: FitPredict, ds: Dataset,
                  folds: list[tuple[np.ndarray, np.ndarray]], n_repeats: int,
                  eval_heads: list[str], with_proba: bool = False):
    """Per-repeat pooled OOF predictions. Folds are repeat-major per RepeatedStratifiedKFold.

    Returns list[dict] (the original contract) unless `with_proba`, in which case it returns
    list[Predictions] carrying globally-aligned probability matrices. Defaulting to the old
    shape keeps every existing caller working.
    """
    n_splits = len(folds) // n_repeats
    repeats: list[Any] = []
    for r in range(n_repeats):
        oof = {h: np.full(ds.n, -1, dtype=int) for h in eval_heads}
        oof_p = {h: np.full((ds.n, ds.head_info[h]["n_classes"]), np.nan)
                 for h in eval_heads} if with_proba else None
        for s in range(n_splits):
            tr, te = folds[r * n_splits + s]
            Xtr, Xte = _scale(ds.X, tr, te)
            Ytr = {h: ds.Y[h][tr] for h in eval_heads}
            preds = Predictions.coerce(
                fit_predict(Xtr, Ytr, Xte, lora_applicable_tr=ds.lora_applicable[tr]))
            for h in eval_heads:
                oof[h][te] = preds.hard[h]
                if oof_p is not None and preds.proba is not None:
                    oof_p[h][te] = preds.proba[h]
        repeats.append(Predictions(hard=oof, proba=oof_p) if with_proba else oof)
    return repeats


def _masked(head: str, ds: Dataset) -> np.ndarray:
    """Row mask: drop rows where a LoRA head is inapplicable, or the label is off-grid.

    A negative class index is the off-grid sentinel written by create_dataloader's
    --reuse-mappings path: the head applies to this model, but its value is not a class
    the attacker was trained on. Scoring a prediction against it is meaningless, so those
    rows are excluded from metrics the same way inapplicable LoRA heads are.
    """
    mask = np.ones(ds.n, dtype=bool)
    if head in LORA_HEADS:
        mask &= ds.lora_applicable == 1
    mask &= ds.Y[head] >= 0
    return mask


def score(repeats: list[dict[str, np.ndarray]], ds: Dataset, eval_heads: list[str]
          ) -> dict[str, dict[str, float]]:
    """Per-head CV metrics, averaged over repeats.

    Ordinal heads additionally get `adjacent_acc` (|pred-true| <= 1 in class index) and
    `mean_index_dist`. Exact 3-class accuracy understates an attack that reliably lands next
    to the truth -- distinguishing lr 1e-5 from 1e-4 while confusing 1e-5 with 5e-5 is a real
    capability that plain accuracy scores the same as random. Both work on the hard labels the
    fit_predict contract already returns, so no classifier has to expose probabilities.
    """
    repeats = [Predictions.coerce(r).hard for r in repeats]
    out: dict[str, dict[str, float]] = {}
    for h in eval_heads:
        m = _masked(h, ds)
        info = ds.head_info[h]
        k = info["n_classes"]
        accs, f1s, adj, dist = [], [], [], []
        conf = np.zeros((k, k), dtype=np.int64)
        for oof in repeats:
            yt, yp = ds.Y[h][m], oof[h][m]
            accs.append(accuracy_score(yt, yp))
            f1s.append(f1_score(yt, yp, average="macro", zero_division=0))
            if info.get("ordinal"):
                d = np.abs(yt.astype(int) - yp.astype(int))
                adj.append(float(np.mean(d <= 1)))
                dist.append(float(np.mean(d)))
            # labels= is explicit: a small or masked subset need not exhibit every class,
            # and sklearn would otherwise silently return a smaller matrix.
            conf += confusion_matrix(yt, yp, labels=list(range(k)))
        rec = {"acc_mean": float(np.mean(accs)), "acc_std": float(np.std(accs)),
               "macro_f1": float(np.mean(f1s)),
               "chance": 1.0 / k, "n": int(m.sum()),
               "confusion": conf.tolist()}
        if info.get("ordinal"):
            rec.update({
                "adjacent_acc_mean": float(np.mean(adj)),
                "adjacent_acc_std": float(np.std(adj)),
                "mean_index_dist": float(np.mean(dist)),
                # chance that two uniform draws land within one class of each other
                "adjacent_chance": float((3 * k - 2) / (k * k)),
            })
        out[h] = rec
    return out


# --------------------------------------------------------------------------- #
# Multiple-comparison correction                                              #
# --------------------------------------------------------------------------- #

def benjamini_hochberg(pvals: list[float]) -> list[float]:
    """Benjamini-Hochberg step-up FDR correction; returns q-values in input order.

    Each run tests every head against its own permutation null, so uncorrected p-values
    overstate significance: 15 ablation configs x 7 heads is 105 tests, where ~5 spurious
    hits at alpha=0.05 are expected -- exactly the 3/15 'significant' lora_dropout cells seen
    in the block ablation.

    Permutation p-values pile up on the floor 1/(n_perms+1), so the sort must be stable
    (np.argsort kind="stable") to keep tied inputs in a deterministic order, and the
    cumulative minimum enforces monotonicity so a q-value never drops below a smaller p's.
    """
    p = np.asarray(pvals, dtype=float)
    n = p.size
    if n == 0:
        return []
    order = np.argsort(p, kind="stable")
    ranks = np.arange(1, n + 1)
    q_sorted = p[order] * n / ranks
    q_sorted = np.minimum.accumulate(q_sorted[::-1])[::-1]   # step-up: enforce monotonicity
    q = np.empty(n, dtype=float)
    q[order] = np.clip(q_sorted, 0.0, 1.0)
    return [float(v) for v in q]


def attach_q_values(per_head: dict[str, dict], heads: list[str]) -> None:
    """Add a `q_value` next to each head's `p_value`, in place. No-op if p-values are absent."""
    present = [h for h in heads if per_head.get(h, {}).get("p_value") is not None]
    if not present:
        return
    qs = benjamini_hochberg([per_head[h]["p_value"] for h in present])
    for h, q in zip(present, qs):
        per_head[h]["q_value"] = q


# --------------------------------------------------------------------------- #
# Permutation test                                                             #
# --------------------------------------------------------------------------- #

def _single_repeat_acc(fit_predict: FitPredict, ds: Dataset, Yoverride: dict[str, np.ndarray],
                       folds_1rep: list[tuple[np.ndarray, np.ndarray]],
                       eval_heads: list[str]) -> dict[str, float]:
    """Pooled-OOF accuracy from a single 3-fold pass (the permutation statistic)."""
    oof = {h: np.full(ds.n, -1, dtype=int) for h in eval_heads}
    for tr, te in folds_1rep:
        Xtr, Xte = _scale(ds.X, tr, te)
        Ytr = {h: Yoverride[h][tr] for h in eval_heads}
        preds = Predictions.coerce(
            fit_predict(Xtr, Ytr, Xte, lora_applicable_tr=ds.lora_applicable[tr]))
        for h in eval_heads:
            oof[h][te] = preds.hard[h]
    accs = {}
    for h in eval_heads:
        m = _masked(h, ds)
        accs[h] = float(accuracy_score(Yoverride[h][m], oof[h][m]))
    return accs


def permutation_pvalue(fit_predict: FitPredict, ds: Dataset, stratify_by: str,
                       n_splits: int, n_perms: int, seed: int, eval_heads: list[str]
                       ) -> dict[str, dict[str, float]]:
    """Empirical p-value per head: observed vs a label-shuffled null, single-repeat 3-fold
    statistic. p = (#null >= obs + 1) / (n_perms + 1)."""
    n_splits = _safe_n_splits(ds.Y[stratify_by], n_splits)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds_1rep = list(skf.split(np.zeros(ds.n), ds.Y[stratify_by]))

    observed = _single_repeat_acc(fit_predict, ds, ds.Y, folds_1rep, eval_heads)
    rng = np.random.default_rng(seed)
    ge = {h: 0 for h in eval_heads}
    for _ in range(n_perms):
        Yperm = dict(ds.Y)
        for h in eval_heads:
            Yperm[h] = ds.Y[h][rng.permutation(ds.n)]
        null = _single_repeat_acc(fit_predict, ds, Yperm, folds_1rep, eval_heads)
        for h in eval_heads:
            if null[h] >= observed[h]:
                ge[h] += 1
    return {h: {"observed_acc": observed[h], "p_value": (ge[h] + 1) / (n_perms + 1)}
            for h in eval_heads}


# --------------------------------------------------------------------------- #
# Fixed-split (secondary) evaluation                                          #
# --------------------------------------------------------------------------- #

def fixed_split_score(fit_predict: FitPredict, ds: Dataset, eval_heads: list[str]
                      ) -> dict[str, dict[str, float]]:
    tr = np.where(ds.split == "train")[0]
    te = np.where(ds.split == "test")[0]
    Xtr, Xte = _scale(ds.X, tr, te)
    Ytr = {h: ds.Y[h][tr] for h in eval_heads}
    preds = Predictions.coerce(fit_predict(Xtr, Ytr, Xte)).hard
    out = {}
    for h in eval_heads:
        m = _masked(h, ds)
        te_m = te[m[te]]
        if len(te_m) == 0:
            continue
        yp = preds[h][np.isin(te, te_m)]
        out[h] = {"acc": float(accuracy_score(ds.Y[h][te_m], yp)), "n_test": int(len(te_m))}
    return out


def evaluate_model(name: str, fit_predict: FitPredict, ds: Dataset,
                   folds: list, n_repeats: int, stratify_by: str, n_splits: int,
                   n_perms: int, seed: int, keep_repeats: bool = False) -> dict[str, Any]:
    """Full CV score + permutation p-values + fixed-split, for one model.

    `keep_repeats=True` additionally collects probabilities (`cross_val_oof(...,
    with_proba=True)`) and returns them under the `"repeats"` key as `list[Predictions]`,
    for callers (e.g. `--save-predictions`) that need the raw per-model, per-repeat
    predictions rather than just the aggregated scores.
    """
    eval_heads = ds.eval_heads()
    repeats = cross_val_oof(fit_predict, ds, folds, n_repeats, eval_heads,
                            with_proba=keep_repeats)
    cv = score(repeats, ds, eval_heads)
    perm = permutation_pvalue(fit_predict, ds, stratify_by, n_splits, n_perms, seed, eval_heads)
    for h in eval_heads:
        cv[h]["p_value"] = perm[h]["p_value"]
    attach_q_values(cv, eval_heads)          # BH across this model's heads
    out = {"cv": cv, "fixed_split": fixed_split_score(fit_predict, ds, eval_heads)}
    if keep_repeats:
        out["repeats"] = repeats
    return out


# --------------------------------------------------------------------------- #
# Per-model out-of-fold prediction export (--save-predictions)                #
# --------------------------------------------------------------------------- #

PRED_COLUMNS = ["model_index", "bank", "run_name", "repeat", "head", "y_true_idx",
                "y_true_value_raw", "y_pred_idx", "y_pred_value", "p_0", "p_1", "p_2"]
MAX_CLASSES = 3          # widest head this fixed schema supports; narrower heads NaN-pad


def write_predictions_csv(path: str, ds: Dataset, mappings: dict,
                          repeats: list, eval_heads: list[str],
                          truth_values: Optional[dict[str, np.ndarray]] = None,
                          run_names: Optional[np.ndarray] = None) -> str:
    """One tidy row per (model, head, repeat), so a later analysis can ask which victim
    models are hard and why.

    `y_true_idx` is the mapped class index (-1 for an off-grid victim, see
    create_dataloader.OFFGRID_CLASS) and `y_true_value_raw` is the real hyperparameter
    value, kept in a SEPARATE column so an off-grid row reads (-1, 8) rather than losing
    the 8 -- pass `truth_values={head: raw_value_array}` (e.g. sourced from a
    `truth_<head>` dataloader column) to preserve it for off-grid rows; without it, an
    off-grid row's raw value falls back to blank since there is no in-grid class to look
    up, and a loud [warn] is printed to stderr naming the head and the affected row count
    (this is a legitimate interim state for callers that have not wired truth_values yet,
    but it must never be silent). Probability columns are NaN-padded out to MAX_CLASSES
    for heads with fewer classes; a head with MORE than MAX_CLASSES classes (e.g. bank4's
    5-value learning_rate head, or an unrestricted --banks dataloader pooling banks with
    different grids) raises ValueError rather than silently truncating the probability
    block -- this project's house style is to fail loudly on bad/lossy data rather than
    keep or truncate it quietly (cf. adapter_stats.py --assert-trained).

    STATISTICAL NOTE for anyone analysing this file: the `repeat` column is NOT ten
    independent observations per victim -- it is the same model re-scored across
    RepeatedStratifiedKFold repeats. Model identity is the statistical unit: compute any
    correlation or hypothesis test WITHIN a repeat and combine across repeats, never pool
    the rows as n = models * repeats, or significance will be silently inflated tenfold.
    """
    coerced = [Predictions.coerce(r) for r in repeats]

    # Fail loudly instead of silently truncating a too-wide head's probability columns.
    for h in eval_heads:
        n_classes = len(mappings[h]["classes"])
        proba_width = max(
            (rep.proba[h].shape[1] for rep in coerced if rep.proba is not None and h in rep.proba),
            default=0,
        )
        # A head with NO probability matrix in any repeat writes an all-NaN p_* block for
        # EVERY row, which reads identically to legitimate narrow-head padding (a real width
        # < MAX_CLASSES leaves only the extra columns NaN, not the whole block). Warn so a
        # reader can tell the two apart instead of silently trusting a classifier that
        # produced no probabilities for this head.
        if proba_width == 0:
            print(f"[warn] write_predictions_csv: head '{h}' has no probability matrix in "
                  f"any repeat -- all p_0..p_{MAX_CLASSES - 1} will be NaN for every row of "
                  "this head (not narrow-head padding).", file=sys.stderr)
        width = max(n_classes, proba_width)
        if width > MAX_CLASSES:
            raise ValueError(
                f"write_predictions_csv: head '{h}' has {width} classes, exceeding the "
                f"fixed schema's MAX_CLASSES={MAX_CLASSES} (columns p_0..p_{MAX_CLASSES - 1}). "
                "Truncating the probability block would silently corrupt the file. "
                "Restrict --banks to a subset sharing a grid of at most MAX_CLASSES "
                "values for this head (e.g. exclude bank4's 5-value learning_rate axis), "
                "or widen PRED_COLUMNS/MAX_CLASSES if the schema itself must grow."
            )

    # Warn (do not fail -- this is a legitimate interim state) when a head has off-grid
    # (-1) rows but no truth_values was supplied for it, so their raw value will be blank.
    for h in eval_heads:
        if truth_values and h in truth_values:
            continue
        n_offgrid = int(np.sum(ds.Y[h] < 0))
        if n_offgrid:
            print(f"[warn] write_predictions_csv: head '{h}' has {n_offgrid} off-grid "
                  f"row(s) (y_true_idx=-1) and no truth_values was supplied for it -- "
                  f"y_true_value_raw will be BLANK for those rows until the caller passes "
                  f"truth_values for '{h}'.", file=sys.stderr)

    records = []
    for r, rep in enumerate(coerced):
        for h in eval_heads:
            classes = list(mappings[h]["classes"])
            hard = rep.hard[h]
            proba = rep.proba[h] if rep.proba is not None else None
            for i in range(ds.n):
                pred_idx = int(hard[i])
                true_idx = int(ds.Y[h][i])
                rec = {
                    "model_index": int(ds.model_index[i]),
                    "bank": (str(ds.bank[i]) if ds.bank is not None else ""),
                    "run_name": (str(run_names[i]) if run_names is not None else ""),
                    "repeat": r, "head": h,
                    "y_true_idx": true_idx,
                    "y_true_value_raw": (truth_values[h][i]
                                         if truth_values and h in truth_values
                                         else (classes[true_idx]
                                               if 0 <= true_idx < len(classes) else "")),
                    "y_pred_idx": pred_idx,
                    "y_pred_value": (classes[pred_idx]
                                     if 0 <= pred_idx < len(classes) else ""),
                }
                for c in range(MAX_CLASSES):
                    rec[f"p_{c}"] = (float(proba[i, c])
                                     if proba is not None and c < proba.shape[1]
                                     else float("nan"))
                records.append(rec)

    df = pd.DataFrame.from_records(records, columns=PRED_COLUMNS)
    df.to_csv(path, index=False)
    return path
