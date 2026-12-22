"""Fold and split definitions, identical to the primary protocol.

Test sets are exactly ``attack_eval.make_folds(Y['lora_rank'], 3, 10, 42)``. Inside each fold, 15% of the
training models (stratified by rank, seed 42 + fold) become inner validation, used only for epoch
selection. The validation size is floored at the number of rank classes, so tiny synthetic sets still
stratify. On the real 297 models (198 training per fold) the floor is inactive.
"""
from __future__ import annotations

import os
import sys

import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "code"))
import attack_eval as ae  # noqa: E402

N_SPLITS, N_REPEATS, FOLD_SEED, VAL_FRAC = 3, 10, 42, 0.15
N_FOLDS = N_SPLITS * N_REPEATS


def load_models(features_dir: str):
    """(model_index, labels by head, Dataset), all in dataloader row order."""
    ds = ae.load_dataset(os.path.join(features_dir, "dataloader.csv"),
                         os.path.join(features_dir, "label_mappings.json"))
    return ds.model_index.copy(), {h: ds.Y[h].copy() for h in ds.Y}, ds


def _folds(ds):
    return ae.make_folds(ds.Y["lora_rank"], N_SPLITS, N_REPEATS, FOLD_SEED)


def fold_split(f: int, ds) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tr_all, te = _folds(ds)[f]
    y = ds.Y["lora_rank"][tr_all]
    n_val = max(int(np.ceil(VAL_FRAC * len(tr_all))), len(np.unique(y)))
    sss = StratifiedShuffleSplit(n_splits=1, test_size=n_val, random_state=FOLD_SEED + f)
    keep, val = next(sss.split(np.zeros(len(tr_all)), y))
    return tr_all[keep], tr_all[val], te


def assert_all_folds_disjoint(ds) -> None:
    for f in range(N_FOLDS):
        tr, va, te = fold_split(f, ds)
        s_tr, s_va, s_te = set(tr.tolist()), set(va.tolist()), set(te.tolist())
        if s_tr & s_va or s_tr & s_te or s_va & s_te or len(s_tr | s_va | s_te) != ds.n:
            raise AssertionError(f"fold {f}: train/val/test overlap or do not cover all {ds.n} models")
