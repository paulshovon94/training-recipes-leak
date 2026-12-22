"""The four Asnani FEN fingerprint losses and the six-head classification loss, as in the official code.

Official ``reverse_eng.py`` defines ``l1 = torch.nn.MSELoss()``: despite the variable name, the low-frequency,
residual-energy and symmetry terms are squared (mean-square) losses. Classification heads use
``CrossEntropyLoss(weight)`` with inverse-frequency class weights (``100 / class percentage``). Here those
weights come from the fold's training models only.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from .model import FenOut, HEADS

W_LOW, W_MAX, W_ENERGY, W_SYM, W_HEAD = 0.05, -0.001, 0.1, 1.0, 10.0


def fen_losses(o: FenOut) -> dict[str, torch.Tensor]:
    """Unsupervised, per-image terms computed only from the FEN output (no labels, no pairs)."""
    return {"low": W_LOW * o.low.pow(2).mean(),
            "max": W_MAX * o.max_high,
            "energy": W_ENERGY * o.residual_gray.pow(2).mean(),
            "sym": W_SYM * (o.spec - o.spec_t).pow(2).mean()}


def class_weights(y_train: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
    """100 / (class percentage among the given training labels); 0 for a class absent from them."""
    out = {}
    for h, k in HEADS.items():
        counts = np.bincount(np.asarray(y_train[h], dtype=int), minlength=k)[:k].astype(float)
        pct = 100.0 * counts / counts.sum()
        out[h] = torch.tensor(np.where(pct > 0, 100.0 / np.maximum(pct, 1e-12), 0.0), dtype=torch.float32)
    return out


def head_losses(logits: dict[str, torch.Tensor], targets: dict[str, torch.Tensor],
                weights: Optional[dict[str, torch.Tensor]] = None) -> torch.Tensor:
    return sum(W_HEAD * F.cross_entropy(logits[h], targets[h],
                                        weight=None if weights is None else weights[h].to(logits[h].device))
               for h in HEADS)
