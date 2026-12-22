"""Asnani et al. FEN + PN, adapted to the six LoRA recipe heads.

The official modules in ``vendor/`` are byte-identical to upstream. Two upstream issues are handled here,
without editing the vendor files:

* ``vendor.fen.DnCNN.forward`` calls ``torch.rfft(..., onesided=False)``, removed after PyTorch 1.7.
  ``fen_forward`` re-runs the same computation with ``torch.fft.fft2``: residual -> grey -> full 2-D FFT ->
  fftshift -> magnitude -> low-frequency window (n = 25), high-frequency max, and transpose. The upstream
  ``fftshift`` is a roll by size//2 on each spatial dim, which equals ``torch.fft.fftshift`` for the even
  size 64 used here.
* ``vendor.encoder_rev_eng.encoder.forward`` returns the undefined name ``out9hL7``, so it crashes as
  released. ``SixHeadPN`` reuses the encoder's layers and never calls that ``forward``.

The vendor files import torchvision / skimage at module level but use neither. If such a package is not
installed, an empty stub module is registered for it, only to satisfy the import. Nothing the networks use
is stubbed.
"""
from __future__ import annotations

import importlib.util
import sys
import types
from typing import NamedTuple

import torch
from torch import nn

HEADS: dict[str, int] = {"lora_rank": 3, "lora_alpha": 3, "learning_rate": 3,
                         "fine_tune_steps": 3, "batch_size": 3, "lora_dropout": 2}
BRANCH1 = ("lora_rank", "lora_alpha", "lora_dropout")          # architecture-analogue branch
BRANCH2 = ("learning_rate", "fine_tune_steps", "batch_size")   # loss-type-analogue branch
LOW_FREQ_N = 25


def _stub_unused_vendor_imports() -> None:
    for name, attrs in (("torchvision", ("datasets", "models", "transforms")), ("skimage", ("io",))):
        if name in sys.modules or importlib.util.find_spec(name) is not None:
            continue
        mod = types.ModuleType(name)
        for a in attrs:
            setattr(mod, a, types.ModuleType(f"{name}.{a}"))
        sys.modules[name] = mod


_stub_unused_vendor_imports()
from .vendor import encoder_rev_eng as _venc  # noqa: E402
from .vendor import fen as _vfen  # noqa: E402


class FenOut(NamedTuple):
    spec: torch.Tensor           # (B, H, W) fftshifted magnitude of the grey residual
    low: torch.Tensor            # (B, 51, 51) centre window
    max_high: torch.Tensor       # scalar: max magnitude outside the centre window (over the batch)
    residual: torch.Tensor       # (B, 3, H, W)
    spec_t: torch.Tensor         # (B, W, H) transpose of spec
    residual_gray: torch.Tensor  # (B, H, W)


def fen_forward(fen: nn.Module, x: torch.Tensor) -> FenOut:
    residual = fen.layers(x)
    gray = 0.299 * residual[:, 0] + 0.587 * residual[:, 1] + 0.114 * residual[:, 2]
    spec = torch.fft.fftshift(torch.fft.fft2(gray), dim=(-2, -1)).abs()
    n = LOW_FREQ_N
    hw, hh = spec.shape[1] // 2, spec.shape[2] // 2
    low = spec[:, hw - n:hw + n + 1, hh - n:hh + n + 1]
    high = spec.clone()
    high[:, hw - n:hw + n + 1, hh - n:hh + n + 1] = 0
    return FenOut(spec, low, high.max(), residual, spec.transpose(1, 2), gray)


class SixHeadPN(nn.Module):
    """Vendor encoder trunk + its first two branches, with six classification heads (logits)."""

    def __init__(self) -> None:
        super().__init__()
        self.enc = _venc.encoder(num_hidden=512)
        self.heads = nn.ModuleDict({h: nn.Linear(64, k) for h, k in HEADS.items()})

    def trunk(self, x: torch.Tensor) -> torch.Tensor:
        e = self.enc
        out = e.layer5(e.layer4(e.layer3(e.layer2(e.layer1(x)))))
        out = e.drop_out(out.reshape(out.size(0), -1))
        return e.relu(e.fc1(out))                                   # out_512

    def forward(self, residual: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        e = self.enc
        out_512 = self.trunk(residual)
        b1 = e.relu(e.fc3(e.relu(e.fc2(out_512))))
        b2 = e.relu(e.fc5(e.relu(e.fc4(out_512))))
        logits = {h: self.heads[h](b1) for h in BRANCH1}
        logits.update({h: self.heads[h](b2) for h in BRANCH2})
        return logits, out_512


def build_networks(seed: int) -> tuple[nn.Module, SixHeadPN]:
    torch.manual_seed(seed)
    return _vfen.DnCNN(), SixHeadPN()
