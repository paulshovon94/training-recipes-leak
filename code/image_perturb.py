"""Output perturbations: the defence a deployed model can actually apply.

A service that generates images cannot retrain itself per request, but it *can* degrade what
it hands back. This module implements the four degradations that cost a defender nothing at
inference time, so the defence curve measures a mechanism a real deployment could ship.

The threat model matters for where this is applied. The defender perturbs **their own
outputs** -- the victim's images, and only those. The attacker's shadow bank is trained and
queried on their own hardware and is never touched, and neither is the base reference the
attacker subtracts to compute v1 drift. Perturbing those too would measure something else
entirely (a noisy channel), and would flatter the defence by degrading the attacker's
reference in the same direction as their signal.

Every perturbation takes uint8 (P, S, H, W, 3) and returns the same shape and dtype, so it
drops in wherever images are loaded. Strength is a single float per kind, and for every kind
strength 0 is the identity -- the curve always starts at the undefended attack.
"""
from __future__ import annotations

import io
from typing import Callable

import numpy as np

try:                                   # Pillow ships with diffusers; guard so the pure-numpy
    from PIL import Image              # perturbations still import on a bare environment.
except ImportError:                    # pragma: no cover
    Image = None


# --------------------------------------------------------------------------- #
# Perturbations                                                                #
# --------------------------------------------------------------------------- #

def _map_over_prompts(images: np.ndarray, fn) -> np.ndarray:
    """Apply fn to one prompt's (S,H,W,3) block at a time, filling a preallocated output.

    A model's image tensor is 96 prompts x 8 seeds x 512 x 512 x 3 -- 604 MB as uint8, and
    eight times that if a perturbation promotes the whole thing to float64 at once. Working
    per prompt keeps the peak bounded at a few hundred MB regardless of bank size, which
    matters because feature extraction already runs several ranks per node.
    """
    out = np.empty(images.shape, dtype=np.uint8)
    for p in range(images.shape[0]):
        out[p] = fn(np.asarray(images[p]))
    return out


def perturb_none(images: np.ndarray, strength: float, rng: np.random.Generator) -> np.ndarray:
    return images


def perturb_gaussian(images: np.ndarray, strength: float,
                     rng: np.random.Generator) -> np.ndarray:
    """Additive white noise, strength = sigma in 0-255 units.

    The obvious defence, and the one a defender reaches for first. Note it *adds* high-
    frequency energy, so it moves the v4 texture block in the opposite direction to
    downscaling -- the two are not interchangeable even at matched PSNR.
    """
    if strength <= 0:
        return images

    def one(block):
        noise = rng.normal(0.0, strength, size=block.shape)
        return np.clip(block.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    return _map_over_prompts(images, one)


def perturb_jpeg(images: np.ndarray, strength: float, rng: np.random.Generator) -> np.ndarray:
    """JPEG re-encode. strength is the amount of quality REMOVED: quality = 100 - strength.

    Parameterised as damage rather than quality so that, as with every other kind here,
    0 is the identity and larger is a stronger defence.
    """
    if strength <= 0:
        return images
    if Image is None:  # pragma: no cover
        raise RuntimeError("JPEG perturbation needs Pillow")
    quality = int(round(max(1.0, min(100.0, 100.0 - strength))))
    out = np.empty_like(images)
    P, S = images.shape[0], images.shape[1]
    for p in range(P):
        for s in range(S):
            buf = io.BytesIO()
            Image.fromarray(images[p, s]).save(buf, format="JPEG", quality=quality)
            buf.seek(0)
            out[p, s] = np.asarray(Image.open(buf).convert("RGB"))
    return out


def perturb_downscale(images: np.ndarray, strength: float,
                      rng: np.random.Generator) -> np.ndarray:
    """Bilinear down- then up-sample. strength is the fraction of resolution removed.

    strength 0.5 means the image makes a round trip through half resolution. This is a
    low-pass filter: it destroys exactly the high-frequency content that gaussian noise
    adds, which is why both belong on the curve.
    """
    if strength <= 0:
        return images
    if Image is None:  # pragma: no cover
        raise RuntimeError("downscale perturbation needs Pillow")
    scale = max(0.01, min(1.0, 1.0 - strength))
    H, W = images.shape[2], images.shape[3]
    h, w = max(1, int(round(H * scale))), max(1, int(round(W * scale)))
    if (h, w) == (H, W):
        return images
    out = np.empty_like(images)
    P, S = images.shape[0], images.shape[1]
    for p in range(P):
        for s in range(S):
            im = Image.fromarray(images[p, s])
            out[p, s] = np.asarray(
                im.resize((w, h), Image.BILINEAR).resize((W, H), Image.BILINEAR))
    return out


def perturb_quantize(images: np.ndarray, strength: float,
                     rng: np.random.Generator) -> np.ndarray:
    """Uniform colour quantisation. strength is bits REMOVED from each 8-bit channel.

    Included because it attacks the v7 colour block directly, and E4 found v7 to be the
    single strongest feature block. A defence that leaves rank recoverable even here is
    strong evidence the signal is not merely a colour statistic.
    """
    if strength <= 0:
        return images
    bits = int(round(max(0.0, min(7.0, strength))))
    if bits == 0:
        return images
    step = 1 << bits

    def one(block):
        q = (block.astype(np.uint16) // step) * step
        # Re-centre in the bin, else quantisation also darkens the image and the utility
        # loss is partly a brightness shift rather than a loss of detail.
        return np.clip(q + step // 2, 0, 255).astype(np.uint8)

    return _map_over_prompts(images, one)


PERTURBATIONS: dict[str, Callable[[np.ndarray, float, np.random.Generator], np.ndarray]] = {
    "none": perturb_none,
    "gaussian": perturb_gaussian,
    "jpeg": perturb_jpeg,
    "downscale": perturb_downscale,
    "quantize": perturb_quantize,
}

# Sweep points used by submit_defense_curve.sbatch. Chosen so the four kinds span a roughly
# comparable PSNR range, which is what makes a leakage-vs-utility comparison across kinds
# meaningful rather than an artefact of how each knob happens to be scaled.
DEFAULT_SWEEP: dict[str, list[float]] = {
    "gaussian":  [0.0, 2.0, 4.0, 8.0, 16.0, 32.0],
    "jpeg":      [0.0, 10.0, 25.0, 50.0, 70.0, 90.0],
    "downscale": [0.0, 0.25, 0.5, 0.75, 0.875],
    "quantize":  [0.0, 2.0, 3.0, 4.0, 5.0, 6.0],
}


def apply_perturbation(images: np.ndarray, kind: str, strength: float,
                       seed: int = 0) -> np.ndarray:
    """Dispatch, with the shape/dtype contract enforced rather than assumed."""
    if kind not in PERTURBATIONS:
        raise ValueError(f"unknown perturbation '{kind}'; "
                         f"expected one of {sorted(PERTURBATIONS)}")
    images = np.asarray(images)
    if images.dtype != np.uint8:
        raise TypeError(f"perturbations expect uint8 images, got {images.dtype}")
    if images.ndim != 5 or images.shape[-1] != 3:
        raise ValueError(f"expected (P,S,H,W,3), got {images.shape}")
    # Seeded per call so a re-run of one model reproduces its noise, and so two models do
    # not receive correlated noise just because they share a global stream.
    rng = np.random.default_rng(seed)
    out = PERTURBATIONS[kind](images, float(strength), rng)
    assert out.shape == images.shape and out.dtype == np.uint8
    return out


# --------------------------------------------------------------------------- #
# Utility                                                                      #
# --------------------------------------------------------------------------- #

def psnr(original: np.ndarray, perturbed: np.ndarray) -> float:
    """Mean PSNR in dB over all images. Identity returns inf.

    PSNR is the fidelity axis of the curve. It is deliberately NOT the only one: it says
    nothing about whether the image still depicts the prompt, which is what a defender's
    users actually care about. The semantic axis comes free from the v5 CLIP text-alignment
    block, recomputed from the perturbed images by the same extractor.
    """
    mse = _per_image_mse(original, perturbed)
    with np.errstate(divide="ignore"):
        per_image = 10.0 * np.log10((255.0 ** 2) / mse)
    if not np.isfinite(per_image).any():
        return float("inf")
    # Average only over images that actually changed; averaging in the infs of untouched
    # images would report inf for any perturbation that happens to be a no-op somewhere.
    return float(per_image[np.isfinite(per_image)].mean())


def _per_image_mse(original: np.ndarray, perturbed: np.ndarray) -> np.ndarray:
    """(P,S) mean squared error, computed one prompt at a time (see _map_over_prompts)."""
    a, b = np.asarray(original), np.asarray(perturbed)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    axes = tuple(range(1, a.ndim - 1))
    mse = np.empty(a.shape[:2], dtype=np.float64)
    for p in range(a.shape[0]):
        d = np.asarray(a[p], dtype=np.float32) - np.asarray(b[p], dtype=np.float32)
        mse[p] = (d.astype(np.float64) ** 2).mean(axis=axes)
    return mse


def utility_metrics(original: np.ndarray, perturbed: np.ndarray) -> dict[str, float]:
    a, b = np.asarray(original), np.asarray(perturbed)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    abs_sum, n, changed = 0.0, 0, 0
    for p in range(a.shape[0]):
        d = np.abs(np.asarray(a[p], dtype=np.float32) - np.asarray(b[p], dtype=np.float32))
        abs_sum += float(d.sum())
        n += d.size
        changed += int((d > 0).any(axis=tuple(range(1, d.ndim))).sum())
    return {
        "psnr_db": psnr(original, perturbed),
        "mae": abs_sum / max(n, 1),
        "changed_frac": changed / max(a.shape[0] * a.shape[1], 1),
    }
