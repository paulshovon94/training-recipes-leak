"""Adapter drift statistics: did a LoRA shadow actually train?

LoRA initialises the down-projection A randomly and the up-projection **B to zero**, so the
injected delta is `dW = B @ A` and is exactly zero at initialisation. A shadow whose B never
moved is therefore not an under-trained model -- it *is* the base checkpoint, and every
behavioural probe will read it as such.

This matters because bank1/bank3 shipped 270 SGD shadows in exactly that state: the learning
rate grid {1e-5, 5e-5, 1e-4} was sized for AdamW's adaptive scaling, and plain SGD on LoRA
needs ~1e-2..1e-1, so no grid point moved the weights. Measured ||B|| was 4e-5..4e-4 against
7..13 for AdamW, and ||A|| sat at its exact initialisation value. Those models made the
`optimizer` head trivially separable (fine-tuned vs untrained) and diluted every other head.

`||B||` is the ground-truth "did this train" signal -- it is zero by construction at init, so
unlike a loss value it needs no baseline to interpret. This module computes it once per shadow
and provides `--assert-trained` as a hard gate so the failure cannot recur silently.

Usage:
    python adapter_stats.py --banks bank0 bank1 bank3     # write adapter_stats.json
    python adapter_stats.py --assert-trained --banks bank4  # gate a bank (exit 1 on fail)

Run it under SLURM, not on the login node: reading 567 safetensors is enough I/O to get the
process reaped (`sbatch -p <PARTITION> -A <ACCOUNT> -n4 -t 2:00:00 --wrap ...`, ~9 min).
"""

from __future__ import annotations

import argparse
import json
import math
import os
DATA_ROOT = os.environ.get("HPLEAK_DATA_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root")))
import sys
from typing import Any, Optional

STATS_NAME = "adapter_stats.json"
ADAPTER_NAME = "pytorch_lora_weights.safetensors"
DEFAULT_SHADOWS_ROOT = DATA_ROOT + "/shadows"

# Measured over the 567 LoRA shadows of bank0+bank1+bank3:
#     SGD   (never trained): max ||B|| = 0.00174
#     AdamW (trained)      : min ||B|| = 0.23971
# a 138x gap with nothing in between, so any threshold in [0.01, 0.1] separates them exactly
# (270 SGD dropped, 0 AdamW). 0.05 sits inside that gap with room on both sides.
#
# Do NOT raise this toward 1.0: legitimately lightly-trained AdamW shadows (lr=1e-5,
# steps=200) land at ||B|| = 0.24-0.97, and low drift there is a REAL hyperparameter effect
# the attack is supposed to detect. The gate exists to catch adapters that never left their
# zero init, not to filter weak training.
DEFAULT_MIN_B_NORM = 0.05

# peft/diffusers have used both naming conventions across versions
B_KEYS = ("lora_B", "lora_up")
A_KEYS = ("lora_A", "lora_down")


def classify_key(key: str) -> Optional[str]:
    """'B' for the zero-initialised up-projection, 'A' for the down-projection, else None."""
    if any(t in key for t in B_KEYS):
        return "B"
    if any(t in key for t in A_KEYS):
        return "A"
    return None


def adapter_norms(state_dict: dict) -> dict[str, Any]:
    """Frobenius norms of the A and B factors, plus the delta-scale proxy ||A||*||B||.

    dW = B @ A, and ||B @ A|| <= ||B|| * ||A||, so the product is a cheap upper bound on the
    injected delta that needs no matmul over 256 tensors. ||B|| alone is the trained/untrained
    discriminator, since B starts at exactly zero.
    """
    a_sq = b_sq = 0.0
    n_a = n_b = 0
    for key, tensor in state_dict.items():
        which = classify_key(key)
        if which is None:
            continue
        sq = float((tensor.float() ** 2).sum())
        if which == "B":
            b_sq += sq
            n_b += 1
        else:
            a_sq += sq
            n_a += 1
    a_norm, b_norm = math.sqrt(a_sq), math.sqrt(b_sq)
    return {
        "a_norm": a_norm,
        "b_norm": b_norm,
        "delta_scale": a_norm * b_norm,
        "n_a_tensors": n_a,
        "n_b_tensors": n_b,
        "n_tensors": len(state_dict),
    }


def stats_for_adapter(path: str) -> dict[str, Any]:
    from safetensors.torch import load_file          # imported lazily: --help needs no torch

    return adapter_norms(load_file(path))


def is_trained(stats: dict[str, Any], min_b_norm: float) -> bool:
    """A shadow trained iff its zero-initialised B factor moved appreciably off zero."""
    b = stats.get("b_norm")
    return isinstance(b, (int, float)) and math.isfinite(b) and b >= min_b_norm


# --------------------------------------------------------------------------- #
# Driver                                                                       #
# --------------------------------------------------------------------------- #

def iter_shadow_dirs(shadows_root: str, banks: Optional[list[str]]):
    """Yield (bank, run_name, dir) for every shadow dir holding an adapter."""
    if not os.path.isdir(shadows_root):
        raise SystemExit(f"shadows root not found: {shadows_root}")
    for bank in sorted(os.listdir(shadows_root)):
        bank_dir = os.path.join(shadows_root, bank)
        if not os.path.isdir(bank_dir):
            continue
        if banks is not None and bank not in banks:
            continue
        for run_name in sorted(os.listdir(bank_dir)):
            d = os.path.join(bank_dir, run_name)
            if os.path.isfile(os.path.join(d, ADAPTER_NAME)):
                yield bank, run_name, d


def process(args: argparse.Namespace) -> int:
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    for bank, run_name, d in iter_shadow_dirs(args.shadows_root, args.banks):
        out_path = os.path.join(d, STATS_NAME)
        if os.path.isfile(out_path) and not args.force:
            stats = json.load(open(out_path))
        else:
            try:
                stats = stats_for_adapter(os.path.join(d, ADAPTER_NAME))
            except Exception as exc:                       # keep the sweep going
                print(f"[warn] {run_name}: {type(exc).__name__}: {exc}", file=sys.stderr)
                continue
            stats.update({"bank": bank, "run_name": run_name})
            tmp = out_path + f".{os.getpid()}.tmp"
            with open(tmp, "w") as fh:
                json.dump(stats, fh, indent=2)
            os.replace(tmp, out_path)

        stats.setdefault("bank", bank)
        stats.setdefault("run_name", run_name)
        rows.append(stats)
        if not is_trained(stats, args.min_b_norm):
            failures.append(stats)

    if not rows:
        raise SystemExit("no adapters found -- check --shadows-root / --banks.")

    bs = sorted(r["b_norm"] for r in rows)
    q = lambda p: bs[int(p * (len(bs) - 1))]
    print(f"[adapter-stats] {len(rows)} adapters | ||B||: min={bs[0]:.6f} "
          f"q25={q(.25):.4f} med={q(.5):.4f} q75={q(.75):.4f} max={bs[-1]:.4f}")
    print(f"[adapter-stats] untrained (||B|| < {args.min_b_norm}): {len(failures)}")

    if failures:
        for r in failures[:5]:
            print(f"    {r['bank']}/{r['run_name']}  ||B||={r['b_norm']:.6g}")
        if len(failures) > 5:
            print(f"    ... and {len(failures) - 5} more")

    if args.assert_trained and failures:
        print(f"[adapter-stats] FAIL: {len(failures)} untrained adapters "
              f"(||B|| < {args.min_b_norm}). These are the base checkpoint, not shadows.",
              file=sys.stderr)
        return 1
    return 0


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Compute LoRA adapter drift norms; gate banks on ||B||.")
    p.add_argument("--shadows-root", default=DEFAULT_SHADOWS_ROOT)
    p.add_argument("--banks", nargs="+", default=None, help="Banks to scan (default: all).")
    p.add_argument("--min-b-norm", type=float, default=DEFAULT_MIN_B_NORM,
                   help="||B|| below this means the adapter never left its zero init "
                        f"(default {DEFAULT_MIN_B_NORM}; measured gap is 0.0017 vs 0.24).")
    p.add_argument("--assert-trained", action="store_true",
                   help="Exit 1 if any scanned adapter is untrained.")
    p.add_argument("--force", action="store_true", help="Recompute cached adapter_stats.json.")
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    raise SystemExit(process(parse_args(argv)))


if __name__ == "__main__":
    main()
