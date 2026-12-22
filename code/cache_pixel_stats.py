"""Cache per-model pixel statistics so prompt-subset experiments never re-read images.

v4 (texture) and v7 (colour) are derived from raw pixels, and nothing caches them: Phase B
of feature extraction calls compute_pixel_stats fresh every run. For the prompt-count sweep
that would mean re-reading 604 MB per model per subset size. This writes the statistics once
-- (P,S,4) texture and (P,S,6) colour, about 61 KB per model -- beside the images.

Encoder-independent by construction, so this runs once and serves dinov2, clip and deit.

CPU only, but I/O bound: run it on a compute node, not the login node.
"""
from __future__ import annotations

import argparse
import os
DATA_ROOT = os.environ.get("HPLEAK_DATA_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root")))
import sys
import time
from typing import Optional

import numpy as np

from feature_extraction import PIXEL_STATS_NAME, compute_pixel_stats
from shadow_common import (get_rank_world, load_shadow_config, load_summary,
                           parse_model_indices, resolve_config_path)

DEFAULT_QUERIES_ROOT = DATA_ROOT + "/queries"
DEFAULT_SUMMARY = "config_summary.csv"


def cache_one(queries_dir: str, force: bool) -> str:
    """Write pixel_stats.npz for one model. Returns a one-line status string."""
    out_path = os.path.join(queries_dir, PIXEL_STATS_NAME)
    if os.path.isfile(out_path) and not force:
        return "skip (cached)"
    img_path = os.path.join(queries_dir, "images.npy")
    if not os.path.isfile(img_path):
        return f"MISSING {img_path}"

    started = time.time()
    images = np.load(img_path, mmap_mode="r")
    tex, col = compute_pixel_stats(np.asarray(images))
    tmp = out_path + ".tmp.npz"
    np.savez(tmp, tex=tex, col=col)
    os.replace(tmp, out_path)          # atomic: a killed job never leaves a partial cache
    return f"ok ({time.time() - started:.1f}s, tex{tex.shape} col{col.shape})"


def main(argv: Optional[list[str]] = None) -> None:
    args = _parse_args(argv)
    rank, world, _ = get_rank_world()  # returns (rank, world_size, local_rank)
    summary = load_summary(args.config_summary)
    indices = parse_model_indices(args.model_indices)[rank::world]

    failures = 0
    for idx in indices:
        row = summary[idx]
        cfg = resolve_config_path(row["config_path"], args.config_summary)
        shadow, _ = load_shadow_config(cfg)
        qdir = os.path.join(args.queries_root, shadow["bank"], shadow["run_name"])
        msg = cache_one(qdir, args.force)
        if msg.startswith("MISSING"):
            failures += 1
        print(f"[rank{rank}] idx {idx} {shadow['run_name']}: {msg}", flush=True)

    if failures:
        print(f"[rank{rank}] {failures} model(s) had no images.npy", file=sys.stderr)
        sys.exit(1)


def _parse_args(argv):
    p = argparse.ArgumentParser(description="Cache per-model pixel statistics.")
    p.add_argument("--model_indices", nargs="+", required=True)
    p.add_argument("--config-summary", default=DEFAULT_SUMMARY)
    p.add_argument("--queries-root", default=DEFAULT_QUERIES_ROOT)
    p.add_argument("--force", action="store_true", help="Recompute an existing cache.")
    return p.parse_args(argv)


if __name__ == "__main__":
    main()
