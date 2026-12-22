"""Query-count sweep: how many images per prompt does the attacker actually need?

Stage 7 queried every shadow with m = 8 seeded images per prompt and cached, per model:

    <features_root>/<encoder>/<bank>/<run>/embeddings.npy   (P, S, D) L2-normalized
    <features_root>/<encoder>/<bank>/<run>/v5align.npy      (P, S)    CLIP text-image cos
    <queries_root>/<bank>/<run>/images.npy                  (P, S, H, W, 3) uint8

Every feature block is an aggregate over the seed axis S, so a smaller query budget is a
slice of what is already on disk -- no shadow retraining, no image generation and no
re-embedding. This script slices the seed axis to m, recomputes the 78-dim vector, and
writes a parallel feature tree per m:

    <features_root>/<encoder>_m<m>/<bank>/<run>/features.npy
    <features_root>/<encoder>_m<m>/feature_names.json

which create_dataloader.py and experiment.py then consume unchanged via
`--encoder <encoder>_m<m>`.

The pixel pass (v4 texture, v7 color) is the expensive part and is independent per image,
so it is computed ONCE per model at full S and sliced per m -- the whole sweep costs about
one m=8 extraction, not one per m.

  m = 1 caveat: v2 (output diversity) is the mean pairwise distance across seeds and is
  undefined for a single sample. At m=1 its 8 columns are written as 0.0 and the status
  file records v2_undefined=true, so the m=1 point is "everything except diversity"
  rather than a silent NaN. Compare it against a --blocks run that drops v2 if you want a
  like-for-like curve.

Usage (CPU-only; shard with --shard/--num-shards or run under srun/torchrun):

    python query_count_exp.py --encoder dinov2 --m 1 2 4 8 --model-indices 0-593
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
import warnings
from typing import Any, Optional

import numpy as np

from feature_extraction import (
    DEFAULT_OUTPUT_ROOT, DEFAULT_PROBE_SUITE, DEFAULT_QUERIES_ROOT, DEFAULT_SUMMARY,
    STATUS_NAME, build_row_meta, compute_features, compute_pixel_stats, load_probe_map,
)
from shadow_common import (
    get_rank_world, is_done, load_shadow_config, load_summary, parse_model_indices,
    resolve_config_path, write_status,
)

V2_BLOCK = "v2"


# --------------------------------------------------------------------------- #
# Seed selection                                                              #
# --------------------------------------------------------------------------- #

def seed_indices(m: int, total: int, mode: str, seed: int, run_name: str) -> np.ndarray:
    """Which m of the S generated seeds to keep.

    'first' (default) takes seeds 0..m-1 -- deterministic, identical across models, and
    consistent with the fixed seed set the probe suite was generated with. 'random' draws
    a per-model subset (seeded by run_name) to check the curve is not an artifact of one
    particular seed prefix.
    """
    if m > total:
        raise ValueError(f"m={m} exceeds the {total} generated seeds")
    if mode == "first":
        return np.arange(m)
    # Not hash(): Python salts str hashing per process (PYTHONHASHSEED), so hash()
    # would hand the same model a different subset on every run -- the opposite of
    # the "seeded by run_name" reproducibility this mode promises. blake2b is stable
    # across processes and machines.
    digest = hashlib.blake2b(f"{seed}:{run_name}".encode(), digest_size=8).digest()
    rng = np.random.default_rng(int.from_bytes(digest, "big") % (2 ** 32))
    return np.sort(rng.choice(total, size=m, replace=False))


def features_at_m(emb: np.ndarray, base_emb: np.ndarray, v5align: np.ndarray,
                  tex: np.ndarray, col: np.ndarray, row_meta: list[dict],
                  sel: np.ndarray) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """78-dim vector from the seed-subset `sel` of the cached per-model arrays.

    At len(sel) == 1 the v2 pairwise-distance mean is taken over an empty set and numpy
    warns before yielding NaN. That is expected and handled by the caller (zero_v2), so
    the warning is silenced here rather than repeated once per model.
    """
    single = len(sel) == 1
    with warnings.catch_warnings():
        if single:
            warnings.simplefilter("ignore", RuntimeWarning)
        with np.errstate(invalid="ignore" if single else "warn"):
            return compute_features(
                emb[:, sel], base_emb[:, sel], v5align[:, sel], None, row_meta,
                pixel_stats=(tex[:, sel], col[:, sel]),
            )


def zero_v2(vec: np.ndarray, names: list[dict]) -> int:
    """Zero the v2 columns (m=1: diversity across seeds is undefined). Returns the count."""
    cols = [n["index"] for n in names if n["block"] == V2_BLOCK]
    vec[cols] = 0.0
    return len(cols)


# --------------------------------------------------------------------------- #
# Per-model driver                                                            #
# --------------------------------------------------------------------------- #

def process_model(idx: int, row, args, pmap, probe_hash: str, rank: int) -> Optional[str]:
    """Write features.npy for every requested m. Returns an error string, or None on success."""
    cfg = resolve_config_path(row["config_path"], args.config_summary)
    shadow, _ = load_shadow_config(cfg)
    bank, run_name = shadow["bank"], shadow["run_name"]

    src_dir = os.path.join(args.features_root, args.encoder, bank, run_name)
    q_dir = os.path.join(args.queries_root, bank, run_name)
    emb_path = os.path.join(src_dir, "embeddings.npy")
    v5_path = os.path.join(src_dir, "v5align.npy")
    img_path = os.path.join(q_dir, "images.npy")
    base_path = os.path.join(args.features_root, args.encoder, "base", "embeddings.npy")

    for p in (emb_path, v5_path, base_path):
        if not os.path.isfile(p):
            return f"missing {p} (run stage 7 for --encoder {args.encoder} first)"
    if not os.path.isfile(img_path):
        return f"missing {img_path} (v4/v7 need the raw images; see --skip-pixel-blocks)"

    todo = [m for m in args.m
            if args.force or not is_done(_out_dir(args, m, bank, run_name), STATUS_NAME)]
    if not todo:
        print(f"[rank{rank}] skip idx {idx} ({run_name}): all m complete.", flush=True)
        return None

    started = time.time()
    index = json.load(open(os.path.join(q_dir, "index.json")))
    if probe_hash and index.get("probe_suite_hash") != probe_hash:
        return (f"probe_suite_hash mismatch: index={index.get('probe_suite_hash')} "
                f"!= suite={probe_hash}")
    row_meta = build_row_meta(index["prompt_ids"], pmap)

    emb = np.load(emb_path)
    base_emb = np.load(base_path)
    v5align = np.load(v5_path)
    if not (emb.shape[:2] == base_emb.shape[:2] == v5align.shape[:2]):
        return (f"seed-axis mismatch: emb{emb.shape[:2]} base{base_emb.shape[:2]} "
                f"v5{v5align.shape[:2]}")
    total_seeds = emb.shape[1]

    # one pixel pass at full S; every m slices it
    images = np.load(img_path, mmap_mode="r")
    if images.shape[:2] != emb.shape[:2]:
        return f"images{images.shape[:2]} do not match embeddings{emb.shape[:2]}"
    tex, col = compute_pixel_stats(np.asarray(images))

    for m in todo:
        sel = seed_indices(m, total_seeds, args.seed_subset, args.seed, run_name)
        vec, names = features_at_m(emb, base_emb, v5align, tex, col, row_meta, sel)
        n_zeroed = zero_v2(vec, names) if m == 1 else 0
        if not np.all(np.isfinite(vec)):
            bad = [names[i] for i in np.where(~np.isfinite(vec))[0]]
            return f"non-finite features at m={m}: {bad[:3]}"

        out_dir = _out_dir(args, m, bank, run_name)
        os.makedirs(out_dir, exist_ok=True)
        np.save(os.path.join(out_dir, "features.npy"), vec)
        _write_feature_names(args, m, names)
        write_status(out_dir, {
            "run_name": run_name, "bank": bank, "model_index": idx, "status": "complete",
            "encoder": args.encoder, "m": m, "seeds_used": [int(s) for s in sel],
            "seeds_available": int(total_seeds), "seed_subset": args.seed_subset,
            "num_features": int(vec.shape[0]),
            "v2_undefined": bool(n_zeroed), "v2_columns_zeroed": n_zeroed,
            "probe_suite_hash": index.get("probe_suite_hash", ""),
            "source_features": src_dir, "rank": rank,
        }, STATUS_NAME)

    print(f"[rank{rank}] {run_name} -> m={todo} ({round(time.time() - started, 1)}s)",
          flush=True)
    return None


def _out_dir(args, m: int, bank: str, run_name: str) -> str:
    return os.path.join(args.features_root, f"{args.encoder}_m{m}", bank, run_name)


def _write_feature_names(args, m: int, names: list[dict]) -> None:
    """Mirror stage 7's per-encoder feature_names.json into the per-m tree (once).

    Every shard races to write this one shared file, so the temp must be unique per
    writer: with a shared `path + ".tmp"` two shards both pass the isfile check, both
    write the same temp, and the first os.replace renames it out from under the second,
    which then dies with FileNotFoundError. mkstemp gives a name unique across processes
    AND threads (a pid-based name does not). os.replace is atomic and the payload is
    identical across shards, so a last-writer-wins overwrite is harmless.
    """
    path = os.path.join(args.features_root, f"{args.encoder}_m{m}", "feature_names.json")
    if os.path.isfile(path):
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix="feature_names.",
                               suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(json.dumps(names, indent=2, sort_keys=True))
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)                      # never leave a stray temp behind
        raise


# --------------------------------------------------------------------------- #
# CLI                                                                         #
# --------------------------------------------------------------------------- #

def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Query-count (m) sweep over cached embeddings -- no GPU, no regeneration.")
    p.add_argument("--encoder", default="dinov2", help="Source feature tree to slice.")
    p.add_argument("--m", type=int, nargs="+", default=[1, 2, 4, 8],
                   help="Query budgets to emit (default: 1 2 4 8).")
    p.add_argument("--model-indices", nargs="+", default=["0-593"])
    p.add_argument("--features-root", default=DEFAULT_OUTPUT_ROOT)
    p.add_argument("--queries-root", default=DEFAULT_QUERIES_ROOT)
    p.add_argument("--probe-suite", default=DEFAULT_PROBE_SUITE)
    p.add_argument("--config-summary", default=DEFAULT_SUMMARY)
    p.add_argument("--seed-subset", choices=["first", "random"], default="first")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--shard", type=int, default=None,
                   help="Shard id for manual sharding (default: derived from rank/world).")
    p.add_argument("--num-shards", type=int, default=None)
    p.add_argument("--force", action="store_true", help="Recompute completed models.")
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    indices = parse_model_indices(args.model_indices)
    summary = load_summary(args.config_summary)
    missing = [i for i in indices if i not in summary]
    if missing:
        raise SystemExit(f"Indices not in summary {args.config_summary}: {missing}")
    pmap, probe_hash = load_probe_map(args.probe_suite)

    rank, world, _ = get_rank_world()
    if args.shard is not None or args.num_shards is not None:
        if args.shard is None or args.num_shards is None:
            raise SystemExit("--shard and --num-shards must be given together.")
        rank, world = args.shard, args.num_shards
    mine = indices[rank::world]
    print(f"[rank{rank}/{world}] encoder={args.encoder} m={args.m}; "
          f"{len(mine)}/{len(indices)} models", flush=True)

    errors: list[tuple[int, str]] = []
    for idx in mine:
        try:
            err = process_model(idx, summary[idx], args, pmap, probe_hash, rank)
        except Exception as exc:                                  # keep the sweep going
            err = f"{type(exc).__name__}: {exc}"
        if err:
            errors.append((idx, err))
            print(f"[rank{rank}] idx {idx} ERRORED: {err}", file=sys.stderr, flush=True)

    print(f"[rank{rank}] done: {len(mine) - len(errors)}/{len(mine)} models", flush=True)
    if errors:
        print(f"[rank{rank}] {len(errors)} errored: {errors[:5]}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
