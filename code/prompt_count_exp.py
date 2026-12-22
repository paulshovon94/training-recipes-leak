"""Prompt-count sweep (E17): the real black-box query budget.

E5 (query_count_exp.py) varies images per prompt while holding all 96 prompts. Fixing
m=1 and varying the number of prompts instead makes the x-axis the literal number of API
calls an attacker issues: 8, 16, 24, 48, 96.

Subsets are drawn at the level of BASE-PROMPT GROUPS -- one parent plus its three
perturbation children -- never at the level of individual prompts. v3 is defined as a
seed-matched parent-to-child distance, so an orphaned child would leave parent_row unset and
quietly degenerate 14 of the 78 features while everything downstream still ran. Group-level
sampling also lands exactly on the requested sizes, since 2/4/6/12/24 groups are 8/16/24/48/96
prompts. `row_meta` is REBUILT from each subset's prompt ids (not sliced from the full-suite
row_meta), so parent_row indices point inside the subset rather than out of range or, worse,
at the wrong row.

Within a replicate the SAME prompt ids are used for every shadow and every victim: the seed
that picks a subset is a function of (Q, replicate) only, never of run_name, because the
experiment represents an attacker issuing one fixed probe set -- not one who re-randomises
their probes per victim.

Below three groups, full in/near/out domain coverage is impossible (pigeonhole on 3 domains)
and the per-domain entries of v1/v2/v5/v6 for a missing domain collapse to zeros. That is
expected, not a bug, but it is recorded in the status file (domains_present /
domain_coverage_complete) rather than left silent, so the Q=8 point on the curve can be
annotated honestly.

CPU only. Reads cached embeddings/v5align and the cached pixel statistics
(cache_pixel_stats.py -- see PIXEL_STATS_NAME / load_pixel_stats); never re-reads images.npy.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import warnings
from typing import Any, Optional

import numpy as np

from feature_extraction import (
    DEFAULT_OUTPUT_ROOT, DEFAULT_PROBE_SUITE, DEFAULT_QUERIES_ROOT, DEFAULT_SUMMARY,
    STATUS_NAME, build_row_meta, compute_features, load_pixel_stats, load_probe_map,
)
from shadow_common import (
    get_rank_world, is_done, load_shadow_config, load_summary, parse_model_indices,
    resolve_config_path, write_status,
)

DOMAINS = ["in", "near", "out"]
V2_BLOCK = "v2"
ROWS_PER_GROUP = 4                     # 1 base + 3 perturbation children


# --------------------------------------------------------------------------- #
# Pure selection logic (unit-tested; no torch, no disk I/O)                   #
# --------------------------------------------------------------------------- #

def group_rows(row_meta: list[dict]) -> dict[str, list[int]]:
    """Base prompt id -> [its own row] + [its children's rows], in row order."""
    groups: dict[str, list[int]] = {}
    for i, r in enumerate(row_meta):
        if r["role"] == "base":
            groups.setdefault(r["prompt_id"], []).insert(0, i)
        else:
            parent_row = r["parent_row"]
            if parent_row is None:
                continue
            groups.setdefault(row_meta[parent_row]["prompt_id"], []).append(i)
    return groups


def select_groups(groups: dict[str, list[int]], row_meta: list[dict],
                   n_groups: int, rng: np.random.Generator) -> list[int]:
    """Pick `n_groups` whole groups, spread across in/near/out as evenly as arity allows.

    Below 3 groups, full domain coverage is impossible; the caller records that (see
    `domain_coverage`) rather than treating it as an error, because the per-domain entries
    of v1/v2/v5/v6 for a missing domain collapse to zeros rather than raising.
    """
    if n_groups > len(groups):
        raise ValueError(f"requested {n_groups} groups but only {len(groups)} groups exist")

    by_domain: dict[str, list[str]] = {d: [] for d in DOMAINS}
    for parent, rows in groups.items():
        by_domain[row_meta[rows[0]]["category"]].append(parent)
    for d in DOMAINS:
        by_domain[d] = sorted(by_domain[d])
        rng.shuffle(by_domain[d])

    picked: list[str] = []
    # round-robin across domains so the split stays as even as the count allows, and rotate
    # the starting domain so the 8-query point is not always in-domain heavy
    order = list(DOMAINS)
    rng.shuffle(order)
    while len(picked) < n_groups:
        progressed = False
        for d in order:
            if len(picked) == n_groups:
                break
            if by_domain[d]:
                picked.append(by_domain[d].pop())
                progressed = True
        if not progressed:
            break

    rows: list[int] = []
    for parent in picked:
        rows.extend(groups[parent])
    return sorted(rows)


def domain_coverage(row_meta: list[dict], sel: list[int]) -> tuple[list[str], bool]:
    """Which of in/near/out are present in `sel`, and whether all three are."""
    domains = sorted({row_meta[i]["category"] for i in sel})
    return domains, domains == sorted(DOMAINS)


def subset_seed(seed: int, q: int, rep: int) -> np.random.Generator:
    """RNG for one (Q, replicate) subset draw. Deliberately takes no model identity --
    every shadow and every victim in a replicate must see the identical probe subset."""
    return np.random.default_rng(seed * 100_000 + q * 100 + rep)


def features_at_prompts(emb: np.ndarray, base_emb: np.ndarray, v5align: np.ndarray,
                         tex: np.ndarray, col: np.ndarray, prompt_ids: list[str],
                         pmap: dict[str, dict], sel: list[int], m: int = 1,
                         ) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """78-dim vector from a prompt subset at m images per prompt.

    row_meta is REBUILT from the subset's prompt ids, so parent_row indices point inside the
    subset. Passing the full-suite row_meta alongside sliced arrays would index out of range
    or, worse, silently pair a child with the wrong parent.
    """
    sub_ids = [prompt_ids[i] for i in sel]
    sub_meta = build_row_meta(sub_ids, pmap)
    seeds = np.arange(m)
    single = m == 1
    with warnings.catch_warnings():
        if single:
            warnings.simplefilter("ignore", RuntimeWarning)
        with np.errstate(invalid="ignore" if single else "warn"):
            return compute_features(
                emb[np.ix_(sel, seeds)], base_emb[np.ix_(sel, seeds)],
                v5align[np.ix_(sel, seeds)], None, sub_meta,
                pixel_stats=(tex[np.ix_(sel, seeds)], col[np.ix_(sel, seeds)]),
            )


def zero_v2(vec: np.ndarray, names: list[dict]) -> int:
    """At m=1 diversity across seeds is undefined; zero those columns (as query_count_exp)."""
    cols = [n["index"] for n in names if n["block"] == V2_BLOCK]
    vec[cols] = 0.0
    return len(cols)


# --------------------------------------------------------------------------- #
# Per-model driver (cluster-only: needs cached embeddings/pixel stats on disk) #
# --------------------------------------------------------------------------- #

def _out_dir(args, q: int, rep: int, bank: str, run_name: str) -> str:
    return os.path.join(args.output_root, f"{args.encoder}_q{q}_r{rep}", bank, run_name)


def _write_feature_names(args, q: int, rep: int, names: list[dict]) -> None:
    """Mirror stage 7's per-encoder feature_names.json into each per-(Q,rep) tree (once).

    Every shard races to write this one shared file, so the temp must be unique per writer
    (mkstemp, not a shared `path + ".tmp"`), and os.replace is atomic; the payload is
    identical across shards so a last-writer-wins overwrite is harmless. Mirrors
    query_count_exp._write_feature_names.
    """
    path = os.path.join(args.output_root, f"{args.encoder}_q{q}_r{rep}", "feature_names.json")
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
        os.unlink(tmp)
        raise


def process_model(idx: int, row, args, pmap, probe_hash: str, rank: int) -> Optional[str]:
    cfg = resolve_config_path(row["config_path"], args.config_summary)
    shadow, _ = load_shadow_config(cfg)
    bank, run_name = shadow["bank"], shadow["run_name"]

    src = os.path.join(args.features_root, args.encoder, bank, run_name)
    qdir = os.path.join(args.queries_root, bank, run_name)
    base_emb_path = os.path.join(args.features_root, args.encoder, "base", "embeddings.npy")

    for p in (os.path.join(src, "embeddings.npy"), os.path.join(src, "v5align.npy"),
              base_emb_path):
        if not os.path.isfile(p):
            return f"missing {p} (run stage 7 for --encoder {args.encoder} first)"

    cached = load_pixel_stats(qdir)
    if cached is None:
        return f"missing pixel stats in {qdir} (run cache_pixel_stats.py first)"
    tex, col = cached

    index = json.load(open(os.path.join(qdir, "index.json")))
    if probe_hash and index.get("probe_suite_hash") != probe_hash:
        return (f"probe_suite_hash mismatch: index={index.get('probe_suite_hash')} "
                f"!= suite={probe_hash}")

    emb = np.load(src + "/embeddings.npy")
    base_emb = np.load(base_emb_path)
    v5align = np.load(src + "/v5align.npy")
    prompt_ids = index["prompt_ids"]
    row_meta = build_row_meta(prompt_ids, pmap)
    groups = group_rows(row_meta)

    for q in args.prompt_counts:
        if q % ROWS_PER_GROUP != 0:
            return f"--prompt-counts entry {q} is not a multiple of {ROWS_PER_GROUP}"
        n_groups = q // ROWS_PER_GROUP
        n_reps = args.replicates if q < len(prompt_ids) else 1   # Q=96 is the full suite
        for rep in range(n_reps):
            out_dir = _out_dir(args, q, rep, bank, run_name)
            if is_done(out_dir, STATUS_NAME) and not args.force:
                continue

            rng = subset_seed(args.seed, q, rep)
            sel = select_groups(groups, row_meta, n_groups, rng)
            vec, names = features_at_prompts(emb, base_emb, v5align, tex, col,
                                              prompt_ids, pmap, sel, m=args.m)
            n_zeroed = zero_v2(vec, names) if args.m == 1 else 0
            if not np.all(np.isfinite(vec)):
                bad = [names[i] for i in np.where(~np.isfinite(vec))[0]]
                return f"non-finite features at Q={q} rep={rep}: {bad[:3]}"

            domains, complete = domain_coverage(row_meta, sel)
            os.makedirs(out_dir, exist_ok=True)
            np.save(os.path.join(out_dir, "features.npy"), vec)
            _write_feature_names(args, q, rep, names)
            write_status(out_dir, {
                "run_name": run_name, "bank": bank, "model_index": idx,
                "status": "complete", "encoder": args.encoder,
                "prompt_count": q, "n_groups": n_groups, "replicate": rep, "m": args.m,
                "prompt_ids": [prompt_ids[i] for i in sel],
                "domains_present": domains,
                "domain_coverage_complete": complete,
                "v2_undefined": bool(n_zeroed), "v2_columns_zeroed": n_zeroed,
                "probe_suite_hash": index.get("probe_suite_hash", ""),
                "num_features": int(vec.shape[0]),
                "source_features": src, "rank": rank,
            }, STATUS_NAME)
    return None


# --------------------------------------------------------------------------- #
# CLI                                                                         #
# --------------------------------------------------------------------------- #

def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prompt-count / query-budget sweep (E17).")
    p.add_argument("--model_indices", nargs="+", required=True)
    p.add_argument("--encoder", default="dinov2")
    p.add_argument("--config-summary", default=DEFAULT_SUMMARY)
    p.add_argument("--queries-root", default=DEFAULT_QUERIES_ROOT)
    p.add_argument("--features-root", default=DEFAULT_OUTPUT_ROOT)
    p.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT)
    p.add_argument("--probe-suite", default=DEFAULT_PROBE_SUITE)
    p.add_argument("--prompt-counts", nargs="+", type=int, default=[8, 16, 24, 48, 96],
                    dest="prompt_counts")
    p.add_argument("--replicates", type=int, default=20,
                    help="Stratified prompt subsets per Q. Q=96 is the complete suite, so "
                         "it runs once regardless.")
    p.add_argument("--m", type=int, default=1, help="Images per prompt. Fixed at 1: this "
                                                      "experiment varies prompts, not images.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--force", action="store_true", help="Recompute completed (Q, rep) cells.")
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    args = _parse_args(argv)
    rank, world, _ = get_rank_world()   # returns (rank, world_size, local_rank)
    pmap, probe_hash = load_probe_map(args.probe_suite)
    summary = load_summary(args.config_summary)
    indices = parse_model_indices(args.model_indices)[rank::world]
    print(f"[rank{rank}/{world}] encoder={args.encoder} Q={args.prompt_counts}; "
          f"{len(indices)} models", flush=True)

    errors: list[tuple[int, str]] = []
    for idx in indices:
        try:
            err = process_model(idx, summary[idx], args, pmap, probe_hash, rank)
        except Exception as exc:                                  # keep the sweep going
            err = f"{type(exc).__name__}: {exc}"
        if err:
            errors.append((idx, err))
            print(f"[rank{rank}] idx {idx} ERRORED: {err}", file=sys.stderr, flush=True)

    print(f"[rank{rank}] done: {len(indices) - len(errors)}/{len(indices)} models", flush=True)
    if errors:
        print(f"[rank{rank}] {len(errors)} errored: {errors[:5]}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
