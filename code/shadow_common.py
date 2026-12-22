"""Shared plumbing for the shadow-bank pipeline stages (train + query).

Stages 4 (`train_shadow_model_lora.py`) and 6 (`query_shadows.py`) both select models
from `config_summary.csv` by `--model_indices`, shard work across GPUs by index stride,
load per-shadow YAML, and write a terminal status file for idempotent cluster restarts.
Those helpers live here so the two stages can't drift apart.

Stdlib + PyYAML only -- deliberately no torch/diffusers import, so callers' `--help` and
all the config/index plumbing run on a CPU-only box.
"""

from __future__ import annotations

import csv
import json
import os
from typing import Any

import yaml

# --------------------------------------------------------------------------- #
# Index selection + config loading                                            #
# --------------------------------------------------------------------------- #

def parse_model_indices(tokens: list[str]) -> list[int]:
    """Expand CLI `--model_indices` tokens into a sorted, de-duplicated index list.

    Accepts bare ints and inclusive ranges, mixed: `0-26`, `0-2 5 7`, `10`.
    """
    out: set[int] = set()
    for tok in tokens:
        tok = tok.strip()
        if not tok:
            continue
        if "-" in tok and not tok.startswith("-"):
            lo_s, hi_s = tok.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if hi < lo:
                raise ValueError(f"Bad range '{tok}': end < start.")
            out.update(range(lo, hi + 1))
        else:
            out.add(int(tok))
    return sorted(out)


def load_summary(summary_path: str) -> dict[int, dict[str, str]]:
    """Read config_summary.csv -> {model_index: row}. Used to map indices -> config_path."""
    if not os.path.isfile(summary_path):
        raise SystemExit(f"Summary not found: {summary_path}")
    rows: dict[int, dict[str, str]] = {}
    with open(summary_path, newline="") as fh:
        for row in csv.DictReader(fh):
            rows[int(row["model_index"])] = row
    if not rows:
        raise SystemExit(f"Summary is empty: {summary_path}")
    return rows


def load_shadow_config(config_path: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load one shadow YAML -> (shadow_dict, training_dict)."""
    with open(config_path) as fh:
        doc = yaml.safe_load(fh)
    if "shadow" not in doc or "training" not in doc:
        raise SystemExit(f"Malformed config (need shadow:/training:): {config_path}")
    return doc["shadow"], doc["training"]


def resolve_config_path(config_path: str, summary_path: str) -> str:
    """`config_path` in the summary is relative to the summary file's directory."""
    if os.path.isabs(config_path):
        return config_path
    return os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(summary_path)),
                                          config_path))


# --------------------------------------------------------------------------- #
# Sharding (each process independent; no DDP)                                 #
# --------------------------------------------------------------------------- #

def get_rank_world() -> tuple[int, int, int]:
    """(rank, world_size, local_rank) from the launcher env. Defaults: single process."""
    rank = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", 0)))
    world = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    return rank, world, local_rank


# --------------------------------------------------------------------------- #
# Status file (idempotency + flag-don't-delete)                               #
#                                                                             #
# `name` is per-stage: "training_status.json" (stage 4), "query_status.json"  #
# (stage 6). A terminal status file (any status) marks the model as already   #
# attempted, so cluster resubmissions skip it.                                #
# --------------------------------------------------------------------------- #

def status_path(out_dir: str, name: str = "status.json") -> str:
    return os.path.join(out_dir, name)


def is_done(out_dir: str, name: str = "status.json") -> bool:
    return os.path.isfile(status_path(out_dir, name))


def write_status(out_dir: str, payload: dict[str, Any], name: str = "status.json") -> None:
    os.makedirs(out_dir, exist_ok=True)
    tmp = status_path(out_dir, name) + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(payload, fh, indent=2)
    os.replace(tmp, status_path(out_dir, name))
