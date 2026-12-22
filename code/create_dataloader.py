"""Stage 8 of the hyperparameter-stealing pipeline: build the attack dataloader.

Aggregates the Stage-7 per-model feature vectors into a single table -- one row per model --
joined with integer-encoded hyperparameter labels, a reproducible train/test split, and a
LoRA-applicability mask. This is the table the Stage-9 attack classifier and the RF/XGB
baselines consume.

Design (see the design notes):
  * Labels are joined from config_summary.csv by model_index (authoritative), NOT parsed
    from run_name.
  * Each head is encoded as an integer class index; label_mappings.json carries the
    value<->index maps (one-hot is trivially derivable).
  * All 8 heads are emitted plus a lora_applicable mask (1 for LoRA, 0 for future full-FT);
    constant Bank-0 heads degenerate to a single class -- a stable schema that grows in
    Bank 1.
  * A deterministic seeded `split` column (model-level, stratified by lora_rank, 80/20) is
    written so the NN and baselines share one reproducible split. Stage 9 may ignore it for
    k-fold CV.
  * Features are written RAW; Stage 9 standardizes per-split (fit on train) to avoid
    train/test leakage.

Lightweight: pandas/numpy/stdlib, no torch/GPU. Encoder-parameterized (features live under
features/<encoder>/), so each encoder variant gets its own dataloader.
"""

from __future__ import annotations

import argparse
import json
import os
DATA_ROOT = os.environ.get("HPLEAK_DATA_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root")))
import random
import sys
from typing import Any, Optional

import numpy as np
import pandas as pd

from shadow_common import load_summary

# Heads in canonical order. Numeric heads sort numerically; categorical sort lexically.
HEADS = [
    "fine_tune_method", "learning_rate", "batch_size", "fine_tune_steps",
    "lora_rank", "lora_alpha", "lora_dropout", "optimizer",
]
NUMERIC_HEADS = {"learning_rate", "batch_size", "fine_tune_steps",
                 "lora_rank", "lora_alpha", "lora_dropout"}
LORA_HEADS = ["lora_rank", "lora_alpha", "lora_dropout"]
N_FEATURES = 78

# Reserved class index for a label value absent from a reused mapping -- an off-grid
# victim (bank11/bank12). Distinct from the LoRA N/A index (len(v2i)), which means "this
# head does not apply to this model"; -1 means "this head applies but its value is not a
# class the attacker trained on". Rows carrying -1 are excluded from training and scoring.
OFFGRID_CLASS = -1

DEFAULT_FEATURES_ROOT = DATA_ROOT + "/features"
DEFAULT_SHADOWS_ROOT = DATA_ROOT + "/shadows"
DEFAULT_SUMMARY = "config_summary.csv"
FEATURE_STATUS = "feature_status.json"
TRAIN_STATUS = "training_status.json"
ADAPTER_STATS = "adapter_stats.json"

# Per-model training-side columns, emitted between `split` and the y_* block. Not features:
# attack_eval reads feature columns by name from label_mappings, so these are inert unless a
# analysis asks for them. `mean_loss` is deliberately absent -- across all 540 shadows it spans
# only 0.0517-0.0570, too narrow to carry information.
CONV_COLS = ["conv_final_loss", "conv_clip_score", "conv_adapter_b_norm"]


# --------------------------------------------------------------------------- #
# Feature-name slugs                                                          #
# --------------------------------------------------------------------------- #

def _slug(entry: dict[str, Any]) -> str:
    """Unique, readable column name from a feature_names entry:
    block + (pixel_stat?) + (pert_type?) + (domain?) + stat."""
    parts = [entry["block"]]
    for key in ("pixel_stat", "pert_type", "domain"):
        val = entry.get(key)
        if val is not None:
            parts.append(str(val))
    parts.append(entry["stat"])
    return "_".join(parts)


def load_feature_slugs(enc_dir: str) -> list[str]:
    """Read feature_names.json -> ordered unique column slugs (asserts 78 unique)."""
    path = os.path.join(enc_dir, "feature_names.json")
    if not os.path.isfile(path):
        raise SystemExit(f"feature_names.json not found: {path} (run stage 7 first).")
    with open(path) as fh:
        names = json.load(fh)
    # honor the explicit column index if present, else file order
    names = sorted(names, key=lambda e: e.get("index", 0))
    slugs = [_slug(e) for e in names]
    if len(slugs) != N_FEATURES:
        raise SystemExit(f"expected {N_FEATURES} feature names, got {len(slugs)}.")
    if len(set(slugs)) != len(slugs):
        dupes = [s for s in slugs if slugs.count(s) > 1]
        raise SystemExit(f"non-unique feature slugs: {sorted(set(dupes))}")
    return slugs


# --------------------------------------------------------------------------- #
# Collect per-model features + labels                                         #
# --------------------------------------------------------------------------- #

def _coerce(head: str, raw: str) -> Any:
    """Normalize a raw label string for stable ordering/keys."""
    if head in NUMERIC_HEADS:
        return float(raw)
    return str(raw)


def parse_exclusions(tokens: Optional[list[str]]) -> dict[str, set[str]]:
    """['optimizer=sgd', 'bank=bank2'] -> {'optimizer': {'sgd'}}. Values compared as strings."""
    out: dict[str, set[str]] = {}
    for tok in tokens or []:
        if "=" not in tok:
            raise SystemExit(f"--exclude-label expects HEAD=VALUE, got {tok!r}")
        head, value = tok.split("=", 1)
        if head not in HEADS:
            raise SystemExit(f"--exclude-label: unknown head {head!r}; known: {HEADS}")
        out.setdefault(head, set()).add(value)
    return out


def read_convergence(shadows_root: Optional[str], bank: str, run_name: str) -> dict[str, float]:
    """Per-model training-side signals, joined from the shadow run directory.

    `conv_adapter_b_norm` is the important one: LoRA initialises B to zero, so ||B|| == 0 means
    the adapter never moved and the "shadow" is the base checkpoint. Missing files and the
    NaN/absent loss fields of diverged and errored runs all degrade to NaN rather than raising,
    so a partially-populated bank still builds.
    """
    nan = float("nan")
    out = {"conv_final_loss": nan, "conv_clip_score": nan, "conv_adapter_b_norm": nan}
    if not shadows_root:
        return out
    sdir = os.path.join(shadows_root, bank, run_name)
    try:
        with open(os.path.join(sdir, TRAIN_STATUS)) as fh:
            st = json.load(fh)
        for key, src in (("conv_final_loss", "final_loss"), ("conv_clip_score", "clip_score")):
            v = st.get(src)
            out[key] = float(v) if isinstance(v, (int, float)) else nan
    except (OSError, ValueError):
        pass
    try:
        with open(os.path.join(sdir, ADAPTER_STATS)) as fh:
            v = json.load(fh).get("b_norm")
        out["conv_adapter_b_norm"] = float(v) if isinstance(v, (int, float)) else nan
    except (OSError, ValueError):
        pass
    return out


def collect_models(enc_dir: str, banks: Optional[list[str]], summary: dict[int, dict],
                   exclude: Optional[dict[str, set[str]]] = None,
                   shadows_root: Optional[str] = None,
                   ) -> tuple[list[dict], list[dict]]:
    """Gather complete models. Returns (rows, dropped). Each row carries ids, raw label
    values, per-model convergence signals, and the 78-d feature vector."""
    rows: list[dict] = []
    dropped: list[dict] = []
    exclude = exclude or {}
    for idx in sorted(summary):
        meta = summary[idx]
        bank = meta["bank"]
        if banks is not None and bank not in banks:
            continue
        # Label-level exclusion, e.g. --exclude-label optimizer=sgd to drop a bank's untrained
        # half. Compared as raw strings, before _coerce, so the CLI matches config_summary.csv.
        hit = next((f"{h}={meta[h]}" for h, vals in exclude.items() if str(meta[h]) in vals), None)
        if hit:
            dropped.append({"model_index": idx, "reason": f"excluded {hit}"}); continue
        run_name = meta["run_name"]
        mdir = os.path.join(enc_dir, bank, run_name)
        status_path = os.path.join(mdir, FEATURE_STATUS)
        feat_path = os.path.join(mdir, "features.npy")
        if not os.path.isfile(status_path):
            dropped.append({"model_index": idx, "reason": "no feature_status"}); continue
        with open(status_path) as fh:
            fstatus = json.load(fh)
        if fstatus.get("status") != "complete":
            dropped.append({"model_index": idx, "reason": f"status={fstatus.get('status')}"})
            continue
        if not os.path.isfile(feat_path):
            dropped.append({"model_index": idx, "reason": "no features.npy"}); continue
        vec = np.load(feat_path)
        if vec.shape != (N_FEATURES,):
            dropped.append({"model_index": idx, "reason": f"bad shape {vec.shape}"}); continue
        rows.append({
            "model_index": idx, "bank": bank, "run_name": run_name,
            "labels": {h: _coerce(h, meta[h]) for h in HEADS},
            "probe_suite_hash": fstatus.get("probe_suite_hash", ""),
            "convergence": read_convergence(shadows_root, bank, run_name),
            "features": vec.astype(np.float64),
        })
    return rows, dropped


# --------------------------------------------------------------------------- #
# Label mappings + split                                                       #
# --------------------------------------------------------------------------- #

def build_label_mappings(rows: list[dict]) -> dict[str, dict]:
    """Per head: ordered class list (numeric heads numeric-sorted) + value->index.

    For the LoRA-only heads, the class list is built from LoRA models alone: full-fine-tune
    shadows (Bank 2) carry sentinel rank/alpha/dropout values that must not become real
    classes -- those models are assigned the reserved N/A index in build_dataframe."""
    heads: dict[str, dict] = {}
    for h in HEADS:
        values = sorted({
            r["labels"][h] for r in rows
            if h not in LORA_HEADS or r["labels"]["fine_tune_method"] == "lora"
        })
        v2i = {v: i for i, v in enumerate(values)}
        heads[h] = {"classes": values, "value_to_index": {str(v): i for v, i in v2i.items()}}
    return heads


def load_reused_mappings(path: str) -> dict[str, dict]:
    """Load an existing label_mappings.json and return its per-head block.

    Off-grid victim banks must be labelled against the ATTACKER's mapping, never their own:
    deriving a fresh mapping from bank11 would make lora_rank a nine-class head, silently
    invalidating the three-class attack and every experiment sharing the file.
    """
    with open(path) as fh:
        payload = json.load(fh)
    heads = payload.get("heads")
    if not heads:
        raise SystemExit(f"--reuse-mappings: no 'heads' block in {path}")
    missing = [h for h in HEADS if h not in heads]
    if missing:
        raise SystemExit(f"--reuse-mappings: {path} is missing heads {missing}")
    return heads


def assign_split(rows: list[dict], stratify_by: str, test_frac: float, seed: int
                 ) -> dict[int, str]:
    """Deterministic model-level split, stratified by one head. Within each stratum a
    seeded shuffle assigns round(test_frac*n) to test."""
    if stratify_by not in HEADS:
        raise SystemExit(f"--stratify-by '{stratify_by}' not a head: {HEADS}")
    groups: dict[Any, list[int]] = {}
    for r in rows:
        groups.setdefault(r["labels"][stratify_by], []).append(r["model_index"])
    rng = random.Random(seed)
    split: dict[int, str] = {}
    for value in sorted(groups):
        members = sorted(groups[value])
        rng.shuffle(members)
        n_test = round(test_frac * len(members))
        for j, mi in enumerate(members):
            split[mi] = "test" if j < n_test else "train"
    return split


# --------------------------------------------------------------------------- #
# Assemble + write                                                             #
# --------------------------------------------------------------------------- #

def build_dataframe(rows: list[dict], mappings: dict, slugs: list[str],
                    split: dict[int, str]) -> pd.DataFrame:
    records = []
    for r in rows:
        method = r["labels"]["fine_tune_method"]
        lora_applicable = int(method == "lora")
        rec: dict[str, Any] = {
            "model_index": r["model_index"], "bank": r["bank"], "run_name": r["run_name"],
            "lora_applicable": lora_applicable, "split": split[r["model_index"]],
        }
        conv = r.get("convergence") or {}
        for c in CONV_COLS:
            rec[c] = conv.get(c, float("nan"))
        for h in HEADS:
            v2i = mappings[h]["value_to_index"]
            raw = r["labels"][h]
            rec[f"truth_{h}"] = raw
            if h in LORA_HEADS and not lora_applicable:
                rec[f"y_{h}"] = len(v2i)          # reserved N/A index
            else:
                rec[f"y_{h}"] = v2i.get(str(raw), OFFGRID_CLASS)
        for k, slug in enumerate(slugs):
            rec[slug] = float(r["features"][k])
        records.append(rec)
    # NOTE: `cols` is a whitelist handed to from_records -- a key present in `rec` but absent
    # here is silently dropped. Feature slugs must stay last and contiguous, because
    # attack_eval.load_dataset slices them by the feature_names list.
    cols = (["model_index", "bank", "run_name", "lora_applicable", "split"] + CONV_COLS
            + [f"truth_{h}" for h in HEADS]
            + [f"y_{h}" for h in HEADS] + slugs)
    return pd.DataFrame.from_records(records, columns=cols).sort_values("model_index")


def write_outputs(df: pd.DataFrame, mappings: dict, slugs: list[str], meta: dict,
                  out_dir: str) -> tuple[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "dataloader.csv")
    map_path = os.path.join(out_dir, "label_mappings.json")
    df.to_csv(csv_path, index=False)
    payload = {"heads": mappings, "lora_heads": LORA_HEADS, "feature_names": slugs,
               "meta": meta}
    with open(map_path, "w") as fh:
        json.dump(payload, fh, indent=2, default=str)
    return csv_path, map_path


# --------------------------------------------------------------------------- #
# Driver                                                                       #
# --------------------------------------------------------------------------- #

def run(args: argparse.Namespace) -> None:
    summary = load_summary(args.config_summary)
    enc_dir = os.path.join(args.features_root, args.encoder)
    if not os.path.isdir(enc_dir):
        raise SystemExit(f"encoder feature dir not found: {enc_dir}")
    slugs = load_feature_slugs(enc_dir)
    banks = args.banks if args.banks else None

    exclude = parse_exclusions(args.exclude_label)
    rows, dropped = collect_models(enc_dir, banks, summary, exclude=exclude,
                                   shadows_root=args.shadows_root)
    if dropped:
        for d in dropped:
            print(f"[drop] idx {d['model_index']}: {d['reason']}", file=sys.stderr)
    if exclude:
        n_ex = sum(1 for d in dropped if d["reason"].startswith("excluded"))
        print(f"[dataloader] --exclude-label {sorted(args.exclude_label)} dropped {n_ex} models")
    if len(rows) < 2:
        raise SystemExit(f"only {len(rows)} complete model(s); need >=2 for a dataloader.")

    # integrity: probe-suite alignment across models
    phashes = {r["probe_suite_hash"] for r in rows if r["probe_suite_hash"]}
    if len(phashes) > 1:
        print(f"[warn] divergent probe_suite_hash across models: {phashes}", file=sys.stderr)

    if args.reuse_mappings:
        mappings = load_reused_mappings(args.reuse_mappings)
        n_offgrid = sum(
            1 for r in rows for h in HEADS
            if str(r["labels"][h]) not in mappings[h]["value_to_index"]
        )
        print(f"[dataloader] --reuse-mappings {args.reuse_mappings}: "
              f"{n_offgrid} off-grid (head, model) cells assigned class {OFFGRID_CLASS}")
    else:
        mappings = build_label_mappings(rows)
    split = assign_split(rows, args.stratify_by, args.test_frac, args.seed)
    df = build_dataframe(rows, mappings, slugs, split)

    out_dir = args.out_dir or enc_dir
    meta = {
        "encoder": args.encoder,
        "banks": sorted({r["bank"] for r in rows}),
        "n_models": len(rows), "n_features": N_FEATURES,
        "n_dropped": len(dropped), "dropped": dropped,
        "split_seed": args.seed, "test_frac": args.test_frac,
        "stratify_by": args.stratify_by,
        "excluded_labels": sorted(args.exclude_label or []),
        "convergence_cols": CONV_COLS,
        # Heads whose class index order is also value order, so |pred-true| is a real distance.
        # _coerce() casts these to float before sorting, so `classes` is numerically ascending.
        "ordinal_heads": sorted(NUMERIC_HEADS),
    }
    csv_path, map_path = write_outputs(df, mappings, slugs, meta, out_dir)

    print(f"[dataloader] {len(rows)} models ({len(dropped)} dropped) -> {csv_path}")
    print(f"[dataloader] split: {dict(df['split'].value_counts())}")
    print("[dataloader] per-head class counts: "
          + ", ".join(f"{h}={len(mappings[h]['classes'])}" for h in HEADS))
    print(f"[dataloader] label_mappings -> {map_path}")


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build the attack dataloader (stage 8).")
    p.add_argument("--encoder", default="dinov2", help="Encoder feature tree to read.")
    p.add_argument("--features-root", default=DEFAULT_FEATURES_ROOT)
    p.add_argument("--config-summary", default=DEFAULT_SUMMARY)
    p.add_argument("--banks", nargs="+", default=None, help="Banks to include (default: all).")
    p.add_argument("--exclude-label", nargs="+", default=None, metavar="HEAD=VALUE",
                   help="Drop models by raw label, e.g. --exclude-label optimizer=sgd. "
                        "Repeatable; values match config_summary.csv strings.")
    p.add_argument("--shadows-root", default=DEFAULT_SHADOWS_ROOT,
                   help="Shadow run dirs, for joining per-model convergence columns "
                        f"({', '.join(CONV_COLS)}). Pass '' to skip the join.")
    p.add_argument("--reuse-mappings", default=None, metavar="LABEL_MAPPINGS_JSON",
                   help="Label against an existing mapping instead of deriving one. "
                        "Required for off-grid victim banks (bank11/bank12): values absent "
                        f"from the mapping get class {OFFGRID_CLASS} and their raw value is "
                        "kept in truth_<head>.")
    p.add_argument("--stratify-by", default="lora_rank", help="Head to stratify the split on.")
    p.add_argument("--test-frac", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", default=None, help="Default: features/<encoder>/.")
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    run(parse_args(argv))


if __name__ == "__main__":
    main()
