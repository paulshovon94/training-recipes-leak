"""Stage 2 of the hyperparameter-stealing pipeline: fixed fine-tuning corpus.

Every shadow model in a bank must fine-tune on the *exact same, frozen* corpus, so the
only thing varying across shadows is hyperparameters -- never the training data. This
script materializes that corpus once, deterministically, in the HuggingFace
`imagefolder` layout, and writes a manifest (incl. a content hash) so the frozen set is
reproducible and verifiable.

Output lands at `${cache_dir}/corpus/<bank>/`, which matches the `corpus_path` that
`generate_configs.py` already writes into every shadow YAML. The stage-4 LoRA trainer
loads it via `load_dataset("imagefolder", data_dir=...)`.

Deps: datasets, Pillow, tqdm (+ stdlib). No torch/diffusers needed here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
DATA_ROOT = os.environ.get("HPLEAK_DATA_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root")))
import random
import sys
from typing import Any, Optional

from datasets import load_dataset
from PIL import Image
from tqdm import tqdm

# --------------------------------------------------------------------------- #
# Fixed source + defaults.                          CACHE_DIR is per-machine.           #
# --------------------------------------------------------------------------- #

# Public mirror of the (now-gated) canonical lambdalabs/pokemon-blip-captions; identical
# image/text schema and BLIP captions. Override with --source-repo for a different source.
SOURCE_REPO = "reach-vb/pokemon-blip-captions"
SOURCE_SPLIT = "train"
IMAGE_COLUMN = "image"
TEXT_COLUMN = "text"
DEFAULT_CACHE_DIR = DATA_ROOT
DEFAULT_RESOLUTION = 512

PREPROCESS_RECIPE = "rgb -> resize_shorter_side_lanczos -> center_crop -> png"


# --------------------------------------------------------------------------- #
# Source loading + deterministic selection                                    #
# --------------------------------------------------------------------------- #

def resolve_hf_token() -> Optional[str]:
    """Find an HF token: env (HUGGINGFACE_TOKEN / HF_TOKEN), else a .env file walked
    up from cwd. The base corpus is gated, so this is needed for the download."""
    for var in ("HUGGINGFACE_TOKEN", "HF_TOKEN"):
        if os.environ.get(var):
            return os.environ[var]
    here = os.getcwd()
    while True:
        env_path = os.path.join(here, ".env")
        if os.path.isfile(env_path):
            with open(env_path) as fh:
                for line in fh:
                    line = line.strip()
                    if line.startswith(("HUGGINGFACE_TOKEN", "HF_TOKEN")) and "=" in line:
                        return line.split("=", 1)[1].strip().strip('"').strip("'")
        parent = os.path.dirname(here)
        if parent == here:
            return None
        here = parent


def load_source(repo_id: str, split: str, cache_dir: str):
    """Load the source captions dataset from HuggingFace."""
    token = resolve_hf_token()
    try:
        return load_dataset(repo_id, split=split, cache_dir=cache_dir, token=token)
    except Exception as exc:  # noqa: BLE001 -- surface a clear, actionable message
        hint = (
            "If the dataset is gated, request access on the Hub and set "
            "HUGGINGFACE_TOKEN in .env, then retry."
        )
        if token is None:
            hint = "No HUGGINGFACE_TOKEN found (env or .env). " + hint
        raise SystemExit(f"Failed to load '{repo_id}' (split='{split}'): {exc}\n{hint}")


def select_indices(n: int, seed: int, total: int) -> list[int]:
    """Deterministic index selection. n == -1 (or n >= total) -> all, in order.
    Otherwise a sorted seed-based sample of size n."""
    if n < 0 or n >= total:
        if n > total:
            print(f"[warn] requested n={n} > dataset size {total}; using all {total}.")
        return list(range(total))
    rng = random.Random(seed)
    return sorted(rng.sample(range(total), n))


# --------------------------------------------------------------------------- #
# Preprocessing                                                                #
# --------------------------------------------------------------------------- #

def preprocess_image(img: Image.Image, resolution: int) -> Image.Image:
    """RGB -> resize shorter side to `resolution` (Lanczos) -> center-crop square.

    Deterministic and baked into the saved PNG so every shadow sees identical pixels.
    """
    img = img.convert("RGB")
    w, h = img.size
    scale = resolution / min(w, h)
    new_w, new_h = round(w * scale), round(h * scale)
    img = img.resize((new_w, new_h), Image.LANCZOS)
    left = (new_w - resolution) // 2
    top = (new_h - resolution) // 2
    return img.crop((left, top, left + resolution, top + resolution))


# --------------------------------------------------------------------------- #
# Writing                                                                      #
# --------------------------------------------------------------------------- #

def write_corpus(dataset, indices: list[int], out_dir: str, resolution: int) -> tuple[list[dict], list[int]]:
    """Write preprocessed PNGs into out_dir/images and return (metadata rows, skipped
    source indices). Output filenames are zero-padded by *output* position."""
    images_dir = os.path.join(out_dir, "images")
    os.makedirs(images_dir, exist_ok=True)

    rows: list[dict[str, Any]] = []
    skipped: list[int] = []
    out_pos = 0
    for src_idx in tqdm(indices, desc="corpus", unit="img"):
        example = dataset[src_idx]
        try:
            img = preprocess_image(example[IMAGE_COLUMN], resolution)
        except Exception as exc:  # noqa: BLE001 -- one bad image shouldn't abort the run
            print(f"[warn] skipping source index {src_idx}: {exc}")
            skipped.append(src_idx)
            continue
        fname = f"{out_pos:06d}.png"
        img.save(os.path.join(images_dir, fname))
        rows.append({
            "file_name": f"images/{fname}",
            "text": example[TEXT_COLUMN],
            "source_index": src_idx,
        })
        out_pos += 1
    return rows, skipped


def write_metadata_jsonl(rows: list[dict], out_dir: str) -> None:
    """HF imagefolder contract: file_name + text per line (source_index dropped here,
    kept in the manifest)."""
    path = os.path.join(out_dir, "metadata.jsonl")
    with open(path, "w") as fh:
        for row in rows:
            fh.write(json.dumps({"file_name": row["file_name"], "text": row["text"]}) + "\n")


def compute_content_hash(out_dir: str, rows: list[dict]) -> str:
    """SHA-256 over saved-image bytes + captions, in file order -> reproducibility check."""
    h = hashlib.sha256()
    for row in rows:
        with open(os.path.join(out_dir, row["file_name"]), "rb") as fh:
            h.update(fh.read())
        h.update(row["text"].encode("utf-8"))
    return h.hexdigest()


def write_manifest(
    out_dir: str, *, repo_id: str, split: str, n: int, seed: int, resolution: int,
    rows: list[dict], skipped: list[int], content_hash: str,
) -> None:
    manifest = {
        "repo_id": repo_id,
        "split": split,
        "requested_n": n,
        "seed": seed,
        "resolution": resolution,
        "preprocess": PREPROCESS_RECIPE,
        "num_images": len(rows),
        "num_skipped": len(skipped),
        "skipped_source_indices": skipped,
        "content_hash_sha256": content_hash,
        "examples": [
            {"file_name": r["file_name"], "source_index": r["source_index"], "text": r["text"]}
            for r in rows
        ],
    }
    with open(os.path.join(out_dir, "corpus_manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)


# --------------------------------------------------------------------------- #
# Driver                                                                       #
# --------------------------------------------------------------------------- #

def prepare(bank: str, n: int, seed: int, cache_dir: str, resolution: int, force: bool,
            source_repo: str = SOURCE_REPO) -> None:
    out_dir = os.path.join(cache_dir, "corpus", bank)
    if os.path.isdir(out_dir) and os.listdir(out_dir) and not force:
        raise SystemExit(
            f"Refusing to clobber non-empty corpus '{out_dir}'. Re-run with --force."
        )
    os.makedirs(out_dir, exist_ok=True)

    dataset = load_source(source_repo, SOURCE_SPLIT, cache_dir)
    indices = select_indices(n, seed, len(dataset))
    print(f"[corpus] {source_repo}:{SOURCE_SPLIT} -> selecting {len(indices)}/{len(dataset)} examples")

    rows, skipped = write_corpus(dataset, indices, out_dir, resolution)
    write_metadata_jsonl(rows, out_dir)
    content_hash = compute_content_hash(out_dir, rows)
    write_manifest(
        out_dir, repo_id=source_repo, split=SOURCE_SPLIT, n=n, seed=seed,
        resolution=resolution, rows=rows, skipped=skipped, content_hash=content_hash,
    )

    print(f"[corpus] wrote {len(rows)} images (skipped {len(skipped)}) -> {out_dir}")
    print(f"[corpus] content hash: {content_hash}")


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepare the fixed fine-tuning corpus (stage 2).")
    p.add_argument("--bank", default="bank0", help="Bank name (corpus is frozen per bank).")
    p.add_argument("--n", type=int, default=-1, help="Corpus size; -1 = all (default).")
    p.add_argument("--seed", type=int, default=0, help="Seed for subset draw when --n >= 0.")
    p.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR, help="Cache/output root.")
    p.add_argument("--resolution", type=int, default=DEFAULT_RESOLUTION, help="Square size.")
    p.add_argument("--force", action="store_true", help="Overwrite an existing corpus.")
    p.add_argument("--source-repo", default=SOURCE_REPO,
                   help="HF dataset repo id (default: the gated original; override with a mirror).")
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    prepare(args.bank, args.n, args.seed, args.cache_dir, args.resolution, args.force,
            source_repo=args.source_repo)


if __name__ == "__main__":
    main()
