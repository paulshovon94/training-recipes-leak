"""Build the per-model 64x64 image cache used by the Asnani baseline.

Each model's cached generations ``queries/<bank>/<run>/images.npy`` (96 prompts x 8 seeds x 512x512x3,
uint8) are resized with PIL bilinear (the official ``transforms.Resize((64, 64))``) and stored prompt-major
as ``<cache_root>/<model_index>.npy`` with shape (768, 64, 64, 3). Only that model's own images go in;
no cross-model statistics are computed. Re-running skips models whose cache file is already valid.

    python experiments/model_parsing_baseline/build_cache.py --model-indices all
"""
from __future__ import annotations

import argparse
import os
DATA_ROOT = os.environ.get("HPLEAK_DATA_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data_root")))
import sys

import numpy as np
from PIL import Image

N_IMAGES = 768
SIZE = 64
DEFAULT_CACHE = DATA_ROOT + "/experiments/model_parsing/cache"
QUERIES = DATA_ROOT + "/queries"


def resize64(img: np.ndarray) -> np.ndarray:
    return np.asarray(Image.fromarray(img).resize((SIZE, SIZE), Image.BILINEAR))


def cache_path(cache_root: str, model_index: int) -> str:
    return os.path.join(cache_root, f"{int(model_index)}.npy")


def _valid(path: str) -> bool:
    try:
        a = np.load(path, mmap_mode="r")
        return a.shape == (N_IMAGES, SIZE, SIZE, 3) and a.dtype == np.uint8
    except (OSError, ValueError):
        return False


def build_model_cache(images_npy: str, out_path: str) -> None:
    if os.path.isfile(out_path) and _valid(out_path):
        return
    src = np.load(images_npy, mmap_mode="r")
    if src.ndim != 5 or src.shape[0] * src.shape[1] != N_IMAGES:
        raise ValueError(f"{images_npy}: expected 96x8 = {N_IMAGES} images, got shape {src.shape}")
    flat = src.reshape(N_IMAGES, *src.shape[2:])
    out = np.stack([resize64(np.asarray(flat[i])) for i in range(N_IMAGES)])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tmp = out_path + f".{os.getpid()}.tmp.npy"
    np.save(tmp, out)
    os.replace(tmp, out_path)


def load_model_cache(cache_root: str, model_index: int) -> np.ndarray:
    a = np.load(cache_path(cache_root, model_index))
    if a.shape != (N_IMAGES, SIZE, SIZE, 3):
        raise ValueError(f"cache for model {model_index} has shape {a.shape}, expected ({N_IMAGES},64,64,3)")
    return a


def main(argv=None) -> None:
    import pandas as pd
    p = argparse.ArgumentParser()
    p.add_argument("--model-indices", default="all", help="'all' (the 297 dataloader models) or comma list")
    p.add_argument("--features-dir", default=DATA_ROOT + "/features/dinov2")
    p.add_argument("--config-summary", default=os.path.join(
        os.path.dirname(__file__), "..", "..", "code", "config_summary.csv"))
    p.add_argument("--cache-root", default=DEFAULT_CACHE)
    a = p.parse_args(argv)
    summ = pd.read_csv(a.config_summary).set_index("model_index")
    ids = (pd.read_csv(os.path.join(a.features_dir, "dataloader.csv")).model_index.tolist()
           if a.model_indices == "all" else [int(x) for x in a.model_indices.split(",")])
    for k, mi in enumerate(ids):
        r = summ.loc[mi]
        build_model_cache(os.path.join(QUERIES, r.bank, r.run_name, "images.npy"), cache_path(a.cache_root, mi))
        print(f"[cache] {k + 1}/{len(ids)} model {mi}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
