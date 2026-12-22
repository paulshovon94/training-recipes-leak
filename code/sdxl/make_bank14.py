"""Bank14: 27 SDXL LoRA victims for the architecture-transfer test.

Bank0's grid exactly (lr {1e-5, 5e-5, 1e-4} x steps {200, 800, 2000} x rank {4, 16, 64}; alpha 16, batch 4,
dropout 0, AdamW, seed 0, grad-accum 4, same Pokemon corpus), with the base replaced by SDXL and the native training
resolution of 1024. Writes one YAML per model in the schema of every other bank, plus a SEPARATE summary CSV, so the
existing pipeline (feature extraction, dataloader) runs unchanged and the main config_summary.csv is untouched.

    python code/sdxl/make_bank14.py
"""
from __future__ import annotations

import argparse
import itertools
import os
DATA_ROOT = os.environ.get("HPLEAK_DATA_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data_root")))

import pandas as pd
import yaml

SDXL_BASE = "stabilityai/stable-diffusion-xl-base-1.0"
BANK, START_INDEX, RESOLUTION = "bank14", 2000, 1024
LRS, STEPS, RANKS = (1e-05, 5e-05, 1e-04), (200, 800, 2000), (4, 16, 64)
COLUMNS = ["model_index", "bank", "run_name", "fine_tune_method", "learning_rate", "batch_size", "fine_tune_steps",
           "lora_rank", "lora_alpha", "lora_dropout", "optimizer", "seed", "base_checkpoint", "config_path"]


def build(out_root: str, corpus: str, probe: str, cache: str) -> str:
    cfg_dir = os.path.join(out_root, "configs", BANK, "lora")
    os.makedirs(cfg_dir, exist_ok=True)
    rows = []
    for k, (lr, steps, rank) in enumerate(itertools.product(LRS, STEPS, RANKS)):
        idx = START_INDEX + k
        run = f"{BANK}_lora_lr{lr:.0e}_bs4_steps{steps}_rank{rank}_alpha16_drop0.0_optadamw_seed0"
        shadow = {"model_index": idx, "bank": BANK, "seed": 0, "fine_tune_method": "lora", "run_name": run,
                  "learning_rate": lr, "batch_size": 4, "fine_tune_steps": steps, "lora_rank": rank,
                  "lora_alpha": 16, "lora_dropout": 0.0, "optimizer": "adamw", "base_checkpoint": SDXL_BASE,
                  "corpus_path": corpus, "probe_suite_path": probe, "resolution": RESOLUTION}
        training = {"gradient_accumulation_steps": 4, "mixed_precision": "fp16", "cache_dir": cache,
                    "sanity_clip_threshold": 0.2}
        path = os.path.join(cfg_dir, f"shadow_{idx}.yaml")
        with open(path, "w") as fh:
            yaml.safe_dump({"shadow": shadow, "training": training}, fh, sort_keys=False)
        rows.append({**{c: shadow.get(c) for c in COLUMNS if c != "config_path"}, "config_path": path})
    summary = os.path.join(out_root, "bank14_summary.csv")
    pd.DataFrame(rows, columns=COLUMNS).to_csv(summary, index=False)
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-root", default=DATA_ROOT + "/sdxl_bank14")
    p.add_argument("--corpus", default=DATA_ROOT + "/corpus/bank0")
    p.add_argument("--probe", default=DATA_ROOT + "/probe_suite")
    p.add_argument("--cache", default=DATA_ROOT)
    a = p.parse_args()
    print(build(a.out_root, a.corpus, a.probe, a.cache))


if __name__ == "__main__":
    main()
