"""Query bank14 SDXL victims (and the SDXL base) with the fixed 96-prompt suite.

Identical to query_shadows.py in prompts, prompt order, seeds (0-7, seed-matched), sampler (DPM-Solver++ pinned),
30 steps, guidance 7.5, fp16. SDXL-specific: generation at its native 1024 px; each image is downscaled to 512 px
(PIL LANCZOS) before storage, so images.npy / index.json / query_status.json have exactly the format the existing
feature extraction expects. gen_params records both resolutions. Multi-GPU: torchrun --nproc_per_node=N; rank 0
generates the base reference first; models are split indices[rank::world].

    torchrun --nproc_per_node=4 code/sdxl/query_sdxl.py --model_indices 2000-2026 \
        --config-summary $HPLEAK_DATA_ROOT/sdxl_bank14/bank14_summary.csv
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
DATA_ROOT = os.environ.get("HPLEAK_DATA_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data_root")))
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from query_shadows import ADAPTER_FILE, STATUS_NAME, load_probe_suite  # noqa: E402
from shadow_common import (get_rank_world, is_done, load_shadow_config, load_summary,  # noqa: E402
                           parse_model_indices, resolve_config_path, write_status)

GEN_RES, STORE_RES = 1024, 512
DEFAULT_SHADOWS = DATA_ROOT + "/shadows_sdxl"
DEFAULT_OUT = DATA_ROOT + "/queries_sdxl"
DEFAULT_PROBE = DATA_ROOT + "/probe_suite"


def build_pipe(base: str, cache, device):
    import torch
    from diffusers import DPMSolverMultistepScheduler, StableDiffusionXLPipeline
    pipe = StableDiffusionXLPipeline.from_pretrained(base, torch_dtype=torch.float16, cache_dir=cache,
                                                     use_safetensors=True)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, algorithm_type="dpmsolver++")
    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def query_one(pipe, entries, seeds, out_dir, meta, steps, guidance, device, max_prompts=None):
    import numpy as np
    import torch
    from PIL import Image
    entries = entries[:max_prompts] if max_prompts else entries
    n, m, started = len(entries), len(seeds), time.time()
    os.makedirs(os.path.join(out_dir, "samples"), exist_ok=True)
    mm = np.lib.format.open_memmap(os.path.join(out_dir, "images.npy"), mode="w+", dtype=np.uint8,
                                   shape=(n, m, STORE_RES, STORE_RES, 3))
    for i, e in enumerate(entries):
        gens = [torch.Generator(device=device).manual_seed(int(s)) for s in seeds]
        imgs = pipe([e["text"]] * m, num_inference_steps=steps, guidance_scale=guidance,
                    height=GEN_RES, width=GEN_RES, generator=gens).images
        for j, img in enumerate(imgs):
            mm[i, j] = np.asarray(img.convert("RGB").resize((STORE_RES, STORE_RES), Image.LANCZOS), dtype=np.uint8)
        if i == 0:
            for j, img in enumerate(imgs[:2]):
                img.save(os.path.join(out_dir, "samples", f"sample_p00_s{seeds[j]}_1024.png"))
        if (i + 1) % 24 == 0 or i + 1 == n:
            print(f"[rank{meta['rank']}] {meta['run_name']} prompt {i + 1}/{n}", flush=True)
    mm.flush()
    del mm
    gen = {"sampler": "dpmpp", "steps": steps, "guidance_scale": guidance, "resolution": STORE_RES,
           "generation_resolution": GEN_RES, "downscale": "PIL LANCZOS", "precision": "fp16", "m": m}
    idx = {"run_name": meta["run_name"], "bank": meta["bank"], "model_index": meta["model_index"],
           "prompt_ids": [e["prompt_id"] for e in entries], "seeds": [int(s) for s in seeds],
           "shape": [n, m, STORE_RES, STORE_RES, 3], "probe_suite_hash": meta["probe_suite_hash"], "gen_params": gen}
    text = json.dumps(idx, indent=2, sort_keys=True)
    open(os.path.join(out_dir, "index.json"), "w").write(text)
    payload = {"run_name": meta["run_name"], "bank": meta["bank"], "model_index": meta["model_index"],
               "status": "complete" if n == 96 else "smoke", "num_prompts": n, "m": m, "num_images": n * m,
               "lineage_hash": hashlib.sha256(text.encode()).hexdigest(), "probe_suite_hash": meta["probe_suite_hash"],
               "gen_params": gen, "rank": meta["rank"], "world_size": meta["world_size"],
               "duration_sec": round(time.time() - started, 1)}
    write_status(out_dir, payload, STATUS_NAME)
    print(f"[rank{meta['rank']}] {meta['run_name']} -> {payload['status']} ({n * m} images, "
          f"{payload['duration_sec']}s)", flush=True)


def main(argv=None) -> None:
    import torch
    p = argparse.ArgumentParser()
    p.add_argument("--model_indices", nargs="+", required=True)
    p.add_argument("--config-summary", required=True)
    p.add_argument("--shadows-root", default=DEFAULT_SHADOWS)
    p.add_argument("--output-root", default=DEFAULT_OUT)
    p.add_argument("--probe-suite", default=DEFAULT_PROBE)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--guidance", type=float, default=7.5)
    p.add_argument("--skip-base", action="store_true")
    p.add_argument("--max-prompts", type=int, default=None, help="smoke test only")
    p.add_argument("--global-world", type=int, default=None, help="total GPUs across all jobs (multi-node split)")
    p.add_argument("--rank-offset", type=int, default=0, help="this job's first global rank")
    a = p.parse_args(argv)
    entries, probe_hash = load_probe_suite(a.probe_suite)
    seeds = list(range(8))
    summary = load_summary(a.config_summary)
    idx = parse_model_indices(a.model_indices)
    rank, world, local = get_rank_world()
    rank, world = rank + a.rank_offset, a.global_world or world
    device = torch.device(f"cuda:{local}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    first_shadow, first_training = load_shadow_config(resolve_config_path(summary[idx[0]]["config_path"], a.config_summary))
    base, cache = first_shadow["base_checkpoint"], first_training.get("cache_dir") or None
    base_out = os.path.join(a.output_root, "base")
    if rank == 0 and not a.skip_base and not is_done(base_out, STATUS_NAME):
        pipe = build_pipe(base, cache, device)
        query_one(pipe, entries, seeds, base_out, {"run_name": "base", "bank": "base", "model_index": -1,
                  "probe_suite_hash": probe_hash, "rank": rank, "world_size": world}, a.steps, a.guidance,
                  device, a.max_prompts)
        del pipe
        torch.cuda.empty_cache()
    # global rank 0 also renders the base, so victims are dealt starting from rank 1 (equal per-model cost)
    mine = [i for j, i in enumerate(idx) if (j + 1) % world == rank]
    print(f"[rank{rank}] assigned {mine}", flush=True)
    for i in mine:
        shadow, training = load_shadow_config(resolve_config_path(summary[i]["config_path"], a.config_summary))
        out = os.path.join(a.output_root, shadow["bank"], shadow["run_name"])
        if is_done(out, STATUS_NAME):
            continue
        sdir = os.path.join(a.shadows_root, shadow["bank"], shadow["run_name"])
        try:
            if not os.path.isfile(os.path.join(sdir, ADAPTER_FILE)):
                raise FileNotFoundError(f"adapter not found in {sdir}")
            pipe = build_pipe(shadow["base_checkpoint"], training.get("cache_dir") or None, device)
            pipe.load_lora_weights(sdir, weight_name=ADAPTER_FILE)
            query_one(pipe, entries, seeds, out, {"run_name": shadow["run_name"], "bank": shadow["bank"],
                      "model_index": i, "probe_suite_hash": probe_hash, "rank": rank, "world_size": world},
                      a.steps, a.guidance, device, a.max_prompts)
            del pipe
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            write_status(out, {"run_name": shadow["run_name"], "bank": shadow["bank"], "model_index": i,
                               "status": "errored", "error": f"{type(exc).__name__}: {exc}", "rank": rank}, STATUS_NAME)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
