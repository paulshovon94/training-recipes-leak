"""Stage 6 of the hyperparameter-stealing pipeline: query the shadow bank.

Generates the raw behavioral material for Stage 7. Each shadow (and the unmodified SD1.5
base) is queried with the fixed global 96-prompt suite, producing `m` seed-matched images
per prompt. The base reference exists so Stage 7 can compute v1 (drift-from-base) as a
seed-matched paired comparison.

Everything that could leak into the features is held constant across models (confounder
control): a single global seed set reused for EVERY (model, prompt), DPMSolver++ at a
fixed step count, fixed guidance, 512x512, fp16. Diversity (v2) comes only from the
distinct seeds, never from sampler stochasticity.

Output per model -> `<output-root>/<bank>/<run_name>/`:
  * images.npy        uint8 (n_prompts, m, 512, 512, 3); axis0 = probe-suite order, axis1 = seed
  * index.json        prompt_ids (ordered), seeds, shape, model_index, run_name, bank,
                      probe_suite_hash (locks row alignment), gen params
  * samples/          a few PNGs (prompt 0 x seeds) for eyeballing
  * query_status.json status + counts + gen params + lineage_hash (sha256 of index.json)
The base reference lands once at `<output-root>/base/` (bank-agnostic).

Reuses the Stage 4 skeleton via shadow_common: index-stride sharding (no DDP), idempotent
skip on a terminal status file, lazy heavy imports so `--help`/plumbing run CPU-only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
DATA_ROOT = os.environ.get("HPLEAK_DATA_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root")))
import sys
import time
import traceback
from typing import Any, Optional

from shadow_common import (
    get_rank_world, is_done, load_shadow_config, load_summary,
    parse_model_indices, resolve_config_path, write_status,
)

# --------------------------------------------------------------------------- #
# Fixed knobs (confounder control). Defaults are also exposed as CLI flags.    #
# --------------------------------------------------------------------------- #

DEFAULT_PROBE_SUITE = DATA_ROOT + "/probe_suite"
DEFAULT_SHADOWS_ROOT = DATA_ROOT + "/shadows"
DEFAULT_OUTPUT_ROOT = DATA_ROOT + "/queries"
DEFAULT_SUMMARY = "config_summary.csv"
ADAPTER_FILE = "pytorch_lora_weights.safetensors"
STATUS_NAME = "query_status.json"
RESOLUTION = 512
N_PROMPTS_EXPECTED = 96

# Sampler registry: maps friendly names to diffusers scheduler class names.
SAMPLERS = {
    "dpmpp": "DPMSolverMultistepScheduler",
    "euler": "EulerDiscreteScheduler",
    "ddim": "DDIMScheduler",
}
GEN_SETTINGS_NAME = "generation_settings.json"


# --------------------------------------------------------------------------- #
# Generation settings binding (marker file to prevent silent reuse)            #
# --------------------------------------------------------------------------- #

def assert_generation_root(root: str, settings: dict) -> None:
    """Bind an output root to exactly one generation setting.

    Each shifted setting must write to its own root. is_done() skips any model with a
    terminal query_status.json, so re-querying into an existing root would silently SKIP
    every model and leave the previous setting's images in place under a new label. This
    marker turns that silent reuse into a hard error.
    """
    os.makedirs(root, exist_ok=True)
    path = os.path.join(root, GEN_SETTINGS_NAME)
    if os.path.isfile(path):
        with open(path) as fh:
            existing = json.load(fh)
        if existing != settings:
            raise SystemExit(
                f"output root '{root}' is bound to a different generation setting.\n"
                f"  bound:     {existing}\n"
                f"  requested: {settings}\n"
                "Use a separate --output-root per setting.")
        return
    with open(path, "w") as fh:
        json.dump(settings, fh, indent=2)


# --------------------------------------------------------------------------- #
# Probe-suite loading (no torch needed)                                       #
# --------------------------------------------------------------------------- #

def load_probe_suite(probe_dir: str) -> tuple[list[dict[str, str]], str]:
    """Load the ordered 96-prompt suite + its master content hash.

    Returns (entries, probe_suite_hash). Hard-fails on a structurally inconsistent suite
    -- it is a project-wide invariant and silent drift would corrupt cross-model row
    alignment in the dataloader.
    """
    suite_path = os.path.join(probe_dir, "probe_suite.json")
    manifest_path = os.path.join(probe_dir, "probe_manifest.json")
    if not os.path.isfile(suite_path):
        raise SystemExit(f"Probe suite not found: {suite_path} (run prepare_probe_suite.py)")
    with open(suite_path) as fh:
        entries = json.load(fh)

    ids = [e["prompt_id"] for e in entries]
    if len(entries) != N_PROMPTS_EXPECTED:
        raise SystemExit(f"Probe suite has {len(entries)} prompts, expected {N_PROMPTS_EXPECTED}.")
    if len(set(ids)) != len(ids):
        raise SystemExit("Probe suite has duplicate prompt_id -- inconsistent suite.")

    probe_hash = ""
    if os.path.isfile(manifest_path):
        with open(manifest_path) as fh:
            probe_hash = json.load(fh).get("content_hash_sha256", "")
    return entries, probe_hash


# --------------------------------------------------------------------------- #
# Generation (heavy imports live here so plumbing runs CPU-only)              #
# --------------------------------------------------------------------------- #

def build_pipeline(base_ckpt: str, cache_dir: Optional[str], device, sampler: str = "dpmpp"):
    """txt2img pipeline, fp16, safety checker off, scheduler selected by `sampler`.

    The scheduler is constructed from the checkpoint's own config but with the class pinned
    rather than inherited: community checkpoints commonly ship `algorithm_type: "deis"`,
    which raises on load and would otherwise silently generate a bank with a DIFFERENT
    sampler from every other bank.
    """
    import torch
    import diffusers
    from diffusers import StableDiffusionPipeline

    if sampler not in SAMPLERS:
        raise SystemExit(f"unknown --sampler '{sampler}'; choose from {sorted(SAMPLERS)}")

    pipe = StableDiffusionPipeline.from_pretrained(
        base_ckpt, torch_dtype=torch.float16, safety_checker=None,
        requires_safety_checker=False, cache_dir=cache_dir,
    )
    cls = getattr(diffusers, SAMPLERS[sampler])
    kwargs = {"algorithm_type": "dpmsolver++"} if sampler == "dpmpp" else {}
    pipe.scheduler = cls.from_config(pipe.scheduler.config, **kwargs)
    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def query_one_model(pipe, entries: list[dict[str, str]], seeds: list[int], out_dir: str,
                    meta: dict[str, Any], *, steps: int, guidance: float, n_samples: int,
                    sampler: str, device) -> dict[str, Any]:
    """Generate m seed-matched images for each of the 96 prompts, stream them into a
    preallocated uint8 memmap, and write index.json + samples + query_status.json.

    Returns the status payload (also written to disk)."""
    import numpy as np
    import torch

    m = len(seeds)
    n = len(entries)
    started = time.time()
    os.makedirs(out_dir, exist_ok=True)
    samples_dir = os.path.join(out_dir, "samples")
    os.makedirs(samples_dir, exist_ok=True)

    # Preallocated memmap: peak RAM is one prompt's m-image batch, not the whole array.
    images_path = os.path.join(out_dir, "images.npy")
    mm = np.lib.format.open_memmap(
        images_path, mode="w+", dtype=np.uint8, shape=(n, m, RESOLUTION, RESOLUTION, 3))

    for i, entry in enumerate(entries):
        text = entry["text"]
        generators = [torch.Generator(device=device).manual_seed(int(s)) for s in seeds]
        result = pipe([text] * m, num_inference_steps=steps, guidance_scale=guidance,
                      height=RESOLUTION, width=RESOLUTION, generator=generators)
        for j, img in enumerate(result.images):
            mm[i, j] = np.asarray(img.convert("RGB"), dtype=np.uint8)
        if i == 0:  # one prompt x seeds, for a quick visual gut-check
            for j, img in enumerate(result.images[:n_samples]):
                img.save(os.path.join(samples_dir, f"sample_p00_s{seeds[j]}.png"))
        if (i + 1) % 24 == 0 or (i + 1) == n:
            print(f"[rank{meta['rank']}] {meta['run_name']} prompt {i + 1}/{n}", flush=True)
    mm.flush()
    del mm

    # index.json: the lineage record. It embeds probe_suite_hash (the master probe
    # manifest hash) + prompt order + gen params, so hashing its TEXT secures full data
    # lineage without ever reading the ~600 MB images.npy back.
    index_payload = {
        "run_name": meta["run_name"],
        "bank": meta["bank"],
        "model_index": meta["model_index"],
        "prompt_ids": [e["prompt_id"] for e in entries],
        "seeds": [int(s) for s in seeds],
        "shape": [n, m, RESOLUTION, RESOLUTION, 3],
        "probe_suite_hash": meta["probe_suite_hash"],
        "gen_params": {
            "sampler": sampler, "steps": steps, "guidance_scale": guidance,
            "resolution": RESOLUTION, "precision": "fp16", "m": m,
        },
    }
    index_text = json.dumps(index_payload, indent=2, sort_keys=True)
    lineage_hash = hashlib.sha256(index_text.encode("utf-8")).hexdigest()
    with open(os.path.join(out_dir, "index.json"), "w") as fh:
        fh.write(index_text)

    payload = {
        "run_name": meta["run_name"], "bank": meta["bank"],
        "model_index": meta["model_index"], "status": "complete",
        "num_prompts": n, "m": m, "num_images": n * m,
        "lineage_hash": lineage_hash, "probe_suite_hash": meta["probe_suite_hash"],
        "gen_params": index_payload["gen_params"],
        "rank": meta["rank"], "world_size": meta["world_size"],
        "duration_sec": round(time.time() - started, 1),
    }
    write_status(out_dir, payload, STATUS_NAME)
    print(f"[rank{meta['rank']}] {meta['run_name']} -> complete ({n*m} images, "
          f"{payload['duration_sec']}s)", flush=True)
    return payload


def _free(pipe) -> None:
    """Drop a pipeline and its GPU memory between models (fresh pipe per model avoids any
    LoRA-adapter bleed across shadows)."""
    import torch
    del pipe
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# --------------------------------------------------------------------------- #
# Driver                                                                       #
# --------------------------------------------------------------------------- #

def _generate_base(summary, indices, args, entries, probe_hash, rank, world, device) -> None:
    """Rank 0 generates the bank-agnostic base reference once (no adapter)."""
    base_out = os.path.join(args.output_root, "base")
    if is_done(base_out, STATUS_NAME) and not args.force:
        print(f"[rank{rank}] base reference exists -> skip.", flush=True)
        return
    # base checkpoint + cache dir are identical across shadows; read from the first config
    first = summary[indices[0]]
    cfg = resolve_config_path(first["config_path"], args.config_summary)
    shadow, training = load_shadow_config(cfg)
    base_ckpt = shadow["base_checkpoint"]
    cache_dir = training.get("cache_dir") or None
    print(f"[rank{rank}] generating base reference ({base_ckpt}) -> {base_out}", flush=True)
    pipe = build_pipeline(base_ckpt, cache_dir, device, sampler=args.sampler)
    meta = {"run_name": "base", "bank": "base", "model_index": -1,
            "probe_suite_hash": probe_hash, "rank": rank, "world_size": world}
    try:
        query_one_model(pipe, entries, args._seeds, base_out, meta, steps=args.steps,
                        guidance=args.guidance, n_samples=args.samples, sampler=args.sampler,
                        device=device)
    finally:
        _free(pipe)


def run(args: argparse.Namespace) -> None:
    args._seeds = parse_model_indices(args.seeds)          # reuse range/int parsing
    if len(args._seeds) < 2:
        raise SystemExit(f"Need >=2 seeds for diversity (v2); got {args._seeds}.")
    indices = parse_model_indices(args.model_indices)
    summary = load_summary(args.config_summary)
    missing = [i for i in indices if i not in summary]
    if missing:
        raise SystemExit(f"Indices not in summary {args.config_summary}: {missing}")

    entries, probe_hash = load_probe_suite(args.probe_suite)

    rank, world, local_rank = get_rank_world()
    my_indices = indices[rank::world]
    print(f"[rank{rank}/{world}] m={len(args._seeds)} seeds={args._seeds}; "
          f"handling {len(my_indices)}/{len(indices)} shadows: {my_indices}", flush=True)

    import torch
    if torch.cuda.is_available():
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")
        print("[warn] no CUDA visible -- running on CPU (debug only).", flush=True)

    if rank == 0:
        gen_settings = {
            "sampler": args.sampler,
            "steps": args.steps,
            "guidance": args.guidance,
        }
        assert_generation_root(args.output_root, gen_settings)

    if not args.skip_base and rank == 0:
        _generate_base(summary, indices, args, entries, probe_hash, rank, world, device)

    for idx in my_indices:
        row = summary[idx]
        cfg_path = resolve_config_path(row["config_path"], args.config_summary)
        shadow, training = load_shadow_config(cfg_path)
        bank, run_name = shadow["bank"], shadow["run_name"]
        out_dir = os.path.join(args.output_root, bank, run_name)

        if is_done(out_dir, STATUS_NAME) and not args.force:
            print(f"[rank{rank}] skip idx {idx} ({run_name}): status exists.", flush=True)
            continue

        # Method-aware weights: LoRA shadows ship an adapter file; full-fine-tune
        # shadows (Bank 2) ship a saved UNet dir. The pipe is rebuilt fresh per model
        # (and freed below), so swapping the UNet can't bleed across shadows.
        method = shadow.get("fine_tune_method", "lora")
        shadow_dir = os.path.join(args.shadows_root, bank, run_name)
        if method == "full":
            weights_path = os.path.join(shadow_dir, "unet")
            exists, missing = os.path.isdir(weights_path), f"unet dir not found: {os.path.join(shadow_dir, 'unet')}"
        else:
            weights_path = os.path.join(shadow_dir, ADAPTER_FILE)
            exists, missing = os.path.isfile(weights_path), f"adapter not found: {weights_path}"
        if not exists:
            err = missing
            print(f"[rank{rank}] idx {idx} ({run_name}) ERRORED: {err}",
                  file=sys.stderr, flush=True)
            write_status(out_dir, {"run_name": run_name, "bank": bank, "model_index": idx,
                                   "status": "errored", "error": err, "rank": rank},
                         STATUS_NAME)
            continue

        pipe = None
        try:
            pipe = build_pipeline(shadow["base_checkpoint"], training.get("cache_dir") or None, device,
                                  sampler=args.sampler)
            if method == "full":
                import torch
                from diffusers import UNet2DConditionModel
                pipe.unet = UNet2DConditionModel.from_pretrained(
                    weights_path, torch_dtype=torch.float16).to(device)
            else:
                pipe.load_lora_weights(shadow_dir, weight_name=ADAPTER_FILE)
            meta = {"run_name": run_name, "bank": bank, "model_index": idx,
                    "probe_suite_hash": probe_hash, "rank": rank, "world_size": world}
            query_one_model(pipe, entries, args._seeds, out_dir, meta, steps=args.steps,
                            guidance=args.guidance, n_samples=args.samples, sampler=args.sampler,
                            device=device)
        except Exception as exc:  # noqa: BLE001 -- one bad model must not kill the queue
            err = f"{type(exc).__name__}: {exc}"
            print(f"[rank{rank}] idx {idx} ({run_name}) ERRORED: {err}",
                  file=sys.stderr, flush=True)
            traceback.print_exc()
            write_status(out_dir, {"run_name": run_name, "bank": bank, "model_index": idx,
                                   "status": "errored", "error": err, "rank": rank},
                         STATUS_NAME)
        finally:
            if pipe is not None:
                _free(pipe)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Query shadow models with the probe suite (stage 6).")
    p.add_argument("--model_indices", nargs="+", required=True,
                   help="Indices from config_summary.csv. Ranges + ints: '0-26', '0-2 5 7'.")
    p.add_argument("--config-summary", default=DEFAULT_SUMMARY,
                   help=f"Summary CSV (default: {DEFAULT_SUMMARY}).")
    p.add_argument("--probe-suite", default=DEFAULT_PROBE_SUITE,
                   help=f"Global probe-suite dir (default: {DEFAULT_PROBE_SUITE}).")
    p.add_argument("--shadows-root", default=DEFAULT_SHADOWS_ROOT,
                   help=f"Trained-adapter root (default: {DEFAULT_SHADOWS_ROOT}).")
    p.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT,
                   help=f"Query-output root (default: {DEFAULT_OUTPUT_ROOT}).")
    p.add_argument("--sampler", default="dpmpp", choices=sorted(SAMPLERS),
                   help="Scheduler. Fixed at dpmpp for every bank; varied only for the "
                        "inference-condition shift, which needs its own --output-root.")
    p.add_argument("--seeds", nargs="+", default=["0-7"],
                   help="Global seed set, reused for every (model, prompt); m = count. Default 0-7.")
    p.add_argument("--steps", type=int, default=30, help="Inference steps (fixed across models).")
    p.add_argument("--guidance", type=float, default=7.5, help="Guidance scale (fixed).")
    p.add_argument("--samples", type=int, default=8, help="PNGs saved per model for eyeballing.")
    p.add_argument("--skip-base", action="store_true", help="Don't (re)generate the base reference.")
    p.add_argument("--force", action="store_true",
                   help="Re-query models with an existing terminal status.")
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    run(parse_args(argv))


if __name__ == "__main__":
    main()
