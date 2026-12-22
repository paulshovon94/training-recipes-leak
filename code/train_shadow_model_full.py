"""Stage 4 (full-fine-tune variant): the full-UNet shadow trainer.

Parallel sibling of `train_shadow_model_lora.py` (the two shadow trainers are split by fine-tune method, edited in tandem). Everything except
the model setup and the saved artifact is byte-identical to the LoRA trainer; the shared
method-agnostic helpers (_build_dataloader, _make_optimizer, _load_probe_prompts,
_run_sanity_gate, _seed_everything) are copied verbatim so the two trainers stay in lock-step.

What differs from the LoRA trainer:
  * No PEFT/LoRA injection. The ENTIRE UNet is trainable (text encoder + VAE stay frozen),
    with gradient checkpointing on so bs8 @ 512 fits one A100. This is the "full fine-tune"
    method -- the contrast to LoRA that the `fine_tune_method` attack head reads.
  * The saved artifact is the full UNet (fp16) under `<out_dir>/unet/`, not a LoRA adapter.
  * Optimizer is AdamW (the Bank-2 grid holds optimizer constant; SGD full-FT mostly diverges).

The Bank-2 grid varies lr x steps x batch; the LoRA-only fields (rank/alpha/dropout) are
sentinels (0/0/0.0) -- not used here, and mapped to a reserved N/A class downstream.

Config schema read here (hyperparameters under `shadow:`, infra under `training:` -- see
generate_configs.py). Heavy deps import lazily inside the training entrypoint so the
config/index plumbing runs CPU-only.
"""

from __future__ import annotations

import argparse
import json
import os
DATA_ROOT = os.environ.get("HPLEAK_DATA_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root")))
import sys
import time
import traceback
from typing import Any, Optional

# --------------------------------------------------------------------------- #
# Fixed knobs (confounder control).                                               #
# --------------------------------------------------------------------------- #

DEFAULT_OUTPUT_ROOT = DATA_ROOT + "/shadows"
DEFAULT_SUMMARY = "config_summary.csv"
CLIP_SANITY_MODEL = "openai/clip-vit-base-patch32"

# Fallback probe prompts for the sanity gate when probe_suite.json is unavailable.
_FALLBACK_PROMPTS = [
    "a fire-type dragon Pokemon",
    "a cute electric mouse Pokemon",
    "a water-type turtle Pokemon",
    "a grass-type creature with a flower",
]


# --------------------------------------------------------------------------- #
# Shared plumbing (index selection, config + summary loading, sharding, status #
# file) lives in shadow_common so the trainers and query_shadows.py can't      #
# drift apart. STATUS_NAME pins this stage's status filename.                  #
# --------------------------------------------------------------------------- #

from shadow_common import (
    get_rank_world, is_done, load_shadow_config, load_summary,
    parse_model_indices, resolve_config_path, write_status,
)

STATUS_NAME = "training_status.json"


# --------------------------------------------------------------------------- #
# Shared training helpers -- copied verbatim from train_shadow_model_lora.py.  #
# Keep the two in lock-step (per-variant convention).                          #
# --------------------------------------------------------------------------- #

def _seed_everything(seed: int, deterministic: bool) -> None:
    import random

    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _build_dataloader(corpus_path: str, resolution: int, batch_size: int,
                      tokenizer, seed: int):
    """HF imagefolder corpus -> infinite shuffled loader of (pixel_values, input_ids)."""
    import torch
    from datasets import load_dataset
    from torchvision import transforms

    if not os.path.isdir(corpus_path):
        raise FileNotFoundError(
            f"Corpus not found at '{corpus_path}'. Run prepare_corpus.py first.")

    dataset = load_dataset("imagefolder", data_dir=corpus_path, split="train")

    tf = transforms.Compose([
        transforms.Resize(resolution, interpolation=transforms.InterpolationMode.LANCZOS),
        transforms.CenterCrop(resolution),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),  # [0,1] -> [-1,1]
    ])

    def collate(examples):
        pixel_values = torch.stack([tf(ex["image"].convert("RGB")) for ex in examples])
        pixel_values = pixel_values.to(memory_format=torch.contiguous_format).float()
        input_ids = tokenizer(
            [ex["text"] for ex in examples],
            padding="max_length", truncation=True,
            max_length=tokenizer.model_max_length, return_tensors="pt",
        ).input_ids
        return {"pixel_values": pixel_values, "input_ids": input_ids}

    generator = torch.Generator().manual_seed(seed)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=True, generator=generator,
        collate_fn=collate, num_workers=2, drop_last=True, pin_memory=True,
    )

    def infinite():
        while True:
            for batch in loader:
                yield batch

    return infinite(), len(dataset)


def _make_optimizer(name: str, params, lr: float):
    import torch

    name = name.lower()
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr)
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr)
    raise ValueError(f"Unsupported optimizer '{name}' (expected adamw|sgd).")


def _load_probe_prompts(probe_suite_path: str, n: int) -> list[str]:
    """First `n` base prompts from the global probe suite; fall back to constants."""
    suite_json = os.path.join(probe_suite_path, "probe_suite.json")
    try:
        with open(suite_json) as fh:
            entries = json.load(fh)
        bases = [e["text"] for e in entries if e.get("role") == "base"]
        if bases:
            return bases[:n]
    except (OSError, json.JSONDecodeError, KeyError):
        pass
    return _FALLBACK_PROMPTS[:n]


def _run_sanity_gate(components, base_checkpoint: str, prompts: list[str],
                     out_dir: str, seed: int, device) -> tuple[Optional[float], str, Optional[str]]:
    """Generate fixed-seed images from the trained UNet and score CLIP text-image
    alignment. Returns (mean_clip_score, note, error). Never raises -- any failure is
    swallowed into ('sanity_skipped', error)."""
    import torch

    tokenizer, text_encoder, vae, unet, _ = components
    try:
        from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline
        from transformers import CLIPModel, CLIPProcessor

        # algorithm_type pinned, not inherited -- see the same note in
        # train_shadow_model_lora.py. A checkpoint shipping `deis` would otherwise make the
        # gate throw, and the surrounding except turns that into a silent `sanity_skipped`.
        scheduler = DPMSolverMultistepScheduler.from_pretrained(
            base_checkpoint, subfolder="scheduler", algorithm_type="dpmsolver++")
        # Unify everything to fp16 for inference so the denoising matmuls don't mix dtypes.
        # Safe: the weights are already saved, so mutating the UNet dtype for the gate
        # cannot lose them.
        unet.to(dtype=torch.float16)
        pipe = StableDiffusionPipeline(
            vae=vae, text_encoder=text_encoder, tokenizer=tokenizer, unet=unet,
            scheduler=scheduler, safety_checker=None, feature_extractor=None,
            requires_safety_checker=False,
        ).to(device, torch.float16)
        pipe.set_progress_bar_config(disable=True)

        samples_dir = os.path.join(out_dir, "samples")
        os.makedirs(samples_dir, exist_ok=True)
        images = []
        for i, prompt in enumerate(prompts):
            g = torch.Generator(device=device).manual_seed(seed + i)
            img = pipe(prompt, num_inference_steps=25, guidance_scale=7.5,
                       generator=g).images[0]
            img.save(os.path.join(samples_dir, f"sanity_{i:02d}.png"))
            images.append(img)

        clip = CLIPModel.from_pretrained(CLIP_SANITY_MODEL).to(device).eval()
        proc = CLIPProcessor.from_pretrained(CLIP_SANITY_MODEL)
        inputs = proc(text=prompts, images=images, return_tensors="pt",
                      padding=True, truncation=True).to(device)
        with torch.no_grad():
            out = clip(**inputs)
            img_emb = out.image_embeds / out.image_embeds.norm(dim=-1, keepdim=True)
            txt_emb = out.text_embeds / out.text_embeds.norm(dim=-1, keepdim=True)
            score = (img_emb * txt_emb).sum(dim=-1).mean().item()  # paired cosine
        return float(score), "scored", None
    except Exception as exc:  # noqa: BLE001 -- sanity must never lose trained weights
        return None, "sanity_skipped", f"{type(exc).__name__}: {exc}"


# --------------------------------------------------------------------------- #
# Training (the full-fine-tune-specific part)                                  #
# --------------------------------------------------------------------------- #

def train_one_shadow(shadow: dict[str, Any], training: dict[str, Any], out_dir: str,
                     rank: int, world: int, device, *, run_sanity: bool,
                     sanity_prompts: int, deterministic: bool) -> dict[str, Any]:
    """Full-fine-tune one shadow end-to-end (entire UNet trainable). Returns the status
    payload (also written to disk). Raises only on programmer error; training failures are
    flagged in-band."""
    import torch
    from diffusers import (AutoencoderKL, DDPMScheduler, UNet2DConditionModel)
    from transformers import CLIPTextModel, CLIPTokenizer

    run_name = shadow["run_name"]
    base = shadow["base_checkpoint"]
    cache_dir = training.get("cache_dir") or None
    grad_accum = int(training.get("gradient_accumulation_steps", 1))
    clip_threshold = float(training.get("sanity_clip_threshold", 0.20))
    steps = int(shadow["fine_tune_steps"])
    seed = int(shadow["seed"])
    started = time.time()

    base_payload: dict[str, Any] = {
        "run_name": run_name, "bank": shadow["bank"], "rank": rank, "world_size": world,
        "base_checkpoint": base, "fine_tune_method": "full",
        "hyperparameters": {
            k: shadow[k] for k in ("learning_rate", "batch_size", "fine_tune_steps",
                                   "lora_rank", "lora_alpha", "lora_dropout",
                                   "optimizer", "seed")
        },
    }

    _seed_everything(seed, deterministic)
    weight_dtype = torch.float16

    # --- load base components ---------------------------------------------- #
    tokenizer = CLIPTokenizer.from_pretrained(base, subfolder="tokenizer", cache_dir=cache_dir)
    text_encoder = CLIPTextModel.from_pretrained(base, subfolder="text_encoder", cache_dir=cache_dir)
    vae = AutoencoderKL.from_pretrained(base, subfolder="vae", cache_dir=cache_dir)
    unet = UNet2DConditionModel.from_pretrained(base, subfolder="unet", cache_dir=cache_dir)
    noise_scheduler = DDPMScheduler.from_pretrained(base, subfolder="scheduler", cache_dir=cache_dir)

    vae.requires_grad_(False).eval().to(device, dtype=weight_dtype)
    text_encoder.requires_grad_(False).eval().to(device, dtype=weight_dtype)
    unet.to(device, dtype=torch.float32)  # keep trainable path in fp32; autocast for fwd

    # --- full fine-tune: whole UNet trainable (text encoder + VAE frozen) --- #
    unet.requires_grad_(True)
    unet.enable_gradient_checkpointing()  # bs8 @ 512 full-FT fits one A100 with this on
    unet.train()
    trainable_params = [p for p in unet.parameters() if p.requires_grad]

    optimizer = _make_optimizer(shadow["optimizer"], trainable_params, float(shadow["learning_rate"]))
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    data_iter, corpus_n = _build_dataloader(
        shadow["corpus_path"], int(shadow["resolution"]), int(shadow["batch_size"]),
        tokenizer, seed)

    # --- training loop ----------------------------------------------------- #
    loss_sum, last_loss, diverged = 0.0, float("nan"), False
    completed_steps = 0
    optimizer.zero_grad(set_to_none=True)
    for opt_step in range(steps):
        for _ in range(grad_accum):
            batch = next(data_iter)
            pixel_values = batch["pixel_values"].to(device, dtype=weight_dtype)
            input_ids = batch["input_ids"].to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16,
                                enabled=(device.type == "cuda")):
                latents = vae.encode(pixel_values).latent_dist.sample()
                latents = latents * vae.config.scaling_factor
                noise = torch.randn_like(latents)
                bsz = latents.shape[0]
                timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps,
                                          (bsz,), device=device).long()
                noisy = noise_scheduler.add_noise(latents, noise, timesteps)
                enc_hidden = text_encoder(input_ids)[0]
                model_pred = unet(noisy, timesteps, enc_hidden).sample
                if noise_scheduler.config.prediction_type == "v_prediction":
                    target = noise_scheduler.get_velocity(latents, noise, timesteps)
                else:
                    target = noise
                loss = torch.nn.functional.mse_loss(model_pred.float(), target.float())

            if not torch.isfinite(loss):
                diverged = True
                break
            scaler.scale(loss / grad_accum).backward()
            last_loss = loss.item()
            loss_sum += last_loss

        if diverged:
            break
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        completed_steps = opt_step + 1
        if completed_steps % 50 == 0 or completed_steps == steps:
            print(f"[rank{rank}] {run_name} step {completed_steps}/{steps} "
                  f"loss={last_loss:.4f}", flush=True)

    micro_steps = max(completed_steps * grad_accum, 1)
    payload = {
        **base_payload,
        "corpus_num_images": corpus_n,
        "steps_requested": steps,
        "steps_completed": completed_steps,
        "mean_loss": loss_sum / micro_steps,
        "final_loss": last_loss,
        "duration_sec": round(time.time() - started, 1),
    }

    if diverged:
        payload["status"] = "diverged"
        payload["clip_score"] = None
        write_status(out_dir, payload, STATUS_NAME)
        print(f"[rank{rank}] {run_name} DIVERGED (non-finite loss) -- preserved.", flush=True)
        return payload

    # --- save full UNet (fp16) BEFORE the sanity gate (never lose weights) -- #
    os.makedirs(out_dir, exist_ok=True)
    unet.eval()
    unet.to(dtype=torch.float16)
    unet.save_pretrained(os.path.join(out_dir, "unet"))
    payload["weights"] = "unet/"

    # --- sanity gate (flag, don't delete) ---------------------------------- #
    clip_score, note, sanity_err = None, "sanity_disabled", None
    if run_sanity:
        prompts = _load_probe_prompts(shadow["probe_suite_path"], sanity_prompts)
        clip_score, note, sanity_err = _run_sanity_gate(
            (tokenizer, text_encoder, vae, unet, noise_scheduler), base, prompts,
            out_dir, seed, device)

    payload["clip_score"] = clip_score
    payload["sanity_note"] = note
    if sanity_err:
        payload["sanity_error"] = sanity_err

    if clip_score is None:
        payload["status"] = "complete" if note == "sanity_disabled" else "sanity_skipped"
    elif clip_score < clip_threshold:
        payload["status"] = "low_quality"
    else:
        payload["status"] = "complete"

    write_status(out_dir, payload, STATUS_NAME)
    print(f"[rank{rank}] {run_name} -> {payload['status']} "
          f"(clip={clip_score}, steps={completed_steps}/{steps})", flush=True)
    return payload


# --------------------------------------------------------------------------- #
# Driver (identical to the LoRA trainer; kept in lock-step)                    #
# --------------------------------------------------------------------------- #

def run(args: argparse.Namespace) -> None:
    indices = parse_model_indices(args.model_indices)
    summary = load_summary(args.config_summary)

    missing = [i for i in indices if i not in summary]
    if missing:
        raise SystemExit(f"Indices not in summary {args.config_summary}: {missing}")

    rank, world, local_rank = get_rank_world()
    my_indices = indices[rank::world]
    print(f"[rank{rank}/{world}] handling {len(my_indices)}/{len(indices)} shadows: "
          f"{my_indices}", flush=True)
    if not my_indices:
        return

    import torch
    if torch.cuda.is_available():
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")
        print("[warn] no CUDA visible -- running on CPU (debug only).", flush=True)

    for idx in my_indices:
        row = summary[idx]
        cfg_path = resolve_config_path(row["config_path"], args.config_summary)
        shadow, training = load_shadow_config(cfg_path)
        out_dir = os.path.join(args.output_root, shadow["bank"], shadow["run_name"])

        if is_done(out_dir, STATUS_NAME) and not args.force:
            print(f"[rank{rank}] skip idx {idx} ({shadow['run_name']}): status exists.",
                  flush=True)
            continue

        try:
            train_one_shadow(
                shadow, training, out_dir, rank, world, device,
                run_sanity=not args.no_sanity, sanity_prompts=args.sanity_prompts,
                deterministic=args.deterministic,
            )
        except Exception as exc:  # noqa: BLE001 -- one bad shadow must not kill the queue
            err = f"{type(exc).__name__}: {exc}"
            print(f"[rank{rank}] idx {idx} ({shadow['run_name']}) ERRORED: {err}",
                  file=sys.stderr, flush=True)
            traceback.print_exc()
            write_status(out_dir, {
                "run_name": shadow["run_name"], "bank": shadow["bank"],
                "status": "errored", "error": err, "rank": rank,
            }, STATUS_NAME)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train full-fine-tune shadow models (stage 4).")
    p.add_argument("--model_indices", nargs="+", required=True,
                   help="Indices from config_summary.csv. Ranges + ints: '297-323', '297 300'.")
    p.add_argument("--config-summary", default=DEFAULT_SUMMARY,
                   help=f"Summary CSV (default: {DEFAULT_SUMMARY}).")
    p.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT,
                   help=f"Weights/log root (default: {DEFAULT_OUTPUT_ROOT}).")
    p.add_argument("--sanity-prompts", type=int, default=4,
                   help="Probe prompts generated + CLIP-scored in the sanity gate.")
    p.add_argument("--no-sanity", action="store_true", help="Skip the CLIP sanity gate.")
    p.add_argument("--deterministic", action="store_true",
                   help="Enable cudnn deterministic mode (slower, reproducible).")
    p.add_argument("--force", action="store_true",
                   help="Retrain shadows even if a terminal status file exists.")
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    run(parse_args(argv))


if __name__ == "__main__":
    main()
