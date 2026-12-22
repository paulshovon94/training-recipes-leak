"""Train bank14 SDXL LoRA victims. Same recipe semantics as train_shadow_model_lora.py.

Kept identical to the SD 1.5 trainer: LoRA targets (to_q/to_k/to_v/to_out.0), PEFT LoraConfig (rank, alpha, dropout),
optimizer construction, seeding, grad-accum, epsilon/v-prediction MSE loss, fp32 adapter with fp16 autocast, status
file name and fields. SDXL-specific: two tokenizers/text encoders (penultimate hidden states concatenated, pooled
embeddings from encoder 2), add_time_ids (1024, 1024, 0, 0, 1024, 1024), VAE in fp32 (SDXL's VAE overflows in fp16),
gradient checkpointing, adapters saved via StableDiffusionXLPipeline.save_lora_weights. Multi-GPU: torchrun
--nproc_per_node=N; each rank trains indices[rank::world] (one victim per GPU at a time).

    torchrun --nproc_per_node=4 code/sdxl/train_sdxl_lora.py --model_indices 2000-2026 \
        --config-summary $HPLEAK_DATA_ROOT/sdxl_bank14/bank14_summary.csv
"""
from __future__ import annotations

import argparse
import os
DATA_ROOT = os.environ.get("HPLEAK_DATA_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data_root")))
import sys
import time
import traceback
from typing import Any, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from shadow_common import (get_rank_world, is_done, load_shadow_config, load_summary,  # noqa: E402
                           parse_model_indices, resolve_config_path, write_status)
from train_shadow_model_lora import (LORA_TARGET_MODULES, STATUS_NAME, _make_optimizer,  # noqa: E402
                                     _seed_everything)

DEFAULT_OUT = DATA_ROOT + "/shadows_sdxl"


def lpt_shard(indices: list[int], steps: dict[int, int], world: int) -> list[list[int]]:
    """Longest-processing-time-first assignment of victims to GPUs (deterministic).

    Each victim is still trained start-to-finish on ONE GPU (no data parallelism), so its optimizer-update count
    and images-per-update are exactly those of its config; only the GPU it lands on changes.
    """
    shards, loads = [[] for _ in range(world)], [0] * world
    for i in sorted(indices, key=lambda j: (-steps[j], j)):
        g = min(range(world), key=lambda w: (loads[w], w))
        shards[g].append(i)
        loads[g] += steps[i]
    return shards


def _sdxl_loader(corpus_path: str, resolution: int, batch_size: int, tok1, tok2, seed: int):
    import torch
    from datasets import load_dataset
    from torchvision import transforms
    ds = load_dataset("imagefolder", data_dir=corpus_path, split="train")
    tf = transforms.Compose([
        transforms.Resize(resolution, interpolation=transforms.InterpolationMode.LANCZOS),
        transforms.CenterCrop(resolution), transforms.ToTensor(), transforms.Normalize([0.5], [0.5])])

    def collate(ex):
        texts = [e["text"] for e in ex]
        tok = lambda t: t(texts, padding="max_length", truncation=True, max_length=t.model_max_length,
                          return_tensors="pt").input_ids
        return {"pixel_values": torch.stack([tf(e["image"].convert("RGB")) for e in ex]).float(),
                "ids1": tok(tok1), "ids2": tok(tok2)}

    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=True, collate_fn=collate,
                                         generator=torch.Generator().manual_seed(seed), num_workers=2,
                                         drop_last=True, pin_memory=True)

    def infinite():
        while True:
            yield from loader
    return infinite(), len(ds)


def train_one(shadow: dict[str, Any], training: dict[str, Any], out_dir: str, rank: int, world: int,
              device, max_steps: Optional[int] = None) -> dict[str, Any]:
    import torch
    from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionXLPipeline, UNet2DConditionModel
    from peft import LoraConfig
    from peft.utils import get_peft_model_state_dict
    from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer

    base, cache = shadow["base_checkpoint"], training.get("cache_dir") or None
    grad_accum = int(training.get("gradient_accumulation_steps", 1))
    steps = int(shadow["fine_tune_steps"]) if max_steps is None else min(max_steps, int(shadow["fine_tune_steps"]))
    res = int(shadow["resolution"])
    started = time.time()
    _seed_everything(int(shadow["seed"]), False)
    f16 = torch.float16

    tok1 = CLIPTokenizer.from_pretrained(base, subfolder="tokenizer", cache_dir=cache)
    tok2 = CLIPTokenizer.from_pretrained(base, subfolder="tokenizer_2", cache_dir=cache)
    te1 = CLIPTextModel.from_pretrained(base, subfolder="text_encoder", cache_dir=cache)
    te2 = CLIPTextModelWithProjection.from_pretrained(base, subfolder="text_encoder_2", cache_dir=cache)
    vae = AutoencoderKL.from_pretrained(base, subfolder="vae", cache_dir=cache)
    unet = UNet2DConditionModel.from_pretrained(base, subfolder="unet", cache_dir=cache)
    sched = DDPMScheduler.from_pretrained(base, subfolder="scheduler", cache_dir=cache)
    vae.requires_grad_(False).eval().to(device, dtype=torch.float32)
    for te in (te1, te2):
        te.requires_grad_(False).eval().to(device, dtype=f16)
    unet.to(device, dtype=torch.float32)
    unet.enable_gradient_checkpointing()

    unet.add_adapter(LoraConfig(r=int(shadow["lora_rank"]), lora_alpha=int(shadow["lora_alpha"]),
                                lora_dropout=float(shadow["lora_dropout"]), target_modules=LORA_TARGET_MODULES,
                                init_lora_weights=True, bias="none"))
    unet.requires_grad_(False)
    params = []
    for n, p in unet.named_parameters():
        if "lora_" in n:
            p.data = p.data.float()
            p.requires_grad_(True)
            params.append(p)
    unet.train()
    opt = _make_optimizer(shadow["optimizer"], params, float(shadow["learning_rate"]))
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))
    data, corpus_n = _sdxl_loader(shadow["corpus_path"], res, int(shadow["batch_size"]), tok1, tok2,
                                  int(shadow["seed"]))
    time_ids = torch.tensor([[res, res, 0, 0, res, res]], dtype=f16, device=device)

    loss_sum, last, diverged, done = 0.0, float("nan"), False, 0
    opt.zero_grad(set_to_none=True)
    for s in range(steps):
        for _ in range(grad_accum):
            b = next(data)
            with torch.no_grad():
                lat = vae.encode(b["pixel_values"].to(device, dtype=torch.float32)).latent_dist.sample()
                lat = (lat * vae.config.scaling_factor).to(f16)
                h1 = te1(b["ids1"].to(device), output_hidden_states=True).hidden_states[-2]
                o2 = te2(b["ids2"].to(device), output_hidden_states=True)
                emb = torch.cat([h1, o2.hidden_states[-2]], dim=-1)
                pooled = o2.text_embeds
            with torch.autocast(device_type=device.type, dtype=f16, enabled=(device.type == "cuda")):
                noise = torch.randn_like(lat)
                t = torch.randint(0, sched.config.num_train_timesteps, (lat.shape[0],), device=device).long()
                noisy = sched.add_noise(lat, noise, t)
                pred = unet(noisy, t, emb, added_cond_kwargs={"text_embeds": pooled,
                                                              "time_ids": time_ids.repeat(lat.shape[0], 1)}).sample
                target = sched.get_velocity(lat, noise, t) if sched.config.prediction_type == "v_prediction" else noise
                loss = torch.nn.functional.mse_loss(pred.float(), target.float())
            if not torch.isfinite(loss):
                diverged = True
                break
            scaler.scale(loss / grad_accum).backward()
            last = loss.item()
            loss_sum += last
        if diverged:
            break
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        done = s + 1
        if done % 50 == 0 or done == steps:
            print(f"[rank{rank}] {shadow['run_name']} step {done}/{steps} loss={last:.4f}", flush=True)

    payload = {"run_name": shadow["run_name"], "bank": shadow["bank"], "rank": rank, "world_size": world,
               "base_checkpoint": base,
               "hyperparameters": {k: shadow[k] for k in ("learning_rate", "batch_size", "fine_tune_steps",
                                                          "lora_rank", "lora_alpha", "lora_dropout", "optimizer", "seed")},
               "corpus_num_images": corpus_n, "steps_requested": int(shadow["fine_tune_steps"]),
               "steps_completed": done, "mean_loss": loss_sum / max(done * grad_accum, 1), "final_loss": last,
               "duration_sec": round(time.time() - started, 1), "resolution": res,
               # documented because SDXL has more attention layers: same nominal rank = more trainable parameters
               "trainable_lora_params": int(sum(p.numel() for p in params)),
               "lora_modules": int(sum(1 for n, _ in unet.named_modules() if n.endswith("lora_A"))),
               "optimizer_updates": done, "micro_batches_per_update": grad_accum,
               "images_per_update": grad_accum * int(shadow["batch_size"])}
    if diverged:
        payload["status"] = "diverged"
        write_status(out_dir, payload, STATUS_NAME)
        return payload
    os.makedirs(out_dir, exist_ok=True)
    StableDiffusionXLPipeline.save_lora_weights(save_directory=out_dir, unet_lora_layers=get_peft_model_state_dict(unet),
                                                safe_serialization=True)
    payload.update({"adapter_file": "pytorch_lora_weights.safetensors", "clip_score": None,
                    "sanity_note": "checked after querying", "status": "complete" if done == int(shadow["fine_tune_steps"]) else "smoke"})
    write_status(out_dir, payload, STATUS_NAME)
    print(f"[rank{rank}] {shadow['run_name']} -> {payload['status']} ({done}/{steps} steps, {payload['duration_sec']}s)", flush=True)
    return payload


def main(argv=None) -> None:
    import torch
    p = argparse.ArgumentParser()
    p.add_argument("--model_indices", nargs="+", required=True)
    p.add_argument("--config-summary", required=True)
    p.add_argument("--output-root", default=DEFAULT_OUT)
    p.add_argument("--max-steps", type=int, default=None, help="smoke test only: cap optimizer steps")
    p.add_argument("--global-world", type=int, default=None, help="total GPUs across all jobs (multi-node split)")
    p.add_argument("--rank-offset", type=int, default=0, help="this job's first global rank")
    a = p.parse_args(argv)
    summary = load_summary(a.config_summary)
    idx = parse_model_indices(a.model_indices)
    rank, world, local = get_rank_world()
    rank, world = rank + a.rank_offset, a.global_world or world
    device = torch.device(f"cuda:{local}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    mine = lpt_shard(idx, {i: int(summary[i]["fine_tune_steps"]) for i in idx}, world)[rank]
    print(f"[rank{rank}] assigned {mine}", flush=True)
    for i in mine:
        shadow, training = load_shadow_config(resolve_config_path(summary[i]["config_path"], a.config_summary))
        out = os.path.join(a.output_root, shadow["bank"], shadow["run_name"])
        if is_done(out, STATUS_NAME):
            print(f"[rank{rank}] skip {i}: status exists", flush=True)
            continue
        try:
            train_one(shadow, training, out, rank, world, device, a.max_steps)
        except Exception as exc:  # noqa: BLE001 -- one bad victim must not kill the queue
            traceback.print_exc()
            write_status(out, {"run_name": shadow["run_name"], "bank": shadow["bank"], "status": "errored",
                               "error": f"{type(exc).__name__}: {exc}", "rank": rank}, STATUS_NAME)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
