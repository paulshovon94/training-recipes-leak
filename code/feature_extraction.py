"""Stage 7 core: behavioral feature extraction (v1-v7) from queried images.

This module is the engine; the thin `create_model_features[_clip|_deit].py` entrypoints
just pick an encoder and call `main(argv, encoder_name=...)`.

Each model's 768 Stage-6 images (96 prompts x 8 seeds) become a fixed 78-dim feature
vector spanning seven behavioral blocks (see the design notes
2026-06-09-create-model-features-design.md). Two phases:
  A. embed -> per-image embeddings + the per-image CLIP text-alignment scalar (cached)
  B. derive -> the 78-dim vector from cached embeddings + the base reference + raw pixels

ALL the feature math (compute_features + the pixel-stat helpers) is pure-numpy and free of
torch/transformers, so it is unit-tested on synthetic fixtures with no GPU. Only the
embedding step imports torch/transformers, lazily.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
DATA_ROOT = os.environ.get("HPLEAK_DATA_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root")))
import sys
import tempfile
import time
import traceback
from typing import Any, Optional

import numpy as np

from image_perturb import PERTURBATIONS, apply_perturbation, utility_metrics
from shadow_common import (
    get_rank_world, is_done, load_shadow_config, load_summary,
    parse_model_indices, resolve_config_path, write_status,
)

STATUS_NAME = "feature_status.json"
EPS = 1e-8

# encoder registry. v5 always uses CLIP regardless of the behavioral encoder.
CLIP_ID = "openai/clip-vit-base-patch32"
ENCODERS: dict[str, dict[str, Any]] = {
    "dinov2": {"hf_id": "facebook/dinov2-base", "kind": "vit", "embed_dim": 768},
    "deit": {"hf_id": "facebook/deit-base-distilled-patch16-224", "kind": "vit", "embed_dim": 768},
    "clip": {"hf_id": CLIP_ID, "kind": "clip", "embed_dim": 512},
}

DEFAULT_QUERIES_ROOT = DATA_ROOT + "/queries"
DEFAULT_PROBE_SUITE = DATA_ROOT + "/probe_suite"
DEFAULT_OUTPUT_ROOT = DATA_ROOT + "/features"
DEFAULT_SUMMARY = "config_summary.csv"

DOMAINS = ["in", "near", "out", "all"]          # v1/v2/v5/v6 + v4/v7 'all'
PERT_TYPES = ["synonym", "shuffle", "typo", "all"]
PERT_DOMAINS = ["in", "near", "out"]
CAT_MAP = {"in_domain": "in", "near_domain": "near", "out_of_domain": "out"}
V4_STATS = ["laplacian_var", "hf_ratio", "grad_mag", "entropy"]
V7_STATS = ["mean_r", "mean_g", "mean_b", "saturation", "lum_mean", "lum_std"]


# --------------------------------------------------------------------------- #
# Probe join (no torch)                                                       #
# --------------------------------------------------------------------------- #

def load_probe_map(probe_dir: str) -> tuple[dict[str, dict], str]:
    """probe_suite.json -> {prompt_id: entry}; also return the manifest content hash."""
    with open(os.path.join(probe_dir, "probe_suite.json")) as fh:
        entries = json.load(fh)
    pmap = {e["prompt_id"]: e for e in entries}
    phash = ""
    mpath = os.path.join(probe_dir, "probe_manifest.json")
    if os.path.isfile(mpath):
        with open(mpath) as fh:
            phash = json.load(fh).get("content_hash_sha256", "")
    return pmap, phash


def build_row_meta(prompt_ids: list[str], pmap: dict[str, dict]) -> list[dict[str, Any]]:
    """Per-row metadata aligned to a model's image-array row order (its index.json
    prompt_ids): category (in/near/out), role, parent_row index, perturbation_type."""
    pid_to_row = {pid: i for i, pid in enumerate(prompt_ids)}
    rows: list[dict[str, Any]] = []
    for pid in prompt_ids:
        e = pmap[pid]
        parent = e.get("parent_id")
        rows.append({
            "prompt_id": pid,
            "category": CAT_MAP[e["category"]],
            "role": e["role"],
            "parent_row": pid_to_row[parent] if parent in pid_to_row else None,
            "pert_type": e.get("perturbation_type"),
        })
    return rows


# --------------------------------------------------------------------------- #
# Pure-numpy math helpers (unit-tested)                                       #
# --------------------------------------------------------------------------- #

def l2norm(x: np.ndarray, axis: int = -1) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=axis, keepdims=True) + EPS)


def _meanstd(values: np.ndarray) -> list[float]:
    v = np.asarray(values, dtype=np.float64).ravel()
    if v.size == 0:
        return [0.0, 0.0]
    return [float(v.mean()), float(v.std())]


def _domain_rows(row_meta: list[dict], dom: str, role: Optional[str] = None) -> list[int]:
    out = []
    for i, r in enumerate(row_meta):
        if role is not None and r["role"] != role:
            continue
        if dom == "all" or r["category"] == dom:
            out.append(i)
    return out


def compute_pixel_stats(images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """images (P,S,H,W,3) uint8 -> (texture (P,S,4), color (P,S,6)).

    texture = [laplacian_var, hf_fft_energy_ratio, grad_mag_mean, hist_entropy]
    color   = [mean_r, mean_g, mean_b, saturation, lum_mean, lum_std]   (RGB/lum in 0..255)
    """
    P, S = images.shape[0], images.shape[1]
    H, W = images.shape[2], images.shape[3]
    tex = np.zeros((P, S, 4), dtype=np.float64)
    col = np.zeros((P, S, 6), dtype=np.float64)
    # high-frequency mask: energy outside a central radius = min(H,W)/8
    cy, cx = H // 2, W // 2
    yy, xx = np.ogrid[:H, :W]
    radius = max(min(H, W) / 8.0, 1.0)
    low_mask = (yy - cy) ** 2 + (xx - cx) ** 2 <= radius ** 2

    for p in range(P):
        for s in range(S):
            img = images[p, s].astype(np.float64)
            r, g, b = img[..., 0], img[..., 1], img[..., 2]
            gray = 0.299 * r + 0.587 * g + 0.114 * b

            # texture
            lap = (gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:]
                   - 4.0 * gray[1:-1, 1:-1]) if (H > 2 and W > 2) else gray
            tex[p, s, 0] = float(np.var(lap))
            F = np.fft.fftshift(np.fft.fft2(gray))
            power = np.abs(F) ** 2
            total = power.sum() + EPS
            tex[p, s, 1] = float((total - power[low_mask].sum()) / total)
            gy, gx = np.gradient(gray)
            tex[p, s, 2] = float(np.sqrt(gx ** 2 + gy ** 2).mean())
            hist, _ = np.histogram(gray, bins=256, range=(0.0, 255.0))
            pdf = hist[hist > 0].astype(np.float64)
            pdf /= pdf.sum()
            tex[p, s, 3] = float(-(pdf * np.log2(pdf)).sum())

            # color
            col[p, s, 0], col[p, s, 1], col[p, s, 2] = r.mean(), g.mean(), b.mean()
            mx = np.maximum(np.maximum(r, g), b)
            mn = np.minimum(np.minimum(r, g), b)
            col[p, s, 3] = float(((mx - mn) / (mx + EPS)).mean())
            col[p, s, 4] = float(gray.mean())
            col[p, s, 5] = float(gray.std())
    return tex, col


def compute_features(
    emb: np.ndarray, base_emb: np.ndarray, v5align: np.ndarray,
    images: Optional[np.ndarray], row_meta: list[dict],
    pixel_stats: Optional[tuple[np.ndarray, np.ndarray]] = None,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Derive the 78-dim feature vector + matching feature_names.

    emb, base_emb: (P,S,D) L2-normalized embeddings. v5align: (P,S) CLIP cosine alignment.
    images: (P,S,H,W,3) uint8. row_meta: per-row probe metadata (build_row_meta).

    pixel_stats: optional precomputed (tex, col) from compute_pixel_stats, shaped
    (P,S,4)/(P,S,6). Supplied by the query-count sweep, which derives the pixel pass once
    at full S and slices the seed axis per m instead of re-scanning the images for every m.
    When given, `images` is unused and may be None.
    """
    P, S, D = emb.shape
    vals: list[float] = []
    names: list[dict[str, Any]] = []

    def add(v: float, block: str, stat: str, **tags: Any) -> None:
        vals.append(float(v))
        names.append({"index": len(vals) - 1, "block": block, "stat": stat, **tags})

    # ---- v1 drift-from-base: cosdist(E[p,s], Base[p,s]) ---------------------- #
    d1 = 1.0 - (emb * base_emb).sum(axis=-1)          # (P,S)
    for dom in DOMAINS:
        rows = _domain_rows(row_meta, dom)
        m, sd = _meanstd(d1[rows])
        add(m, "v1", "mean", domain=dom); add(sd, "v1", "std", domain=dom)

    # ---- v2 diversity: mean pairwise cosdist across the S seeds -------------- #
    iu = np.triu_indices(S, k=1)
    d2 = np.array([(1.0 - emb[p] @ emb[p].T)[iu].mean() for p in range(P)])  # (P,)
    for dom in DOMAINS:
        rows = _domain_rows(row_meta, dom)
        m, sd = _meanstd(d2[rows])
        add(m, "v2", "mean", domain=dom); add(sd, "v2", "std", domain=dom)

    # ---- v3 perturbation sensitivity: cosdist(child, parent), seed-matched --- #
    child_rows = [i for i, r in enumerate(row_meta) if r["role"] == "perturbation"]
    d3 = {c: 1.0 - (emb[c] * emb[row_meta[c]["parent_row"]]).sum(axis=-1) for c in child_rows}
    for t in PERT_TYPES:
        sel = child_rows if t == "all" else [c for c in child_rows if row_meta[c]["pert_type"] == t]
        arr = np.concatenate([d3[c] for c in sel]) if sel else np.array([])
        m, sd = _meanstd(arr)
        add(m, "v3", "mean", pert_type=t); add(sd, "v3", "std", pert_type=t)
    for dom in PERT_DOMAINS:
        sel = [c for c in child_rows if row_meta[c]["category"] == dom]
        arr = np.concatenate([d3[c] for c in sel]) if sel else np.array([])
        m, sd = _meanstd(arr)
        add(m, "v3", "mean", domain=dom); add(sd, "v3", "std", domain=dom)

    # ---- v4 texture (pixel) ------------------------------------------------- #
    tex, col = pixel_stats if pixel_stats is not None else compute_pixel_stats(images)
    for k, sn in enumerate(V4_STATS):
        arr = tex[:, :, k]
        m, sd = _meanstd(arr)
        add(m, "v4", "mean", pixel_stat=sn, domain="all")
        add(sd, "v4", "std", pixel_stat=sn, domain="all")
        for dom in PERT_DOMAINS:
            rows = _domain_rows(row_meta, dom)
            add(_meanstd(arr[rows])[0], "v4", "mean", pixel_stat=sn, domain=dom)

    # ---- v5 CLIP text-image alignment --------------------------------------- #
    for dom in DOMAINS:
        rows = _domain_rows(row_meta, dom)
        m, sd = _meanstd(v5align[rows])
        add(m, "v5", "mean", domain=dom); add(sd, "v5", "std", domain=dom)

    # ---- v6 cross-prompt consistency: spread to per-domain centroid --------- #
    ebar = l2norm(emb.mean(axis=1))                   # (P,D)
    for dom in DOMAINS:
        rows = _domain_rows(row_meta, dom)
        centroid = l2norm(ebar[rows].mean(axis=0))
        spread = 1.0 - ebar[rows] @ centroid
        m, sd = _meanstd(spread)
        add(m, "v6", "mean", domain=dom); add(sd, "v6", "std", domain=dom)

    # ---- v7 color (pixel) --------------------------------------------------- #
    for k, sn in enumerate(V7_STATS):
        m, sd = _meanstd(col[:, :, k])
        add(m, "v7", "mean", pixel_stat=sn); add(sd, "v7", "std", pixel_stat=sn)

    return np.asarray(vals, dtype=np.float32), names


# --------------------------------------------------------------------------- #
# Embedding (torch/transformers; imported lazily)                             #
# --------------------------------------------------------------------------- #

def _load_behavioral(encoder_name: str, device):
    """Return (kind, processor, model) for the behavioral encoder."""
    import torch
    from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor
    spec = ENCODERS[encoder_name]
    if spec["kind"] == "clip":
        proc = CLIPProcessor.from_pretrained(spec["hf_id"])
        model = CLIPModel.from_pretrained(spec["hf_id"]).to(device).eval()
    else:
        proc = AutoImageProcessor.from_pretrained(spec["hf_id"])
        model = AutoModel.from_pretrained(spec["hf_id"]).to(device).eval()
    return spec["kind"], proc, model


def _as_tensor(out):
    """transformers >=5 returns get_{image,text}_features as a ModelOutput, not a bare
    tensor. Pull the projected embedding (pooler_output / image_embeds / text_embeds)."""
    import torch
    if isinstance(out, torch.Tensor):
        return out
    for attr in ("image_embeds", "text_embeds", "pooler_output"):
        v = getattr(out, attr, None)
        if v is not None:
            return v
    raise TypeError(f"cannot extract embedding tensor from {type(out)}")


def _embed_images(kind, proc, model, images_flat: np.ndarray, device, batch_size: int) -> np.ndarray:
    """images_flat (N,H,W,3) uint8 -> (N,D) L2-normalized float32."""
    import torch
    feats = []
    for i in range(0, len(images_flat), batch_size):
        chunk = [np.ascontiguousarray(images_flat[j]) for j in range(i, min(i + batch_size, len(images_flat)))]
        inputs = proc(images=chunk, return_tensors="pt").to(device)
        with torch.no_grad():
            if kind == "clip":
                f = _as_tensor(model.get_image_features(**inputs))
            else:
                f = model(**inputs).last_hidden_state[:, 0]
        f = torch.nn.functional.normalize(f, dim=-1)
        feats.append(f.float().cpu().numpy())
    return np.concatenate(feats, axis=0)


def _clip_textalign(clip_proc, clip_model, img_feats_flat: np.ndarray, texts: list[str],
                    device, P: int, S: int) -> np.ndarray:
    """v5 scalar: cosine(CLIP_img[p,s], CLIP_txt(text_p)) -> (P,S). img_feats_flat are the
    already-normalized CLIP image features (N=P*S, 512)."""
    import torch
    with torch.no_grad():
        tin = clip_proc(text=texts, padding=True, truncation=True, return_tensors="pt").to(device)
        tfeat = torch.nn.functional.normalize(_as_tensor(clip_model.get_text_features(**tin)), dim=-1)
        tfeat = tfeat.float().cpu().numpy()                      # (P,512)
    img = img_feats_flat.reshape(P, S, -1)
    return (img * tfeat[:, None, :]).sum(axis=-1)                # (P,S)


# --------------------------------------------------------------------------- #
# Per-model phases                                                            #
# --------------------------------------------------------------------------- #

def _embeddings_path(out_dir: str) -> str:
    return os.path.join(out_dir, "embeddings.npy")


PIXEL_STATS_NAME = "pixel_stats.npz"


def load_pixel_stats(queries_dir: str):
    """Cached (tex, col) for one model, or None if not cached yet.

    Lives beside images.npy rather than under an encoder directory: pixel statistics are
    computed from raw pixels and are identical for dinov2/clip/deit, so one cache serves
    all three. ~61 KB per model against the 604 MB image array it replaces.
    """
    path = os.path.join(queries_dir, PIXEL_STATS_NAME)
    if not os.path.isfile(path):
        return None
    with np.load(path) as z:
        return z["tex"], z["col"]


def embed_model(images: np.ndarray, out_dir: str, bundle: dict, *, is_base: bool,
                texts: Optional[list[str]], force_embed: bool, batch_size: int) -> None:
    """Phase A: write embeddings.npy (+ v5align.npy for non-base) if missing."""
    os.makedirs(out_dir, exist_ok=True)
    emb_path = _embeddings_path(out_dir)
    v5_path = os.path.join(out_dir, "v5align.npy")
    need_emb = force_embed or not os.path.isfile(emb_path)
    need_v5 = (not is_base) and (force_embed or not os.path.isfile(v5_path))
    if not need_emb and not need_v5:
        return

    P, S = images.shape[0], images.shape[1]
    flat = images.reshape(P * S, *images.shape[2:])
    if need_emb:
        emb = _embed_images(bundle["kind"], bundle["proc"], bundle["model"], flat,
                            bundle["device"], batch_size).reshape(P, S, -1)
        np.save(emb_path, emb.astype(np.float32))
    if need_v5:
        clip_img = _embed_images("clip", bundle["clip_proc"], bundle["clip_model"], flat,
                                 bundle["device"], batch_size)
        align = _clip_textalign(bundle["clip_proc"], bundle["clip_model"], clip_img, texts,
                                bundle["device"], P, S)
        np.save(v5_path, align.astype(np.float32))


def _align_base_seeds(emb: np.ndarray, base_emb: np.ndarray, base_dir: str) -> np.ndarray:
    """Trim the base reference to the seeds the victim was actually queried with.

    v1 pairs a model against the base *per seed* -- `1 - (emb * base_emb).sum(-1)` -- so the
    two arrays must agree on the seed axis. They normally do, because one query root feeds
    both. The inference-shift experiment's `blind` arm deliberately breaks that: the victims
    are re-queried under a shifted setting at m=2, while the base is the untouched reference
    at m=8 (symlinked in, because moving the attacker's reference with their signal would
    destroy the comparison the arm exists to make). Left alone, numpy refuses to broadcast
    (96,2,768) against (96,8,768) and every model in the arm dies.

    query_shadows.py builds one generator per seed in list order and stores the samples in
    that order, and every root here is seeded with a range starting at 0, so the shorter
    seed list is a prefix of the longer one: column j is seed j in both arrays. Trimming the
    base to the victim's first S columns therefore compares like with like -- same prompt,
    same seed, same initial noise -- leaving the fine-tuned weights as the only difference,
    which is exactly what v1 is supposed to measure.

    Averaging the base over all 8 of its seeds instead would blur the reference across
    initial-noise draws the victim never saw, so v1 would carry sampling noise rather than
    drift. The trim is the correct operation, not merely the convenient one.

    A base with FEWER seeds than the victim cannot be paired at all, so that is an error.
    """
    s_v, s_b = emb.shape[1], base_emb.shape[1]
    if s_b == s_v:
        return base_emb
    if s_b < s_v:
        raise ValueError(
            f"base reference has {s_b} seeds but the victim has {s_v}; v1 pairs per seed and "
            f"cannot pair against a shorter base ({base_dir})."
        )
    print(f"[features] base has {s_b} seeds, victim has {s_v} -> trimming base to the first "
          f"{s_v} (seed-aligned prefix)", flush=True)
    return base_emb[:, :s_v]


def features_for_model(out_dir: str, base_dir: str, images: np.ndarray, row_meta: list[dict]):
    """Phase B: load cached emb + base emb + v5align, derive the 78-dim vector."""
    emb = np.load(_embeddings_path(out_dir))
    base_emb = np.load(_embeddings_path(base_dir))
    v5align = np.load(os.path.join(out_dir, "v5align.npy"))
    base_emb = _align_base_seeds(emb, base_emb, base_dir)
    return compute_features(emb, base_emb, v5align, images, row_meta)


# --------------------------------------------------------------------------- #
# Driver                                                                       #
# --------------------------------------------------------------------------- #

def _load_images(path: str) -> np.ndarray:
    return np.load(path, mmap_mode="r")


def _wait_for_base(base_dir: str, timeout: float = 1800.0) -> None:
    """Ranks > 0 block until rank 0 has written the base embeddings (v1 depends on them)."""
    deadline = time.time() + timeout
    emb_path = _embeddings_path(base_dir)
    while not os.path.isfile(emb_path):
        if time.time() > deadline:
            raise SystemExit(f"Timed out waiting for base embeddings: {emb_path}")
        time.sleep(5)


def _process_base(args, bundle, encoder_name: str, rank: int) -> None:
    base_in = os.path.join(args.queries_root, "base", "images.npy")
    base_dir = os.path.join(args.output_root, encoder_name, "base")
    if is_done(base_dir, STATUS_NAME) and not args.force and os.path.isfile(_embeddings_path(base_dir)):
        print(f"[rank{rank}] base embeddings exist -> skip.", flush=True)
        return
    if not os.path.isfile(base_in):
        raise SystemExit(f"Base query images not found: {base_in} (run query_shadows first).")
    print(f"[rank{rank}] embedding base reference -> {base_dir}", flush=True)
    images = _load_images(base_in)
    embed_model(images, base_dir, bundle, is_base=True, texts=None,
                force_embed=args.force_embed, batch_size=args.batch_size)
    write_status(base_dir, {"role": "base", "encoder": encoder_name, "status": "complete",
                            "rank": rank}, STATUS_NAME)


def _process_model(idx: int, row, args, bundle, encoder_name: str, pmap, probe_hash,
                   base_dir: str, rank: int, world: int) -> None:
    cfg = resolve_config_path(row["config_path"], args.config_summary)
    shadow, _ = load_shadow_config(cfg)
    bank, run_name = shadow["bank"], shadow["run_name"]
    out_dir = os.path.join(args.output_root, encoder_name, bank, run_name)
    if is_done(out_dir, STATUS_NAME) and not args.force:
        print(f"[rank{rank}] skip idx {idx} ({run_name}): status exists.", flush=True)
        return

    q_dir = os.path.join(args.queries_root, bank, run_name)
    img_path = os.path.join(q_dir, "images.npy")
    if not os.path.isfile(img_path):
        write_status(out_dir, {"run_name": run_name, "bank": bank, "model_index": idx,
                               "status": "errored", "error": f"missing {img_path}",
                               "rank": rank}, STATUS_NAME)
        print(f"[rank{rank}] idx {idx} ERRORED: missing {img_path}", file=sys.stderr, flush=True)
        return

    started = time.time()
    index = json.load(open(os.path.join(q_dir, "index.json")))
    if probe_hash and index.get("probe_suite_hash") != probe_hash:
        raise SystemExit(f"probe_suite_hash mismatch for {run_name}: index={index.get('probe_suite_hash')} "
                         f"!= suite={probe_hash}. Row alignment is not guaranteed.")
    prompt_ids = index["prompt_ids"]
    row_meta = build_row_meta(prompt_ids, pmap)
    texts = [pmap[pid]["text"] for pid in prompt_ids]
    images = _load_images(img_path)

    # The defence, if one is being measured. Applied to the victim's images only, and
    # BEFORE embedding, so the attacker sees nothing but the degraded output -- both the
    # encoder embeddings and the raw pixel statistics (v4 texture, v7 colour) are computed
    # from the perturbed pixels, which is what a real attacker would have.
    utility = None
    if args.perturb != "none":
        original = images
        images = apply_perturbation(original, args.perturb, args.perturb_strength,
                                    seed=args.perturb_seed + idx)
        utility = utility_metrics(original, images)
        del original

    embed_model(images, out_dir, bundle, is_base=False, texts=texts,
                # Cached embeddings were computed from *different pixels*, so reusing them
                # under a perturbation would silently report the undefended attack.
                force_embed=args.force_embed or args.perturb != "none",
                batch_size=args.batch_size)
    vec, names = features_for_model(out_dir, base_dir, np.asarray(images), row_meta)
    if not np.all(np.isfinite(vec)):
        raise ValueError("non-finite feature value")

    np.save(os.path.join(out_dir, "features.npy"), vec)
    names_text = _write_feature_names(args.output_root, encoder_name, names)

    src_lineage = ""
    qstatus = os.path.join(q_dir, "query_status.json")
    if os.path.isfile(qstatus):
        src_lineage = json.load(open(qstatus)).get("lineage_hash", "")
    lineage = hashlib.sha256((names_text + src_lineage).encode("utf-8")).hexdigest()

    status = {
        "run_name": run_name, "bank": bank, "model_index": idx, "status": "complete",
        "encoder": encoder_name, "embed_dim": int(np.load(_embeddings_path(out_dir)).shape[-1]),
        "num_features": int(vec.shape[0]), "lineage_hash": lineage,
        "probe_suite_hash": index.get("probe_suite_hash", ""),
        "source_query_lineage": src_lineage, "rank": rank, "world_size": world,
        "duration_sec": round(time.time() - started, 1),
    }
    if utility is not None:
        status["perturbation"] = {"kind": args.perturb, "strength": args.perturb_strength,
                                  "seed": args.perturb_seed + idx, **utility}
    write_status(out_dir, status, STATUS_NAME)
    print(f"[rank{rank}] {run_name} -> complete ({vec.shape[0]} feats, "
          f"{round(time.time()-started,1)}s)", flush=True)


def _write_feature_names(output_root: str, encoder_name: str, names: list[dict]) -> str:
    """Write the global per-encoder feature_names.json once; return its text for hashing."""
    path = os.path.join(output_root, encoder_name, "feature_names.json")
    text = json.dumps(names, indent=2, sort_keys=True)
    if not os.path.isfile(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        # Unique temp per writer: concurrent ranks would otherwise share one temp name
        # and the first os.replace would rename it out from under the others.
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix="feature_names.",
                                   suffix=".tmp")
        try:
            with os.fdopen(fd, "w") as fh:
                fh.write(text)
            os.replace(tmp, path)
        except BaseException:
            os.unlink(tmp)
            raise
    return text


PERTURB_MARKER = "perturbation.json"


def _read_marker(path: str) -> Optional[dict]:
    """Read a marker, tolerating one that is absent or not yet complete.

    Returns None when the file cannot be parsed. The atomic write below means a torn
    marker should be unreachable, but a tree written by an older build may still hold a
    zero-byte file, and refusing to start on one would strand that tree permanently: the
    marker is a guard against mixing perturbation settings, not a record worth dying for.
    """
    try:
        with open(path) as fh:
            return json.load(fh)
    except (json.JSONDecodeError, OSError):
        return None


def _assert_perturbation_root(args, encoder_name: str, rank: int = 0) -> None:
    """Bind a feature tree to exactly one perturbation setting, for its whole life.

    The failure this prevents is the expensive one: writing perturbed features into the
    clean tree, or mixing two sweep points in one directory. Neither is detectable
    downstream -- the feature vectors have the same shape and the same finite values, so
    every gate in the pipeline passes and the defence curve is quietly wrong. This is the
    same class of bug as the untrained-shadow defect, so it gets an explicit marker rather
    than a naming convention.
    """
    enc_dir = os.path.join(args.output_root, encoder_name)
    path = os.path.join(enc_dir, PERTURB_MARKER)
    want = {"kind": args.perturb, "strength": float(args.perturb_strength),
            "seed": int(args.perturb_seed)}

    if os.path.isfile(path):
        have = _read_marker(path)
        if have is not None and have != want:
            raise SystemExit(
                f"{enc_dir} already holds features for perturbation {have}, but this run "
                f"asks for {want}. Mixing two settings in one tree makes the defence curve "
                f"unreadable -- point --output-root at a fresh directory.")
        return

    # A tree with existing features but no marker predates this flag: it is unperturbed by
    # definition, so only a perturbed run needs to be stopped.
    has_features = os.path.isdir(enc_dir) and any(
        entry.startswith("bank") for entry in os.listdir(enc_dir))
    if has_features and args.perturb != "none":
        raise SystemExit(
            f"{enc_dir} already holds unperturbed features (no {PERTURB_MARKER}). Writing "
            f"perturbed features into it would silently mix defended and undefended "
            f"models -- point --output-root at a fresh directory.")

    # Every rank validates against an existing marker; only rank 0 creates one. That alone
    # does NOT make the pair safe, which is what the cfg5 arm of the inference-shift sweep
    # discovered: `open(path, "w")` publishes a zero-byte file the instant it is called, so
    # a non-zero rank reaching the isfile() check inside that window read an empty file and
    # died with JSONDecodeError, taking the whole torchrun group with it. Write through a
    # temp file and rename instead -- os.replace is atomic, so the marker is either absent
    # or complete and never observably empty. This is the pattern write_status already uses.
    if rank != 0:
        return
    os.makedirs(enc_dir, exist_ok=True)
    tmp = path + f".tmp.{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(want, fh, indent=2)
    os.replace(tmp, path)


def main(argv: Optional[list[str]] = None, encoder_name: str = "dinov2") -> None:
    args = _parse_args(argv)
    if encoder_name not in ENCODERS:
        raise SystemExit(f"Unknown encoder '{encoder_name}'. Known: {sorted(ENCODERS)}.")

    indices = parse_model_indices(args.model_indices)
    summary = load_summary(args.config_summary)
    missing = [i for i in indices if i not in summary]
    if missing:
        raise SystemExit(f"Indices not in summary {args.config_summary}: {missing}")
    pmap, probe_hash = load_probe_map(args.probe_suite)

    rank, world, local_rank = get_rank_world()
    _assert_perturbation_root(args, encoder_name, rank)
    my_indices = indices[rank::world]
    print(f"[rank{rank}/{world}] encoder={encoder_name}; handling {len(my_indices)}/"
          f"{len(indices)} shadows: {my_indices}", flush=True)

    import torch
    device = torch.device(f"cuda:{local_rank}") if torch.cuda.is_available() else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    else:
        print("[warn] no CUDA visible -- running on CPU (debug only).", flush=True)

    kind, proc, model = _load_behavioral(encoder_name, device)
    bundle = {"kind": kind, "proc": proc, "model": model, "device": device}
    if kind == "clip":
        bundle["clip_proc"], bundle["clip_model"] = proc, model
    else:
        from transformers import CLIPModel, CLIPProcessor
        bundle["clip_proc"] = CLIPProcessor.from_pretrained(CLIP_ID)
        bundle["clip_model"] = CLIPModel.from_pretrained(CLIP_ID).to(device).eval()

    base_dir = os.path.join(args.output_root, encoder_name, "base")
    if not args.skip_base and rank == 0:
        _process_base(args, bundle, encoder_name, rank)
    elif not args.skip_base:
        _wait_for_base(base_dir)

    for idx in my_indices:
        try:
            _process_model(idx, summary[idx], args, bundle, encoder_name, pmap, probe_hash,
                           base_dir, rank, world)
        except Exception as exc:  # noqa: BLE001 -- one bad model must not kill the queue
            err = f"{type(exc).__name__}: {exc}"
            print(f"[rank{rank}] idx {idx} ERRORED: {err}", file=sys.stderr, flush=True)
            traceback.print_exc()
            shadow, _ = load_shadow_config(resolve_config_path(summary[idx]["config_path"],
                                                               args.config_summary))
            out_dir = os.path.join(args.output_root, encoder_name, shadow["bank"], shadow["run_name"])
            write_status(out_dir, {"run_name": shadow["run_name"], "bank": shadow["bank"],
                                   "model_index": idx, "status": "errored", "error": err,
                                   "rank": rank}, STATUS_NAME)


def _parse_args(argv: Optional[list[str]]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Extract v1-v7 behavioral features (stage 7).")
    p.add_argument("--model_indices", nargs="+", required=True,
                   help="Indices from config_summary.csv. Ranges + ints: '0-26', '0-2 5 7'.")
    p.add_argument("--config-summary", default=DEFAULT_SUMMARY)
    p.add_argument("--queries-root", default=DEFAULT_QUERIES_ROOT)
    p.add_argument("--probe-suite", default=DEFAULT_PROBE_SUITE)
    p.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT)
    p.add_argument("--batch-size", type=int, default=64, help="Images per encoder forward.")
    p.add_argument("--skip-base", action="store_true", help="Assume base embeddings exist.")
    p.add_argument("--force", action="store_true", help="Recompute features (reuse cached embeddings).")
    p.add_argument("--force-embed", action="store_true", help="Also re-embed images.")
    p.add_argument("--perturb", default="none", choices=sorted(PERTURBATIONS),
                   help="Output-perturbation defence applied to the VICTIM's images before "
                        "embedding (see image_perturb.py). The base reference is never "
                        "perturbed -- the defender degrades their own outputs, not the "
                        "attacker's copy of the base model.")
    p.add_argument("--perturb-strength", type=float, default=0.0,
                   help="Strength for --perturb; 0 is the identity for every kind.")
    p.add_argument("--perturb-seed", type=int, default=0,
                   help="Base seed for stochastic perturbations. Offset by model index so "
                        "two shadows never receive identical noise.")
    args = p.parse_args(argv)
    if args.perturb != "none" and args.perturb_strength <= 0:
        raise SystemExit(f"--perturb {args.perturb} with strength {args.perturb_strength} "
                         "is the identity; drop --perturb or give a positive strength.")
    return args
