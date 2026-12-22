"""Build bank13's corpus: Pokemon-domain images provably disjoint from the shadows' 833.

WHY THIS EXISTS
---------------
Every pokemon bank in this project shares one corpus -- `prepare_corpus.py` defaults to
`--n -1`, i.e. the *entire* 833-image `pokemon-blip-captions` set, so shadows and victims
train on byte-identical images. That is deliberate (it makes the recipe the only variable)
but it is the strongest form of the attacker-data assumption: the attacker holds the
victim's exact training set.

bank13 relaxes it to the intermediate rung the paper otherwise skips:

    same corpus  ->  [ disjoint sample, same domain ]  ->  different domain (bank10)

The victim trains on Pokemon images the shadows have never seen. If recipe inference still
works, exact training-set knowledge is unnecessary and auxiliary same-domain data suffice.

WHY NOT JUST SPLIT THE 833
--------------------------
The existing shadows already trained on all 833, so no subset of them is unseen. A split
would require retraining the whole 297-model shadow bank. A fresh image source keeps the
shadow bank and the trained predictor completely fixed, which is what makes this a test of
attacker-data mismatch rather than another cross-validation.

SOURCE AND THE CONTAMINATION PROBLEM
------------------------------------
`huggan/pokemon` (7357 images, a Kaggle fan-art compilation) has different provenance from
the lambdalabs BLIP scrape, but it is NOT clean: sampling 400 of its >=384px images against
the 833 found 9 pixel-identical and 58 within 4 hash bits. Fan-art compilations absorb
official artwork. So the source is filtered, not trusted.

Two independent duplicate screens, because either alone is attackable:

  1. Perceptual hash (8x8 average hash), Hamming distance. Catches re-encodes, rescales and
     recompressions that a byte hash misses entirely.
  2. DINOv2 embedding cosine similarity. Catches crops, palette shifts and small edits that
     survive a coarse 64-bit hash.

An image is kept only if it clears BOTH.

CALIBRATING THE HASH CUT (this is subtler than it looks)
--------------------------------------------------------
The obvious calibration -- the naruto corpus, genuinely disjoint, sits at median Hamming 21
-- is the WRONG reference, and using it costs most of the usable pool. naruto is a different
*domain*; a 64-bit average hash scores it far away because the pictures look different, not
because it is disjoint. Same-domain Pokemon art legitimately lands much closer (huggan's
median against the 833 is 8), so a cut at 10 bits would discard thousands of perfectly
distinct images and leave only 429 above 384px -- not enough to build a corpus.

The cut is therefore taken from direct evidence of what duplicates actually look like.
Probing `kvpratama/pokemon-images-dataset`, which is the same artwork pool re-encoded, put
336/400 at distance 0 and 397/400 within 4 bits. True duplicates are concentrated at 0-4.
A cut at 6 sits comfortably above that mass while keeping same-domain originals, and the
DINOv2 screen -- which is semantic, not a 64-bit summary -- then catches the crops, palette
shifts and small edits that a coarse hash cannot resolve.

For reference, across all 7357 source images: 53 are pixel-identical to a shadow image and
893 fall within 4 bits. The source is contaminated; that is precisely why it is screened.

ALPHA IS A TRAP
---------------
Grayscaling an RGBA image ignores alpha, so transparent-background artwork scores as
"disjoint" against the same artwork on white. That flaw made `kvpratama` look clean in an
early probe when it is in fact 336/400 pixel-identical. Everything here composites onto
white before hashing.

CAPTIONS
--------
The 833 carry BLIP captions ("a drawing of a green pokemon with red eyes"). To keep the
*caption* distribution matched -- so the only shift is which images, not how they are
described -- new images are captioned with the same BLIP model rather than given synthetic
or class-label text.

Output matches prepare_corpus.py exactly (imagefolder + metadata.jsonl + manifest), so the
downstream pipeline needs no special case.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
DATA_ROOT = os.environ.get("HPLEAK_DATA_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root")))
from typing import Optional

import numpy as np
import torch
from PIL import Image

DEFAULT_CACHE_DIR = DATA_ROOT
SOURCE_REPO = "huggan/pokemon"
REFERENCE_BANK = "bank1"          # the shadows' corpus -- what we must stay away from
DEFAULT_RESOLUTION = 512
CAPTION_MODEL = "Salesforce/blip-image-captioning-base"
PREPROCESS_RECIPE = "rgba_on_white -> resize_shorter_side_lanczos -> center_crop -> png"

# See "CALIBRATING THE HASH CUT" above: 6 sits above the 0-4 band where real duplicates
# concentrate, without discarding same-domain originals the way a cross-domain null would.
HASH_REJECT_MAX = 6               # reject if min Hamming distance <= this
EMBED_REJECT_MIN = 0.90           # reject if max DINOv2 cosine similarity >= this
MIN_WIDTH = 320                   # below this, upscaling to 512 is a quality confound


# --------------------------------------------------------------------------- #
# Image handling                                                               #
# --------------------------------------------------------------------------- #

def to_rgb_on_white(img: Image.Image) -> Image.Image:
    """Flatten any alpha onto white. Required before hashing OR training: the reference
    corpus is opaque, so comparing an un-composited RGBA image to it is meaningless."""
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img)
    return img.convert("RGB")


def ahash_bits(img: Image.Image) -> np.ndarray:
    """64-bit average hash as a uint8 bit vector (so XOR+sum gives Hamming distance)."""
    g = to_rgb_on_white(img).convert("L").resize((8, 8), Image.LANCZOS)
    a = np.asarray(g, dtype=np.float32)
    return (a > a.mean()).flatten().astype(np.uint8)


def preprocess_image(img: Image.Image, resolution: int) -> Image.Image:
    """Identical geometry to prepare_corpus.py, plus the alpha flatten."""
    img = to_rgb_on_white(img)
    w, h = img.size
    scale = resolution / min(w, h)
    new_w, new_h = round(w * scale), round(h * scale)
    img = img.resize((new_w, new_h), Image.LANCZOS)
    left, top = (new_w - resolution) // 2, (new_h - resolution) // 2
    return img.crop((left, top, left + resolution, top + resolution))


# --------------------------------------------------------------------------- #
# Duplicate screens                                                            #
# --------------------------------------------------------------------------- #

def load_reference(cache_dir: str, bank: str) -> tuple[np.ndarray, list[Image.Image]]:
    """Hashes and images of the corpus the shadows actually trained on."""
    d = os.path.join(cache_dir, "corpus", bank, "images")
    files = sorted(f for f in os.listdir(d) if f.endswith(".png"))
    imgs = [Image.open(os.path.join(d, f)).copy() for f in files]
    return np.stack([ahash_bits(i) for i in imgs]), imgs


def dinov2_embed(images: list[Image.Image], device: str, batch: int = 32) -> np.ndarray:
    """L2-normalised DINOv2 CLS embeddings -- the second, finer duplicate screen."""
    from transformers import AutoImageProcessor, AutoModel
    name = "facebook/dinov2-base"
    proc = AutoImageProcessor.from_pretrained(name)
    model = AutoModel.from_pretrained(name).to(device).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(images), batch):
            chunk = [to_rgb_on_white(im) for im in images[i:i + batch]]
            px = proc(images=chunk, return_tensors="pt").to(device)
            emb = model(**px).last_hidden_state[:, 0]
            out.append(torch.nn.functional.normalize(emb, dim=-1).cpu().numpy())
    return np.concatenate(out)


# --------------------------------------------------------------------------- #
# Captioning                                                                   #
# --------------------------------------------------------------------------- #

def undegenerate(caption: str, max_repeats: int = 3) -> str:
    """Collapse beam-search repetition collapse.

    Plain beam search on fan art -- which often carries watermarks and caption text baked
    into the image -- degenerates badly: a first pass produced "a pokemon pokemon pokemon
    ..." x20 and "the legend legend legend ..." x29. Measured against the reference corpus,
    17.8% of captions had a word repeated 4+ times versus 0.7% for the shadows' own 833 and
    1.0% for naruto. Left in, that is a CAPTION shift riding along with the image shift,
    and the experiment's whole claim is that only the images differ.

    Generation flags suppress most of it; this is the belt-and-braces pass for whatever
    still slips through. Consecutive duplicates are dropped, then the caption is truncated
    before any word's (max_repeats+1)-th occurrence.
    """
    words = caption.split()
    out: list[str] = []
    seen: dict[str, int] = {}
    for w in words:
        if out and w == out[-1]:
            continue                      # "ant ant ant" -> "ant"
        if seen.get(w, 0) >= max_repeats:
            break                         # truncate rather than emit a degenerate tail
        seen[w] = seen.get(w, 0) + 1
        out.append(w)
    return " ".join(out).strip()


def blip_caption(images: list[Image.Image], device: str, batch: int = 16) -> list[str]:
    """Caption with the same BLIP family used to build the reference corpus, so the
    caption distribution is matched and only the images differ.

    no_repeat_ngram_size=3 forbids a trigram recurring (which is what the collapse looks
    like) while leaving ordinary English repetition -- "a ... of a ..." -- untouched; a
    bigram block would be too aggressive and would forbid legitimate phrasing.
    """
    from transformers import BlipForConditionalGeneration, BlipProcessor
    proc = BlipProcessor.from_pretrained(CAPTION_MODEL)
    model = BlipForConditionalGeneration.from_pretrained(CAPTION_MODEL).to(device).eval()
    caps: list[str] = []
    with torch.no_grad():
        for i in range(0, len(images), batch):
            chunk = [to_rgb_on_white(im) for im in images[i:i + batch]]
            px = proc(images=chunk, return_tensors="pt").to(device)
            ids = model.generate(**px, max_new_tokens=30, num_beams=3,
                                 no_repeat_ngram_size=3, repetition_penalty=1.2)
            caps.extend(proc.batch_decode(ids, skip_special_tokens=True))
    return [undegenerate(c.strip()) for c in caps]


# --------------------------------------------------------------------------- #
# Driver                                                                       #
# --------------------------------------------------------------------------- #

def build(bank: str, n: int, cache_dir: str, resolution: int, force: bool,
          source_repo: str, seed: int, min_width: int, hash_max: int,
          embed_min: float) -> None:
    from datasets import load_dataset

    out_dir = os.path.join(cache_dir, "corpus", bank)
    if os.path.isdir(out_dir) and os.listdir(out_dir) and not force:
        raise SystemExit(f"Refusing to clobber non-empty corpus '{out_dir}'. Use --force.")
    os.makedirs(out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ref_hashes, ref_images = load_reference(cache_dir, REFERENCE_BANK)
    print(f"[disjoint] reference: {len(ref_hashes)} shadow-corpus images", flush=True)

    ds = load_dataset(source_repo, split="train", cache_dir=os.path.join(cache_dir, "datasets"))
    imcol = next(c for c in ds.column_names if c in ("image", "img", "images"))
    print(f"[disjoint] source {source_repo}: {len(ds)} images", flush=True)

    # --- screen 1: resolution, then perceptual hash -------------------------- #
    kept: list[tuple[int, Image.Image]] = []
    n_small = n_hash = 0
    for i in range(len(ds)):
        im = ds[i][imcol]
        if min(im.size) < min_width:
            n_small += 1
            continue
        d = int((ref_hashes ^ ahash_bits(im)).sum(axis=1).min())
        if d <= hash_max:
            n_hash += 1
            continue
        kept.append((i, im.copy()))
    print(f"[disjoint] dropped {n_small} below {min_width}px, "
          f"{n_hash} within {hash_max} hash bits -> {len(kept)} survive", flush=True)

    # --- screen 2: DINOv2 nearest neighbour ---------------------------------- #
    cand_emb = dinov2_embed([im for _, im in kept], device)
    ref_emb = dinov2_embed(ref_images, device)
    sim = cand_emb @ ref_emb.T
    max_sim = sim.max(axis=1)
    ok = max_sim < embed_min
    print(f"[disjoint] dropped {(~ok).sum()} at DINOv2 cosine >= {embed_min} "
          f"-> {ok.sum()} clean", flush=True)
    kept = [k for k, good in zip(kept, ok) if good]
    max_sim = max_sim[ok]

    if len(kept) < n:
        raise SystemExit(
            f"Only {len(kept)} clean images survive both screens but {n} requested. "
            f"Lower --n, or relax --min-width (currently {min_width}px)."
        )

    # --- deterministic draw --------------------------------------------------- #
    rng = np.random.default_rng(seed)
    pick = sorted(rng.choice(len(kept), size=n, replace=False).tolist())
    chosen = [kept[p] for p in pick]
    chosen_sim = [float(max_sim[p]) for p in pick]
    print(f"[disjoint] drew {n} (seed={seed}); worst residual DINOv2 similarity "
          f"{max(chosen_sim):.4f}", flush=True)

    captions = blip_caption([im for _, im in chosen], device)

    # Caption health gate. The first build shipped 17.8% repetition-collapsed captions
    # against the reference corpus's 0.7%, which would have made this a caption shift as
    # well as an image shift. Fail loudly rather than train 27 victims on a bad corpus.
    def _worst_rep(c: str) -> int:
        w = c.split()
        return max((w.count(x) for x in set(w)), default=0)

    degenerate = [c for c in captions if _worst_rep(c) >= 4]
    ref_caps = [json.loads(line)["text"]
                for line in open(os.path.join(cache_dir, "corpus", REFERENCE_BANK,
                                              "metadata.jsonl"))]
    ref_rate = sum(1 for c in ref_caps if _worst_rep(c) >= 4) / len(ref_caps)
    rate = len(degenerate) / len(captions)
    print(f"[disjoint] caption health: {rate * 100:.1f}% repetition-collapsed "
          f"(reference corpus {ref_rate * 100:.1f}%)", flush=True)
    if rate > max(3 * ref_rate, 0.03):
        raise SystemExit(
            f"REFUSING: {rate * 100:.1f}% of captions are repetition-collapsed against the "
            f"reference corpus's {ref_rate * 100:.1f}%. That is a caption shift riding along "
            f"with the image shift. Worst example: {max(captions, key=_worst_rep)[:120]!r}"
        )

    # --- write ---------------------------------------------------------------- #
    images_dir = os.path.join(out_dir, "images")
    os.makedirs(images_dir, exist_ok=True)
    rows = []
    for pos, ((src_idx, im), cap) in enumerate(zip(chosen, captions)):
        fname = f"{pos:06d}.png"
        preprocess_image(im, resolution).save(os.path.join(images_dir, fname))
        rows.append({"file_name": f"images/{fname}", "text": cap, "source_index": src_idx})

    with open(os.path.join(out_dir, "metadata.jsonl"), "w") as fh:
        for r in rows:
            fh.write(json.dumps({"file_name": r["file_name"], "text": r["text"]}) + "\n")

    h = hashlib.sha256()
    for r in rows:
        with open(os.path.join(out_dir, r["file_name"]), "rb") as fh:
            h.update(fh.read())
        h.update(r["text"].encode("utf-8"))
    content_hash = h.hexdigest()

    manifest = {
        "repo_id": source_repo,
        "split": "train",
        "requested_n": n,
        "seed": seed,
        "resolution": resolution,
        "preprocess": PREPROCESS_RECIPE,
        "num_images": len(rows),
        "num_skipped": 0,
        "skipped_source_indices": [],
        "content_hash_sha256": content_hash,
        "disjointness": {
            "reference_bank": REFERENCE_BANK,
            "reference_n": len(ref_hashes),
            "min_width": min_width,
            "hash_reject_max_hamming": hash_max,
            "embed_reject_min_cosine": embed_min,
            "caption_model": CAPTION_MODEL,
            "caption_repetition_rate": rate,
            "caption_repetition_rate_reference": ref_rate,
            "dropped_below_min_width": n_small,
            "dropped_by_hash": n_hash,
            "dropped_by_embedding": int((~ok).sum()),
            "clean_pool": len(kept),
            "worst_residual_cosine": max(chosen_sim),
            # Disclosed because it is a real difference from the shadow corpus: the 833
            # reference images are mostly DOWN-scaled to 512, while some of these are
            # up-scaled to it. Reported so the paper can state it rather than be asked.
            "source_short_side": {
                "min": int(min(min(im.size) for _, im in chosen)),
                "median": float(np.median([min(im.size) for _, im in chosen])),
                "max": int(max(min(im.size) for _, im in chosen)),
                "n_upscaled_to_512": int(sum(1 for _, im in chosen if min(im.size) < 512)),
            },
        },
        "examples": [
            {"file_name": r["file_name"], "source_index": r["source_index"], "text": r["text"]}
            for r in rows
        ],
    }
    with open(os.path.join(out_dir, "corpus_manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)

    print(f"[disjoint] wrote {len(rows)} images -> {out_dir}", flush=True)
    print(f"[disjoint] content hash: {content_hash}", flush=True)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build a disjoint same-domain corpus (bank13).")
    p.add_argument("--bank", default="bank13")
    p.add_argument("--n", type=int, default=833, help="Size; matches the shadow corpus.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR)
    p.add_argument("--resolution", type=int, default=DEFAULT_RESOLUTION)
    p.add_argument("--force", action="store_true")
    p.add_argument("--source-repo", default=SOURCE_REPO)
    p.add_argument("--min-width", type=int, default=MIN_WIDTH,
                   help="Reject below this; upscaling far past it is a quality confound.")
    p.add_argument("--hash-reject-max", type=int, default=HASH_REJECT_MAX,
                   help="Reject if within this Hamming distance of a shadow image.")
    p.add_argument("--embed-reject-min", type=float, default=EMBED_REJECT_MIN,
                   help="Reject if DINOv2 cosine to a shadow image reaches this.")
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    a = parse_args(argv)
    build(a.bank, a.n, a.cache_dir, a.resolution, a.force, a.source_repo, a.seed,
          a.min_width, a.hash_reject_max, a.embed_reject_min)


if __name__ == "__main__":
    main()
