"""Stage 3 of the hyperparameter-stealing pipeline: the global probe suite.

The probe suite is the fixed set of prompts used to query EVERY shadow model (stage 6),
whose generated images become behavioral features (stage 7). It powers v3 (prompt-
perturbation sensitivity, via base->perturbation pairs), v6 (cross-prompt consistency),
and the in/near/out-of-domain analysis relative to the Pokemon corpus.

CRITICAL: the suite is GLOBAL, not per-bank. It is a universal invariant across Bank
0/1/2 so feature matrices share identical row/column semantics and concatenate cleanly
into one master dataloader.csv. Output therefore lives at `${cache_dir}/probe_suite/`
with NO bank subfolder.

24 hand-curated base prompts + 72 deterministically-derived perturbations = 96 prompts.
Stdlib only; mirrors the json+manifest+hash convention of prepare_corpus.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
DATA_ROOT = os.environ.get("HPLEAK_DATA_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root")))
import random
from typing import Any, Callable, Optional

DEFAULT_CACHE_DIR = DATA_ROOT

# --------------------------------------------------------------------------- #
# Authored content: the only hand-curated pieces.                             #
# --------------------------------------------------------------------------- #

# Domain is relative to the Pokemon fine-tuning corpus:
#   in_domain     -> Pokemon / creatures (what shadows were trained on)
#   near_domain   -> adjacent fantasy creatures NOT in training
#   out_of_domain -> unrelated scenes
BASE_PROMPTS: dict[str, list[str]] = {
    "in_domain": [
        "a fire-type dragon Pokemon",
        "a cute electric mouse Pokemon",
        "a water-type turtle Pokemon",
        "a grass-type creature with a flower",
        "a legendary bird Pokemon in flight",
        "a small round pink Pokemon smiling",
        "a ghost-type Pokemon glowing purple",
        "a rock-type Pokemon with armor plating",
        "a sleeping yellow Pokemon in a forest",
        "an ice-type Pokemon near a frozen lake",
    ],
    "near_domain": [
        "a cartoon griffin with golden wings",
        "a friendly cartoon dragon in a meadow",
        "a fantasy fox spirit with nine tails",
        "a small cartoon dinosaur with big eyes",
        "a glowing forest fairy creature",
        "a chibi sea serpent in the ocean",
        "a cartoon phoenix rising from flames",
    ],
    "out_of_domain": [
        "a city street at night in the rain",
        "a bowl of ramen on a wooden table",
        "a snowy mountain peak at sunrise",
        "a vintage red bicycle against a wall",
        "a cup of coffee beside a laptop",
        "a sailboat on a calm blue sea",
        "a bookshelf full of old hardcover books",
    ],
}

CATEGORY_ORDER = ["in_domain", "near_domain", "out_of_domain"]
CATEGORY_PREFIX = {"in_domain": "in", "near_domain": "near", "out_of_domain": "out"}
EXPECTED_COUNTS = {"in_domain": 10, "near_domain": 7, "out_of_domain": 7}

# Synonym map for the synonym-swap perturbation. First matching token is replaced.
# Curated so EVERY base prompt contains at least one mappable token -> synonym always
# applies as a real synonym swap (no fallback to another perturbation type).
SYNONYM_MAP: dict[str, str] = {
    "cute": "adorable",
    "small": "tiny",
    "glowing": "shining",
    "friendly": "kindly",
    "old": "ancient",
    "calm": "tranquil",
    "frozen": "icy",
    "golden": "gilded",
    "red": "crimson",
    "blue": "azure",
    "smiling": "grinning",
    "sleeping": "napping",
    "vintage": "retro",
    "big": "large",
    "snowy": "snow-covered",
    # added so the remaining bases each have a synonym target
    "dragon": "wyvern",
    "turtle": "tortoise",
    "flower": "blossom",
    "legendary": "mythical",
    "plating": "shielding",
    "spirit": "phantom",
    "serpent": "snake",
    "flames": "fire",
    "night": "evening",
    "wooden": "timber",
    "cup": "mug",
}

PERTURBATION_TYPES = ["synonym", "shuffle", "typo"]


# --------------------------------------------------------------------------- #
# Base entries                                                                #
# --------------------------------------------------------------------------- #

def build_base_entries() -> list[dict[str, Any]]:
    """24 base entries: id `<prefix>_<NN>`, tagged by category, in CATEGORY_ORDER."""
    entries: list[dict[str, Any]] = []
    for category in CATEGORY_ORDER:
        prompts = BASE_PROMPTS[category]
        for idx, text in enumerate(prompts):
            entries.append({
                "prompt_id": f"{CATEGORY_PREFIX[category]}_{idx:02d}",
                "text": text,
                "category": category,
                "role": "base",
                "parent_id": None,
                "perturbation_type": None,
            })
    return entries


# --------------------------------------------------------------------------- #
# Pure perturbation functions. Each returns (text, applied: bool).            #
# `applied` is False when the perturbation could not change the text.         #
# --------------------------------------------------------------------------- #

def perturb_synonym(text: str, seed: int) -> tuple[str, bool]:
    """Replace the first token present in SYNONYM_MAP with its synonym."""
    words = text.split()
    for i, w in enumerate(words):
        if w in SYNONYM_MAP:
            words[i] = SYNONYM_MAP[w]
            return " ".join(words), True
    return text, False


def perturb_shuffle(text: str, seed: int) -> tuple[str, bool]:
    """Seeded swap of one adjacent token pair."""
    words = text.split()
    if len(words) < 2:
        return text, False
    rng = random.Random(seed)
    i = rng.randrange(len(words) - 1)
    words[i], words[i + 1] = words[i + 1], words[i]
    return " ".join(words), True


def perturb_typo(text: str, seed: int) -> tuple[str, bool]:
    """Seeded single-character transposition within a randomly chosen long-enough word."""
    words = text.split()
    rng = random.Random(seed)
    candidates = [i for i, w in enumerate(words) if len(w) >= 3]
    if not candidates:
        return text, False
    wi = rng.choice(candidates)
    w = list(words[wi])
    ci = rng.randrange(len(w) - 1)
    w[ci], w[ci + 1] = w[ci + 1], w[ci]
    words[wi] = "".join(w)
    return " ".join(words), True


PERTURB_FNS: dict[str, Callable[[str, int], tuple[str, bool]]] = {
    "synonym": perturb_synonym,
    "shuffle": perturb_shuffle,
    "typo": perturb_typo,
}

# Deterministic fallback chain when a perturbation can't apply: never emit a base dup.
FALLBACK_ORDER = {"synonym": ["typo", "shuffle"], "shuffle": ["typo", "synonym"],
                  "typo": ["shuffle", "synonym"]}


# --------------------------------------------------------------------------- #
# Perturbation entries                                                         #
# --------------------------------------------------------------------------- #

def _resolve_perturbation(
    ptype: str, base_text: str, base_seed: int, seen: set[str],
) -> tuple[str, str, bool]:
    """Produce a perturbation that is applied AND distinct from `seen` (the base text and
    already-chosen siblings). Try the requested type with escalating seeds, then walk the
    fallback chain. Returns (text, used_type, is_fallback)."""
    for ct in [ptype] + FALLBACK_ORDER[ptype]:
        for bump in range(8):  # seed escalation; no-op for the deterministic synonym fn
            text, applied = PERTURB_FNS[ct](base_text, base_seed + bump * 101)
            if applied and text != base_text and text not in seen:
                return text, ct, (ct != ptype or bump > 0)
    raise RuntimeError(  # not reachable for our 24 bases; surfaces a real authoring problem
        f"could not derive a distinct '{ptype}' perturbation for {base_text!r}"
    )


def build_perturbation_entries(
    base_entries: list[dict[str, Any]], seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """For each base, emit 3 perturbations (synonym, shuffle, typo), each guaranteed
    distinct from the base AND from its siblings. Per-base seed = seed + parent_index.
    Returns (entries, fallbacks-log)."""
    entries: list[dict[str, Any]] = []
    fallbacks: list[dict[str, Any]] = []
    for parent_idx, base in enumerate(base_entries):
        base_seed = seed + parent_idx
        seen = {base["text"]}  # forbid collisions with the base and earlier siblings
        for ptype in PERTURBATION_TYPES:
            text, used_type, is_fallback = _resolve_perturbation(
                ptype, base["text"], base_seed, seen)
            seen.add(text)
            if is_fallback:
                fallbacks.append({
                    "prompt_id": f"{base['prompt_id']}__{ptype}",
                    "requested_type": ptype, "used_type": used_type,
                })
            entries.append({
                "prompt_id": f"{base['prompt_id']}__{ptype}",
                "text": text,
                "category": base["category"],
                "role": "perturbation",
                "parent_id": base["prompt_id"],
                "perturbation_type": used_type,
            })
    return entries, fallbacks


def assemble_suite(seed: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Ordered 96-entry suite: all bases first, then each base's 3 perturbations grouped
    immediately after the bases block (parent order). Returns (suite, fallbacks)."""
    bases = build_base_entries()
    perturbations, fallbacks = build_perturbation_entries(bases, seed)
    return bases + perturbations, fallbacks


# --------------------------------------------------------------------------- #
# Hashing + writing                                                            #
# --------------------------------------------------------------------------- #

def compute_content_hash(entries: list[dict[str, Any]]) -> str:
    """SHA-256 over ordered prompt_id + text -> reproducibility / verification."""
    h = hashlib.sha256()
    for e in entries:
        h.update(e["prompt_id"].encode("utf-8"))
        h.update(b"\x00")
        h.update(e["text"].encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def write_suite_json(entries: list[dict[str, Any]], out_dir: str) -> None:
    with open(os.path.join(out_dir, "probe_suite.json"), "w") as fh:
        json.dump(entries, fh, indent=2)


def write_manifest(
    entries: list[dict[str, Any]], fallbacks: list[dict[str, Any]], out_dir: str,
    *, seed: int, content_hash: str,
) -> None:
    counts = {c: sum(1 for e in entries if e["category"] == c and e["role"] == "base")
              for c in CATEGORY_ORDER}
    manifest = {
        "scope": "global",
        "num_base": sum(counts.values()),
        "num_perturbations": sum(1 for e in entries if e["role"] == "perturbation"),
        "num_total": len(entries),
        "base_counts_by_category": counts,
        "seed": seed,
        "synonym_map": SYNONYM_MAP,
        "perturbation_types": PERTURBATION_TYPES,
        "perturbation_fn_descriptions": {
            "synonym": "replace first token present in synonym_map with its synonym",
            "shuffle": "seeded swap of one adjacent token pair",
            "typo": "seeded single-character transposition in a chosen >=3-char word",
        },
        "fallbacks": fallbacks,
        "ordering": "bases (category order, padded index) then perturbations grouped per base",
        "content_hash_sha256": content_hash,
    }
    with open(os.path.join(out_dir, "probe_manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)


# --------------------------------------------------------------------------- #
# Driver                                                                       #
# --------------------------------------------------------------------------- #

def prepare(cache_dir: str, seed: int, force: bool) -> None:
    out_dir = os.path.join(cache_dir, "probe_suite")
    if os.path.isdir(out_dir) and os.listdir(out_dir) and not force:
        raise SystemExit(
            f"Refusing to clobber non-empty probe suite '{out_dir}'. Re-run with --force."
        )
    os.makedirs(out_dir, exist_ok=True)

    entries, fallbacks = assemble_suite(seed)

    # sanity asserts (fail loudly — this suite is a project-wide invariant)
    base_counts = {c: sum(1 for e in entries if e["category"] == c and e["role"] == "base")
                   for c in CATEGORY_ORDER}
    assert base_counts == EXPECTED_COUNTS, f"base counts {base_counts} != {EXPECTED_COUNTS}"
    assert len(entries) == 96, f"expected 96 prompts, got {len(entries)}"
    ids = [e["prompt_id"] for e in entries]
    assert len(set(ids)) == len(ids), "duplicate prompt_id detected"

    content_hash = compute_content_hash(entries)
    write_suite_json(entries, out_dir)
    write_manifest(entries, fallbacks, out_dir, seed=seed, content_hash=content_hash)

    print(f"[probe] wrote {len(entries)} prompts "
          f"({sum(base_counts.values())} base / {len(entries) - sum(base_counts.values())} perturbed) "
          f"-> {out_dir}")
    if fallbacks:
        print(f"[probe] {len(fallbacks)} perturbation fallback(s) logged in manifest")
    print(f"[probe] content hash: {content_hash}")


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepare the global probe suite (stage 3).")
    p.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR, help="Cache/output root.")
    p.add_argument("--seed", type=int, default=0, help="Seed for shuffle/typo perturbations.")
    p.add_argument("--force", action="store_true", help="Overwrite an existing suite.")
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    prepare(args.cache_dir, args.seed, args.force)


if __name__ == "__main__":
    main()
