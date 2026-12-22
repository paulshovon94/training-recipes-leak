"""Stage 1 of the hyperparameter-stealing pipeline: shadow-model config generation.

Generates one YAML config per shadow model plus a `config_summary.csv` index across
all banks. Downstream stages select shadows from the summary via `--model_indices`.

This implements **Bank 0** (the 27-model LoRA pilot, full factorial) and **Bank 1**
(270-model stratified sample over a 7-axis, 972-config grid) and is structured so
Bank 2 (full fine-tune) slots in later by adding a `BankSpec` -- without touching
the generation core.

Stdlib + PyYAML only; no torch/diffusers import, so this runs fast anywhere.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import os
DATA_ROOT = os.environ.get("HPLEAK_DATA_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root")))
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

import numpy as np
import yaml

# --------------------------------------------------------------------------- #
# Fixed, project-wide constants. Placeholders flagged at exit. #
# --------------------------------------------------------------------------- #

BASE_CHECKPOINT = "stable-diffusion-v1-5/stable-diffusion-v1-5"  # fixed base for all shadows (live HF slug; the old runwayml/ repo was removed)
CACHE_DIR = DATA_ROOT                     # hard-coded absolute path; per-machine
RESOLUTION = 512                                    # fixed across all banks

# config_summary.csv columns, in order (one CSV for all banks).
SUMMARY_COLUMNS = [
    "model_index", "bank", "run_name", "fine_tune_method",
    "learning_rate", "batch_size", "fine_tune_steps",
    "lora_rank", "lora_alpha", "lora_dropout", "optimizer",
    "seed", "base_checkpoint", "config_path",
]


# --------------------------------------------------------------------------- #
# Data model                                                                  #
# --------------------------------------------------------------------------- #

@dataclass
class ShadowConfig:
    """The variable, per-model definition -- carries all label-bearing fields."""
    model_index: int
    bank: str
    seed: int
    fine_tune_method: str
    run_name: str
    # label-bearing hyperparameters
    learning_rate: float
    batch_size: int
    fine_tune_steps: int
    lora_rank: int
    lora_alpha: int
    lora_dropout: float
    optimizer: str
    # fixed references
    base_checkpoint: str = BASE_CHECKPOINT
    corpus_path: str = ""
    probe_suite_path: str = ""
    resolution: int = RESOLUTION


@dataclass
class TrainingConfig:
    """The fixed training scaffolding -- identical for every shadow in a bank."""
    gradient_accumulation_steps: int = 4
    mixed_precision: str = "fp16"
    cache_dir: str = CACHE_DIR
    output_dir: str = "runs"
    wandb_project: str = "diffusion-hparam-stealing"
    wandb_mode: str = "online"
    sanity_fid_threshold: float = 200.0
    sanity_clip_threshold: float = 0.20


@dataclass
class BankSpec:
    """Declarative description of one bank -- the extensibility hook."""
    name: str                       # "bank0"
    method: str                     # "lora" | "full"
    grid: dict[str, list]           # axis_name -> values enumerated (factorial)
    constants: dict[str, Any]       # fixed per-bank fields merged into every shadow
    sampler: str                    # "factorial" | "stratified"
    n_samples: Optional[int] = None  # None for factorial; e.g. 270 for Bank 1
    sampler_seed: int = 42          # base RNG seed for the stratified sampler
    disjoint_from: Optional[str] = None  # if set, draw a sample disjoint from this bank
    # Per-bank base checkpoint, for cross-architecture victim banks. Defaults to the
    # project-wide SD v1.5 so every existing bank is unchanged.
    #
    # A bank on a different base MUST be queried and featurised under its own
    # --output-root/--queries-root: the base reference is derived from those roots
    # (query_shadows writes <output-root>/base/, feature_extraction reads
    # <queries-root>/base/), and v1 measures drift FROM that reference. Scored against an
    # SD 1.5 base, an SD 2.1 victim's v1 would silently become "architecture gap +
    # fine-tuning" instead of "fine-tuning", with nothing raising an error.
    base_checkpoint: str = BASE_CHECKPOINT


# --------------------------------------------------------------------------- #
# Bank definitions. Add Bank 1 / Bank 2 here later; the core is untouched.     #
# --------------------------------------------------------------------------- #

BANK0 = BankSpec(
    name="bank0",
    method="lora",
    grid={
        "learning_rate": [1e-5, 5e-5, 1e-4],
        "fine_tune_steps": [200, 800, 2000],
        "lora_rank": [4, 16, 64],
    },
    constants={
        "lora_alpha": 16,
        "lora_dropout": 0.0,
        "optimizer": "adamw",
        "batch_size": 4,
        "seed": 0,
    },
    sampler="factorial",
    n_samples=None,
)

BANK1 = BankSpec(
    name="bank1",
    method="lora",
    grid={
        "learning_rate": [1e-5, 5e-5, 1e-4],
        "fine_tune_steps": [200, 800, 2000],
        "lora_rank": [4, 16, 64],
        "lora_alpha": [8, 16, 32],
        "batch_size": [1, 4, 8],
        "lora_dropout": [0.0, 0.1],
        "optimizer": ["adamw", "sgd"],
    },
    constants={"seed": 0},
    sampler="stratified",
    n_samples=270,
)

BANK2 = BankSpec(
    name="bank2",
    method="full",
    grid={
        # LR partially overlaps the LoRA banks (1e-5, 1e-4) so `learning_rate` only
        # weakly correlates with method; 1e-6 keeps full-FT from all-diverging. steps
        # and batch fully overlap the LoRA banks -> clean steps/batch heads.
        "learning_rate": [1e-6, 1e-5, 1e-4],
        "fine_tune_steps": [200, 800, 2000],
        "batch_size": [1, 4, 8],
    },
    # The LoRA-only heads do not apply to a full fine-tune. Sentinel 0 / 0 / 0.0 flags
    # them as N/A; create_dataloader maps non-LoRA models to a reserved N/A class index
    # and excludes these sentinels from the LoRA-head class lists.
    constants={
        "lora_rank": 0,
        "lora_alpha": 0,
        "lora_dropout": 0.0,
        "optimizer": "adamw",
        "seed": 0,
    },
    sampler="factorial",
    n_samples=None,
)

BANK3 = BankSpec(
    name="bank3",
    method="lora",
    # Identical 7-axis LoRA grid to BANK1: bank3 is the Bank 1 *extension*, a second
    # stratified 270-draw DISJOINT from bank1. The union (bank1 + bank3) is a balanced
    # 540-shadow sample (180/180/180 on the 3-level axes, 270/270 on the 2-level axes).
    grid={
        "learning_rate": [1e-5, 5e-5, 1e-4],
        "fine_tune_steps": [200, 800, 2000],
        "lora_rank": [4, 16, 64],
        "lora_alpha": [8, 16, 32],
        "batch_size": [1, 4, 8],
        "lora_dropout": [0.0, 0.1],
        "optimizer": ["adamw", "sgd"],
    },
    constants={"seed": 0},
    sampler="stratified",
    n_samples=270,
    sampler_seed=143,           # distinct draw from bank1's seed 42
    disjoint_from="bank1",      # no config tuple is shared with bank1
)

BANK4 = BankSpec(
    name="bank4",
    method="lora",
    # SGD learning-rate CALIBRATION sweep, not a study bank.
    #
    # bank1/bank3 shipped 270 SGD shadows that never trained: the LR axis {1e-5, 5e-5, 1e-4}
    # was sized for AdamW's adaptive scaling, and plain SGD (momentum 0, no warmup, no
    # clipping) moved ||B|| by at most 0.0017 against AdamW's 0.24-22. Those models were the
    # base checkpoint, which made the `optimizer` head trivially separable.
    #
    # This bank brackets the plausible SGD range so the main study can pick the LRs whose
    # ACHIEVED DRIFT overlaps the AdamW population (v1_all_mean mean 0.434, range
    # 0.036-0.950; ||B|| >= 0.24). rank is varied because ||A|| scales with sqrt(rank), and
    # steps is bracketed at both ends because drift at 200 steps need not rank the LRs the
    # same way as at 2000.
    grid={
        "learning_rate": [1e-3, 1e-2, 5e-2, 1e-1, 5e-1],
        "lora_rank": [4, 16, 64],
        "fine_tune_steps": [200, 2000],
    },
    constants={
        "lora_alpha": 16,
        "lora_dropout": 0.0,
        "optimizer": "sgd",
        "batch_size": 4,
        "seed": 0,
    },
    sampler="factorial",        # 5 x 3 x 2 = 30 shadows
    n_samples=None,
)

BANK5 = BankSpec(
    name="bank5",
    method="lora",
    # VARIANCE study: the same 9 configs at 3 seeds, so every headline head gets an error
    # bar. Everything else is single-seed.
    #
    # `seed` is an ordinary axis here -- it is already a first-class ShadowConfig field that
    # drives _seed_everything, the dataloader shuffle generator and the sanity-gate noise,
    # and it is the last token of run_name, so these coexist with bank0's seed-0 runs
    # without colliding. Kept product-shaped (lr x rank x seed) because BankSpec.grid is a
    # Cartesian product; an arbitrary config list would need a new sampler branch.
    #
    # steps is fixed at the middle level so the 27 shadows spend their budget on the two
    # heads with the most signal (lora_rank, learning_rate) rather than spreading thin.
    grid={
        "learning_rate": [1e-5, 5e-5, 1e-4],
        "lora_rank": [4, 16, 64],
        "seed": [0, 1, 2],
    },
    constants={
        "fine_tune_steps": 800,
        "lora_alpha": 16,
        "lora_dropout": 0.0,
        "optimizer": "adamw",
        "batch_size": 4,
    },
    sampler="factorial",        # 3 x 3 x 3 = 27 shadows
    n_samples=None,
)

BANK6 = BankSpec(
    name="bank6",
    method="lora",
    # SGD study bank at MATCHED DRIFT -- the honest replacement for bank1/bank3's dead
    # SGD half, and the bank that makes the `optimizer` head a real result.
    #
    # The LR axis is deliberately NOT the AdamW one. bank4's calibration showed the two
    # optimizers have no usable overlap: AdamW works at 1e-5..1e-4 (||B|| 0.24-22), while
    # vanilla SGD sits in a linear-response regime where ||B|| ~ lr*steps/sqrt(rank) and
    # only reaches AdamW's range at lr ~ 0.5 (||B|| 0.80-0.98 at 2000 steps, 3/3 ranks
    # inside). AdamW at lr=0.5 would diverge immediately, so a shared LR axis does not
    # exist. Matching on ACHIEVED DRIFT is the only fair comparison available; lr 1.0 and
    # 2.0 extend upward toward AdamW's median (3.14), which 0.5 alone does not reach.
    #
    # ANALYSIS CONSTRAINT: because the LR axes are disjoint by construction, `learning_rate`
    # must be evaluated WITHIN optimizer, never pooled across bank6 and the AdamW banks --
    # pooled, the LR value alone would identify the optimizer. The `optimizer` head is the
    # one that pools, and only over drift-comparable subsets.
    #
    # Structure otherwise mirrors BANK1/BANK3 exactly so the comparison is like-for-like.
    grid={
        "learning_rate": [0.5, 1.0, 2.0],
        "fine_tune_steps": [200, 800, 2000],
        "lora_rank": [4, 16, 64],
        "lora_alpha": [8, 16, 32],
        "batch_size": [1, 4, 8],
        "lora_dropout": [0.0, 0.1],
    },
    constants={"optimizer": "sgd", "seed": 0},
    sampler="stratified",       # 270 of the 486-point grid; 270 % 3 == 270 % 2 == 0
    n_samples=270,
    sampler_seed=271,
)

# Cross-architecture second base. NOT a stabilityai/ slug: as of 2026-09 every
# stabilityai/stable-diffusion-2* repo returns RepositoryNotFoundError -- 2-1-base, 2-1,
# 2-base and 2 were all checked and all are gone, the same way runwayml/ removed SD v1.5
# (see BASE_CHECKPOINT above). This community mirror is the highest-download survivor.
#
# Verified before adoption: diffusers layout (unet/text_encoder/vae/tokenizer/scheduler/
# feature_extractor) and text_encoder hidden_size 1024, i.e. OpenCLIP ViT-H against SD
# v1.5's CLIP ViT-L at 768. The differing text encoder and cross-attention width are what
# make this a genuine architecture change rather than another SD 1.5 fine-tune.
#
# Provenance caveat for the writeup: this is a third-party mirror, not a first-party
# release. It is structurally SD 2.1-base, but the paper should say which artefact was used
# rather than implying an official checkpoint.
SD21_BASE = "Manojb/stable-diffusion-2-1-base"

BANK7 = BankSpec(
    name="bank7",
    method="lora",
    # CROSS-ARCHITECTURE PILOT: 9 SD 2.1 victims, to prove the pipeline runs on a second
    # base checkpoint before a full victim bank is committed. Deliberately small -- bank6
    # cost 270 shadows to discover that its design premise was wrong, and the same mistake
    # is cheaper to make here.
    #
    # The 2-1-BASE variant is required, not 2-1: it is natively 512x512, and RESOLUTION is
    # hard-coded at 512 in query_shadows (it also sets the images.npy memmap shape) while
    # the project freezes resolution across banks so output size cannot leak the answer.
    #
    # Must be queried/featurised under its own roots so it gets an SD 2.1 base reference --
    # see BankSpec.base_checkpoint. What this pilot has to establish, in order:
    #   1. training runs at all (SD 2.1's text encoder differs from SD 1.5's)
    #   2. v-prediction is handled -- the trainer branches on the scheduler config
    #   3. the adapters actually move (adapter_stats --assert-trained)
    #   4. querying and feature extraction produce a finite 78-dim vector
    grid={
        "learning_rate": [1e-5, 5e-5, 1e-4],
        "lora_rank": [4, 16, 64],
    },
    constants={
        "fine_tune_steps": 800,
        "lora_alpha": 16,
        "lora_dropout": 0.0,
        "optimizer": "adamw",
        "batch_size": 4,
        "seed": 0,
    },
    sampler="factorial",        # 3 x 3 = 9 shadows
    n_samples=None,
    base_checkpoint=SD21_BASE,
)

BANK8 = BankSpec(
    name="bank8",
    method="lora",
    # CROSS-ARCHITECTURE VICTIM BANK. The question: if the victim's architecture differs
    # from the attacker's shadows, does the attack still work?
    #
    # Same six axes and same stratified draw as bank1/bank3, AdamW-only to match the clean
    # SD 1.5 bank, so the ONLY difference from the same-architecture baseline is the base
    # checkpoint. That is what makes the side-by-side interpretable: any drop is
    # attributable to architecture rather than to a different grid or class balance.
    #
    # n=138 rather than bank3's 135: the stratified sampler requires n divisible by every
    # axis arity, so n must be a multiple of 6 (five 3-level axes plus 2-level dropout).
    # 138 is the nearest valid value; the 3-model difference against bank3 is immaterial.
    #
    # The pilot (bank7, 9 shadows) already established that this base trains, that
    # v-prediction needs no code change, that the adapters move (||B|| 0.85-11.7, median
    # 3.26 against SD 1.5's 3.14), and that features come out finite -- so this bank is a
    # scale-up of a proven path, not a second gamble.
    grid={
        "learning_rate": [1e-5, 5e-5, 1e-4],
        "fine_tune_steps": [200, 800, 2000],
        "lora_rank": [4, 16, 64],
        "lora_alpha": [8, 16, 32],
        "batch_size": [1, 4, 8],
        "lora_dropout": [0.0, 0.1],
    },
    constants={"optimizer": "adamw", "seed": 0},
    sampler="stratified",
    n_samples=138,
    sampler_seed=821,
    base_checkpoint=SD21_BASE,
)

# A popular community SD 1.5 derivative. Same architecture as SD 1.5 -- same UNet, same
# CLIP ViT-L text encoder (hidden 768) -- but different weights, having been further trained
# by a third party. That is the point: it separates "different weights" from "different
# architecture", which bank8 (SD 2.1, OpenCLIP ViT-H, hidden 1024) confounds together.
# It is also the realistic victim: people fine-tune from community checkpoints, not vanilla
# SD 1.5.
SD15_DERIVATIVE = "SG161222/Realistic_Vision_V5.1_noVAE"

# Reduced bank size for the three generality probes. n must be divisible by every axis
# arity (five 3-level axes plus 2-level dropout), so a multiple of 6; 72 is ~half of bank8's
# 138 and still gives a usable accuracy estimate on a held-out victim set.
GENERALITY_N = 72

BANK9 = BankSpec(
    name="bank9",
    method="lora",
    # GENERALITY PROBE 2 of 3: different base WEIGHTS, same architecture.
    #
    # The three probes decompose the question "does the attack survive a shift?":
    #   bank8  SD 2.1            -> different architecture AND weights
    #   bank9  SD 1.5 derivative -> different weights, SAME architecture   <- this bank
    #   bank10 different corpus  -> same base entirely, different training data
    # Read together they attribute any degradation to the right cause. Read alone, bank8
    # would leave "architecture" and "weights" inseparable.
    #
    # Corpus stays pokemon so the only variable is the base checkpoint.
    grid={
        "learning_rate": [1e-5, 5e-5, 1e-4],
        "fine_tune_steps": [200, 800, 2000],
        "lora_rank": [4, 16, 64],
        "lora_alpha": [8, 16, 32],
        "batch_size": [1, 4, 8],
        "lora_dropout": [0.0, 0.1],
    },
    constants={"optimizer": "adamw", "seed": 0},
    sampler="stratified",
    n_samples=GENERALITY_N,
    sampler_seed=911,
    base_checkpoint=SD15_DERIVATIVE,
)

BANK10 = BankSpec(
    name="bank10",
    method="lora",
    # GENERALITY PROBE 3 of 3: different CORPUS, same base checkpoint.
    #
    # Victims fine-tuned on naruto-blip-captions rather than pokemon-blip-captions, on
    # vanilla SD 1.5, so the base is identical to the attacker's shadows and the ONLY
    # variable is the fine-tuning data.
    #
    # The corpus is subsampled to 833 images to match pokemon exactly (naruto ships 1221),
    # so this measures a DOMAIN shift and not a data-volume difference -- see the
    # prepare_corpus --n flag in the launcher.
    #
    # NOTE the probe suite is NOT changed. Its in/near/out-of-domain labels are defined
    # relative to the POKEMON corpus, so for these victims "in-domain" means the shadows'
    # domain, not the victim's. That is the honest attacker's position -- they do not know
    # the victim's corpus -- and changing the suite would force re-querying every existing
    # shadow because of the probe_suite_hash gate.
    grid={
        "learning_rate": [1e-5, 5e-5, 1e-4],
        "fine_tune_steps": [200, 800, 2000],
        "lora_rank": [4, 16, 64],
        "lora_alpha": [8, 16, 32],
        "batch_size": [1, 4, 8],
        "lora_dropout": [0.0, 0.1],
    },
    constants={"optimizer": "adamw", "seed": 0},
    sampler="stratified",
    n_samples=GENERALITY_N,
    sampler_seed=1013,
)

# --------------------------------------------------------------------------- #
# Off-grid victim banks. Values absent from the attacker's shadow grid, so the  #
# attack is tested on hyperparameters it has never seen.                        #
# --------------------------------------------------------------------------- #

BANK11 = BankSpec(
    name="bank11",
    method="lora",
    # THE RANK LADDER -- the claim-bearing off-grid experiment.
    #
    # rank takes six values absent from the shadow bank; every OTHER axis is sampled
    # on-grid and stratified exactly as bank1/bank3. Fixing the other axes would give a
    # cleaner ladder but would recreate the bank5 problem: its learning-rate figure is
    # uncitable precisely because the rest of the recipe was held constant. Varying them
    # keeps this comparable to E3's 77.9-81.5% transfer baseline.
    #
    # n=48 is divisible by every axis arity (6, 3, 3, 3, 3, 2), which the stratified
    # sampler requires.
    grid={
        "lora_rank": [6, 8, 12, 24, 32, 48],
        "learning_rate": [1e-5, 5e-5, 1e-4],
        "fine_tune_steps": [200, 800, 2000],
        "lora_alpha": [8, 16, 32],
        "batch_size": [1, 4, 8],
        "lora_dropout": [0.0, 0.1],
    },
    constants={"optimizer": "adamw", "seed": 0},
    sampler="stratified",
    n_samples=48,
    sampler_seed=1117,
)

BANK12 = BankSpec(
    name="bank12",
    method="lora",
    # JOINT OFF-GRID -- supportive, and the designated first casualty if GPU time slips.
    #
    # rank stays on-grid while every other axis moves off it, asking whether the attack
    # still reads rank when the rest of the recipe is entirely unseen. Deliberately NOT
    # split one-axis-at-a-time: four axes at six victims each would be underpowered, and
    # the joint question has no attribution problem because it is not a per-axis claim.
    #
    # Every off-grid value is the geometric midpoint of its bracketing on-grid pair:
    # alpha sqrt(8*16)~12, steps sqrt(800*2000)~1200, lr sqrt(1e-5*5e-5)~2.2e-5,
    # batch sqrt(1*4)=2. The grid is log-spaced, so "midway" is well defined.
    #
    # lora_dropout is fixed at 0.0: it is the one head established as unrecoverable in all
    # 12 generality cells, so an off-grid dropout value would spend victims on a null head.
    grid={
        "lora_rank": [4, 16, 64],
        "lora_alpha": [12, 24],
        "fine_tune_steps": [400, 1200],
        "learning_rate": [2.2e-5, 7.1e-5],
        "batch_size": [2, 6],
    },
    constants={"lora_dropout": 0.0, "optimizer": "adamw", "seed": 0},
    sampler="stratified",
    n_samples=24,
    sampler_seed=1223,
)

BANK13 = BankSpec(
    name="bank13",
    method="lora",
    # THE DATA-KNOWLEDGE LADDER's missing rung: a DISJOINT SAME-DOMAIN corpus.
    #
    # Every pokemon bank shares one corpus (prepare_corpus.py defaults to --n -1, the
    # entire 833-image set), so in the primary experiment the attacker holds the victim's
    # exact training images. bank10 jumps straight from that to a different domain. This
    # bank fills the gap:
    #
    #   same corpus (bank3)  ->  disjoint sample, same domain (HERE)  ->  naruto (bank10)
    #
    # The corpus is built by prepare_disjoint_corpus.py from a different-provenance pokemon
    # image pool, screened against the shadows' 833 by BOTH perceptual hash and DINOv2
    # embedding distance. Splitting the existing 833 would not work: the shadows already
    # trained on all of them, so no subset is unseen without retraining the 297-model bank.
    #
    # FULL FACTORIAL, not stratified, over exactly the three axes this bank can speak to:
    # rank (the strongest fingerprint), alpha (the other strong LoRA head) and lr (an
    # optimisation rather than adapter parameter -- it tests whether the two kinds of
    # hyperparameter survive a data shift equally). 3x3x3 = 27 victims, 9 per class per
    # head, balanced by construction and trivially legible.
    #
    # steps/batch/dropout are held at grid values rather than varied: 27 models spread over
    # all six axes would be too sparse to interpret, and this is an assumption-relaxation
    # probe, not a re-estimate of headline accuracy. steps=800 and batch=4 are the middle
    # grid values; dropout=0.0 because it is the one head unrecoverable in all 12 generality
    # cells, so varying it would spend victims on a known null.
    grid={
        "learning_rate": [1e-5, 5e-5, 1e-4],
        "lora_rank": [4, 16, 64],
        "lora_alpha": [8, 16, 32],
    },
    constants={
        "fine_tune_steps": 800,
        "batch_size": 4,
        "lora_dropout": 0.0,
        "optimizer": "adamw",
        "seed": 0,
    },
    sampler="factorial",
    n_samples=None,
)

# Order matters: --banks defaults to sorted(BANKS), and generate() assigns contiguous
# model_index blocks in that order. Every new bank name must sort AFTER every existing one,
# or indices 0-593 shift and the hardcoded ranges in every submit_*_bank*.sbatch break.
#
# CAUTION: "bank10" sorts BEFORE "bank2" lexicographically. sorted(BANKS) would therefore
# renumber everything from bank2 onward. generate() is always invoked with an explicit
# --banks list in the launchers for exactly this reason; the canonical order is the numeric
# one below, and BANK_ORDER is what any caller should pass.
BANKS: dict[str, BankSpec] = {
    BANK0.name: BANK0, BANK1.name: BANK1, BANK2.name: BANK2, BANK3.name: BANK3,
    BANK4.name: BANK4, BANK5.name: BANK5, BANK6.name: BANK6, BANK7.name: BANK7,
    BANK8.name: BANK8, BANK9.name: BANK9, BANK10.name: BANK10,
    BANK11.name: BANK11, BANK12.name: BANK12, BANK13.name: BANK13,
}

# The canonical index order. NOT sorted(BANKS): "bank10" sorts before "bank2", so a
# lexicographic order would insert bank10 third and renumber every index from bank2 onward,
# silently invalidating the model_index -> shadow mapping for every bank already trained and
# every hardcoded range in the submit_*.sbatch launchers. Append new banks to the END.
BANK_ORDER: list[str] = [
    "bank0", "bank1", "bank2", "bank3", "bank4",
    "bank5", "bank6", "bank7", "bank8", "bank9", "bank10",
    "bank11", "bank12", "bank13",
]
assert set(BANK_ORDER) == set(BANKS), "BANK_ORDER must list every bank exactly once"


# --------------------------------------------------------------------------- #
# Run-name encoding                                                            #
# --------------------------------------------------------------------------- #

def _fmt_lr(lr: float) -> str:
    """1e-5 -> '1e-05', 5e-5 -> '5e-05', 1e-4 -> '1e-04'."""
    return f"{lr:.0e}"


def build_run_name(bank: str, method: str, params: dict[str, Any]) -> str:
    """`key<value>` token encoding, parsed back into labels by create_dataloader.py.

    e.g. bank0_lora_lr1e-05_bs4_steps200_rank4_alpha16_drop0.0_optadamw_seed0
    """
    return "_".join([
        bank,
        method,
        f"lr{_fmt_lr(params['learning_rate'])}",
        f"bs{params['batch_size']}",
        f"steps{params['fine_tune_steps']}",
        f"rank{params['lora_rank']}",
        f"alpha{params['lora_alpha']}",
        f"drop{params['lora_dropout']}",
        f"opt{params['optimizer']}",
        f"seed{params['seed']}",
    ])


# --------------------------------------------------------------------------- #
# Config generation                                                            #
# --------------------------------------------------------------------------- #

def _factorial_params(spec: BankSpec) -> list[dict[str, Any]]:
    """Cartesian product over the grid axes (in definition order), merged with
    constants. Deterministic: re-runs yield identical ordering."""
    axes = list(spec.grid.keys())          # definition order -> stable nesting
    value_lists = [spec.grid[a] for a in axes]
    rows: list[dict[str, Any]] = []
    for combo in itertools.product(*value_lists):
        params = dict(spec.constants)
        params.update(dict(zip(axes, combo)))
        rows.append(params)
    return rows


def _stratified_rows(
    spec: BankSpec, seed: int = 42, exclude: frozenset = frozenset()
) -> list[tuple[int, ...]]:
    """Build `spec.n_samples` balanced level-index rows from `spec.grid`.

    Balanced column construction: for each axis, build a length-n array with
    each level-index repeated n/k times (k = number of levels) and shuffle it
    independently. Zipping the columns into rows preserves each axis's marginal
    distribution exactly. Duplicate rows -- and any row colliding with `exclude`
    (the level-index rows of another bank, for a disjoint draw) -- are then
    repaired via targeted same-axis swaps that re-check uniqueness against both
    the other rows and `exclude`, which leaves marginals untouched.

    With `exclude=frozenset()` (the default) no row is ever forbidden by it, so
    the repair sequence -- and thus the resulting draw -- is byte-identical to
    the original single-bank sampler (this preserves bank0/bank1 on regeneration).
    """
    axes = list(spec.grid.keys())
    n = spec.n_samples

    columns: list[np.ndarray] = []
    for i, axis in enumerate(axes):
        k = len(spec.grid[axis])
        if n % k != 0:
            raise ValueError(f"n_samples={n} not divisible by len({axis})={k}")
        col = np.tile(np.arange(k), n // k)
        np.random.default_rng(seed + i).shuffle(col)
        columns.append(col)

    rows: list[tuple[int, ...]] = [tuple(int(c[r]) for c in columns) for r in range(n)]

    # Dedup repair: swap one axis's value between a bad row (seen-before, or in
    # `exclude`) and a random other row, accepting only if both rows become
    # globally unique AND disjoint from `exclude`.
    rng = np.random.default_rng(seed + len(axes))
    seen: dict[tuple[int, ...], int] = {}
    for r in range(n):
        row = rows[r]
        if row not in seen and row not in exclude:
            seen[row] = r
            continue
        for _attempt in range(2000):
            axis_i = int(rng.integers(0, len(axes)))
            p = int(rng.integers(0, n))
            if p == r:
                continue
            new_r = rows[r][:axis_i] + (rows[p][axis_i],) + rows[r][axis_i + 1:]
            new_p = rows[p][:axis_i] + (rows[r][axis_i],) + rows[p][axis_i + 1:]
            if new_r == new_p:
                continue
            others = {rows[i] for i in range(n) if i != r and i != p}
            if new_r in others or new_p in others:
                continue
            if new_r in exclude or new_p in exclude:
                continue
            rows[r], rows[p] = new_r, new_p
            seen[new_r] = r
            break
        else:
            raise RuntimeError(f"Could not repair duplicate row at index {r}")

    if len(set(rows)) != n:
        raise RuntimeError("Stratified sampler produced duplicate rows after repair.")
    if exclude and not set(rows).isdisjoint(exclude):
        raise RuntimeError("Stratified sampler produced rows overlapping `exclude`.")

    print(f"[{spec.name}] stratified marginal counts (n={n}):")
    for i, axis in enumerate(axes):
        levels = spec.grid[axis]
        target = n // len(levels)
        counts = Counter(row[i] for row in rows)
        for li, level in enumerate(levels):
            if counts.get(li, 0) != target:
                raise RuntimeError(
                    f"Axis '{axis}' level {level!r}: count {counts.get(li, 0)} != "
                    f"target {target}."
                )
        breakdown = ", ".join(f"{level}={counts.get(li, 0)}" for li, level in enumerate(levels))
        print(f"  {axis:16s} {breakdown}")

    return rows


def _stratified_params(
    spec: BankSpec, seed: int = 42, exclude: frozenset = frozenset()
) -> list[dict[str, Any]]:
    """Map a stratified draw (`_stratified_rows`) back to param dicts merged with
    `spec.constants`. Public contract: `BankSpec -> list[dict]`."""
    axes = list(spec.grid.keys())
    rows = _stratified_rows(spec, seed=seed, exclude=exclude)
    param_rows: list[dict[str, Any]] = []
    for row in rows:
        params = dict(spec.constants)
        for i, axis in enumerate(axes):
            params[axis] = spec.grid[axis][row[i]]
        param_rows.append(params)
    return param_rows


def build_configs_params(spec: BankSpec) -> list[dict[str, Any]]:
    """Resolve a bank's param-dict rows from its sampler, handling a disjoint draw.

    For a `disjoint_from` bank, the referenced bank's level-index rows are
    reconstructed deterministically (its own `sampler_seed`, no exclude) and passed
    as the `exclude` set so this bank's draw shares no config tuple with it.
    """
    if spec.sampler == "factorial":
        return _factorial_params(spec)
    if spec.sampler == "stratified":
        exclude: frozenset = frozenset()
        if spec.disjoint_from is not None:
            ref = BANKS[spec.disjoint_from]
            exclude = frozenset(_stratified_rows(ref, seed=ref.sampler_seed))
        return _stratified_params(spec, seed=spec.sampler_seed, exclude=exclude)
    raise ValueError(f"Unknown sampler '{spec.sampler}' for bank '{spec.name}'.")


def build_configs(spec: BankSpec, start_index: int) -> list[ShadowConfig]:
    """Build the ShadowConfig list for one bank, assigning contiguous model_index
    values from `start_index`."""
    param_rows = build_configs_params(spec)

    corpus_path = os.path.join(CACHE_DIR, "corpus", spec.name)
    # The probe suite is a GLOBAL invariant across all banks (stage 3), so it has no
    # per-bank segment -- every shadow is queried with the byte-identical prompt set.
    probe_suite_path = os.path.join(CACHE_DIR, "probe_suite")

    configs: list[ShadowConfig] = []
    for offset, params in enumerate(param_rows):
        idx = start_index + offset
        run_name = build_run_name(spec.name, spec.method, params)
        configs.append(ShadowConfig(
            model_index=idx,
            bank=spec.name,
            seed=params["seed"],
            fine_tune_method=spec.method,
            run_name=run_name,
            learning_rate=params["learning_rate"],
            batch_size=params["batch_size"],
            fine_tune_steps=params["fine_tune_steps"],
            lora_rank=params["lora_rank"],
            lora_alpha=params["lora_alpha"],
            lora_dropout=params["lora_dropout"],
            optimizer=params["optimizer"],
            corpus_path=corpus_path,
            probe_suite_path=probe_suite_path,
            base_checkpoint=spec.base_checkpoint,
        ))
    return configs


# --------------------------------------------------------------------------- #
# Writing                                                                      #
# --------------------------------------------------------------------------- #

def write_shadow_yaml(shadow: ShadowConfig, training: TrainingConfig, path: str) -> None:
    """One YAML per shadow with top-level `shadow:` and `training:` keys."""
    doc = {"shadow": asdict(shadow), "training": asdict(training)}
    with open(path, "w") as fh:
        yaml.safe_dump(doc, fh, default_flow_style=False, sort_keys=False)


def summary_row(shadow: ShadowConfig, config_path: str) -> dict[str, Any]:
    return {
        "model_index": shadow.model_index,
        "bank": shadow.bank,
        "run_name": shadow.run_name,
        "fine_tune_method": shadow.fine_tune_method,
        "learning_rate": shadow.learning_rate,
        "batch_size": shadow.batch_size,
        "fine_tune_steps": shadow.fine_tune_steps,
        "lora_rank": shadow.lora_rank,
        "lora_alpha": shadow.lora_alpha,
        "lora_dropout": shadow.lora_dropout,
        "optimizer": shadow.optimizer,
        "seed": shadow.seed,
        "base_checkpoint": shadow.base_checkpoint,
        "config_path": config_path,
    }


def write_summary_csv(rows: list[dict[str, Any]], path: str) -> None:
    """Atomic write: temp file -> rename."""
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


# --------------------------------------------------------------------------- #
# Driver                                                                       #
# --------------------------------------------------------------------------- #

def generate(bank_names: list[str], out_dir: str, summary_path: str, force: bool) -> None:
    training = TrainingConfig()
    all_rows: list[dict[str, Any]] = []
    start_index = 0

    for bank_name in bank_names:
        if bank_name not in BANKS:
            raise SystemExit(
                f"Unknown bank '{bank_name}'. Defined banks: {sorted(BANKS)}."
            )
        spec = BANKS[bank_name]
        configs = build_configs(spec, start_index)

        # uniqueness check across run names within this generation call
        run_names = {c.run_name for c in configs}
        if len(run_names) != len(configs):
            raise SystemExit(f"Duplicate run_name detected in bank '{bank_name}'.")

        bank_dir = os.path.join(out_dir, spec.name, spec.method)
        if os.path.isdir(bank_dir) and os.listdir(bank_dir) and not force:
            raise SystemExit(
                f"Refusing to clobber non-empty '{bank_dir}'. Re-run with --force."
            )
        os.makedirs(bank_dir, exist_ok=True)

        for cfg in configs:
            fname = f"shadow_{cfg.model_index:03d}.yaml"
            cfg_path = os.path.join(bank_dir, fname)
            write_shadow_yaml(cfg, training, cfg_path)
            all_rows.append(summary_row(cfg, cfg_path))

        print(f"[{spec.name}] wrote {len(configs)} configs -> {bank_dir}")
        start_index += len(configs)

    # global run_name uniqueness across all banks generated this call
    all_run_names = [r["run_name"] for r in all_rows]
    if len(set(all_run_names)) != len(all_run_names):
        raise SystemExit("Duplicate run_name detected across banks.")

    write_summary_csv(all_rows, summary_path)
    print(f"[summary] wrote {len(all_rows)} rows -> {summary_path}")

    print(
        "\n[!] Placeholder check: 'base_checkpoint' "
        f"({BASE_CHECKPOINT}) and 'cache_dir' ({CACHE_DIR}) are defaults -- "
        "verify both per-machine before training."
    )


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate shadow-model configs (Bank 0).")
    p.add_argument(
        "--banks", nargs="+", default=BANK_ORDER,
        help=f"Banks to generate. Defined: {sorted(BANKS)}. Default: all.",
    )
    p.add_argument("--out-dir", default="configs", help="Config output root.")
    p.add_argument("--summary", default="config_summary.csv", help="Summary CSV path.")
    p.add_argument("--force", action="store_true", help="Overwrite existing configs.")
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    generate(args.banks, args.out_dir, args.summary, args.force)


if __name__ == "__main__":
    main()
