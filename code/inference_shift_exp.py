"""Inference-condition shift (E15): does the fingerprint survive a different sampler?

The threat model so far assumes the victim generates with the attacker's sampler, step
count and guidance scale. Training hyperparameters are upstream of generation; sampler and
guidance are downstream. This measures what a mismatch costs.

Two arms per setting, differing only in the base reference the features are computed
against:

  blind    victim @ shifted, base @ reference  -- the realistic attacker, who does not know
                                                  the victim's sampler. v1 folds in the gap.
  matched  victim @ shifted, base @ shifted    -- isolates the fingerprint from the gap.

Running both decomposes the outcome instead of silently picking a threat model, exactly as
E11's aware/blind split did.

Victims are bank3, the same held-out set as E3, so the unshifted baseline is the E3 number
by construction rather than a nearby one.

CPU only: the features are already on disk.

Baseline structure note: results_transfer.json (written by experiment.py's --train-banks/
--test-banks path, `run_transfer`) nests per-model results under a top-level "transfer"
key -- {"meta": ..., "chance": {head: float}, "transfer": {model_name: {head: record}}} --
not model names directly at the top level. `_best_model_head` reads that "transfer" block,
and `evaluate_arm` below produces its own per-model result in exactly the same shape, so the
same helper reads both the baseline and the shifted-arm result.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
DATA_ROOT = os.environ.get("HPLEAK_DATA_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root")))
from typing import Any, Optional

import attack_eval as ae
import experiment as ex

DEFAULT_FEATURES_ROOT = DATA_ROOT + "/features"
DEFAULT_SHIFT_ROOT = DATA_ROOT + "/features_inf"
ARMS = ["blind", "matched"]


def retention(shifted_acc: float, baseline_acc: float, chance: float) -> float:
    """Share of the baseline's excess-over-chance that survives the shift.

    Deliberately unclamped: E11 saw 101% retention on one arm, and clamping would hide a
    real effect behind a ceiling. NaN when the baseline is itself at chance, because the
    ratio is undefined rather than zero. Computed per head against that head's OWN chance
    level -- never a global constant, since chance varies with the number of classes on a
    head's grid.
    """
    denom = baseline_acc - chance
    if abs(denom) < 1e-9:
        return math.nan
    return (shifted_acc - chance) / denom


def _best_model_head(per_model: dict[str, dict], head: str) -> Optional[tuple[str, dict]]:
    """Best-accuracy (model_name, record) for `head` across a {model_name: {head: record}}
    result, matching how the paper reports best-model-per-head.

    A record with acc_mean=None -- transfer_eval's sentinel for a head with zero on-grid
    test rows -- is never picked as "best"; it carries no accuracy to compare. Returns None
    if the head is absent everywhere or every model skipped it.

    The model name is returned alongside the record (not just the record) because this
    function is applied INDEPENDENTLY to the shifted arm and the baseline: retention can
    legitimately be best-nn2-shifted over best-rf-baseline, and a reader of the output must
    be able to see that the two sides were not necessarily won by the same architecture.
    """
    best_name, best = None, None
    for name, heads in per_model.items():
        if not isinstance(heads, dict):
            continue
        rec = heads.get(head)
        if not isinstance(rec, dict) or rec.get("acc_mean") is None:
            continue
        if best is None or rec["acc_mean"] > best["acc_mean"]:
            best_name, best = name, rec
    return (best_name, best) if best is not None else None


def head_retention(shifted_rec: Optional[dict], baseline_rec: Optional[dict],
                   shifted_model: Optional[str] = None,
                   baseline_model: Optional[str] = None) -> dict[str, Any]:
    """Combine one head's shifted-arm and baseline records into a retention summary.

    Either side can be missing outright, or present but unscored (acc_mean=None, the
    skipped-head sentinel transfer_eval emits for zero on-grid test rows). Both cases must
    read as "this head could not be scored" -- `"available": False` -- never as retention
    0.0, which would claim the shift destroyed a signal that was simply never measured.

    `shifted_model`/`baseline_model` name which classifier's record won "best" on each side
    (see `_best_model_head`) -- retention can legitimately be best-nn2-shifted over
    best-rf-baseline, and the output must say so rather than implying a single model's
    number throughout.
    """
    if shifted_rec is None or baseline_rec is None:
        return {"available": False}
    shifted_acc = shifted_rec.get("acc_mean")
    baseline_acc = baseline_rec.get("acc_mean")
    if shifted_acc is None or baseline_acc is None:
        return {"available": False}
    chance = shifted_rec.get("chance")
    if chance is None:
        chance = baseline_rec.get("chance")
    return {
        "available": True,
        "shifted_acc": shifted_acc,
        "baseline_acc": baseline_acc,
        "chance": chance,
        "retention": retention(shifted_acc, baseline_acc, chance),
        "shifted_model": shifted_model,
        "baseline_model": baseline_model,
    }


def evaluate_arm(train_ds: ae.Dataset, test_csv: str, mappings_path: str,
                 args: argparse.Namespace) -> dict[str, dict[str, Any]]:
    """Transfer-evaluate one (setting, arm) feature tree against the shadow bank.

    Mirrors experiment.py's `run_transfer`: for each requested model, `--n-repeats`
    independently seeded fits (never one seeded model reused, which would give an
    `acc_std` of exactly 0 -- see `ae.transfer_eval`'s docstring), scored with
    `ae.transfer_eval`. Returns {model_name: {head: record}}, the same shape
    results_transfer.json's "transfer" key holds, so `_best_model_head` reads either.
    """
    test_ds = ae.load_dataset(test_csv, mappings_path)
    eval_heads = train_ds.eval_heads()
    if not eval_heads:
        raise SystemExit(f"no evaluable head in the training dataset backing {mappings_path}")
    head_classes = {h: train_ds.head_info[h]["n_classes"] for h in eval_heads}

    seeded: dict[str, list] = {}
    included: list[str] = []
    for r in range(args.n_repeats):
        rep_args = copy.copy(args)
        rep_args.seed = args.seed + r
        built, included = ex.build_models(args.models, train_ds, rep_args,
                                          head_classes=head_classes)
        for name in included:
            seeded.setdefault(name, []).append(built[name])

    per_model: dict[str, Any] = {}
    for name in included:
        per_model[name] = ae.transfer_eval(seeded[name], train_ds, test_ds, eval_heads,
                                           args.permutations, args.seed)
    return per_model


def run(args: argparse.Namespace) -> None:
    enc_dir = os.path.join(args.features_root, args.encoder)
    dataloader_path = os.path.join(enc_dir, "dataloader.csv")
    mappings_path = os.path.join(enc_dir, "label_mappings.json")
    if not os.path.isfile(dataloader_path) or not os.path.isfile(mappings_path):
        raise SystemExit(
            f"missing {dataloader_path} or {mappings_path}. Build the shadow-bank dataloader "
            f"for --encoder {args.encoder} first with:\n"
            f"  python create_dataloader.py --encoder {args.encoder}")
    train_ds = ae.load_dataset(dataloader_path, mappings_path)

    baseline_path = os.path.join(enc_dir, "results_transfer.json")
    if not os.path.isfile(baseline_path):
        raise SystemExit(
            f"missing {baseline_path}. The unshifted baseline is the E3 held-out-victim "
            "transfer run (train bank0+bank1, test bank3); produce it first with:\n"
            f"  python experiment.py --encoder {args.encoder} --features-root "
            f"{args.features_root} --train-banks bank0 bank1 --test-banks bank3")
    with open(baseline_path) as fh:
        baseline = json.load(fh)
    baseline_transfer = baseline.get("transfer")
    if not isinstance(baseline_transfer, dict) or not baseline_transfer:
        raise SystemExit(
            f"{baseline_path} has no non-empty 'transfer' section -- is this really a "
            "results_transfer.json produced by experiment.py --train-banks/--test-banks?")

    out: dict[str, Any] = {
        "meta": {"encoder": args.encoder, "settings": list(args.settings), "arms": ARMS,
                 "models": args.models, "n_repeats": args.n_repeats, "seed": args.seed,
                 "baseline_path": baseline_path,
                 # The shifted arms are queried at fewer seeds than the m=8 baseline (see
                 # submit_inference_shift.sbatch's --seeds range) -- this is the
                 # machine-readable anchor for the caveat the paper must state alongside
                 # any shifted-arm number.
                 "m": args.m, "baseline_m": args.baseline_m},
        "settings": {},
    }

    for setting in args.settings:
        out["settings"][setting] = {}
        for arm in ARMS:
            csv_path = os.path.join(args.shift_root, setting, arm,
                                    args.encoder, "dataloader.csv")
            if not os.path.isfile(csv_path):
                print(f"[shift] missing {csv_path}; skipping {setting}/{arm}")
                continue
            per_model = evaluate_arm(train_ds, csv_path, mappings_path, args)
            heads = sorted({h for heads_dict in per_model.values() for h in heads_dict})

            summary: dict[str, Any] = {}
            for head in heads:
                shifted_named = _best_model_head(per_model, head)
                baseline_named = _best_model_head(baseline_transfer, head)
                shifted_model, shifted_best = shifted_named if shifted_named else (None, None)
                baseline_model, baseline_best = (
                    baseline_named if baseline_named else (None, None))
                summary[head] = head_retention(shifted_best, baseline_best,
                                               shifted_model, baseline_model)
            out["settings"][setting][arm] = {"transfer": per_model, "summary": summary}

            rank = summary.get("lora_rank", {"available": False})
            if rank.get("available"):
                print(f"[shift] {setting}/{arm}: lora_rank acc={rank['shifted_acc']:.3f} "
                      f"(baseline {rank['baseline_acc']:.3f}, "
                      f"retention {rank['retention']:.2f})")
            else:
                print(f"[shift] {setting}/{arm}: lora_rank unavailable "
                      "(skipped, or no baseline record)")

    out_path = args.out or os.path.join(args.shift_root, f"results_shift_{args.encoder}.json")
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"[shift] results -> {out_path}")


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Inference-condition shift (E15).")
    p.add_argument("--encoder", default="dinov2")
    p.add_argument("--features-root", default=DEFAULT_FEATURES_ROOT)
    p.add_argument("--shift-root", default=DEFAULT_SHIFT_ROOT)
    p.add_argument("--settings", nargs="+",
                   default=["euler", "steps20", "steps50", "cfg5", "cfg12"])
    p.add_argument("--models", nargs="+", default=["rf", "logreg", "xgb", "nn2"])
    p.add_argument("--n-repeats", type=int, default=5,
                   help="independently seeded fits per model, for a real acc_std "
                        "(matches submit_crossarch_eval.sbatch's N_REPEATS).")
    p.add_argument("--m", type=int, default=2,
                   help="images per prompt used to query the SHIFTED arms (see "
                        "submit_inference_shift.sbatch's --seeds range) -- recorded in "
                        "meta so the paper's required m=2-vs-m=8 caveat has a "
                        "machine-readable anchor, not just a comment in a launcher.")
    p.add_argument("--baseline-m", type=int, default=8,
                   help="images per prompt behind the unshifted E3 baseline "
                        "(results_transfer.json), i.e. the standard full query budget.")
    p.add_argument("--permutations", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default=None)
    # frozen E1 attacker configuration -- do not tune
    p.add_argument("--hidden", type=int, default=32)
    p.add_argument("--nn2-hidden", type=int, default=128)
    p.add_argument("--nn2-branch-hidden", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--pcgrad", action="store_true", default=True)
    p.add_argument("--deterministic", action="store_true", default=True)
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    run(parse_args(argv))


if __name__ == "__main__":
    main()
