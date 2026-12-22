"""Validation -- does the seed-free fingerprint work without seed alignment?

E19's "no seed, no base" arms dropped the seed-paired blocks (v1, v3) but kept features
computed from the original collection, where (i) every prompt has 8 images and (ii) every
model was generated with the SAME seeds 0-7, so models share their initial noise. An attacker
without seed control gets neither. This rebuilds the v4 v5 v6 v7 fingerprint (48 dims) from
ONE image per prompt whose seed is drawn independently at random for every (model, prompt):
no alignment across prompts, across models, or with any base model. Cached embeddings, CLIP
alignment and pixel statistics are sliced -- no new images.

Arms (DINOv2, 297 clean models, fixed 300-tree RF, 3x10 model-level CV stratified by rank):
  m8_aligned      48 dims averaged over all 8 shared seeds (= E19 arm B, reference)
  m1_aligned      1 image per prompt, seed 0 for every model and prompt
  m1_random_d<k>  1 image per prompt, seed ~ U{0..7} i.i.d. per (model, prompt), draws k=0..4
Permutation test (200, floor .005) on m1_aligned and m1_random_d0; accuracy only for d1..d4.

    python experiments/seed_independent_recovery.py
"""
import dataclasses
import json
import os
DATA_ROOT = os.environ.get("HPLEAK_DATA_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root")))
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SD = os.path.join(HERE, "..", "code")
sys.path.insert(0, SD)
import attack_eval as ae  # noqa: E402
from experiment import make_rf  # noqa: E402
from feature_extraction import (DEFAULT_PROBE_SUITE, build_row_meta,  # noqa: E402
                                compute_features, load_probe_map)

L = DATA_ROOT
OUT = f"{L}/experiments/analysis"
KEEP = {"v4", "v5", "v6", "v7"}
SEED, SPLITS, REPEATS, N_PERMS, N_DRAWS = 42, 3, 10, 200, 5


def load_model(bank, run):
    f = f"{L}/features/dinov2/{bank}/{run}"
    q = f"{L}/queries/{bank}/{run}"
    z = np.load(f"{q}/pixel_stats.npz")
    idx = json.load(open(f"{q}/index.json"))
    return (np.load(f"{f}/embeddings.npy"), np.load(f"{f}/v5align.npy"), z["tex"], z["col"],
            idx["prompt_ids"])


def features(emb, base, v5, tex, col, meta, sel):
    """sel: (P,) seed index per prompt, or None for all seeds. Returns (vec, names)."""
    if sel is None:
        return compute_features(emb, base, v5, None, meta, pixel_stats=(tex, col))
    r = np.arange(emb.shape[0])
    one = lambda a: a[r, sel][:, None]                     # (P, 1, ...)
    with np.errstate(invalid="ignore", divide="ignore"):
        return compute_features(one(emb), one(base), one(v5), None, meta,
                                pixel_stats=(one(tex), one(col)))


def main():
    os.makedirs(OUT, exist_ok=True)
    ds = ae.load_dataset(f"{L}/features/dinov2/dataloader.csv", f"{L}/features/dinov2/label_mappings.json")
    import pandas as pd
    dl = pd.read_csv(f"{L}/features/dinov2/dataloader.csv")
    summ = pd.read_csv(f"{SD}/config_summary.csv").set_index("model_index")
    pmap, _ = load_probe_map(DEFAULT_PROBE_SUITE)
    base = np.load(f"{L}/features/dinov2/base/embeddings.npy")

    arms = ["m8_aligned", "m1_aligned"] + [f"m1_random_d{k}" for k in range(N_DRAWS)]
    X = {a: [] for a in arms}
    names_keep = None
    for mi in ds.model_index:
        row = summ.loc[int(mi)]
        emb, v5, tex, col, pids = load_model(row.bank, row.run_name)
        meta = build_row_meta(pids, pmap)
        P, S = emb.shape[:2]
        for a in arms:
            if a == "m8_aligned":
                sel = None
            elif a == "m1_aligned":
                sel = np.zeros(P, dtype=int)
            else:
                k = int(a.rsplit("d", 1)[1])
                sel = np.random.default_rng([k, int(mi)]).integers(0, S, P)   # i.i.d. per (model, prompt)
            vec, names = features(emb, base, v5, tex, col, meta, sel)
            cols = [n["index"] for n in names if n["block"] in KEEP]
            if names_keep is None:
                names_keep = [names[i]["name"] if "name" in names[i] else str(i) for i in cols]
            v = vec[cols]
            assert np.all(np.isfinite(v)), (a, mi)
            X[a].append(v)

    # sanity: m8_aligned must reproduce the dataloader's v4-v7 columns (E19 arm B features)
    ref = ae.select_blocks(ds, sorted(KEEP)).X
    diff = float(np.abs(np.array(X["m8_aligned"]) - ref).max())
    print(f"[seedfree] m8_aligned vs dataloader v4-v7: max |diff| = {diff:.2e}", flush=True)

    heads = ds.eval_heads()
    out = {"m8_vs_dataloader_max_abs_diff": diff, "arms": {}}
    for a in arms:
        sub = dataclasses.replace(ae.select_blocks(ds, sorted(KEEP)), X=np.array(X[a]))
        fp = make_rf(SEED, {h: sub.head_info[h]["n_classes"] for h in heads})
        folds = ae.make_folds(sub.Y["lora_rank"], SPLITS, REPEATS, SEED)
        sc = ae.score(ae.cross_val_oof(fp, sub, folds, REPEATS, heads), sub, heads)
        rec = {h: {"acc": sc[h]["acc_mean"], "sd": sc[h]["acc_std"]} for h in heads}
        if a in ("m1_aligned", "m1_random_d0"):
            perm = ae.permutation_pvalue(fp, sub, "lora_rank", SPLITS, N_PERMS, SEED, heads)
            for h in heads:
                rec[h]["p"] = perm[h]["p_value"]
        out["arms"][a] = rec
        print(f"[seedfree] {a:15s} " + "  ".join(
            f"{h} {100 * rec[h]['acc']:.1f}" + (f" (p={rec[h]['p']:.3f})" if "p" in rec[h] else "")
            for h in heads), flush=True)
    rnd = [out["arms"][f"m1_random_d{k}"]["lora_rank"]["acc"] for k in range(N_DRAWS)]
    print(f"[seedfree] m1_random lora_rank over {N_DRAWS} draws: mean {100*np.mean(rnd):.1f} "
          f"sd {100*np.std(rnd):.1f} min {100*min(rnd):.1f} max {100*max(rnd):.1f}", flush=True)
    json.dump(out, open(f"{OUT}/w1_seedfree_validation.json", "w"), indent=2)


if __name__ == "__main__":
    main()
