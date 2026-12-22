"""Control -- is LoRA-vs-full detection driven by the unmatched learning-rate grid?

Full fine-tunes use lr {1e-6, 1e-5, 1e-4}; LoRA uses {1e-5, 5e-5, 1e-4}. So 1e-6 is always
full-FT and 5e-5 always LoRA. This script:

1. Diagnostic on the ORIGINAL balanced set (27 full + 27 LoRA, experiment._balanced_method_indices,
   seed 42 -- the paper's sample): recipe distributions per class, and how well a classifier that
   sees ONLY (lr, steps, batch) can predict the method (upper bound on what the confound explains).
2. Recipe-matched control: the 18 full-FT models with lr in {1e-5, 1e-4}, each paired with one LoRA
   model with IDENTICAL (lr, steps, batch), drawn at random from its 7-16 twins. 20 independent
   draws. lr/steps/batch are then identically distributed in both classes by construction (the
   recipe-only classifier must sit at chance). Fixed 300-tree RF on the 78-dim fingerprint,
   3x10 model-level CV stratified by method; 1000-permutation test on draw 0.

    python experiments/method_id_recipe_matched.py --encoder dinov2
"""
import argparse
import dataclasses
import json
import os
DATA_ROOT = os.environ.get("HPLEAK_DATA_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root")))
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SD = os.path.join(HERE, "..", "code")
sys.path.insert(0, SD)
import attack_eval as ae  # noqa: E402
import experiment as ex  # noqa: E402

L = DATA_ROOT
OUT = f"{L}/experiments/analysis"
H = "fine_tune_method"
KEY = ["learning_rate", "fine_tune_steps", "batch_size"]
SEED, SPLITS, REPEATS, N_PERMS, N_DRAWS = 42, 3, 10, 1000, 20


def cv_acc(ds, perms=0):
    fp = ex.make_rf(SEED, {H: ds.head_info[H]["n_classes"]})
    folds = ae.make_folds(ds.Y[H], SPLITS, REPEATS, SEED)
    sc = ae.score(ae.cross_val_oof(fp, ds, folds, REPEATS, [H]), ds, [H])[H]
    p = ae.permutation_pvalue(fp, ds, H, SPLITS, perms, SEED, [H])[H]["p_value"] if perms else None
    return sc["acc_mean"], sc["acc_std"], p


def recipe_only(ds, recipe):
    """Same pipeline, X = one-hot (lr, steps, batch) of each row."""
    X = pd.get_dummies(recipe[KEY].astype(str)).to_numpy(dtype=float)
    return cv_acc(dataclasses.replace(ds, X=X, feature_names=[f"r{i}" for i in range(X.shape[1])]))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--encoder", default="dinov2")
    enc = a.parse_args().encoder
    d = f"{L}/features/{enc}/method"
    ds = ae.load_dataset(f"{d}/dataloader.csv", f"{d}/label_mappings.json")
    summ = pd.read_csv(f"{SD}/config_summary.csv").set_index("model_index")
    rec = summ.loc[ds.model_index, KEY].reset_index(drop=True)
    full = np.where(ds.lora_applicable == 0)[0]
    lora = np.where(ds.lora_applicable == 1)[0]
    out = {"encoder": enc}

    # 1. original sample
    orig = ex._balanced_method_indices(ds, SEED)
    o_ds, o_rec = ae.subset_rows(ds, orig), rec.iloc[orig].reset_index(drop=True)
    cls = np.where(o_ds.lora_applicable == 0, "full", "lora")
    out["original_recipe_counts"] = {c: {k: o_rec[cls == c][k].value_counts().sort_index().to_dict()
                                         for k in KEY} for c in ("full", "lora")}
    out["original_fingerprint"] = cv_acc(o_ds)
    out["original_recipe_only"] = recipe_only(o_ds, o_rec)
    print(f"[method-id] {enc} original 27+27: fingerprint {100*out['original_fingerprint'][0]:.1f} | "
          f"recipe-only (lr,steps,batch) {100*out['original_recipe_only'][0]:.1f}", flush=True)
    print(f"[method-id] {enc} original recipe counts: {json.dumps(out['original_recipe_counts'], default=str)}", flush=True)

    # 2. recipe-matched control
    f_ok = [i for i in full if rec.loc[i, "learning_rate"] in (1e-5, 1e-4)]
    twins = {i: [j for j in lora if tuple(rec.loc[j, KEY]) == tuple(rec.loc[i, KEY])] for i in f_ok}
    assert all(len(v) >= 1 for v in twins.values())
    draws = []
    for k in range(N_DRAWS):
        rng = np.random.default_rng([SEED, k])
        used, pick = set(), []
        for i in f_ok:
            cand = [j for j in twins[i] if j not in used]
            j = int(rng.choice(cand))
            used.add(j); pick.append(j)
        idx = np.array(sorted(f_ok + pick))
        m_ds, m_rec = ae.subset_rows(ds, idx), rec.iloc[idx].reset_index(drop=True)
        acc, sd, p = cv_acc(m_ds, perms=N_PERMS if k == 0 else 0)
        r_only = recipe_only(m_ds, m_rec)[0] if k == 0 else None
        draws.append({"acc": acc, "sd": sd, "p": p, "recipe_only": r_only})
        if k == 0:
            print(f"[method-id] {enc} matched draw 0: n={m_ds.n} ({len(f_ok)}+{len(pick)}) fingerprint "
                  f"{100*acc:.1f} (p={p:.3f}) | recipe-only {100*r_only:.1f} (must be ~50)", flush=True)
    accs = [x["acc"] for x in draws]
    out["matched"] = {"n_full": len(f_ok), "n_lora": len(f_ok), "draws": draws,
                      "mean": float(np.mean(accs)), "sd_across_draws": float(np.std(accs)),
                      "min": float(min(accs)), "max": float(max(accs))}
    print(f"[method-id] {enc} matched over {N_DRAWS} twin draws: mean {100*np.mean(accs):.1f} sd {100*np.std(accs):.1f} "
          f"[{100*min(accs):.1f}, {100*max(accs):.1f}]", flush=True)
    json.dump(out, open(f"{OUT}/w3_matched_{enc}.json", "w"), indent=2, default=str)


if __name__ == "__main__":
    main()
