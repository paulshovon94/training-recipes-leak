"""Feature blocks under distribution shift (sections 2 and 3).

Section 2 -- which fingerprint blocks carry cross-setting transfer?
  For each published shift arm (SD 2.1 aware/blind, changed base weights, changed corpus,
  disjoint corpus), train the fixed RF on bank0+1+3 (as published; the victims are other
  models) restricted to one feature group, and test on the shifted victims.
    groups: all (78) | v1 only (base drift, needs the base checkpoint) | no v1 (70) |
            pixel v4+v7 (32, no encoder) | encoder-specific v1 v2 v3 v6 (38)

Section 3 -- why does guidance 5 never predict rank 4? (DINOv2 blind)
  Uses the HELD-OUT model (train bank0+1 only; see section 1). Compares the 135 bank3 victims
  under guidance 5 (m=2) against the same victims at the default guidance and m=2
  (features/dinov2_m2), so the comparison isolates guidance from sample count.
  (a) confusion of the full-vector RF, clean-m2 vs cfg5
  (b) per solo block: share of true-rank-4 victims predicted rank 4, clean-m2 vs cfg5
  (c) per block: position of true-rank-4 victims on the training rank4->rank16 centroid axis
      (0 = rank-4 centroid, 1 = rank-16 centroid), clean-m2 vs cfg5. The block whose rank-4
      victims jump toward 1 under cfg5 is the one moving them.

    python experiments/shift_feature_blocks.py --section 2 --encoder dinov2
    python experiments/shift_feature_blocks.py --section 3
"""
import argparse
import json
import os
DATA_ROOT = os.environ.get("HPLEAK_DATA_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root")))
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
import attack_eval as ae  # noqa: E402
from experiment import make_rf  # noqa: E402

L = DATA_ROOT
OUT = f"{L}/experiments/shift_blocks"
SEED, N_FITS, N_PERMS = 42, 5, 1000
BLOCKS = ["v1", "v2", "v3", "v4", "v5", "v6", "v7"]
GROUPS = {"all": BLOCKS, "v1_only": ["v1"], "no_v1": [b for b in BLOCKS if b != "v1"],
          "pixel_v4_v7": ["v4", "v7"], "encoder_specific": ["v1", "v2", "v3", "v6"]}
ARMS = {  # name -> (feature-root dir holding gen dataloader, test bank)
    "arch_aware": ("features/{e}/gen", "bank8"),
    "arch_blind": ("features_evalblind/{e}/gen", "bank8"),
    "base_weights": ("features/{e}/gen", "bank9"),
    "corpus_naruto": ("features/{e}/gen", "bank10"),
    "corpus_disjoint": ("features/{e}/gen13_disjoint", "bank13"),
}
TRAIN = ["bank0", "bank1", "bank3"]
HEADS = ["lora_rank", "lora_alpha"]


def fixed_rf_transfer(train, test, heads):
    hc = {h: train.head_info[h]["n_classes"] for h in heads}
    fits = [make_rf(SEED + r, hc) for r in range(N_FITS)]
    return ae.transfer_eval(fits, train, test, heads, N_PERMS, SEED)


def section2(enc):
    out = {}
    for arm, (d, test_bank) in ARMS.items():
        d = f"{L}/{d.format(e=enc)}"
        ds = ae.load_dataset(f"{d}/dataloader.csv", f"{d}/label_mappings.json")
        tr = ae.subset_rows(ds, ae.bank_rows(ds, TRAIN))
        te = ae.subset_rows(ds, ae.bank_rows(ds, [test_bank]))
        out[arm] = {}
        for g, blocks in GROUPS.items():
            r = fixed_rf_transfer(ae.select_blocks(tr, blocks), ae.select_blocks(te, blocks), HEADS)
            out[arm][g] = {h: {k: r[h].get(k) for k in ("acc_mean", "acc_std", "p_value", "chance")}
                           for h in HEADS if isinstance(r.get(h), dict)}
            print(f"[s2] {enc} {arm:15s} {g:17s} " + "  ".join(
                f"{h} {100 * out[arm][g][h]['acc_mean']:.1f} (p={out[arm][g][h]['p_value']:.3f})"
                for h in out[arm][g]), flush=True)
    json.dump(out, open(f"{OUT}/s2_blocks_{enc}.json", "w"), indent=2)


def _fit_predict_hard(train, test, head):
    """Hard predictions pooled over N_FITS seeded RFs (list of arrays)."""
    a, b = ae._scale(np.vstack([train.X, test.X]), np.arange(train.n),
                     np.arange(train.n, train.n + test.n))
    preds = []
    for r in range(N_FITS):
        fp = make_rf(SEED + r, {head: train.head_info[head]["n_classes"]})
        preds.append(ae.Predictions.coerce(fp(a, {head: train.Y[head]}, b)).hard[head])
    return preds


def section3():
    h = "lora_rank"
    maps = f"{L}/features/dinov2/label_mappings.json"
    full = ae.load_dataset(f"{L}/features/dinov2/dataloader.csv", maps)
    train = ae.subset_rows(full, ae.bank_rows(full, ["bank0", "bank1"]))
    m2 = ae.load_dataset(f"{L}/features/dinov2_m2/dataloader.csv", f"{L}/features/dinov2_m2/label_mappings.json")
    m2 = ae.subset_rows(m2, ae.bank_rows(m2, ["bank3"]))
    cfg5 = ae.load_dataset(f"{L}/features_inf/cfg5/blind/dinov2/dataloader.csv", maps)
    assert m2.feature_names == train.feature_names == cfg5.feature_names
    assert m2.head_info[h]["classes"] == train.head_info[h]["classes"] == cfg5.head_info[h]["classes"]
    # pair the two victim sets by model so every comparison is the same 135 models
    common = sorted(set(m2.model_index.tolist()) & set(cfg5.model_index.tolist()))
    pick = lambda ds: ae.subset_rows(ds, np.array([np.where(ds.model_index == m)[0][0] for m in common]))
    sets = {"clean_m2": pick(m2), "cfg5": pick(cfg5)}
    y = sets["cfg5"].Y[h]
    assert np.array_equal(y, sets["clean_m2"].Y[h])
    k = train.head_info[h]["n_classes"]
    classes = [float(c) for c in train.head_info[h]["classes"]]
    r4, r16 = classes.index(4.0), classes.index(16.0)
    res = {"n_victims": len(common), "full": {}, "solo": {}, "axis": {}}

    for name, te in sets.items():
        preds = _fit_predict_hard(train, te, h)
        conf = sum(np.bincount(y * k + p, minlength=k * k).reshape(k, k) for p in preds)
        res["full"][name] = {"acc": float(np.mean([np.mean(p == y) for p in preds])),
                             "confusion_rows_true_4_16_64": conf.tolist()}
        print(f"[s3] full-78 {name}: acc {res['full'][name]['acc']:.3f} confusion {conf.tolist()}", flush=True)

    for b in BLOCKS:
        tr_b = ae.select_blocks(train, [b])
        res["solo"][b], res["axis"][b] = {}, {}
        sc_mu = tr_b.X.mean(0); sc_sd = tr_b.X.std(0) + 1e-12
        z = lambda X: (X - sc_mu) / sc_sd
        mu4 = z(tr_b.X[tr_b.Y[h] == r4]).mean(0)
        mu16 = z(tr_b.X[tr_b.Y[h] == r16]).mean(0)
        d = mu16 - mu4
        for name, te in sets.items():
            te_b = ae.select_blocks(te, [b])
            preds = _fit_predict_hard(tr_b, te_b, h)
            m4 = y == r4
            res["solo"][b][name] = {"acc": float(np.mean([np.mean(p == y) for p in preds])),
                                    "rank4_recall": float(np.mean([np.mean(p[m4] == r4) for p in preds]))}
            t = (z(te_b.X[m4]) - mu4) @ d / (d @ d)
            res["axis"][b][name] = {"mean": float(t.mean()), "median": float(np.median(t))}
        print(f"[s3] {b}: rank-4 recall clean {res['solo'][b]['clean_m2']['rank4_recall']:.2f} -> "
              f"cfg5 {res['solo'][b]['cfg5']['rank4_recall']:.2f} | axis pos of rank-4 victims "
              f"clean {res['axis'][b]['clean_m2']['mean']:+.2f} -> cfg5 {res['axis'][b]['cfg5']['mean']:+.2f}",
              flush=True)
    json.dump(res, open(f"{OUT}/s3_cfg5_rank4.json", "w"), indent=2)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--section", type=int, choices=[2, 3], required=True)
    a.add_argument("--encoder", default="dinov2")
    args = a.parse_args()
    os.makedirs(OUT, exist_ok=True)
    section2(args.encoder) if args.section == 2 else section3()


if __name__ == "__main__":
    main()
