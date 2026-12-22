"""Checks on the existing shadow-bank scaling experiment (E16). No new models.

1. Reproduce E16's per-replicate fits for N = 25 and N = 162 exactly (same orderings:
   default_rng(42 + rep), balanced_ordering, nested prefixes; one fixed RF, seed 42, via
   ae.transfer_eval) and check the replicate means equal the stored curve means.
2. Verify nesting (S_25 subset of S_162 in every replicate) and that no bank3 victim is ever in
   a training subset.
3. Paired 25-vs-162 gap: per-replicate difference (mean, 2.5-97.5 percentile over the 20
   replicates) and a victim-level paired bootstrap of the mean gap (10,000 resamples of the 135
   victims; each victim's correctness averaged over the 20 replicates).
4. N90 ratios recomputed from the unrounded stored means: (A_N - chance)/(A_162 - chance).
5. Feature-extraction time per shadow for CLIP and DeiT (DINOv2 already reported).

    python experiments/shadow_count_checks.py
"""
import json
import os
DATA_ROOT = os.environ.get("HPLEAK_DATA_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root")))
import statistics as st
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SD = os.path.join(HERE, "..", "code")
sys.path.insert(0, SD)
import attack_eval as ae  # noqa: E402
import bank_scaling_exp as bse  # noqa: E402
from experiment import make_rf  # noqa: E402

L = DATA_ROOT
OUT = f"{L}/experiments/analysis"
HEADS = ["lora_rank", "lora_alpha"]
SIZES = (25, 162)
SEED, REPS, N_BOOT = 42, 20, 10000


def per_victim_correct(train, test, head):
    fp = make_rf(SEED, {head: train.head_info[head]["n_classes"]})
    res, preds = ae.transfer_eval([fp], train, test, [head], 0, SEED, return_predictions=True)
    return ae.Predictions.coerce(preds[0]).hard[head] == test.Y[head], res[head]["acc_mean"]


def main():
    out = {}
    for enc in ("dinov2", "clip", "deit"):
        d = f"{L}/features/{enc}"
        ds = ae.load_dataset(f"{d}/dataloader.csv", f"{d}/label_mappings.json")
        pool = ae.subset_rows(ds, ae.bank_rows(ds, bse.TRAIN_BANKS))
        test = ae.subset_rows(ds, ae.bank_rows(ds, bse.TEST_BANKS))
        assert not set(pool.model_index.tolist()) & set(test.model_index.tolist()), "victim in pool"
        stored = json.load(open(f"{d}/results_scaling.json"))
        sizes = stored["meta"]["sizes"]
        rec = {"n_pool": pool.n, "n_victims": test.n, "heads": {}}
        corr = {h: {n: [] for n in SIZES} for h in HEADS}
        accs = {h: {n: [] for n in SIZES} for h in HEADS}
        nested_ok = True
        for rep in range(REPS):
            order = bse.balanced_ordering(pool.Y["lora_rank"], np.random.default_rng(SEED + rep))
            subs = bse.nested_subsets(order, list(SIZES))
            nested_ok &= set(subs[25].tolist()) <= set(subs[162].tolist())
            for n, idx in subs.items():
                sub = ae.subset_rows(pool, idx)
                for h in HEADS:
                    c, a = per_victim_correct(sub, test, h)
                    corr[h][n].append(c)
                    accs[h][n].append(a)
        rec["nested_ok"] = bool(nested_ok)
        rng = np.random.default_rng(SEED)
        for h in HEADS:
            c = stored["curves"][h]
            chance = c["chance"]
            mean_stored = {n: c["mean"][sizes.index(n)] for n in SIZES}
            mean_repro = {n: float(np.mean(accs[h][n])) for n in SIZES}
            gap_rep = np.array(accs[h][162]) - np.array(accs[h][25])
            v162 = np.mean(corr[h][162], axis=0)
            v25 = np.mean(corr[h][25], axis=0)
            dv = v162 - v25
            boots = np.array([dv[rng.integers(0, len(dv), len(dv))].mean() for _ in range(N_BOOT)])
            ratios = {n: (m - chance) / (c["mean"][-1] - chance) for n, m in zip(sizes, c["mean"])}
            rec["heads"][h] = {
                "chance_used_for_n90": chance,
                "mean_stored": mean_stored, "mean_reproduced": mean_repro,
                "max_abs_repro_diff": max(abs(mean_stored[n] - mean_repro[n]) for n in SIZES),
                "gap_162_minus_25_mean": float(gap_rep.mean()),
                "gap_replicate_p2.5_p97.5": [float(np.percentile(gap_rep, 2.5)), float(np.percentile(gap_rep, 97.5))],
                "gap_victim_bootstrap_ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                "replicates_where_162_beats_25": int(np.sum(gap_rep > 0)),
                "n90_ratio_by_size": {str(k): round(v, 4) for k, v in ratios.items()},
            }
            r = rec["heads"][h]
            print(f"[shadow-count] {enc} {h}: repro diff {r['max_abs_repro_diff']:.2e} | 25 {100*mean_repro[25]:.1f} "
                  f"162 {100*mean_repro[162]:.1f} | gap {100*r['gap_162_minus_25_mean']:+.1f} "
                  f"(rep pct [{100*r['gap_replicate_p2.5_p97.5'][0]:+.1f},{100*r['gap_replicate_p2.5_p97.5'][1]:+.1f}], "
                  f"victim-boot CI [{100*r['gap_victim_bootstrap_ci95'][0]:+.1f},{100*r['gap_victim_bootstrap_ci95'][1]:+.1f}], "
                  f"162>25 in {r['replicates_where_162_beats_25']}/20) | ratio@25 {r['n90_ratio_by_size']['25']:.3f}",
                  flush=True)
        print(f"[shadow-count] {enc}: nested_ok={nested_ok}, pool {pool.n}, victims {test.n}, overlap 0", flush=True)
        out[enc] = rec

    # 5. feature-extraction time for every encoder over the 297 clean shadows
    summ = pd.read_csv(f"{SD}/config_summary.csv")
    keep = summ[summ.bank.isin(["bank0", "bank1", "bank3"]) & (summ.optimizer == "adamw")]
    times = {}
    for enc in ("dinov2", "clip", "deit"):
        t = [json.load(open(f"{L}/features/{enc}/{r.bank}/{r.run_name}/feature_status.json"))["duration_sec"]
             for r in keep.itertuples()]
        times[enc] = {"median_min": st.median(t) / 60, "mean_min": st.mean(t) / 60, "total_h": sum(t) / 3600, "n": len(t)}
        print(f"[shadow-count] feature extraction {enc}: median {st.median(t)/60:.2f} min, total {sum(t)/3600:.2f} h (n={len(t)})")
    out["feature_extraction_time"] = times
    json.dump(out, open(f"{OUT}/w2_checks.json", "w"), indent=2)


if __name__ == "__main__":
    main()
