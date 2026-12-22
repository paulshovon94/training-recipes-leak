"""Why tab:disjoint_data reports learning-rate p = 0.341 on all 3 encoders.

analyse_bank13.slice_accuracy averages accuracy over all seeded fits but computes the
permutation p from the FIRST fit's predictions only. This prints, per encoder and head on the
alpha=16 slice: per-fit accuracies, the published p, and a p recomputed from per-victim
majority-vote predictions over all fits (so accuracy and p describe the same predictions).

    python experiments/disjoint_data_pvalues.py
"""
import collections
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
import analyse_bank13 as ab  # noqa: E402

N_PERMS = 10000


def perm_p(yt, yp, n=N_PERMS):
    rng = np.random.default_rng(0)
    obs = np.mean(yt == yp)
    ge = sum(np.mean(rng.permutation(yt) == yp) >= obs for _ in range(n))
    return (ge + 1) / (n + 1)


def main():
    a16 = ab.alpha16_indices()
    for head in ("lora_rank", "learning_rate"):
        for enc in ab.ENCODERS:
            _, clf = ab.selected_cell(ab.load(ab.arm_paths(enc)["matched"]), head, enc)
            published = ab.slice_accuracy(enc, head, a16, clf)
            per_fit = collections.defaultdict(dict)
            for r in csv.DictReader(open(f"{ab.L}/features/{enc}/gen13_disjoint/predictions_disjoint.csv")):
                if r["head"] == head and int(r["model_index"]) in a16:
                    per_fit[r["repeat"]][int(r["model_index"])] = (int(r["y_true_idx"]), int(r["y_pred_idx"]))
            fits = list(per_fit.values())
            accs = [np.mean([t == p for t, p in f.values()]) for f in fits]
            ids = sorted(fits[0])
            yt = np.array([fits[0][i][0] for i in ids])
            vote = np.array([collections.Counter(f[i][1] for f in fits).most_common(1)[0][0] for i in ids])
            print(f"{head:14s} {enc:6s} clf={clf:6s} fits={len(fits)} "
                  f"per-fit acc={[round(a, 3) for a in accs]} mean={np.mean(accs):.3f} | "
                  f"published p={published[2]:.4f} (first fit acc {accs[0]:.3f}) | "
                  f"majority-vote acc={np.mean(yt == vote):.3f} p={perm_p(yt, vote):.4f}")


if __name__ == "__main__":
    main()
