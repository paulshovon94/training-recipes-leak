"""Does E15 (inference-condition shift) train on its own victims?

inference_shift_exp.run() loads features/<enc>/dataloader.csv -- the 297-model pool that
INCLUDES bank3 -- as the training set, then tests on bank3 re-queried under a shifted
sampler/steps/guidance. If so, each victim's clean fingerprint is in the attacker's training
data. E3/E13 instead train on bank0+bank1 only. This re-runs E15's evaluation both ways with
the same models, seeds and repeats, and reports lora_rank / lora_alpha per setting and arm.

    python experiments/inference_shift_heldout.py --encoder dinov2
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
import inference_shift_exp as ise  # noqa: E402

L = DATA_ROOT
SETTINGS = ["euler", "steps20", "steps50", "cfg5", "cfg12"]
HEADS = ["lora_rank", "lora_alpha"]


def best(per_model, head):
    accs = {m: r[head]["acc_mean"] for m, r in per_model.items()
            if isinstance(r.get(head), dict) and r[head].get("acc_mean") is not None}
    m = max(accs, key=accs.get)
    return m, accs[m]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--encoder", default="dinov2")
    p.add_argument("--models", nargs="+", default=["rf", "logreg", "xgb", "nn2"])
    cli = p.parse_args()
    args = ise.parse_args(["--encoder", cli.encoder, "--models", *cli.models,
                           "--permutations", "200"])
    enc_dir = f"{L}/features/{cli.encoder}"
    mappings = f"{enc_dir}/label_mappings.json"
    full = ae.load_dataset(f"{enc_dir}/dataloader.csv", mappings)
    held = ae.subset_rows(full, ae.bank_rows(full, ["bank0", "bank1"]))
    print(f"[leak] {cli.encoder}: full train n={full.n} "
          f"(banks {sorted(set(full.bank.astype(str)))}), held-out train n={held.n}", flush=True)

    out = {"encoder": cli.encoder, "models": cli.models, "rows": []}
    for s in SETTINGS:
        for arm in ise.ARMS:
            csv_path = f"{args.shift_root}/{s}/{arm}/{cli.encoder}/dataloader.csv"
            if not os.path.isfile(csv_path):
                print(f"[leak] missing {csv_path}")
                continue
            test = ae.load_dataset(csv_path, mappings)
            overlap = len(set(test.model_index.tolist()) & set(full.model_index.tolist()))
            pm_full = ise.evaluate_arm(full, csv_path, mappings, args)
            pm_held = ise.evaluate_arm(held, csv_path, mappings, args)
            for h in HEADS:
                (mf, af), (mh, ah) = best(pm_full, h), best(pm_held, h)
                rf_f = pm_full.get("rf", {}).get(h, {}).get("acc_mean")
                rf_h = pm_held.get("rf", {}).get(h, {}).get("acc_mean")
                row = {"setting": s, "arm": arm, "head": h, "victims_in_full_train": overlap,
                       "best_full": af, "best_full_model": mf, "best_heldout": ah,
                       "best_heldout_model": mh, "rf_full": rf_f, "rf_heldout": rf_h}
                out["rows"].append(row)
                print(f"[leak] {s:7s} {arm:7s} {h:10s} victims-in-train={overlap:3d} | "
                      f"best: full {af:.3f} ({mf}) vs held-out {ah:.3f} ({mh}) | "
                      f"rf: {rf_f:.3f} vs {rf_h:.3f}", flush=True)
    os.makedirs(f"{L}/experiments/shift_blocks", exist_ok=True)
    json.dump(out, open(f"{L}/experiments/shift_blocks/e15_leakcheck_{cli.encoder}.json", "w"), indent=2)


if __name__ == "__main__":
    main()
