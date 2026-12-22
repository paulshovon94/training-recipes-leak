"""Non-adaptive (E13) vs adaptive attacker, side by side.

Reads E13's results_<tag>.json and utility_<tag>.json and the adaptive
results_adaptive_<tag>.json, and prints one row per setting for the held-out transfer
accuracy on bank3: the fixed RF and best-of-four (the statistic in the paper's defence table).

    python experiments/adaptive_defence_summary.py
"""
import json
import os
DATA_ROOT = os.environ.get("HPLEAK_DATA_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root")))

L = DATA_ROOT
SETTINGS = [("downscale", 0.875, "downscale x0.125"), ("quantize", 6.0, "quantize -6 bits"),
            ("jpeg", 90.0, "JPEG q10"), ("gaussian", 32.0, "gaussian sigma 32")]
HEADS = ["lora_rank", "lora_alpha", "learning_rate", "fine_tune_steps"]


def load(p):
    return json.load(open(p)) if os.path.isfile(p) else None


def cells(r, head):
    """(fixed RF acc, best-of-four acc) on the held-out transfer."""
    if r is None:
        return None, None
    t = r.get("transfer", {})
    rf = (t.get("rf", {}).get(head) or {}).get("acc_mean")
    accs = [(h.get(head) or {}).get("acc_mean") for h in t.values()]
    accs = [a for a in accs if a is not None]
    return rf, (max(accs) if accs else None)


def f(x):
    return "  n/a" if x is None else f"{100 * x:5.1f}"


def main():
    rows = []
    for kind, s, label in SETTINGS:
        tag = f"{kind}_{s}"
        nonad = load(f"{L}/features_def/dinov2/curve_{kind}/results_{tag}.json")
        adapt = load(f"{L}/experiments/adaptive_defence/results/results_adaptive_{tag}.json")
        util = load(f"{L}/features_def/dinov2/curve_{kind}/utility_{tag}.json") or {}
        rec = {"setting": label, "psnr_db": util.get("psnr_db")}
        for h in HEADS:
            rec[h] = {"nonadaptive": cells(nonad, h), "adaptive": cells(adapt, h)}
        rows.append(rec)

    print("held-out bank3 transfer accuracy (%), fixed RF | best-of-4; chance 33.3")
    for h in HEADS:
        print(f"\n{h}")
        print(f"  {'setting':20s} {'PSNR':>6s}   non-adaptive RF|best   adaptive RF|best")
        for r in rows:
            (nr, nb), (ar, ab) = r[h]["nonadaptive"], r[h]["adaptive"]
            ps = "  n/a" if r["psnr_db"] is None else f"{r['psnr_db']:5.1f}"
            print(f"  {r['setting']:20s} {ps:>6s}   {f(nr)} | {f(nb)}       {f(ar)} | {f(ab)}")
    out = f"{L}/experiments/adaptive_defence/results/summary.json"
    json.dump(rows, open(out, "w"), indent=2)
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
