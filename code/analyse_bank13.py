"""E18 analysis: the data-knowledge ladder, rendered straight from the result artefacts.

Emits markdown tables for the paper. Nothing here is transcribed by hand -- every number
is read from the JSON the eval wrote, because transcription is where this project has
historically lost numbers.

The ladder:

    bank5   same corpus,     nuisance-matched, n=27   <- the control
    bank13  disjoint corpus, nuisance-matched, n=27   <- the experiment
    bank10  different domain (naruto),         n=72   <- context, NOT matched
    bank3   same corpus, all axes vary,        n=135  <- the E3 baseline, NOT matched

Only the bank5 <-> bank13 pair is a like-for-like comparison. The other two rows vary
nuisance axes that bank5/bank13 pin, which makes their tasks harder for reasons that have
nothing to do with the corpus. They are printed for orientation and must not be used to
compute retention.
"""

from __future__ import annotations

import argparse
import json
import os
DATA_ROOT = os.environ.get("HPLEAK_DATA_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root")))

import numpy as np

L = DATA_ROOT
ENCODERS = ("dinov2", "clip", "deit")
HEADS = ("lora_rank", "lora_alpha", "learning_rate")


def load(path):
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        return json.load(fh)


def arm_paths(enc):
    return {
        "matched": f"{L}/features/{enc}/gen13_matched/results_matched.json",
        "disjoint": f"{L}/features/{enc}/gen13_disjoint/results_disjoint.json",
        "naruto": f"{L}/features/{enc}/gen/results_xa_corpus.json",
        "baseline": f"{L}/features/{enc}/results_transfer.json",
    }


def best_cell(res, head):
    """The best-performing model for this head, mirroring how the paper reports transfer.

    ⚠️ This is SELECTION ON THE TEST SET: the winner is chosen by looking at the victims.
    With 135 victims (E3) the optimism is small; with E18's 27 it is not. Reported only as
    a secondary, explicitly-labelled figure. `selected_cell` is the primary.
    """
    if res is None:
        return None
    best = None
    for _model, heads in res["transfer"].items():
        c = heads.get(head)
        if isinstance(c, dict) and c.get("acc_mean") is not None:
            if best is None or c["acc_mean"] > best["acc_mean"]:
                best = c
    return best


def selected_model(enc, head):
    """Pick the classifier using the SHADOW BANK ALONE -- cross-validated over the 297
    shadows, with no victim involved.

    E18's whole claim is that the attacker never sees the victim's data. An attacker
    choosing between four classifiers by their victim accuracy would be reaching into the
    test set, and at n=27 the max of four correlated estimates is optimistic by a
    non-trivial margin. So the choice is made where a real attacker would make it: by
    cross-validation on their own shadows, before the victim is queried at all.

    Returns None if the shadow-bank CV results are unavailable, in which case the caller
    must fall back and say so rather than silently reverting to test-set selection.
    """
    res = load(f"{L}/features/{enc}/results.json")
    if res is None or "cv" not in res:
        return None
    best, best_acc = None, -1.0
    for model, heads in res["cv"].items():
        c = heads.get(head)
        if isinstance(c, dict) and c.get("acc_mean") is not None:
            if c["acc_mean"] > best_acc:
                best, best_acc = model, c["acc_mean"]
    return best


def selected_cell(res, head, enc):
    """The victim-set result for the shadow-selected classifier. The primary endpoint."""
    if res is None:
        return None, None
    model = selected_model(enc, head)
    if model is None:
        return None, None
    c = res["transfer"].get(model, {}).get(head)
    if isinstance(c, dict) and c.get("acc_mean") is not None:
        return c, model
    return None, model


def bh_qvalues(pvals):
    """Benjamini-Hochberg, matching attack_eval.attach_q_values' convention."""
    idx = [i for i, p in enumerate(pvals) if p is not None]
    if not idx:
        return [None] * len(pvals)
    ps = np.array([pvals[i] for i in idx], dtype=float)
    order = np.argsort(ps)
    m = len(ps)
    q = np.empty(m)
    prev = 1.0
    for rank in range(m - 1, -1, -1):
        i = order[rank]
        prev = min(prev, ps[i] * m / (rank + 1))
        q[i] = prev
    out = [None] * len(pvals)
    for slot, i in enumerate(idx):
        out[i] = float(q[slot])
    return out


def fmt(cell, q=None):
    if cell is None or cell.get("acc_mean") is None:
        return "n/a"
    s = f"{cell['acc_mean']:.3f}"
    if q is not None:
        s += " ***" if q <= 0.05 else " n.s."
    return s


RECIPE_HEADS = ("learning_rate", "batch_size", "fine_tune_steps",
                "lora_rank", "lora_alpha", "lora_dropout", "optimizer")
SUMMARY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config_summary.csv")


def _recipe(row):
    def norm(h):
        return row[h] if h == "optimizer" else str(float(row[h]))
    return tuple(norm(h) for h in RECIPE_HEADS)


def twin_table():
    """Which victims share an exact hyperparameter recipe with a training shadow?

    bank5 is 100% twinned (9 recipes x 3 seeds, every one present in training) while
    bank13 is 70%. Any raw gap between the arms therefore mixes corpus shift with recipe
    novelty, and the bias runs AGAINST bank13 -- so retention against bank5 is a lower
    bound on corpus-only retention, not an unbiased estimate of it.
    """
    import csv
    if not os.path.exists(SUMMARY):
        return None, None
    rows = list(csv.DictReader(open(SUMMARY)))
    train = {_recipe(r) for r in rows
             if r["bank"] in ("bank0", "bank1", "bank3") and r["optimizer"] == "adamw"}
    twin = {int(r["model_index"]): (_recipe(r) in train) for r in rows}
    counts = {}
    for bank in ("bank5", "bank13"):
        b = [r for r in rows if r["bank"] == bank]
        if b:
            counts[bank] = (sum(twin[int(r["model_index"])] for r in b), len(b))
    return twin, counts


def alpha16_indices():
    """bank13's alpha=16 victims -- the slice holding bank5's exact recipes."""
    import csv
    if not os.path.exists(SUMMARY):
        return set()
    return {int(r["model_index"]) for r in csv.DictReader(open(SUMMARY))
            if r["bank"] == "bank13" and r["lora_alpha"] == "16"}


def slice_accuracy(enc, head, keep, model, n_perms=10000):
    """Accuracy of one classifier on a subset of victims, with a permutation p-value.

    Averages within each seeded fit before averaging across fits; the permutation null
    shuffles the subset's true labels against fixed predictions, which is the same
    question transfer_eval asks and needs no refit.
    """
    import csv
    p = f"{L}/features/{enc}/gen13_disjoint/predictions_disjoint.csv"
    if not os.path.exists(p) or not keep or model is None:
        return None
    per_fit = {}
    for r in csv.DictReader(open(p)):
        if r["head"] != head or int(r["model_index"]) not in keep:
            continue
        per_fit.setdefault(r["repeat"], []).append(
            (int(r["y_true_idx"]), int(r["y_pred_idx"])))
    if not per_fit:
        return None
    accs = [np.mean([t == q for t, q in v]) for v in per_fit.values()]
    first = list(per_fit.values())[0]
    yt = np.array([t for t, _ in first])
    yp = np.array([q for _, q in first])
    rng = np.random.default_rng(0)
    obs = float(np.mean(yt == yp))
    ge = sum(1 for _ in range(n_perms) if np.mean(rng.permutation(yt) == yp) >= obs)
    return float(np.mean(accs)), len(yt), (ge + 1) / (n_perms + 1)


def stratified_accuracy(pred_path, twin, head):
    """Accuracy on twinned vs novel victims, averaged within fit then across fits.

    Model identity is the statistical unit: the same victim appears once per seeded fit,
    so pooling all rows as independent would inflate n fivefold.
    """
    import csv
    if not os.path.exists(pred_path) or twin is None:
        return None
    per_fit = {}
    for r in csv.DictReader(open(pred_path)):
        if r["head"] != head:
            continue
        mi = int(r["model_index"])
        if mi not in twin:
            continue
        correct = r["y_true_idx"] == r["y_pred_idx"]
        per_fit.setdefault(r["repeat"], {True: [], False: []})[twin[mi]].append(correct)
    if not per_fit:
        return None
    out = {}
    for group in (True, False):
        means = [np.mean(v[group]) for v in per_fit.values() if v[group]]
        out[group] = (float(np.mean(means)), len(next(iter(per_fit.values()))[group])) \
            if means else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None, help="Write markdown here as well as stdout.")
    args = ap.parse_args()
    lines: list[str] = []

    def emit(s=""):
        print(s)
        lines.append(s)

    # ---- the matched pair: the actual result --------------------------------- #
    emit("## E18: disjoint same-domain corpus -- the matched pair")
    emit()
    emit("Both arms: 27 victims, steps=800 / batch=4 / dropout=0 / AdamW, 9 per class,")
    emit("chance 1/3, evaluated by the SAME frozen 297-shadow predictor. The only")
    emit("difference is whether the victim trained on the shadows' own 833 images.")
    emit()
    emit("The classifier is chosen by cross-validation on the 297 SHADOWS alone, before any")
    emit("victim is touched — an attacker cannot pick a model by its victim accuracy, and at")
    emit("n=27 the max over four correlated estimates is materially optimistic.")
    emit()
    emit("| head | encoder | clf (shadow-selected) | same corpus (bank5) | disjoint (bank13) | retention |")
    emit("|---|---|---|---|---|---|")

    retention: dict[str, list[float]] = {h: [] for h in HEADS}
    for head in HEADS:
        for enc in ENCODERS:
            p = arm_paths(enc)
            m, clf = selected_cell(load(p["matched"]), head, enc)
            d, _ = selected_cell(load(p["disjoint"]), head, enc)
            qs = bh_qvalues([m["p_value"] if m else None, d["p_value"] if d else None])
            ret = "n/a"
            if m and d and m.get("acc_mean") is not None and d.get("acc_mean") is not None:
                chance = m["chance"]
                denom = m["acc_mean"] - chance
                # Unclamped on purpose: a value above 1.0 means the shifted arm beat the
                # control, and hiding that would misrepresent the result.
                if abs(denom) > 1e-9:
                    r = (d["acc_mean"] - chance) / denom
                    retention[head].append(r)
                    ret = f"{r * 100:.0f}%"
            emit(f"| {head} | {enc} | {clf or '**UNSELECTED**'} | {fmt(m, qs[0])} | "
                 f"{fmt(d, qs[1])} | {ret} |")

    emit()
    emit("*** = q <= 0.05 (Benjamini-Hochberg over the two arms), 1000 permutations.")
    emit()
    for head in HEADS:
        if retention[head]:
            v = retention[head]
            emit(f"- **{head}** median retention across encoders: "
                 f"{np.median(v) * 100:.0f}% (range {min(v) * 100:.0f}-{max(v) * 100:.0f}%)")

    # ---- secondary: best-of-four, labelled as test-set selection ------------- #
    emit()
    emit("### Secondary: best of four classifiers (SELECTED ON THE VICTIMS)")
    emit()
    emit("Optimistic by construction — the winner is chosen by looking at the test set.")
    emit("Shown only so the gap against the pre-registered choice above is visible; the")
    emit("paper must quote the shadow-selected number.")
    emit()
    emit("| head | encoder | same corpus | disjoint | retention |")
    emit("|---|---|---|---|---|")
    for head in HEADS:
        for enc in ENCODERS:
            p = arm_paths(enc)
            m = best_cell(load(p["matched"]), head)
            d = best_cell(load(p["disjoint"]), head)
            ret = "n/a"
            if m and d and m.get("acc_mean") is not None and d.get("acc_mean") is not None:
                denom = m["acc_mean"] - m["chance"]
                if abs(denom) > 1e-9:
                    ret = f"{(d['acc_mean'] - m['chance']) / denom * 100:.0f}%"
            emit(f"| {head} | {enc} | {fmt(m)} | {fmt(d)} | {ret} |")

    # ---- unmatched context --------------------------------------------------- #
    emit()
    emit("## Unmatched context (orientation only -- do NOT compute retention from these)")
    emit()
    emit("bank10 and the E3 baseline vary steps/batch/dropout, which bank5 and bank13 pin.")
    emit("Their tasks are harder for reasons unrelated to the corpus.")
    emit()
    emit("| head | encoder | E3 baseline (bank3, n=135) | naruto (bank10, n=72) |")
    emit("|---|---|---|---|")
    for head in HEADS:
        for enc in ENCODERS:
            p = arm_paths(enc)
            b = best_cell(load(p["baseline"]), head)
            n = best_cell(load(p["naruto"]), head)
            emit(f"| {head} | {enc} | {fmt(b)} | {fmt(n)} |")

    # ---- the alpha-matched comparison ---------------------------------------- #
    # The pre-registered comparison was MIS-SPECIFIED and this corrects it: bank5 contains
    # only alpha=16, while bank13 spans alpha {8,16,32}. Comparing all 27 bank13 victims to
    # bank5 therefore charges the corpus for a difference in alpha coverage. Restricting
    # bank13 to its alpha=16 slice leaves the IDENTICAL nine (lr x rank) recipes bank5
    # holds, so the corpus is the only thing that differs.
    a16, sel = alpha16_indices(), {}
    if a16:
        emit()
        emit("## The alpha-matched comparison (post-hoc, and the correct one)")
        emit()
        emit("bank5 is alpha=16 ONLY. Comparing it to all 27 bank13 victims charges the")
        emit("corpus for bank13's alpha 8 and 32, which bank5 does not contain. Restricted")
        emit("to alpha=16, the two arms hold the *identical nine* (lr x rank) recipes and")
        emit("differ only in the corpus.")
        emit()
        emit("⚠️ Decided AFTER seeing the results, and n=9. Pre-registered numbers above.")
        emit()
        emit("| head | encoder | same corpus (bank5, n=27) | disjoint α=16 (n=9) | retention | perm p |")
        emit("|---|---|---|---|---|---|")
        for head in ("lora_rank", "learning_rate"):
            for enc in ENCODERS:
                m, clf = selected_cell(load(arm_paths(enc)["matched"]), head, enc)
                got = slice_accuracy(enc, head, a16, clf)
                if m is None or got is None:
                    continue
                acc, n, pv = got
                denom = m["acc_mean"] - m["chance"]
                ret = f"{(acc - m['chance']) / denom * 100:.0f}%" if abs(denom) > 1e-9 else "n/a"
                star = "***" if pv <= 0.05 else "n.s."
                emit(f"| {head} | {enc} | {m['acc_mean']:.3f} | {acc:.3f} | {ret} | "
                     f"{pv:.4f} {star} |")
        emit()
        emit("Permutation test shuffles the nine true labels against fixed predictions,")
        emit("10,000 draws. At n=9 this is the honest power available — a non-significant")
        emit("cell means underpowered, not disproved.")

    # ---- recipe-novelty control ---------------------------------------------- #
    twin, counts = twin_table()
    if counts:
        emit()
        emit("## Recipe-novelty control")
        emit()
        emit("bank5's victims all share an exact hyperparameter recipe with a training")
        emit("shadow; bank13's do not. Some of any gap between the arms is therefore recipe")
        emit("novelty rather than the corpus, and the bias runs AGAINST bank13 — so")
        emit("retention against bank5 is a **lower bound** on corpus-only retention.")
        emit()
        for bank, (s, n) in counts.items():
            emit(f"- {bank}: {s}/{n} ({100 * s / n:.0f}%) victims have an exact recipe twin "
                 "in the 297-shadow training set")
        emit()
        emit("bank13 accuracy split by whether the victim's recipe was seen in training:")
        emit()
        emit("| head | encoder | twinned recipe | novel recipe | gap |")
        emit("|---|---|---|---|---|")
        for head in HEADS:
            for enc in ENCODERS:
                p = (f"{L}/features/{enc}/gen13_disjoint/predictions_disjoint.csv")
                st = stratified_accuracy(p, twin, head)
                if not st:
                    continue
                t, nv = st.get(True), st.get(False)
                gap = (f"{(t[0] - nv[0]) * 100:+.1f} pts" if t and nv else "n/a")
                emit(f"| {head} | {enc} | "
                     f"{f'{t[0]:.3f} (n={t[1]})' if t else 'n/a'} | "
                     f"{f'{nv[0]:.3f} (n={nv[1]})' if nv else 'n/a'} | {gap} |")
        emit()
        emit("A gap near zero means recipe novelty is not driving the result and the raw")
        emit("retention can be read as the corpus effect. A large positive gap means the")
        emit("headline understates it.")

    # ---- confusion, DINOv2 --------------------------------------------------- #
    emit()
    emit("## Confusion matrices (DINOv2, best model per head)")
    for head in HEADS:
        for arm in ("matched", "disjoint"):
            c = best_cell(load(arm_paths("dinov2")[arm]), head)
            if c and c.get("confusion"):
                emit(f"- `{head}` / {arm}: {c['confusion']}"
                     f"  (exact {c['acc_mean']:.3f}, adjacent "
                     f"{c.get('adjacent_acc_mean')})")

    # ---- corpus provenance ---------------------------------------------------- #
    man = load(f"{L}/corpus/bank13/corpus_manifest.json")
    if man:
        d = man.get("disjointness", {})
        emit()
        emit("## bank13 corpus provenance")
        emit(f"- source `{man['repo_id']}`, {man['num_images']} images, "
             f"content hash `{man['content_hash_sha256'][:16]}`")
        emit(f"- screened against {d.get('reference_n')} shadow images; dropped "
             f"{d.get('dropped_below_min_width')} below {d.get('min_width')}px, "
             f"{d.get('dropped_by_hash')} within {d.get('hash_reject_max_hamming')} hash "
             f"bits, {d.get('dropped_by_embedding')} at DINOv2 cosine >= "
             f"{d.get('embed_reject_min_cosine')}")
        emit(f"- clean pool {d.get('clean_pool')}; worst residual cosine in the drawn 833: "
             f"{d.get('worst_residual_cosine', float('nan')):.4f}")
        ss = d.get("source_short_side", {})
        if ss:
            emit(f"- source short side: min {ss.get('min')}, median {ss.get('median')}, "
                 f"max {ss.get('max')}; {ss.get('n_upscaled_to_512')} of 833 upscaled to 512")
        emit(f"- captions: {d.get('caption_model')}")

    if args.out:
        with open(args.out, "w") as fh:
            fh.write("\n".join(lines) + "\n")
        print(f"\n[analyse] markdown -> {args.out}")


if __name__ == "__main__":
    main()
