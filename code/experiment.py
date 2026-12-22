"""Stage 9 of the hyperparameter-stealing pipeline: the attack classifier.

Trains the shared-encoder multi-head neural net and the RF/XGB/logreg baselines to predict
the hidden hyperparameters from the v1-v7 behavioral features, all evaluated through the
shared protocol in attack_eval.py (RepeatedStratifiedKFold, per-fold fit-on-train
standardization, per-head accuracy + a label-permutation test). Writes results.json + a
per-head comparison table.

On Bank 0 this is a premise check on the 3 varying heads (learning_rate, fine_tune_steps,
lora_rank; 33.3% chance). torch is imported lazily, so --help and the sklearn baselines run
on a CPU-only box without torch installed.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
DATA_ROOT = os.environ.get("HPLEAK_DATA_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root")))
import random
import sys
from typing import Any, Optional

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

import attack_eval as ae

DEFAULT_FEATURES_ROOT = DATA_ROOT + "/features"


# --------------------------------------------------------------------------- #
# Baseline fit_predict factories (sklearn; per-head independent classifiers)   #
# --------------------------------------------------------------------------- #

def make_rf(seed: int, head_classes: dict[str, int]):
    def fit_predict(Xtr, Ytr, Xte, **_):
        hard, proba = {}, {}
        for h, y in Ytr.items():
            clf = RandomForestClassifier(n_estimators=300, random_state=seed)
            clf.fit(Xtr, y)
            hard[h] = clf.predict(Xte)
            proba[h] = ae.align_proba(clf, clf.predict_proba(Xte), head_classes[h])
        return ae.Predictions(hard=hard, proba=proba)
    return fit_predict


def make_logreg(seed: int, head_classes: dict[str, int]):
    def fit_predict(Xtr, Ytr, Xte, **_):
        hard, proba = {}, {}
        for h, y in Ytr.items():
            clf = LogisticRegression(max_iter=2000, C=1.0, random_state=seed)
            clf.fit(Xtr, y)
            hard[h] = clf.predict(Xte)
            proba[h] = ae.align_proba(clf, clf.predict_proba(Xte), head_classes[h])
        return ae.Predictions(hard=hard, proba=proba)
    return fit_predict


def make_xgb(seed: int, head_classes: dict[str, int]):
    from xgboost import XGBClassifier  # caller guards the import

    def fit_predict(Xtr, Ytr, Xte, **_):
        hard, proba = {}, {}
        for h, y in Ytr.items():
            clf = XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.1,
                                num_class=head_classes[h], objective="multi:softmax",
                                random_state=seed, verbosity=0, tree_method="hist")
            clf.fit(Xtr, y)
            hard[h] = clf.predict(Xte)
            proba[h] = ae.align_proba(clf, clf.predict_proba(Xte), head_classes[h])
        return ae.Predictions(hard=hard, proba=proba)
    return fit_predict


# --------------------------------------------------------------------------- #
# The shared-encoder multi-head NN (torch, lazy)                              #
# --------------------------------------------------------------------------- #

def make_nn(head_classes: dict[str, int], hp: dict[str, Any], seed: int, deterministic: bool):
    import torch
    import torch.nn as nn

    class MultiHeadNet(nn.Module):
        def __init__(self, in_dim, hidden, heads):
            super().__init__()
            self.trunk = nn.Sequential(
                nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(hp["dropout"]))
            self.heads = nn.ModuleDict({h: nn.Linear(hidden, k) for h, k in heads.items()})

        def forward(self, x):
            z = self.trunk(x)
            return {h: head(z) for h, head in self.heads.items()}

    def fit_predict(Xtr, Ytr, Xte, **_):
        torch.manual_seed(seed)
        np.random.seed(seed)
        if deterministic:
            torch.use_deterministic_algorithms(True, warn_only=True)
        device = torch.device("cpu")
        heads = {h: head_classes[h] for h in Ytr}
        net = MultiHeadNet(Xtr.shape[1], hp["hidden"], heads).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
        ce = nn.CrossEntropyLoss(label_smoothing=hp["label_smoothing"])
        xt = torch.tensor(Xtr, dtype=torch.float32, device=device)
        yt = {h: torch.tensor(Ytr[h], dtype=torch.long, device=device) for h in heads}
        net.train()
        for _ in range(hp["epochs"]):
            opt.zero_grad()
            logits = net(xt)
            loss = sum(ce(logits[h], yt[h]) for h in heads)  # masking is no-op in Bank 0
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            out_logits = net(torch.tensor(Xte, dtype=torch.float32, device=device))
        return ae.Predictions(
            hard={h: out_logits[h].argmax(dim=1).cpu().numpy() for h in heads},
            proba={h: torch.softmax(out_logits[h], dim=1).cpu().numpy() for h in heads},
        )
    return fit_predict


def _pcgrad_project(grads, rng):
    """PCGrad (Yu et al.): return per-head gradients with conflicting components removed.

    grads: list[Tensor] -- one flattened shared-trunk gradient per head.
    For each head i, iterate the other heads j in a random order; if g_i . g_j < 0,
    subtract the projection of g_i onto g_j. Pure; rng is a random.Random for the order.
    """
    import torch
    proj = []
    n = len(grads)
    for i in range(n):
        order = [j for j in range(n) if j != i]
        rng.shuffle(order)
        gi = grads[i].clone()
        for j in order:
            gj = grads[j]
            dot = torch.dot(gi, gj)
            if dot < 0:
                gi = gi - (dot / (torch.dot(gj, gj) + 1e-12)) * gj
        proj.append(gi)
    return proj


def make_nn2(head_classes: dict[str, int], hp: dict[str, Any], seed: int, deterministic: bool):
    """Wide-trunk, decoupled-branch multi-head net with PCGrad + masked LoRA-head loss."""
    import torch
    import torch.nn as nn

    class MultiHeadNet2(nn.Module):
        def __init__(self, in_dim, hidden, branch_hidden, heads, p):
            super().__init__()
            self.trunk = nn.Sequential(
                nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Dropout(p))
            self.branches = nn.ModuleDict({
                h: nn.Sequential(nn.Linear(hidden, branch_hidden), nn.ReLU(),
                                 nn.Dropout(p), nn.Linear(branch_hidden, k))
                for h, k in heads.items()})

        def forward(self, x):
            z = self.trunk(x)
            return {h: br(z) for h, br in self.branches.items()}

    def fit_predict(Xtr, Ytr, Xte, lora_applicable_tr=None):
        torch.manual_seed(seed)
        np.random.seed(seed)
        rng = random.Random(seed)
        if deterministic:
            torch.use_deterministic_algorithms(True, warn_only=True)
        device = torch.device("cpu")
        heads = {h: head_classes[h] for h in Ytr}
        net = MultiHeadNet2(Xtr.shape[1], hp["nn2_hidden"], hp["nn2_branch_hidden"],
                            heads, hp["dropout"]).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
        ce = nn.CrossEntropyLoss(label_smoothing=hp["label_smoothing"])
        xt = torch.tensor(Xtr, dtype=torch.float32, device=device)
        yt = {h: torch.tensor(Ytr[h], dtype=torch.long, device=device) for h in heads}
        if lora_applicable_tr is None:
            mask = torch.ones(Xtr.shape[0], dtype=torch.bool, device=device)
        else:
            mask = torch.tensor(np.asarray(lora_applicable_tr) == 1, device=device)
        trunk_params = list(net.trunk.parameters())
        net.train()
        for _ in range(hp["epochs"]):
            logits = net(xt)
            head_losses = {}
            for h in heads:
                if h in ae.LORA_HEADS and lora_applicable_tr is not None:
                    if mask.sum() == 0:
                        continue
                    head_losses[h] = ce(logits[h][mask], yt[h][mask])
                else:
                    head_losses[h] = ce(logits[h], yt[h])
            if hp["pcgrad"] and len(head_losses) > 1:
                trunk_grads = []
                for lh in head_losses.values():
                    gs = torch.autograd.grad(lh, trunk_params, retain_graph=True,
                                             allow_unused=True)
                    trunk_grads.append(torch.cat([
                        (g if g is not None else torch.zeros_like(p)).reshape(-1)
                        for g, p in zip(gs, trunk_params)]))
                opt.zero_grad()
                sum(head_losses.values()).backward()      # fills branch + head grads
                merged = torch.stack(_pcgrad_project(trunk_grads, rng)).sum(dim=0)
                idx = 0
                for p in trunk_params:                     # overwrite trunk grads with merged
                    nidx = p.numel()
                    p.grad = merged[idx:idx + nidx].reshape(p.shape)
                    idx += nidx
                opt.step()
            else:
                opt.zero_grad()
                sum(head_losses.values()).backward()
                opt.step()
        net.eval()
        with torch.no_grad():
            out = net(torch.tensor(Xte, dtype=torch.float32, device=device))
        return ae.Predictions(
            hard={h: out[h].argmax(dim=1).cpu().numpy() for h in heads},
            proba={h: torch.softmax(out[h], dim=1).cpu().numpy() for h in heads},
        )
    return fit_predict


# --------------------------------------------------------------------------- #
# Driver                                                                       #
# --------------------------------------------------------------------------- #

def build_models(names: list[str], ds: ae.Dataset, args,
                 head_classes: Optional[dict[str, int]] = None) -> tuple[dict, list[str]]:
    """Map requested model names -> fit_predict callables. Returns (models, included).

    head_classes defaults to every eval head; pass an override (e.g. a single head) for a
    targeted evaluation like the balanced method-head path."""
    if head_classes is None:
        head_classes = {h: ds.head_info[h]["n_classes"] for h in ds.eval_heads()}
    hp = {"hidden": args.hidden, "dropout": args.dropout, "lr": args.lr,
          "weight_decay": args.weight_decay, "label_smoothing": args.label_smoothing,
          "epochs": args.epochs, "nn2_hidden": args.nn2_hidden,
          "nn2_branch_hidden": args.nn2_branch_hidden, "pcgrad": args.pcgrad}
    models, included = {}, []
    for name in names:
        if name == "rf":
            models["rf"] = make_rf(args.seed, head_classes)
        elif name == "logreg":
            models["logreg"] = make_logreg(args.seed, head_classes)
        elif name == "nn":
            models["nn"] = make_nn(head_classes, hp, args.seed, args.deterministic)
        elif name == "nn2":
            models["nn2"] = make_nn2(head_classes, hp, args.seed, args.deterministic)
        elif name == "xgb":
            try:
                models["xgb"] = make_xgb(args.seed, head_classes)
            except ImportError:
                print("[warn] xgboost not installed -- skipping xgb.", file=sys.stderr)
                continue
        else:
            raise SystemExit(f"unknown model '{name}'")
        included.append(name)
    if not models:
        raise SystemExit("no usable models selected.")
    return models, included


def print_table(results: dict, eval_heads: list[str], included: list[str]) -> None:
    print("\n=== CV per-head accuracy (mean +- std, p-value) ===")
    width = max(len(h) for h in eval_heads) + 2
    header = "head".ljust(width) + "chance  " + "  ".join(m.ljust(20) for m in included)
    print(header)
    for h in eval_heads:
        chance = results["cv"][included[0]][h]["chance"]
        cells = []
        for m in included:
            c = results["cv"][m][h]
            cells.append(f"{c['acc_mean']:.3f}±{c['acc_std']:.2f}(p={c['p_value']:.3f})".ljust(20))
        print(h.ljust(width) + f"{chance:.3f}   " + "  ".join(cells))


def _load(args: argparse.Namespace) -> tuple[ae.Dataset, str, str]:
    """Shared loader: resolve paths, read the dataset, apply an optional --blocks subset."""
    enc_dir = os.path.join(args.features_root, args.encoder)
    dataloader = args.dataloader or os.path.join(enc_dir, "dataloader.csv")
    mappings = args.label_mappings or os.path.join(enc_dir, "label_mappings.json")
    ds = ae.load_dataset(dataloader, mappings)
    if args.blocks:
        ds = ae.select_blocks(ds, args.blocks)
        print(f"[experiment] feature blocks {sorted(set(args.blocks))} -> "
              f"{ds.X.shape[1]} of the full feature set")
    return ds, enc_dir, dataloader


def _mappings_for(args: argparse.Namespace, enc_dir: str) -> dict:
    """The `heads` block of the label_mappings.json the dataset was built with."""
    path = args.label_mappings or os.path.join(enc_dir, "label_mappings.json")
    with open(path) as fh:
        return json.load(fh)["heads"]


def run(args: argparse.Namespace) -> None:
    ds, enc_dir, dataloader = _load(args)
    eval_heads = ds.eval_heads()
    if not eval_heads:
        raise SystemExit("no non-trivial heads to evaluate (all single-class).")
    print(f"[experiment] {ds.n} models | eval heads: {eval_heads} | "
          f"trivial: {[h for h in ae.HEADS if h not in eval_heads]}")

    models, included = build_models(args.models, ds, args)
    folds = ae.make_folds(ds.Y[args.stratify_by], args.n_splits, args.n_repeats, args.seed)

    results: dict[str, Any] = {"cv": {}, "fixed_split": {}}
    for name in included:
        print(f"[experiment] evaluating '{name}' "
              f"({args.n_splits}x{args.n_repeats} CV + {args.permutations} perms)...", flush=True)
        keep_repeats = bool(args.save_predictions) and name == included[0]
        res = ae.evaluate_model(name, models[name], ds, folds, args.n_repeats,
                                args.stratify_by, args.n_splits, args.permutations, args.seed,
                                keep_repeats=keep_repeats)
        results["cv"][name] = res["cv"]
        results["fixed_split"][name] = res["fixed_split"]
        if keep_repeats:
            pred_path = (args.save_predictions if isinstance(args.save_predictions, str)
                         else os.path.join(enc_dir, "predictions.csv"))
            ae.write_predictions_csv(pred_path, ds, _mappings_for(args, enc_dir),
                                     res["repeats"], eval_heads)
            print(f"[experiment] per-model predictions -> {pred_path}")

    out = {
        "meta": {"encoder": args.encoder, "dataloader": dataloader, "n_models": ds.n,
                 "n_splits": args.n_splits, "n_repeats": args.n_repeats,
                 "n_permutations": args.permutations, "seed": args.seed,
                 "stratify_by": args.stratify_by, "models": included,
                 "heads_evaluated": eval_heads,
                 "blocks": sorted(set(args.blocks)) if args.blocks else "all",
                 "n_features": int(ds.X.shape[1]),
                 "nn_hp": {"hidden": args.hidden, "dropout": args.dropout, "epochs": args.epochs,
                           "weight_decay": args.weight_decay, "label_smoothing": args.label_smoothing}},
        "chance": {h: results["cv"][included[0]][h]["chance"] for h in eval_heads},
        "cv": results["cv"], "fixed_split": results["fixed_split"],
    }
    out_path = args.out or os.path.join(enc_dir, "results.json")
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=2)
    print_table(out, eval_heads, included)
    print(f"\n[experiment] results -> {out_path}")


# --------------------------------------------------------------------------- #
# Balanced method-head evaluation (lora vs full)                               #
# --------------------------------------------------------------------------- #

def _subset(ds: ae.Dataset, idx: np.ndarray) -> ae.Dataset:
    """A row-subset view of the dataset (head_info/feature_names unchanged)."""
    return ae.subset_rows(ds, idx)


def _balanced_method_indices(ds: ae.Dataset, seed: int) -> np.ndarray:
    """All full-FT models + an equal-size LoRA sample stratified by lora_rank. Uses
    lora_applicable (0=full, 1=lora) so it never depends on the method label encoding."""
    full_idx = np.where(ds.lora_applicable == 0)[0]
    lora_idx = np.where(ds.lora_applicable == 1)[0]
    n = len(full_idx)
    if n == 0:
        raise SystemExit("no full-fine-tune models found -- Bank 2 not in this dataloader.")
    rng = np.random.default_rng(seed)
    ranks = ds.Y["lora_rank"][lora_idx]
    uniq = np.unique(ranks)
    per = n // len(uniq)
    chosen: list[int] = []
    for rk in uniq:
        pool = lora_idx[ranks == rk]
        take = min(per, len(pool))
        chosen.extend(int(i) for i in rng.choice(pool, size=take, replace=False))
    if len(chosen) < n:  # top up any rounding deficit from the remaining LoRA pool
        remaining = np.setdiff1d(lora_idx, np.array(chosen, dtype=int))
        chosen.extend(int(i) for i in rng.choice(remaining, size=n - len(chosen), replace=False))
    return np.sort(np.concatenate([full_idx, np.array(chosen, dtype=int)]))


def run_method_head(args: argparse.Namespace) -> None:
    """Evaluate ONLY the fine_tune_method head on a balanced full-vs-LoRA subsample, so the
    297:27 class imbalance can't be gamed by majority-class guessing. Reports accuracy (==
    balanced accuracy on the balanced set), balanced accuracy, macro-F1, and a permutation
    p-value. Writes results_method.json -- separate from the main 324-model sweep."""
    from sklearn.metrics import balanced_accuracy_score

    head = "fine_tune_method"
    ds, enc_dir, dataloader = _load(args)
    if ds.head_info[head]["trivial"]:
        raise SystemExit(f"'{head}' has <2 classes; need Bank 2 (full-FT) models present.")

    idx = _balanced_method_indices(ds, args.seed)
    sub = _subset(ds, idx)
    n_full = int((sub.lora_applicable == 0).sum())
    n_lora = int((sub.lora_applicable == 1).sum())
    print(f"[method-head] balanced subset: {n_full} full + {n_lora} lora = {sub.n} models")

    head_classes = {head: ds.head_info[head]["n_classes"]}
    models, included = build_models(args.models, sub, args, head_classes=head_classes)
    folds = ae.make_folds(sub.Y[head], args.n_splits, args.n_repeats, args.seed)

    per_model: dict[str, Any] = {}
    for name in included:
        print(f"[method-head] evaluating '{name}' "
              f"({args.n_splits}x{args.n_repeats} CV + {args.permutations} perms)...", flush=True)
        repeats = ae.cross_val_oof(models[name], sub, folds, args.n_repeats, [head])
        cv = ae.score(repeats, sub, [head])[head]
        baccs = [balanced_accuracy_score(sub.Y[head], oof[head]) for oof in repeats]
        cv["balanced_acc_mean"] = float(np.mean(baccs))
        cv["balanced_acc_std"] = float(np.std(baccs))
        perm = ae.permutation_pvalue(models[name], sub, head, args.n_splits,
                                     args.permutations, args.seed, [head])
        cv["p_value"] = perm[head]["p_value"]
        per_model[name] = cv

    out = {
        "meta": {"encoder": args.encoder, "dataloader": dataloader, "head": head,
                 "n_full": n_full, "n_lora_sampled": n_lora, "n_total": sub.n,
                 "n_splits": args.n_splits, "n_repeats": args.n_repeats,
                 "n_permutations": args.permutations, "seed": args.seed,
                 "models": included, "sample": "all full + lora stratified by lora_rank"},
        "chance": 1.0 / ds.head_info[head]["n_classes"],
        "method": per_model,
    }
    out_path = args.out or os.path.join(enc_dir, "results_method.json")
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\n=== method head (balanced {n_full}+{n_lora}, chance {out['chance']:.3f}) ===")
    for name in included:
        c = per_model[name]
        print(f"  {name:8} acc={c['acc_mean']:.3f}  bal_acc={c['balanced_acc_mean']:.3f}  "
              f"macroF1={c['macro_f1']:.3f}  p={c['p_value']:.3f}")
    print(f"[method-head] results -> {out_path}")


# --------------------------------------------------------------------------- #
# Held-out victim transfer (train on shadow banks, test on victim banks)       #
# --------------------------------------------------------------------------- #

def run_transfer(args: argparse.Namespace) -> None:
    """Train on --train-banks, evaluate once on --test-banks.

    Every accuracy reported so far is model-level cross-validation *within* one bank, which
    measures generalisation to a held-out model from the same stratified draw. The threat
    model claims something stronger: an attacker trains shadows and attacks a victim they
    have never seen. This is that number.
    """
    ds, enc_dir, dataloader = _load(args)
    tr_idx = ae.bank_rows(ds, args.train_banks)
    te_idx = ae.bank_rows(ds, args.test_banks)
    overlap = np.intersect1d(ds.model_index[tr_idx], ds.model_index[te_idx])
    if overlap.size:
        raise SystemExit(f"train and test banks share {overlap.size} models -- not held out.")

    train_ds, test_ds = _subset(ds, tr_idx), _subset(ds, te_idx)

    # A head is only evaluable if BOTH sides have it: the classifier cannot learn a class
    # absent from train, and a head constant across the victims is not a real test.
    eval_heads = []
    for h in ds.eval_heads():
        n_tr = len(np.unique(train_ds.Y[h][ae._masked(h, train_ds)]))
        n_te = len(np.unique(test_ds.Y[h][ae._masked(h, test_ds)]))
        if n_tr < 2:
            print(f"[transfer] skip {h}: only {n_tr} class(es) in train banks")
        elif n_te < 2:
            print(f"[transfer] skip {h}: only {n_te} class(es) in test banks")
        else:
            eval_heads.append(h)
    if not eval_heads:
        raise SystemExit("no head has >1 class on both sides of the split.")

    print(f"[transfer] train {sorted(args.train_banks)} n={train_ds.n} -> "
          f"test {sorted(args.test_banks)} n={test_ds.n} | heads: {eval_heads}")

    head_classes = {h: ds.head_info[h]["n_classes"] for h in eval_heads}
    # One independently seeded classifier per repeat. Reusing a single seeded model would
    # refit the identical thing n times: same predictions, acc_std exactly 0, n-times the
    # compute. The seed lives inside the factories, so it has to vary at build time.
    seeded: dict[str, list] = {}
    included: list[str] = []
    for r in range(args.n_repeats):
        rep_args = copy.copy(args)
        rep_args.seed = args.seed + r
        built, included = build_models(args.models, ds, rep_args, head_classes=head_classes)
        for name in included:
            seeded.setdefault(name, []).append(built[name])

    per_model: dict[str, Any] = {}
    collected = None
    for name in included:
        print(f"[transfer] evaluating '{name}' "
              f"({args.n_repeats} seeded fits + {args.permutations} perms)...", flush=True)
        # Export predictions for the first model only, matching the CV path: the file is a
        # per-victim diagnostic, not a model comparison, and one classifier's rows are what
        # an analysis of "which victims are hard, and why" needs.
        want_preds = bool(args.save_predictions) and name == included[0]
        res = ae.transfer_eval(seeded[name], train_ds, test_ds, eval_heads,
                               args.permutations, args.seed,
                               return_predictions=want_preds)
        if want_preds:
            per_model[name], collected = res
        else:
            per_model[name] = res

    if collected is not None:
        # test_ds, not the pooled dataset: transfer predicts only the held-out victims, so
        # the rows must be indexed by the victim bank alone.
        pred_path = (args.save_predictions if isinstance(args.save_predictions, str)
                     else os.path.join(enc_dir, "predictions_transfer.csv"))
        ae.write_predictions_csv(pred_path, test_ds, _mappings_for(args, enc_dir),
                                 collected, eval_heads)
        print(f"[transfer] per-victim predictions -> {pred_path}")

    out = {
        "meta": {"encoder": args.encoder, "dataloader": dataloader,
                 "train_banks": sorted(args.train_banks),
                 "test_banks": sorted(args.test_banks),
                 "n_train": train_ds.n, "n_test": test_ds.n,
                 "n_repeats": args.n_repeats, "n_permutations": args.permutations,
                 "seed": args.seed, "models": included, "heads_evaluated": eval_heads,
                 "blocks": sorted(set(args.blocks)) if args.blocks else "all"},
        "chance": {h: per_model[included[0]][h]["chance"] for h in eval_heads},
        "transfer": per_model,
    }
    out_path = args.out or os.path.join(enc_dir, "results_transfer.json")
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=2)
    print_transfer_table(out, eval_heads, included)
    print(f"\n[transfer] results -> {out_path}")


def print_transfer_table(results: dict, eval_heads: list[str], included: list[str]) -> None:
    print("\n=== held-out victim transfer (acc +- std, majority baseline, p) ===")
    width = max(len(h) for h in eval_heads) + 2
    print("head".ljust(width) + "chance  major  " + "  ".join(m.ljust(22) for m in included))
    for h in eval_heads:
        first = results["transfer"][included[0]][h]
        cells = []
        for m in included:
            c = results["transfer"][m][h]
            p = c["p_value"]
            ptxt = f"p={p:.3f}" if p is not None else "p=n/a"
            cells.append(f"{c['acc_mean']:.3f}±{c['acc_std']:.2f}({ptxt})".ljust(22))
        print(h.ljust(width) + f"{first['chance']:.3f}   "
              f"{first['majority_baseline']:.3f}  " + "  ".join(cells))


# --------------------------------------------------------------------------- #
# Feature-block ablation (which of v1-v7 carries the signal)                   #
# --------------------------------------------------------------------------- #

def _ablation_configs(blocks: list[str], mode: str) -> list[tuple[str, list[str]]]:
    """(name, blocks) pairs. 'all' is always first as the reference row.

    solo -- each block on its own: what does this block know by itself?
    loo  -- every block except one: what is lost when this block is removed?
    The two answer different questions and disagree when blocks are redundant: a block
    can score well solo yet cost nothing when dropped because another block carries the
    same information.
    """
    configs: list[tuple[str, list[str]]] = [("all", list(blocks))]
    if mode in ("solo", "both"):
        configs += [(f"solo:{b}", [b]) for b in blocks]
    if mode in ("loo", "both"):
        configs += [(f"drop:{b}", [x for x in blocks if x != b]) for b in blocks
                    if len(blocks) > 1]
    return configs


def run_block_ablation(args: argparse.Namespace) -> None:
    """Re-run the attack on feature-block subsets to localise the signal to v1-v7.

    Pure re-analysis: no new shadows, queries or embeddings. Folds are built once from the
    labels and reused across every configuration, so the comparison is paired -- the only
    thing that changes between rows is which feature columns the classifier can see.
    """
    ds_full, enc_dir, dataloader = _load(args)
    eval_heads = ds_full.eval_heads()
    if not eval_heads:
        raise SystemExit("no non-trivial heads to evaluate (all single-class).")
    blocks = ae.feature_blocks(ds_full.feature_names)
    configs = _ablation_configs(blocks, args.ablation_mode)

    head_classes = {h: ds_full.head_info[h]["n_classes"] for h in eval_heads}
    models, included = build_models(args.models, ds_full, args, head_classes=head_classes)
    folds = ae.make_folds(ds_full.Y[args.stratify_by], args.n_splits, args.n_repeats, args.seed)

    n_fits = len(configs) * len(included) * (len(folds) + args.permutations * args.n_splits)
    print(f"[blocks] {ds_full.n} models | blocks {blocks} | {len(configs)} configs "
          f"x {len(included)} models | ~{n_fits} model fits "
          f"({args.permutations} perms each)", flush=True)

    out_configs: dict[str, Any] = {}
    for cfg_name, cfg_blocks in configs:
        sub = ae.select_blocks(ds_full, cfg_blocks)
        print(f"[blocks] {cfg_name}: {sub.X.shape[1]} features", flush=True)
        per_model: dict[str, Any] = {}
        for name in included:
            repeats = ae.cross_val_oof(models[name], sub, folds, args.n_repeats, eval_heads)
            cv = ae.score(repeats, sub, eval_heads)
            if args.permutations > 0:
                perm = ae.permutation_pvalue(models[name], sub, args.stratify_by,
                                             args.n_splits, args.permutations, args.seed,
                                             eval_heads)
                for h in eval_heads:
                    cv[h]["p_value"] = perm[h]["p_value"]
                # This path bypasses evaluate_model, so BH has to be applied here too.
                ae.attach_q_values(cv, eval_heads)
            else:
                for h in eval_heads:
                    cv[h]["p_value"] = None      # explicit: not tested, not "p = 1.0"
            per_model[name] = cv
            print(f"    {name:8} " + "  ".join(
                f"{h}={cv[h]['acc_mean']:.3f}" for h in eval_heads), flush=True)
        out_configs[cfg_name] = {"blocks": cfg_blocks, "n_features": int(sub.X.shape[1]),
                                 "cv": per_model}

    out = {
        "meta": {"encoder": args.encoder, "dataloader": dataloader, "n_models": ds_full.n,
                 "n_splits": args.n_splits, "n_repeats": args.n_repeats,
                 "n_permutations": args.permutations, "seed": args.seed,
                 "stratify_by": args.stratify_by, "models": included,
                 "heads_evaluated": eval_heads, "all_blocks": blocks,
                 "ablation_mode": args.ablation_mode},
        "chance": {h: out_configs["all"]["cv"][included[0]][h]["chance"] for h in eval_heads},
        "configs": out_configs,
    }
    out_path = args.out or os.path.join(enc_dir, "results_blocks.json")
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=2)
    print_block_table(out, eval_heads, args.report_model or included[0])
    print(f"\n[blocks] results -> {out_path}")


def print_block_table(results: dict, eval_heads: list[str], model: str) -> None:
    """Config x head accuracy matrix for one classifier, with the delta vs. all-features."""
    cfgs = list(results["configs"])
    print(f"\n=== feature-block ablation ({model}); accuracy, (delta vs all) ===")
    width = max(len(c) for c in cfgs) + 2
    print("config".ljust(width) + "nfeat  " + "  ".join(h[:14].ljust(16) for h in eval_heads))
    base = {h: results["configs"]["all"]["cv"][model][h]["acc_mean"] for h in eval_heads}
    for c in cfgs:
        entry = results["configs"][c]
        cells = []
        for h in eval_heads:
            acc = entry["cv"][model][h]["acc_mean"]
            delta = "" if c == "all" else f" ({acc - base[h]:+.3f})"
            cells.append(f"{acc:.3f}{delta}".ljust(16))
        print(c.ljust(width) + f"{entry['n_features']:<5}  " + "  ".join(cells))
    print(f"\nchance: " + "  ".join(f"{h}={results['chance'][h]:.3f}" for h in eval_heads))


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Attack classifier + baselines (stage 9).")
    p.add_argument("--encoder", default="dinov2")
    p.add_argument("--features-root", default=DEFAULT_FEATURES_ROOT)
    p.add_argument("--dataloader", default=None)
    p.add_argument("--label-mappings", default=None)
    p.add_argument("--models", nargs="+", default=["nn", "rf", "logreg", "xgb"])
    p.add_argument("--n-splits", type=int, default=3)
    p.add_argument("--n-repeats", type=int, default=10)
    p.add_argument("--permutations", type=int, default=1000)
    p.add_argument("--stratify-by", default="lora_rank")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--hidden", type=int, default=32)
    p.add_argument("--nn2-hidden", type=int, default=128)
    p.add_argument("--nn2-branch-hidden", type=int, default=64)
    p.add_argument("--no-pcgrad", dest="pcgrad", action="store_false")
    p.set_defaults(pcgrad=True)
    p.add_argument("--dropout", type=float, default=0.4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--method-head-balanced", action="store_true",
                   help="Evaluate ONLY fine_tune_method on a balanced full-vs-LoRA subsample "
                        "(writes results_method.json); skips the main multi-head sweep.")
    p.add_argument("--blocks", nargs="+", default=None, metavar="BLOCK",
                   help="Restrict features to these v1-v7 blocks (e.g. --blocks v1 v2). "
                        "Default: all blocks.")
    p.add_argument("--block-ablation", action="store_true",
                   help="Sweep feature-block subsets (writes results_blocks.json) instead of "
                        "the single-configuration run. Cost scales with the config count: "
                        "'both' is 1 + 2*n_blocks runs, so lower --permutations accordingly.")
    p.add_argument("--ablation-mode", choices=["solo", "loo", "both"], default="both",
                   help="solo: each block alone. loo: all-but-one. both (default).")
    p.add_argument("--report-model", default=None,
                   help="Which classifier the printed ablation table shows (default: first).")
    p.add_argument("--train-banks", nargs="+", default=None, metavar="BANK",
                   help="Fit on these banks and evaluate on --test-banks (held-out victim "
                        "transfer, writes results_transfer.json). Requires --test-banks.")
    p.add_argument("--test-banks", nargs="+", default=None, metavar="BANK",
                   help="Victim banks held out from training.")
    p.add_argument("--out", default=None)
    p.add_argument("--save-predictions", nargs="?", const=True, default=None,
                   metavar="PATH",
                   help="Write per-model out-of-fold predictions (and probabilities) for "
                        "the first --models entry. Default path: "
                        "features/<encoder>/predictions.csv")
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    transfer = bool(args.train_banks or args.test_banks)
    if transfer and bool(args.train_banks) != bool(args.test_banks):
        raise SystemExit("--train-banks and --test-banks must be given together.")
    if sum([transfer, args.block_ablation, args.method_head_balanced]) > 1:
        raise SystemExit("--train-banks/--test-banks, --block-ablation and "
                         "--method-head-balanced are mutually exclusive.")
    if transfer:
        run_transfer(args)
    elif args.block_ablation:
        run_block_ablation(args)
    elif args.method_head_balanced:
        run_method_head(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
