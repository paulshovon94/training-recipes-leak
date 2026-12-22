"""Train the adapted Asnani FEN+PN on one fold; write E2 predictions and E3 embeddings.

Outputs in ``<out_dir>/fold_<f>/``:
  pred_proba.npz  per head: (n_test, k) softmax averaged over each test model's images; test_model_index
  emb.npz         emb (n_models, 512) = mean PN trunk output ``out_512`` per model; model_index; role
  log.json        per-epoch losses, val mean balanced accuracy, image counts, grad norms, timings, splits
  DONE            written last; a fold with DONE is skipped, a fold dir without it is redone from scratch

    python experiments/model_parsing_baseline/train_fold.py --fold $SLURM_ARRAY_TASK_ID
"""
from __future__ import annotations

import argparse
import copy
import json
import os
DATA_ROOT = os.environ.get("HPLEAK_DATA_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data_root")))
import shutil
import sys
import time
from typing import Optional

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from asnani import build_cache, losses, model, splits  # noqa: E402

MEAN, STD, LR, BATCH, EPOCHS = 0.6490, 0.1269, 1e-4, 16, 20
GATE_MIN_IMAGE_RELSTD = 1e-2       # scale-free: mean per-dim std of out_512 across images / mean |out_512|
GATE_MIN_BETWEEN_SHARE = 0.01      # between-model share of embedding variance ("clearly > 0", spec §7)
DEFAULT_OUT = DATA_ROOT + "/experiments/model_parsing/folds"


def _to_tensor(u8: np.ndarray) -> torch.Tensor:
    x = torch.from_numpy(u8).float().div_(255.0).permute(0, 3, 1, 2)
    return (x - MEAN) / STD


@torch.no_grad()
def _model_level(fen, pn, imgs: np.ndarray, device: str, bs: int = 256):
    """Mean softmax per head and mean out_512 over one model's images, plus image-level stats."""
    probs = {h: [] for h in model.HEADS}
    embs = []
    for i in range(0, len(imgs), bs):
        x = _to_tensor(imgs[i:i + bs]).to(device)
        logits, out_512 = pn(model.fen_forward(fen, x).residual)
        for h in model.HEADS:
            probs[h].append(torch.softmax(logits[h], 1).cpu())
        embs.append(out_512.cpu())
    e = torch.cat(embs)
    return ({h: torch.cat(v).mean(0).numpy() for h, v in probs.items()},
            e.mean(0).numpy(), float(e.std(0).mean()), float(e.var(0).mean()), float(e.abs().mean()))


def run_fold(f: int, cache_root: str, features_dir: str, out_dir: str, epochs: int = EPOCHS,
             model_subset: Optional[list[int]] = None, device: str = "cuda",
             images_per_model: Optional[int] = None) -> str:
    fold_dir = os.path.join(out_dir, f"fold_{f}")
    if os.path.isfile(os.path.join(fold_dir, "DONE")):
        return fold_dir
    if os.path.isdir(fold_dir):
        shutil.rmtree(fold_dir)

    _, _, ds = splits.load_models(features_dir)
    if model_subset is not None:
        keep = np.where(np.isin(ds.model_index, model_subset))[0]
        ds = splits.ae.subset_rows(ds, keep)
    for h, k in model.HEADS.items():          # label maps must match the PN head sizes
        if ds.head_info[h]["n_classes"] != k or ds.Y[h].min() < 0 or ds.Y[h].max() >= k:
            raise ValueError(f"{h}: label map has {ds.head_info[h]['n_classes']} classes "
                             f"(labels {ds.Y[h].min()}..{ds.Y[h].max()}), PN head expects {k}")
    tr, va, te = splits.fold_split(f, ds)
    mi = ds.model_index
    imgs = {}
    for r in range(ds.n):                      # load_model_cache raises unless exactly 768 images
        a = build_cache.load_model_cache(cache_root, int(mi[r]))
        imgs[r] = a[:images_per_model] if images_per_model else a
    counts = {int(mi[r]): len(imgs[r]) for r in tr}
    if len(set(counts.values())) != 1:
        raise ValueError(f"unequal images per training model: {counts}")

    fen, pn = model.build_networks(seed=1 + f)
    fen.to(device), pn.to(device)
    opt_f = torch.optim.Adam(fen.parameters(), lr=LR)
    opt_p = torch.optim.Adam(pn.parameters(), lr=LR)
    pairs = np.array([(r, i) for r in tr for i in range(len(imgs[r]))])
    rng = np.random.default_rng(1 + f)
    cw = losses.class_weights({h: ds.Y[h][tr] for h in model.HEADS})      # training models only
    log = {"fold": f, "n_models": int(ds.n), "class_weights": {h: w.tolist() for h, w in cw.items()},
           "train_model_index": [int(mi[r]) for r in tr],
           "val_model_index": [int(mi[r]) for r in va], "test_model_index": [int(mi[r]) for r in te],
           "epochs": [], "grad_norms": None}
    best, best_score = None, -np.inf

    for ep in range(epochs):
        t0 = time.time()
        fen.train(), pn.train()
        sums = {k: 0.0 for k in ("low", "max", "energy", "sym", "heads")}
        nb = 0
        for b in np.array_split(rng.permutation(len(pairs)), max(1, int(np.ceil(len(pairs) / BATCH)))):
            rows, idx = pairs[b, 0], pairs[b, 1]
            x = _to_tensor(np.stack([imgs[r][i] for r, i in zip(rows, idx)])).to(device)
            tgt = {h: torch.as_tensor(ds.Y[h][rows], device=device) for h in model.HEADS}
            o = model.fen_forward(fen, x)
            logits, _ = pn(o.residual)
            fl = losses.fen_losses(o)
            hl = losses.head_losses(logits, tgt, cw)
            loss = sum(fl.values()) + hl
            if not torch.isfinite(loss):
                raise FloatingPointError(f"fold {f} epoch {ep}: non-finite loss; fold aborted, no DONE written")
            opt_f.zero_grad(), opt_p.zero_grad()
            loss.backward()
            if log["grad_norms"] is None:
                gn = lambda m: float(sum(p.grad.norm() ** 2 for p in m.parameters() if p.grad is not None) ** 0.5)
                log["grad_norms"] = {"fen": gn(fen), "pn": gn(pn)}
            opt_f.step(), opt_p.step()
            for k, v in fl.items():
                sums[k] += float(v.detach())
            sums["heads"] += float(hl.detach())
            nb += 1
        fen.eval(), pn.eval()
        vprobs = [_model_level(fen, pn, imgs[r], device)[0] for r in va]   # one forward pass per val model
        val_bal = [balanced_accuracy_score(ds.Y[h][va], [int(np.argmax(p[h])) for p in vprobs])
                   for h in model.HEADS]
        score = float(np.mean(val_bal))
        log["epochs"].append({"epoch": ep, "losses": {k: v / nb for k, v in sums.items()},
                              "val_mean_balanced_acc": score, "seconds": time.time() - t0,
                              "images_per_train_model": {str(k): v for k, v in counts.items()}})
        if score > best_score:
            best_score, best = score, (copy.deepcopy(fen.state_dict()), copy.deepcopy(pn.state_dict()), ep)

    fen.load_state_dict(best[0]), pn.load_state_dict(best[1])
    fen.eval(), pn.eval()
    log["selected_epoch"] = best[2]
    role = np.array(["train"] * ds.n, dtype=object)
    role[va], role[te] = "val", "test"
    emb, img_std, within_var, val_probs, absmean = np.zeros((ds.n, 512), np.float32), [], [], [], []
    test_probs = {h: [] for h in model.HEADS}
    for r in range(ds.n):
        p, e, s, v, am = _model_level(fen, pn, imgs[r], device)
        emb[r] = e
        img_std.append(s)
        within_var.append(v)
        absmean.append(am)
        if role[r] == "test":
            for h in model.HEADS:
                test_probs[h].append(p[h])
        if role[r] == "val":
            val_probs.append(np.concatenate([p[h] for h in model.HEADS]))
    log["emb_image_std_mean"] = float(np.mean(img_std))
    log["emb_abs_mean"] = float(np.mean(absmean))
    log["emb_image_relstd"] = log["emb_image_std_mean"] / (log["emb_abs_mean"] + 1e-12)
    log["emb_within_var_mean"] = float(np.mean(within_var))
    log["val_proba_std"] = float(np.std(np.stack(val_probs), axis=0).mean()) if val_probs else 0.0

    os.makedirs(fold_dir, exist_ok=True)
    np.savez(os.path.join(fold_dir, "pred_proba.npz"), test_model_index=mi[te],
             **{h: np.stack(v) for h, v in test_probs.items()})
    np.savez(os.path.join(fold_dir, "emb.npz"), emb=emb, model_index=mi, role=role.astype(str))
    json.dump(log, open(os.path.join(fold_dir, "log.json"), "w"), indent=1)
    open(os.path.join(fold_dir, "DONE"), "w").write("ok\n")
    return fold_dir


def smoke_gates(fold_dir: str) -> dict[str, bool]:
    log = json.load(open(os.path.join(fold_dir, "log.json")))
    p = np.load(os.path.join(fold_dir, "pred_proba.npz"))
    e = np.load(os.path.join(fold_dir, "emb.npz"))
    between = float(np.var(e["emb"], axis=0).mean())
    share = between / (between + log["emb_within_var_mean"] + 1e-12)
    tr, va, te = (set(log[k]) for k in ("train_model_index", "val_model_index", "test_model_index"))
    return {
        "1_finite_losses": all(np.isfinite(v) for ep in log["epochs"] for v in ep["losses"].values()),
        "2_nonzero_grads": log["grad_norms"]["fen"] > 0 and log["grad_norms"]["pn"] > 0,
        "3_no_embedding_collapse": log["emb_image_relstd"] > GATE_MIN_IMAGE_RELSTD,
        "4_between_model_variation": share > GATE_MIN_BETWEEN_SHARE,
        "5_head_shapes": all(p[h].shape[1] == k for h, k in model.HEADS.items()),
        "6_split_disjoint": not (tr & va or tr & te or va & te),
        "7_val_not_constant": np.isfinite(log["val_proba_std"]) and log["val_proba_std"] > 0,
    }


def main(argv=None) -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--fold", type=int, required=True)
    a.add_argument("--cache-root", default=build_cache.DEFAULT_CACHE)
    a.add_argument("--features-dir", default=DATA_ROOT + "/features/dinov2")
    a.add_argument("--out-dir", default=DEFAULT_OUT)
    a.add_argument("--epochs", type=int, default=EPOCHS)
    a.add_argument("--model-subset", default=None, help="comma list of model_index (smoke test only)")
    a.add_argument("--smoke", action="store_true", help="print smoke gates and seconds/epoch after the fold")
    args = a.parse_args(argv)
    subset = [int(x) for x in args.model_subset.split(",")] if args.model_subset else None
    d = run_fold(args.fold, args.cache_root, args.features_dir, args.out_dir, args.epochs, subset,
                 "cuda" if torch.cuda.is_available() else "cpu")
    if args.smoke:
        g = smoke_gates(d)
        log = json.load(open(os.path.join(d, "log.json")))
        for k, v in g.items():
            print(f"[smoke] {k}: {'PASS' if v else 'FAIL'}")
        print(f"[smoke] seconds/epoch: {np.mean([ep['seconds'] for ep in log['epochs']]):.1f}")
        print(f"[smoke] ALL {'PASS' if all(g.values()) else 'FAIL'}")


if __name__ == "__main__":
    main(sys.argv[1:])
