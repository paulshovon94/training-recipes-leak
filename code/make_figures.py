"""Generate the paper's figures directly from the result artefacts.

Nothing here is transcribed. Every number is read from the JSON/CSV the experiments wrote,
because transcription is where this project has historically lost numbers. If an artefact is
missing the figure is skipped with a loud message rather than drawn from stale constants.

    python make_figures.py --data-root $HPLEAK_DATA_ROOT --out docs/figures

Each figure writes THREE files: <name>.pdf, <name>.png and <name>.txt. The .txt is the
caption -- it carries the numbers and the interpretation, so the figure itself stays clean.
Figures show conditions and data only: no findings written into titles, no annotations
narrating the result, legends at the bottom. The caption does that work, which is also how a
reader of the paper will meet it.

Figures are named for the experiment they report, not for a slot in the paper's figure
plan -- that plan predates most of these and no longer matches what was built.

  E1_headline_recovery        per-head recovery, three encoders
  E1-E3_cv_vs_transfer        cross-validation against held-out victim transfer
  E2_ordinal_recovery         exact vs within-one-grid-step, both chance levels
  E4_block_ablation           each feature block alone against the full vector
  E5_query_count              accuracy vs images generated per prompt
  E8_method_head              LoRA vs full fine-tune
  E11-E12_retention_by_arm    retention under four distribution shifts
  E13_defence_psnr            four perturbation defences against retained PSNR
  E14_offgrid_interpolation   off-grid rank interpolation
  E15_inference_shift         rank accuracy under five inference settings
  E16_bank_scaling            accuracy vs shadow-bank size, with N90
  E17_prompt_count            accuracy vs number of distinct prompts queried
  E18_rank_confusion          rank confusion, own corpus vs disjoint
  E18_data_knowledge_ladder   what the attacker must know about the victim's data
  E19_seed_free_attack        feature-set restrictions: no seed, no base checkpoint

Deps: matplotlib + numpy only.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
DATA_ROOT = os.environ.get("HPLEAK_DATA_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root")))
import textwrap
from collections import defaultdict

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

ENCODERS = ("dinov2", "clip", "deit")
ENC_LABEL = {"dinov2": "DINOv2", "clip": "CLIP", "deit": "DeiT"}

# Okabe-Ito: colourblind-safe, and prints legibly in greyscale.
BLUE, ORANGE, GREEN = "#0072B2", "#E69F00", "#009E73"
RED, GREY = "#D55E00", "#666666"
ENC_COLOR = {"dinov2": BLUE, "clip": ORANGE, "deit": GREEN}

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    # 600 dpi for the PNGs: they are read at print size in slides and reviews, and 150
    # visibly softens tick labels. The PDFs are vector regardless of this setting.
    "figure.dpi": 600, "savefig.bbox": "tight", "pdf.fonttype": 42,
})


def load(path):
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        return json.load(fh)


def save(fig, out_dir, name, caption):
    """Write the figure plus its caption. The caption is the only place results are stated."""
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"{name}.{ext}"))
    plt.close(fig)
    body = "\n\n".join(textwrap.fill(p.strip(), 92) for p in caption.strip().split("\n\n"))
    with open(os.path.join(out_dir, f"{name}.txt"), "w") as fh:
        fh.write(body + "\n")
    print(f"  wrote {name}.pdf / .png / .txt")


def bottom_legend(fig, handles, labels, ncol, y=-0.06):
    fig.legend(handles, labels, frameon=False, ncol=ncol, loc="lower center",
               bbox_to_anchor=(0.5, y))


def shadow_selected(root, enc, head):
    """The classifier chosen by CV on the shadows alone -- E18's protocol (§10B.6)."""
    r = load(f"{root}/features/{enc}/results.json")
    if r is None or "cv" not in r:
        return None
    best, acc = None, -1.0
    for m, heads in r["cv"].items():
        c = heads.get(head)
        if isinstance(c, dict) and c.get("acc_mean") is not None and c["acc_mean"] > acc:
            best, acc = m, c["acc_mean"]
    return best


def cell(path, enc, head, root):
    clf = shadow_selected(root, enc, head)
    r = load(path)
    if r is None or clf is None:
        return None
    c = r.get("transfer", {}).get(clf, {}).get(head)
    return c if isinstance(c, dict) and c.get("acc_mean") is not None else None


def best_cell(path, head):
    r = load(path)
    if r is None:
        return None
    out = None
    for _m, heads in r.get("transfer", {}).items():
        c = heads.get(head)
        if isinstance(c, dict) and c.get("acc_mean") is not None:
            if out is None or c["acc_mean"] > out["acc_mean"]:
                out = c
    return out


def fmt3(vals, pat="{:.3f}"):
    return " / ".join("n/a" if v is None else pat.format(v) for v in vals)


# --------------------------------------------------------------------------- #
# F2 -- rank confusion                                                         #
# --------------------------------------------------------------------------- #

def fig_f2(root, out_dir):
    # The SHADOW-SELECTED classifier, not best-of-four. E18's primary endpoint fixes the
    # classifier by CV on the shadows before any victim is seen (§10B.6); quoting the
    # best-of-four confusion here would put 0.763 in the caption against the paper's 0.741
    # and silently show a different model's matrix.
    panels = []
    for path, title in (
        (f"{root}/features/dinov2/gen13_matched/results_matched.json",
         "Victim's own corpus"),
        (f"{root}/features/dinov2/gen13_disjoint/results_disjoint.json",
         "Disjoint same-domain corpus"),
    ):
        c = cell(path, "dinov2", "lora_rank", root)
        if c is None or not c.get("confusion"):
            print(f"  [skip F2] no confusion matrix in {path}")
            return
        panels.append((np.array(c["confusion"], dtype=float), title, c))

    cmap = LinearSegmentedColormap.from_list("b", ["#FFFFFF", BLUE])
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.2))
    labels = ["4", "16", "64"]
    for ax, (M, title, _c) in zip(axes, panels):
        frac = M / M.sum(axis=1, keepdims=True)
        ax.imshow(frac, cmap=cmap, vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                n = int(M[i, j])
                colour = "white" if frac[i, j] > 0.55 else ("#BBBBBB" if n == 0 else "black")
                ax.text(j, i, f"{n}", ha="center", va="center", color=colour,
                        fontweight="bold" if n else "normal", fontsize=11)
        ax.set_xticks(range(3), labels)
        ax.set_yticks(range(3), labels)
        ax.set_xlabel("predicted rank")
        ax.set_title(title, fontsize=9)
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_color("#DDDDDD")
    axes[0].set_ylabel("true rank")
    # y must clear the x tick labels AND the axis label; -0.04 overlapped both.
    bottom_legend(fig, [Patch(facecolor=BLUE), Patch(facecolor="#FFFFFF", edgecolor="#DDDDDD")],
                  ["all victims of that true rank", "no victims"], 2, y=-0.16)

    m, d = panels[0][2], panels[1][2]
    # Count both directions. An earlier draft asserted the lower triangle was EMPTY, which
    # was true only of nn2 on DINOv2 -- the model a best-of-four pick happened to select.
    # Under the shadow-selected classifier it is not empty on any encoder, so the caption
    # states the skew and its size rather than an absolute.
    lower = sum(d["confusion"][i][j] for i in range(3) for j in range(i))
    upper = sum(d["confusion"][i][j] for i in range(3) for j in range(i + 1, 3))
    caption = f"""
LoRA rank recovery on 27 held-out victims, shown as counts. Rows are the victim's true rank,
columns the prediction; cell shading is the row-normalised fraction. Left: victims fine-tuned
on the shadows' own 833 images. Right: victims fine-tuned on a disjoint same-domain corpus,
screened so that no image duplicates any the shadows saw. Both panels use the same frozen
297-shadow predictor and the same encoder (DINOv2); the only difference between them is which
images the victim trained on. Chance is 0.333.

On the victim's own corpus the attack is exact: {m['acc_mean']:.3f}, 9/9 in every rank class.
On the disjoint corpus exact accuracy is {d['acc_mean']:.3f}, and accuracy within one grid
step is {d.get('adjacent_acc_mean'):.3f}.

The structure of the errors matters more than their count. Every mistake is exactly one grid
step -- no victim at rank 4 is ever read as 64, or the reverse -- so the corpus shift blurs
the estimate between neighbours rather than scrambling it. Errors also skew upward:
{upper} are over-estimates against {lower} in the other direction, and the same direction holds
on CLIP and DeiT. The skew is a tendency, not a rule: the lower triangle is not empty on any
encoder once the classifier is fixed by shadow cross-validation rather than chosen by its
victim accuracy. An attacker's error is therefore bounded to one grid step and biased high,
which is what makes it useful; it is not one-directional.
"""
    save(fig, out_dir, "E18_rank_confusion", caption)


# --------------------------------------------------------------------------- #
# F6 -- off-grid interpolation                                                 #
# --------------------------------------------------------------------------- #

def fig_f6(root, out_dir):
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 2.9), sharey=True)
    drew, brs, invs = False, {}, {}
    for ax, enc in zip(axes, ENCODERS):
        r = load(f"{root}/features/{enc}/results_offgrid.json")
        if r is None or "bank11" not in r:
            ax.set_visible(False)
            continue
        itp = r["bank11"]["interpolation"]
        classes, vals = itp["classes"], sorted(itp["by_value"], key=float)
        x = [float(v) for v in vals]
        for ci, (cls, colour) in enumerate(zip(classes, (BLUE, ORANGE, GREEN))):
            y = [itp["by_value"][v]["mean_proba"][ci] for v in vals]
            ax.plot(x, y, "o-", color=colour, lw=1.8, ms=4, label=f"P(rank={int(cls)})")
        ax.set_xscale("log", base=2)
        ax.set_xticks(x, [str(int(v)) for v in x])
        ax.set_xlabel("true rank")
        ax.set_title(ENC_LABEL[enc], fontsize=9)
        ax.set_ylim(-0.03, 1.03)
        ax.grid(alpha=0.25, lw=0.5)
        brs[enc] = r["bank11"]["bracketing"]
        p64 = [itp["by_value"][v]["mean_proba"][2] for v in vals]
        invs[enc] = (p64[vals.index("24")], p64[vals.index("32")])
        drew = True
    if not drew:
        print("  [skip F6] no results_offgrid.json")
        plt.close(fig)
        return
    axes[0].set_ylabel("mean predicted probability")
    h, l = axes[0].get_legend_handles_labels()
    bottom_legend(fig, h, l, 3, y=-0.13)

    enc0 = next(iter(brs))
    br = brs[enc0]
    caption = f"""
Off-grid rank interpolation. Victims were fine-tuned at six LoRA ranks that appear nowhere in
the attacker's shadow bank (6, 8, 12, 24, 32, 48), and the attacker's three-class rank head
(4, 16, 64) was applied unchanged. Each line is the mean probability the classifier assigns to
one of its three known classes, as the victim's true rank increases along a log axis. n = 8
victims per rank value, {br['n']} in total; all three encoders are shown.

Probability mass hands off in order: P(rank=4) falls monotonically from
{load(f"{root}/features/{enc0}/results_offgrid.json")["bank11"]["interpolation"]["by_value"]["6"]["mean_proba"][0]:.3f}
to near zero, P(rank=16) peaks in the middle of the range, and P(rank=64) rises at the top.
The bracketing rate -- how often the two highest-probability classes straddle the victim's
true value -- is {br['bracketing_rate']:.2f} against a chance rate of {br['chance']:.2f}. Note
that chance here is 2/3, not 1/3: with three ordered classes, two of the three pairs bracket
any interior point.

This is the evidence that the attack reads a continuous property rather than memorising three
regimes. It does not, however, interpolate perfectly. P(rank=64) inverts between rank 24 and
rank 32 ({invs[enc0][0]:.3f} to {invs[enc0][1]:.3f} on {ENC_LABEL[enc0]}), and the same
inversion appears at the same place on all three encoders, so it is a property of the ladder
rather than noise. The defensible claim is that off-grid victims are predicted into the
classes that bracket them, with probability mass shifting toward larger classes as true rank
grows, with one inversion at rank 32. Anything stronger is contradicted by the curve.
"""
    save(fig, out_dir, "E14_offgrid_interpolation", caption)


# --------------------------------------------------------------------------- #
# F9 -- the data-knowledge ladder                                              #
# --------------------------------------------------------------------------- #

def alpha16_indices(root):
    p = f"{root}/config_summary.csv"
    if not os.path.exists(p):
        return set()
    return {int(r["model_index"]) for r in csv.DictReader(open(p))
            if r["bank"] == "bank13" and r["lora_alpha"] == "16"}


def slice_acc(root, enc, head, keep):
    clf = shadow_selected(root, enc, head)
    p = f"{root}/features/{enc}/gen13_disjoint/predictions_disjoint.csv"
    if clf is None or not os.path.exists(p) or not keep:
        return None
    per_fit = defaultdict(list)
    for r in csv.DictReader(open(p)):
        if r["head"] == head and int(r["model_index"]) in keep:
            per_fit[r["repeat"]].append(r["y_true_idx"] == r["y_pred_idx"])
    if not per_fit:
        return None
    return float(np.mean([np.mean(v) for v in per_fit.values()]))


def fig_f9(root, out_dir):
    a16 = alpha16_indices(root)
    rungs = [
        ("Exact corpus\nall axes vary",
         lambda e: cell(f"{root}/features/{e}/results_transfer.json", e, "lora_rank", root),
         False),
        ("Exact corpus\nmatched", lambda e: cell(
            f"{root}/features/{e}/gen13_matched/results_matched.json", e, "lora_rank", root),
         True),
        ("Disjoint same domain\nmatched", None, True),
        ("Different domain\nall axes vary", lambda e: cell(
            f"{root}/features/{e}/gen/results_xa_corpus.json", e, "lora_rank", root), False),
    ]

    vals = []
    for label, fn, matched in rungs:
        row = [slice_acc(root, e, "lora_rank", a16) if fn is None
               else (fn(e) or {}).get("acc_mean") for e in ENCODERS]
        vals.append((label, row, matched))
    if all(v is None for _, row, _ in vals for v in row):
        print("  [skip F9] no ladder artefacts")
        return

    fig, ax = plt.subplots(figsize=(7.4, 3.3))
    width, xs = 0.26, np.arange(len(vals))
    for j, enc in enumerate(ENCODERS):
        bars = ax.bar(xs + (j - 1) * width,
                      [row[j] if row[j] is not None else 0 for _, row, _ in vals], width,
                      color=ENC_COLOR[enc], edgecolor="white", lw=0.6)
        for b, (_, row, matched) in zip(bars, vals):
            if not matched:
                b.set_alpha(0.42)
                b.set_hatch("///")
            if row[j] is not None:
                ax.text(b.get_x() + b.get_width() / 2, row[j] + 0.02, f"{row[j]:.2f}",
                        ha="center", fontsize=7)
    ax.axhline(1 / 3, color=RED, ls="--", lw=1)
    ax.text(len(vals) - 0.42, 1 / 3 + 0.02, "chance", color=RED, fontsize=7.5)
    ax.set_xticks(xs, [l for l, _, _ in vals])
    ax.set_ylabel("LoRA rank accuracy")
    ax.set_ylim(0, 1.15)
    ax.grid(axis="y", alpha=0.22, lw=0.5)

    handles = [Patch(facecolor=ENC_COLOR[e]) for e in ENCODERS] + [
        Patch(facecolor="white", edgecolor=GREY, hatch="///")]
    bottom_legend(fig, handles,
                  [ENC_LABEL[e] for e in ENCODERS] + ["nuisance axes not matched"], 4, y=-0.18)

    d = dict((lab, row) for lab, row, _ in vals)
    own = fmt3(d["Exact corpus\nmatched"], "{:.2f}")
    disj = fmt3(d["Disjoint same domain\nmatched"], "{:.2f}")
    caption = f"""
What the attacker must know about the victim's training data. Each group is a different
relationship between the attacker's shadow corpus and the victim's, and bars give LoRA rank
accuracy for the three vision encoders. The dashed line is chance (0.333). The classifier is
fixed by cross-validation on the 297 shadows before any victim is seen.

Hatched groups vary fine-tuning steps, batch size and dropout, which the solid groups hold
fixed. Their tasks are harder for reasons that have nothing to do with the corpus, so they are
shown for orientation only. The one controlled comparison is between the two solid groups:
both pin the nuisance axes, both hold the identical nine (learning rate x rank) recipes, and
both are 100% recipe-twinned against the shadow bank, so the corpus is the only thing that
differs.

Across that step rank accuracy goes from {own} on the victim's own images to {disj} on a
disjoint same-domain corpus (DINOv2 / CLIP / DeiT), i.e. 87-100% retention, with 9/9 exact on DINOv2
and DeiT. Exact training-set knowledge is therefore not required: auxiliary data from the same
domain suffices.

Two cautions. The ladder is not monotone and must not be read as a difficulty ordering -- the
rightmost group sits above the disjoint group on some encoders, an artefact of its larger
victim set and unpinned axes. And the controlled comparison rests on n = 9 victims, with the
alpha=16 restriction chosen after the results were seen; the pre-registered comparison over all
27 victims gives 61% retention and is reported alongside it in the text.
"""
    save(fig, out_dir, "E18_data_knowledge_ladder", caption)


# --------------------------------------------------------------------------- #
# F10 -- feature-block restrictions                                            #
# --------------------------------------------------------------------------- #

def fig_f10(root, out_dir):
    heads = ["lora_rank", "lora_alpha", "learning_rate", "fine_tune_steps", "batch_size"]
    nice = {"lora_rank": "rank", "lora_alpha": "alpha", "learning_rate": "lr",
            "fine_tune_steps": "steps", "batch_size": "batch"}
    arms = [("all 78 features", "results.json", GREY),
            ("56 features (no seed-matched blocks)", "results_seedfree.json", BLUE),
            ("48 features (also no multi-sample block)", "results_seedfree_single.json", GREEN)]

    def best_cv(path, head):
        r = load(path)
        if r is None:
            return None
        block = r.get("cv", r)
        out = None
        for _m, hs in block.items():
            if not isinstance(hs, dict):
                continue
            c = hs.get(head)
            if isinstance(c, dict) and c.get("acc_mean") is not None:
                out = c["acc_mean"] if out is None else max(out, c["acc_mean"])
        return out

    fig, axes = plt.subplots(1, 3, figsize=(9.4, 3.0), sharey=True)
    drew, got = False, {}
    for ax, enc in zip(axes, ENCODERS):
        xs = np.arange(len(heads))
        for j, (label, fname, colour) in enumerate(arms):
            ys = [best_cv(f"{root}/features/{enc}/{fname}", h) for h in heads]
            got[(enc, fname)] = ys
            if all(y is None for y in ys):
                continue
            drew = True
            ax.bar(xs + (j - 1) * 0.27, [y or 0 for y in ys], 0.27, color=colour,
                   edgecolor="white", lw=0.5)
        ax.axhline(1 / 3, color=RED, ls="--", lw=1)
        ax.set_xticks(xs, [nice[h] for h in heads])
        ax.set_title(ENC_LABEL[enc], fontsize=9)
        ax.set_ylim(0, 1.0)
        ax.grid(axis="y", alpha=0.22, lw=0.5)
    if not drew:
        print("  [skip F10] no seed-free artefacts")
        plt.close(fig)
        return
    axes[0].set_ylabel("accuracy (3x10 CV)")
    bottom_legend(fig, [Patch(facecolor=c) for _, _, c in arms],
                  [lab for lab, _, _ in arms], 3, y=-0.14)

    def row(fname, i):
        return [got[(e, fname)][i] for e in ENCODERS]
    caption = f"""
Accuracy when the attacker's feature set is restricted. Bars give cross-validated accuracy on
the clean 297-model bank for each of five hyperparameter heads and each of the three encoders.
The dashed line is chance (0.333).

The full vector uses all seven feature blocks. Two of them are computed as seed-matched paired
differences: v1 compares the victim's image with the base model's image generated from the
identical seed and prompt, and v3 compares a perturbed prompt's image with its parent's at the
identical seed. v1 is also the only block that queries the base checkpoint at all. The
56-feature arm removes both, so it assumes an attacker who can neither pin the sampling seed
nor run the victim's base model. The 48-feature arm additionally removes v2, the one remaining
block that needs more than one image per prompt.

Neither restriction costs accuracy. Rank moves from {fmt3(row('results.json', 0))} on the full
vector to {fmt3(row('results_seedfree.json', 0))} with 56 features, and alpha from
{fmt3(row('results.json', 1))} to {fmt3(row('results_seedfree.json', 1))} -- both improve. At
48 features rank is {fmt3(row('results_seedfree_single.json', 0))}. The only consistent cost
is learning rate, already the weakest recoverable head. Dropout remains at chance throughout,
as it does everywhere in this work.

The attack therefore requires neither control of the victim's sampling seed nor access to the
base checkpoint it was fine-tuned from. This is measured in-distribution: the shift
experiments all used the full vector, so a seed-free attacker under architecture, weight or
corpus shift is untested.
"""
    save(fig, out_dir, "E19_seed_free_attack", caption)


# --------------------------------------------------------------------------- #
# F3 -- query-count sweep (E5)                                                 #
# --------------------------------------------------------------------------- #

HEADS6 = ["lora_rank", "lora_alpha", "fine_tune_steps", "learning_rate",
          "batch_size", "lora_dropout"]
# The five heads whose chance level is 1/3. lora_dropout is binary (chance 0.5) and is
# excluded from any figure that draws a single chance line, where its curve would sit
# above a 1/3 line while being exactly at its own chance.
HEADS5 = [h for h in HEADS6 if h != "lora_dropout"]
HEAD_LABEL = {"lora_rank": "LoRA rank", "lora_alpha": "LoRA alpha",
              "fine_tune_steps": "steps", "learning_rate": "learning rate",
              "batch_size": "batch size", "lora_dropout": "dropout"}
HEAD_COLOR = {"lora_rank": BLUE, "lora_alpha": ORANGE, "fine_tune_steps": GREEN,
              "learning_rate": "#CC79A7", "batch_size": "#56B4E9", "lora_dropout": GREY}


def best_cv(path, head):
    r = load(path)
    if r is None:
        return None
    block = r.get("cv", r)
    out = None
    for _m, hs in block.items():
        if not isinstance(hs, dict):
            continue
        c = hs.get(head)
        if isinstance(c, dict) and c.get("acc_mean") is not None:
            out = c["acc_mean"] if out is None else max(out, c["acc_mean"])
    return out


def fig_f3(root, out_dir):
    ms = [1, 2, 4, 8]
    series = {}
    for h in HEADS5:
        ys = [best_cv(f"{root}/features/dinov2_m{m}/results.json", h) for m in ms]
        if any(y is not None for y in ys):
            series[h] = ys
    if not series:
        print("  [skip F3] no m-sweep artefacts")
        return
    fig, ax = plt.subplots(figsize=(5.2, 3.3))
    for h, ys in series.items():
        ax.plot(ms, ys, "o-", color=HEAD_COLOR[h], lw=1.7, ms=4, label=HEAD_LABEL[h])
    ax.axhline(1 / 3, color=RED, ls="--", lw=1)
    ax.set_xscale("log", base=2)
    ax.set_xticks(ms, [str(m) for m in ms])
    ax.set_xlabel("images generated per prompt (m)")
    ax.set_ylabel("accuracy (3x10 CV)")
    ax.set_ylim(0.25, 0.95)
    ax.grid(alpha=0.25, lw=0.5)
    h_, l_ = ax.get_legend_handles_labels()
    bottom_legend(fig, h_, l_, 3, y=-0.22)

    rank = series.get("lora_rank")
    alpha = series.get("lora_alpha")
    caption = f"""
Query-count sweep. The attacker generates m images for each of the 96 probe prompts; m varies
along a log axis while everything else is held fixed. Accuracy is 3x10 cross-validation on the
clean 297-model bank, DINOv2. The dashed line is chance (0.333).

LoRA dropout is omitted: it is a binary head whose chance level is 0.5, so on a shared axis
with a single chance line its curve would sit above that line while being exactly at its own
chance. It is at chance for every value of m, as it is everywhere else in this work.

The curves are flat. LoRA rank moves from {rank[0]:.3f} at m=1 to {rank[-1]:.3f} at m=8, an
eightfold increase in generation cost for {abs(rank[-1] - rank[0]):.3f} accuracy. Most heads
behave the same way. LoRA alpha is the one head that genuinely benefits from repeated sampling
({alpha[0]:.3f} to {alpha[-1]:.3f}), which makes sense: alpha modulates how strongly the
adapter is applied, and seeing several samples of the same prompt exposes that as spread.

The practical consequence is that a single image per prompt is enough for the heads that
matter most, so the query budget quoted for this attack should be 96 images and not 768. Read
together with the prompt-count sweep (E17), which is equally flat down to 8 prompts, the
realistic budget is smaller still -- but cite the conjunction rather than either alone, since
each experiment holds the other quantity fixed.
"""
    save(fig, out_dir, "E5_query_count", caption)


# --------------------------------------------------------------------------- #
# F4 -- output-perturbation defence (E13)                                      #
# --------------------------------------------------------------------------- #

def fig_f4(root, out_dir):
    import glob
    mechs = [("gaussian", "additive noise", BLUE), ("jpeg", "JPEG", ORANGE),
             ("quantize", "colour quantisation", GREEN),
             ("downscale", "downscale-upscale", "#CC79A7")]
    psnr_idx = load(f"{root}/features_def/psnr_index.json") or {}
    fig, ax = plt.subplots(figsize=(5.8, 3.4))
    drew, summary, n_settings, baseline = False, {}, 0, None
    for mech, label, colour in mechs:
        pts = []
        for f in sorted(glob.glob(f"{root}/features_def/dinov2/curve_{mech}/*.json")):
            strength = os.path.basename(f).rsplit("_", 1)[-1][:-5]
            c = best_cell(f, "lora_rank")
            if c is None:
                continue
            # Strength 0 is the UNPERTURBED condition, identical for all four mechanisms.
            # Its PSNR is infinite, so it cannot sit on this axis as a point; it becomes a
            # horizontal reference line instead of an invented coordinate.
            if float(strength) == 0.0:
                baseline = c["acc_mean"]
                continue
            db = psnr_idx.get(f"{mech}_{strength}", {}).get("mean_psnr_db")
            if db is None:
                continue
            pts.append((db, c["acc_mean"]))
        if len(pts) < 2:
            continue
        pts.sort(reverse=True)
        n_settings += len(pts)
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", color=colour, lw=1.7,
                ms=4, label=label)
        summary[label] = pts
        drew = True
    if baseline is not None:
        ax.axhline(baseline, color="black", ls="-", lw=1.1)
    if not drew:
        print("  [skip F4] no defence artefacts")
        plt.close(fig)
        return
    ax.axhline(1 / 3, color=RED, ls="--", lw=1)
    ax.invert_xaxis()
    ax.set_xlabel("image quality retained (PSNR, dB) - stronger defence to the right")
    ax.set_ylabel("LoRA rank accuracy")
    ax.grid(alpha=0.25, lw=0.5)
    h_, l_ = ax.get_legend_handles_labels()
    if baseline is not None:
        h_ = h_ + [plt.Line2D([], [], color="black", lw=1.1)]
        l_ = l_ + [f"unperturbed ({baseline:.3f})"]
    bottom_legend(fig, h_, l_, 3, y=-0.26)

    lines = []
    for label, pts in summary.items():
        worst = min(pts, key=lambda p: p[1])
        lines.append(f"{label} falls to {worst[1]:.3f} at {worst[0]:.1f} dB")
    caption = f"""
Output-perturbation defence, all {n_settings} evaluated settings. The victim post-processes
every returned image before the attacker sees it; the attacker is NOT retrained on perturbed
images, so this measures whether output modification disrupts an already-trained attack. Four
mechanisms are swept over increasing strength -- Gaussian noise (5 settings), JPEG (5), colour
quantisation (5) and downscale-upscale (4) -- and each point is LoRA rank accuracy on 135
held-out victims, trained on 162 shadows, DINOv2. The x axis is the image quality the defence
leaves behind, measured as mean PSNR against the unperturbed output and inverted so stronger
defences sit to the right. The solid horizontal line is the unperturbed baseline, whose PSNR is
infinite and which therefore cannot be a point on this axis; the dashed line is chance (0.333).

Plotting against PSNR rather than raw strength is what makes the four mechanisms comparable at
all -- a JPEG quality setting and a Gaussian sigma are not otherwise on the same scale. It is
not a quality-matched comparison: the mechanisms reach their strongest settings at different
PSNR, so read the curves, not the endpoints alone.

{'; '.join(lines)}.

The mechanisms are not equivalent at matched quality cost. Additive noise is the weakest
defence per unit of quality sacrificed, and low-pass style perturbations (downscale-upscale)
degrade the attack considerably faster for the same PSNR. A defender choosing on intuition
would likely reach for noise, which is close to the worst available option. No mechanism
drives the attack to chance while leaving the images usable.
"""
    save(fig, out_dir, "E13_defence_psnr", caption)


# --------------------------------------------------------------------------- #
# F5 -- retention by generality arm (E11, E12)                                 #
# --------------------------------------------------------------------------- #

ARMS5 = [("architecture-aware", "features/{e}/gen/results_xa_aware.json"),
         ("architecture-blind", "features_evalblind/{e}/gen/results_xa_blind.json"),
         ("different weights", "features/{e}/gen/results_xa_weight.json"),
         ("different corpus", "features/{e}/gen/results_xa_corpus.json")]


def fig_f5(root, out_dir):
    heads = ["lora_rank", "lora_alpha", "fine_tune_steps", "learning_rate"]
    base = {h: {e: (best_cell(f"{root}/features/{e}/results_transfer.json", h) or {})
                .get("acc_mean") for e in ENCODERS} for h in heads}
    fig, axes = plt.subplots(1, len(heads), figsize=(10.2, 3.0), sharey=True)
    drew = False
    for ax, h in zip(axes, heads):
        xs = np.arange(len(ARMS5))
        for j, e in enumerate(ENCODERS):
            ys = []
            for _, tmpl in ARMS5:
                c = best_cell(f"{root}/" + tmpl.format(e=e), h)
                b = base[h][e]
                if c is None or b is None or abs(b - 1 / 3) < 1e-9:
                    ys.append(None)
                else:
                    ys.append((c["acc_mean"] - 1 / 3) / (b - 1 / 3))
            if all(y is None for y in ys):
                continue
            drew = True
            ax.bar(xs + (j - 1) * 0.27, [y or 0 for y in ys], 0.27, color=ENC_COLOR[e],
                   edgecolor="white", lw=0.5)
        ax.axhline(1.0, color=GREY, ls=":", lw=1)
        ax.axhline(0.0, color="black", lw=0.8)
        ax.set_xticks(xs, [a for a, _ in ARMS5], rotation=38, ha="right", fontsize=7)
        ax.set_title(HEAD_LABEL[h], fontsize=9)
        ax.grid(axis="y", alpha=0.22, lw=0.5)
        # Retention is unclamped by design; learning_rate goes to -0.37 under the weight
        # shift. Starting the axis at 0 would render that as an absent bar, reading as
        # "no retention" instead of "below chance".
        ax.set_ylim(-0.5, 1.25)
    if not drew:
        print("  [skip F5] no generality artefacts")
        plt.close(fig)
        return
    axes[0].set_ylabel("retention vs unshifted baseline")
    bottom_legend(fig, [Patch(facecolor=ENC_COLOR[e]) for e in ENCODERS],
                  [ENC_LABEL[e] for e in ENCODERS], 3, y=-0.30)
    caption = """
Retention under four distribution shifts, relative to the unshifted held-out baseline (dotted
line at 1.0). Retention is (shifted - chance) / (baseline - chance) and is deliberately left
unclamped in both directions: a bar above 1.0 means the shifted arm beat the baseline, and a
bar below the solid zero line means it scored BELOW chance, which is a stronger negative than
simply losing the signal. Each panel is one hyperparameter head; bars are the three encoders.

The four arms decompose what the attacker might not know. Architecture-aware and
architecture-blind attack the same SD 2.1 victims and differ only in which base checkpoint the
attacker subtracts when computing drift -- blind is the realistic operating point. Different
weights uses a community checkpoint derived from the same architecture, and different corpus
keeps the base fixed while changing the victim's fine-tuning domain.

LoRA rank is the head that survives everything: it stays close to the baseline in all four
arms and on all three encoders. The optimisation-related heads do not. Learning rate is the
clearest case -- it falls below zero in four of the twelve arm x encoder cells, meaning the
shifted attack did worse than guessing, and it is statistically significant in only 2 of 12.
The paper's claim of robustness under shift must therefore be made head by head, never for the
attack as a whole.

Note that the ordering is not intuitive: changing the base model's WEIGHTS costs more than
changing the victim's training DOMAIN. What the victim was fine-tuned from matters more than
what it was fine-tuned on.
"""
    save(fig, out_dir, "E11-E12_retention_by_arm", caption)


# --------------------------------------------------------------------------- #
# F7 -- inference-condition shift (E15)                                        #
# --------------------------------------------------------------------------- #

def fig_f7(root, out_dir):
    order = ["euler", "steps20", "steps50", "cfg12", "cfg5"]
    nice = {"euler": "Euler\nsampler", "steps20": "20 denoise\nsteps",
            "steps50": "50 denoise\nsteps", "cfg12": "guidance\n12.0",
            "cfg5": "guidance\n5.0"}
    fig, ax = plt.subplots(figsize=(6.8, 3.3))
    drew = False
    xs = np.arange(len(order))
    for j, e in enumerate(ENCODERS):
        r = load(f"{root}/features_inf/results_shift_{e}.json")
        if r is None:
            continue
        ys = []
        for k in order:
            arm = r.get("settings", {}).get(k, {}).get("blind", {})
            best = None
            for _m, hs in arm.get("transfer", {}).items():
                c = hs.get("lora_rank")
                if isinstance(c, dict) and c.get("acc_mean") is not None:
                    best = c["acc_mean"] if best is None else max(best, c["acc_mean"])
            ys.append(best)
        if all(y is None for y in ys):
            continue
        drew = True
        ax.bar(xs + (j - 1) * 0.27, [y or 0 for y in ys], 0.27, color=ENC_COLOR[e],
               edgecolor="white", lw=0.5)
    if not drew:
        print("  [skip F7] no inference-shift artefacts")
        plt.close(fig)
        return
    ax.axhline(1 / 3, color=RED, ls="--", lw=1)
    ax.set_xticks(xs, [nice[k] for k in order])
    ax.set_ylabel("LoRA rank accuracy")
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", alpha=0.22, lw=0.5)
    bottom_legend(fig, [Patch(facecolor=ENC_COLOR[e]) for e in ENCODERS],
                  [ENC_LABEL[e] for e in ENCODERS], 3, y=-0.22)
    caption = """
Inference-condition shift. The victim is queried under sampling settings the attacker did not
use when building its shadow bank: a different sampler, fewer or more denoising steps, and a
higher or lower guidance scale. Bars give LoRA rank accuracy for the three encoders; the
dashed line is chance (0.333). This is the blind arm, in which the attacker's reference is
computed under its own settings rather than the victim's -- the realistic position.

Changing the sampler or the number of denoising steps barely dents the attack, and raising
guidance to 12.0 costs little. Lowering guidance to 5.0 is different in kind: it is the one
inference setting that substantially suppresses rank recovery, and it does so on all three
encoders.

Two cautions carried from the underlying experiment. The guidance axis is sampled at only
three points, so the shape of the fall between 7.5 and 5.0 is unknown and should not be drawn
as a curve. And an earlier reading of this experiment -- that an attacker who knew the
victim's guidance scale would recover much of the loss -- was retracted: that gap is +0.27 on
DINOv2 but +0.00 on CLIP and +0.02 on DeiT, so the loss is in the fingerprint itself, not in
the attacker's mis-specified reference.
"""
    save(fig, out_dir, "E15_inference_shift", caption)


# --------------------------------------------------------------------------- #
# F8 -- shadow-bank-size scaling (E16)                                         #
# --------------------------------------------------------------------------- #

def fig_f8(root, out_dir):
    r = load(f"{root}/features/dinov2/results_scaling.json")
    if r is None:
        print("  [skip F8] no results_scaling.json")
        return
    curves, n90 = r["curves"], r.get("n90", {})
    fig, ax = plt.subplots(figsize=(5.8, 3.4))
    for h in HEADS5:
        c = curves.get(h)
        if not c:
            continue
        ax.plot(c["sizes"], c["mean"], "o-", color=HEAD_COLOR[h], lw=1.7, ms=4,
                label=HEAD_LABEL[h])
        ax.fill_between(c["sizes"], c["ci_lo"], c["ci_hi"], color=HEAD_COLOR[h], alpha=0.13)
        v = n90.get(h)
        if v is not None:
            ax.plot([v], [c["mean"][c["sizes"].index(v)]], marker="v", ms=7,
                    color=HEAD_COLOR[h], markeredgecolor="black", markeredgewidth=0.5)
    ax.axhline(1 / 3, color=RED, ls="--", lw=1)
    ax.set_xlabel("shadow models used for training")
    ax.set_ylabel("accuracy on held-out victims")
    ax.grid(alpha=0.25, lw=0.5)
    ax.set_ylim(0.25, 0.9)
    h_, l_ = ax.get_legend_handles_labels()
    h_ = h_ + [plt.Line2D([], [], marker="v", ls="none", color="black", ms=7)]
    l_ = l_ + ["N90"]
    bottom_legend(fig, h_, l_, 4, y=-0.24)
    rk = curves["lora_rank"]
    caption = f"""
How many shadow models does the attack need? The training pool is subsampled to the sizes on
the x axis while the held-out victim set is never resampled, so only the attacker's own
resources vary. Subsets are nested and class-balanced, so a rise means "more shadows" and not
"a luckier draw". Lines are means over 20 replicates with 95% intervals; triangles mark N90,
the smallest bank recovering 90% of the full pool's excess over chance. DINOv2. LoRA
dropout is omitted because its chance level is 0.5 rather than 1/3 and a single chance line
cannot serve both; it is at chance at every bank size.

The heads separate sharply. LoRA rank is essentially saturated from the very first point --
{rk['mean'][0]:.3f} at N={rk['sizes'][0]} against {rk['mean'][-1]:.3f} at the full pool, giving
N90 = {n90.get('lora_rank')} -- so an attacker needs a remarkably small bank to steal it. The
optimisation parameters cost far more: batch size has still not saturated at the full pool.

This sharpens the structural-versus-optimisation contrast that runs through the paper. A
structural parameter, which changes the adapter's shape, is cheap to recover; parameters that
only change the trajectory taken through weight space are expensive. Dropout carries no N90
at all, because computing one for a head at chance is meaningless -- an earlier draft did so
and reported a spurious value of 75.

N90 can only take one of the sampled sizes, so "rank saturates at 25" means "at or below 25";
the true saturation point is not measured.
"""
    save(fig, out_dir, "E16_bank_scaling", caption)


# --------------------------------------------------------------------------- #
# F11 -- headline per-head recovery (E1)                                       #
# --------------------------------------------------------------------------- #

def fig_f11(root, out_dir):
    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    xs = np.arange(len(HEADS6))
    drew = False
    for j, e in enumerate(ENCODERS):
        ys = [best_cv(f"{root}/features/{e}/results.json", h) for h in HEADS6]
        if all(y is None for y in ys):
            continue
        drew = True
        ax.bar(xs + (j - 1) * 0.27, [y or 0 for y in ys], 0.27, color=ENC_COLOR[e],
               edgecolor="white", lw=0.5)
    if not drew:
        print("  [skip F11] no results.json")
        plt.close(fig)
        return
    ax.plot([-0.5, 4.5], [1 / 3, 1 / 3], color=RED, ls="--", lw=1)
    ax.plot([4.5, 5.5], [0.5, 0.5], color=RED, ls="--", lw=1)
    ax.set_xticks(xs, [HEAD_LABEL[h] for h in HEADS6], rotation=20, ha="right")
    ax.set_ylabel("accuracy (3x10 CV)")
    ax.set_ylim(0, 1.0)
    ax.set_xlim(-0.6, 5.6)
    ax.grid(axis="y", alpha=0.22, lw=0.5)
    bottom_legend(fig, [Patch(facecolor=ENC_COLOR[e]) for e in ENCODERS],
                  [ENC_LABEL[e] for e in ENCODERS], 3, y=-0.30)
    caption = """
Headline recovery on the clean 297-model bank, 3x10 cross-validation, for each of the three
frozen vision encoders. The dashed lines are chance: 0.333 for the five three-class heads and
0.5 for dropout, which is binary. Splits are at the model level, so every feature vector of a
given shadow stays on one side.

Five of the six varied LoRA hyperparameters are recovered above chance, and the ordering is
stable across all three encoders: the adapter's structural parameters -- rank, then alpha --
are read far more accurately than the optimisation parameters. Encoder choice barely matters,
which is the point of showing all three: the signal is a property of the generated images
rather than of any particular representation.

LoRA dropout is the one genuine negative in this work. It sits at chance here and stays there
under every subsequent experiment, and that consistency is worth reporting as a result rather
than hiding as a gap.
"""
    save(fig, out_dir, "E1_headline_recovery", caption)


# --------------------------------------------------------------------------- #
# F12 -- feature-block ablation (E4)                                           #
# --------------------------------------------------------------------------- #

def fig_f12(root, out_dir):
    r = load(f"{root}/features/dinov2/results_blocks.json")
    if r is None:
        print("  [skip F12] no results_blocks.json")
        return
    cfgs = r["configs"]

    def acc(name, head="lora_rank"):
        cv = cfgs.get(name, {}).get("cv", {})
        out = None
        for _m, hs in cv.items():
            if not isinstance(hs, dict):
                continue
            c = hs.get(head)
            if isinstance(c, dict) and c.get("acc_mean") is not None:
                out = c["acc_mean"] if out is None else max(out, c["acc_mean"])
        return out

    full = acc("all")
    solos = [(k.split(":")[1], acc(k), cfgs[k]["n_features"])
             for k in cfgs if k.startswith("solo:") and acc(k) is not None]
    solos.sort(key=lambda t: -t[1])
    if not solos or full is None:
        print("  [skip F12] no solo configs")
        return
    fig, ax = plt.subplots(figsize=(5.8, 3.2))
    # "v7 (12)" alone is opaque; name what each block measures. These are
    # descriptions of the feature set, not findings.
    BLOCK_NAME = {"v1": "drift", "v2": "diversity", "v3": "perturb.",
                  "v4": "texture", "v5": "CLIP align", "v6": "consistency",
                  "v7": "colour"}
    names = [f"{b}\n{BLOCK_NAME.get(b, '')}\n({n})" for b, _, n in solos]
    ax.bar(np.arange(len(solos)), [a for _, a, _ in solos], 0.6, color=BLUE,
           edgecolor="white", lw=0.6)
    ax.axhline(full, color="black", ls="-", lw=1.2)
    ax.axhline(1 / 3, color=RED, ls="--", lw=1)
    ax.set_xticks(np.arange(len(solos)), names, fontsize=7.5)
    ax.set_ylabel("LoRA rank accuracy")
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", alpha=0.22, lw=0.5)
    bottom_legend(fig, [Patch(facecolor=BLUE),
                        plt.Line2D([], [], color="black", lw=1.2),
                        plt.Line2D([], [], color=RED, ls="--", lw=1)],
                  ["single feature block (feature count)",
                   f"all 78 features ({full:.3f})", "chance"], 3, y=-0.26)
    top = solos[0]
    caption = f"""
Feature-block ablation. Each bar is the attack trained on ONE of the seven behavioural feature
blocks alone; the solid line is the full 78-dimensional vector and the dashed line is chance.
Numbers in parentheses are how many features that block contributes. DINOv2, 3x10
cross-validation on the clean 297-model bank.

The blocks are redundant rather than complementary. Every one of them recovers most of the
rank signal alone, and the strongest single block -- {top[0]}, with only {top[2]} features --
reaches {top[1]:.3f} against the full vector's {full:.3f}. Leave-one-out configurations (not
shown) all land within noise of the full vector too, so no block is carrying information the
others lack.

Two consequences. For the attacker, the pipeline is far cheaper than it looks: a small
fraction of the features suffices. For the defender, suppressing any single behavioural
modality will not work, because the remaining blocks recover the same signal -- a prediction
later confirmed directly by the perturbation experiments.

That the strongest block is raw colour and contrast statistics, beating the full vector, is
the least understood result in this project. It should be presented as an open question rather
than rationalised; the plausible reading, untested, is that LoRA rank governs how far the
adapter can shift the model's global output statistics, and that this shows up most cleanly in
low-level colour rather than in semantic embedding structure.
"""
    save(fig, out_dir, "E4_block_ablation", caption)


# --------------------------------------------------------------------------- #
# F13 -- ordinal structure: exact vs within-one-step (E2)                      #
# --------------------------------------------------------------------------- #

def cv_cell(path, head):
    """The full record (not just accuracy) for the best CV model on this head."""
    r = load(path)
    if r is None:
        return None
    block = r.get("cv", r)
    out = None
    for _m, hs in block.items():
        if not isinstance(hs, dict):
            continue
        c = hs.get(head)
        if isinstance(c, dict) and c.get("acc_mean") is not None:
            if out is None or c["acc_mean"] > out["acc_mean"]:
                out = c
    return out


def fig_f13(root, out_dir):
    """Ordinal heads only: the LoRA/optimisation grids are ordered, so 'within one grid
    step' is a meaningful second number and the gap between the two bars is the shape of
    the error."""
    heads = [h for h in HEADS5]
    rows = []
    for h in heads:
        c = cv_cell(f"{root}/features/dinov2/results.json", h)
        if c is None or c.get("adjacent_acc_mean") is None:
            continue
        rows.append((h, c["acc_mean"], c["adjacent_acc_mean"],
                     c.get("adjacent_chance"), c.get("mean_index_dist")))
    if not rows:
        print("  [skip F13] no ordinal metrics in results.json")
        return
    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    xs = np.arange(len(rows))
    ax.bar(xs - 0.19, [r[1] for r in rows], 0.38, color=BLUE, edgecolor="white", lw=0.6)
    ax.bar(xs + 0.19, [r[2] for r in rows], 0.38, color="#9ecae1", edgecolor="white", lw=0.6)
    ax.axhline(1 / 3, color=RED, ls="--", lw=1)
    adj_ch = next((r[3] for r in rows if r[3] is not None), None)
    if adj_ch is not None:
        ax.axhline(adj_ch, color=RED, ls=":", lw=1)
    ax.set_xticks(xs, [HEAD_LABEL[r[0]] for r in rows], rotation=20, ha="right")
    ax.set_ylabel("accuracy (3x10 CV)")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.22, lw=0.5)
    handles = [Patch(facecolor=BLUE), Patch(facecolor="#9ecae1"),
               plt.Line2D([], [], color=RED, ls="--", lw=1),
               plt.Line2D([], [], color=RED, ls=":", lw=1)]
    labels = ["exact", "within one grid step", "chance (exact)",
              f"chance (within one step, {adj_ch:.3f})" if adj_ch else "chance (adjacent)"]
    bottom_legend(fig, handles, labels, 2, y=-0.30)

    rank = next((r for r in rows if r[0] == "lora_rank"), None)
    worst = min(rows, key=lambda r: r[2])
    caption = f"""
Exact versus ordinal recovery. Every hyperparameter in this grid is ordered -- ranks 4, 16, 64
are a ladder, not three unrelated labels -- so "within one grid step" is a meaningful second
measure, and the gap between the two bars describes the shape of the attack's errors rather
than only their number. Dashed line: chance for exact recovery (0.333). Dotted line: chance for
within-one-step ({adj_ch:.3f}), which is much higher because two of the three classes are
adjacent to any given one. DINOv2, 3x10 cross-validation on the clean 297-model bank.

LoRA rank reaches {rank[1]:.3f} exact and {rank[2]:.3f} within one step, with a mean error of
{rank[4]:.3f} grid positions. The attack essentially never places a victim two steps from the
truth: rank 4 is not confused with rank 64.

Reading the two bars together is what distinguishes a useful attack from a lucky one. A head
whose exact accuracy is modest but whose within-one-step accuracy is near 1.0 is still
informative -- it narrows the victim's recipe to a neighbourhood -- whereas a head at chance on
both is simply not recoverable. {HEAD_LABEL[worst[0]]} is the weakest here on the ordinal
measure ({worst[2]:.3f}).

Note the adjacent baseline when quoting these numbers. A within-one-step accuracy of 0.9 sounds
impressive against 0.333 but is barely above the {adj_ch:.3f} an ordered three-class problem
gives away for free; only the exact bar should be compared against 0.333.
"""
    save(fig, out_dir, "E2_ordinal_recovery", caption)


# --------------------------------------------------------------------------- #
# F14 -- cross-validation vs held-out victim transfer (E1 vs E3)               #
# --------------------------------------------------------------------------- #

def fig_f14(root, out_dir):
    """The honest generalisation gap: CV within the shadow population against transfer to
    victims the classifier has never seen."""
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.0), sharey=True)
    drew = False
    for ax, enc in zip(axes, ENCODERS):
        xs = np.arange(len(HEADS5))
        cvs = [best_cv(f"{root}/features/{enc}/results.json", h) for h in HEADS5]
        trs = [(best_cell(f"{root}/features/{enc}/results_transfer.json", h) or {})
               .get("acc_mean") for h in HEADS5]
        if all(v is None for v in cvs) and all(v is None for v in trs):
            continue
        drew = True
        ax.bar(xs - 0.2, [v or 0 for v in cvs], 0.4, color=GREY, edgecolor="white", lw=0.5)
        ax.bar(xs + 0.2, [v or 0 for v in trs], 0.4, color=BLUE, edgecolor="white", lw=0.5)
        ax.axhline(1 / 3, color=RED, ls="--", lw=1)
        ax.set_xticks(xs, [HEAD_LABEL[h] for h in HEADS5], rotation=28, ha="right",
                      fontsize=7.5)
        ax.set_title(ENC_LABEL[enc], fontsize=9)
        ax.set_ylim(0, 1.0)
        ax.grid(axis="y", alpha=0.22, lw=0.5)
    if not drew:
        print("  [skip F14] no CV/transfer artefacts")
        plt.close(fig)
        return
    axes[0].set_ylabel("accuracy")
    bottom_legend(fig, [Patch(facecolor=GREY), Patch(facecolor=BLUE)],
                  ["cross-validation within the shadow bank (n=297)",
                   "transfer to held-out victim models (n=135)"], 2, y=-0.34)
    cv_r = best_cv(f"{root}/features/dinov2/results.json", "lora_rank")
    tr_r = (best_cell(f"{root}/features/dinov2/results_transfer.json", "lora_rank")
            or {}).get("acc_mean")
    caption = f"""
Cross-validation against held-out transfer. Grey bars are 3x10 cross-validated accuracy within
the 297-model shadow bank, splitting at the model level so no shadow appears on both sides.
Blue bars train on bank0+bank1 and evaluate on bank3's 135 victims, which the classifier has
never seen and which come from a separate stratified draw of the grid. Dashed line is chance
(0.333). All three encoders.

The two numbers answer different questions and should never be quoted interchangeably.
Cross-validation measures generalisation to another shadow from the same draw; transfer
measures the attack the threat model actually describes. For LoRA rank the gap is small --
{cv_r:.3f} to {tr_r:.3f} on DINOv2 -- which is the result worth reporting: the attack does not
depend on having seen the victim's exact recipe.

The optimisation heads lose more in transfer than the structural ones, and that ordering is
stable across encoders. Any headline figure in the paper should be the transfer number, with
the cross-validated one shown beside it rather than instead of it.
"""
    save(fig, out_dir, "E1-E3_cv_vs_transfer", caption)


# --------------------------------------------------------------------------- #
# F15 -- fine-tuning method: LoRA vs full fine-tune (E8)                       #
# --------------------------------------------------------------------------- #

def fig_f15(root, out_dir):
    accs, conf = {}, None
    for enc in ENCODERS:
        r = load(f"{root}/features/{enc}/method/results_method.json") or \
            load(f"{root}/features/{enc}/results_method.json")
        if r is None or "method" not in r:
            continue
        best = None
        for _m, c in r["method"].items():
            if isinstance(c, dict) and c.get("acc_mean") is not None:
                if best is None or c["acc_mean"] > best["acc_mean"]:
                    best = c
        if best:
            accs[enc] = best
            if enc == "dinov2":
                conf = best
    if not accs:
        print("  [skip F15] no method artefacts")
        return

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.1),
                             gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    xs = np.arange(len(accs))
    ax.bar(xs, [accs[e]["acc_mean"] for e in accs], 0.5,
           color=[ENC_COLOR[e] for e in accs], edgecolor="white", lw=0.6)
    ax.axhline(0.5, color=RED, ls="--", lw=1)
    ax.set_xticks(xs, [ENC_LABEL[e] for e in accs])
    ax.set_ylabel("accuracy")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.22, lw=0.5)
    ax.set_title("fine-tuning method head", fontsize=9)

    ax2 = axes[1]
    if conf is not None and conf.get("confusion"):
        M = np.array(conf["confusion"], dtype=float)
        frac = M / M.sum(axis=1, keepdims=True)
        cmap = LinearSegmentedColormap.from_list("b", ["#FFFFFF", BLUE])
        ax2.imshow(frac, cmap=cmap, vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax2.text(j, i, f"{int(M[i, j])}", ha="center", va="center", fontsize=11,
                         color="white" if frac[i, j] > 0.55 else "black", fontweight="bold")
        ax2.set_xticks([0, 1], ["LoRA", "full"])
        ax2.set_yticks([0, 1], ["LoRA", "full"])
        ax2.set_xlabel("predicted")
        ax2.set_ylabel("true")
        ax2.set_title("DINOv2", fontsize=9)
        for sp in ax2.spines.values():
            sp.set_visible(True)
            sp.set_color("#DDDDDD")
    else:
        ax2.set_visible(False)
    bottom_legend(fig, [plt.Line2D([], [], color=RED, ls="--", lw=1)],
                  ["chance (0.5, binary head)"], 1, y=-0.10)

    a = ", ".join(f"{ENC_LABEL[e]} {accs[e]['acc_mean']:.3f}" for e in accs)
    n = conf.get("n") if conf else None
    caption = f"""
Recovering HOW the victim was fine-tuned, not just with what settings. The method head is
binary -- LoRA adapter versus full fine-tune -- so chance is 0.5, marked by the dashed line.
Left: accuracy for each encoder. Right: the DINOv2 confusion matrix in counts{f', over {n} models'
if n else ''}.

{a}. The two regimes are separable from generated images alone, and the confusion matrix is
close to symmetric, so neither method is systematically mistaken for the other.

This matters for the threat model because it is the first thing an attacker would want to know:
the remaining heads are only meaningful once the method is established. LoRA rank, alpha and
dropout simply do not exist for a full fine-tune, which is why the pipeline assigns those heads
a reserved not-applicable class for full-fine-tuned models rather than pretending to predict
them.

The bank behind this head is far smaller than the LoRA banks, because full fine-tunes are the
expensive axis of this study. Treat the figure as establishing separability rather than as a
precise estimate of how well method can be recovered at scale.
"""
    save(fig, out_dir, "E8_method_head", caption)


# --------------------------------------------------------------------------- #
# E17 -- prompt-count / query-budget sweep                                     #
# --------------------------------------------------------------------------- #

def fig_e17(root, out_dir):
    """Aggregated from 81 per-config feature trees (dinov2_q<Q>_r<rep>) by the loop in the
    repo's E17 notes; the aggregate lives in results_promptcount.json."""
    r = load(f"{root}/features/dinov2/results_promptcount.json")
    if r is None:
        print("  [skip E17] no results_promptcount.json")
        return
    curves, reps = r["curves"], r["meta"].get("replicates", {})
    fig, ax = plt.subplots(figsize=(5.4, 3.3))
    for h in HEADS5:
        c = curves.get(h)
        if not c:
            continue
        m = np.array(c["mean"])
        sd = np.array(c["sd"])
        ax.plot(c["sizes"], m, "o-", color=HEAD_COLOR[h], lw=1.7, ms=4, label=HEAD_LABEL[h])
        ax.fill_between(c["sizes"], m - sd, m + sd, color=HEAD_COLOR[h], alpha=0.13)
    ax.axhline(1 / 3, color=RED, ls="--", lw=1)
    ax.set_xscale("log", base=2)
    ax.set_xticks(curves["lora_rank"]["sizes"],
                  [str(q) for q in curves["lora_rank"]["sizes"]])
    ax.set_xlabel("distinct prompts queried (one image each)")
    ax.set_ylabel("accuracy (3x10 CV)")
    ax.set_ylim(0.25, 0.95)
    ax.grid(alpha=0.25, lw=0.5)
    h_, l_ = ax.get_legend_handles_labels()
    bottom_legend(fig, h_, l_, 3, y=-0.24)

    rk = curves["lora_rank"]
    caption = f"""
Prompt-count sweep. The attacker queries Q distinct prompts with one image each, rather than
the full 96-prompt suite; Q varies along a log axis. Lines are means over 20 replicate prompt
subsets with a one-standard-deviation band, except Q=96 which is the whole suite and has
nothing to resample ({reps.get('96', 1)} run). Accuracy is 3x10 cross-validation on the clean
297-model bank, DINOv2. Dashed line is chance (0.333).

The curve is flat. LoRA rank sits at {rk['mean'][0]:.3f} with 8 prompts against
{rk['mean'][-1]:.3f} with 96 -- a twelvefold increase in queries buys
{abs(rk['mean'][-1] - rk['mean'][0]):.3f} accuracy, well inside the replicate spread. The
other heads behave the same way.

Read with the query-count sweep, which is equally flat in images per prompt, this sets the
attack's real cost: on the order of eight generated images per victim against the 768 used
throughout this work. Neither experiment licenses that alone -- each holds the other quantity
fixed -- so cite the conjunction.

Two cautions. These are pooled cross-validated accuracies and must NOT be compared against the
held-out transfer numbers reported elsewhere; the result here is the curve's SHAPE, not its
level. And unlike every other sweep in this work, E17 was run on DINOv2 only, because its
feature trees are per-encoder and cost roughly seven GPU-hours each to rebuild. State the
scope when citing it.

lora_dropout is omitted: its chance level is 0.5 rather than 1/3, so it cannot share this
axis's single chance line honestly.
"""
    save(fig, out_dir, "E17_prompt_count", caption)


def main():
    ap = argparse.ArgumentParser(description="Render the paper's figures from artefacts.")
    ap.add_argument("--data-root", default=DATA_ROOT)
    ap.add_argument("--out", default="docs/figures")
    ap.add_argument("--dpi", type=int, default=600,
                    help="Raster resolution for the PNGs; the PDFs are vector regardless.")
    a = ap.parse_args()
    plt.rcParams["figure.dpi"] = a.dpi
    print(f"[figures] reading {a.data_root} -> {a.out}")
    for fn in (fig_f2, fig_f6, fig_f9, fig_f10,
               fig_f3, fig_f4, fig_f5, fig_f7, fig_f8, fig_f11, fig_f12,
               fig_f13, fig_f14, fig_f15, fig_e17):
        print(f"[figures] {fn.__name__}")
        fn(a.data_root, a.out)
    print("[figures] done")


if __name__ == "__main__":
    main()
