"""Bar charts for the results slide, drawn from the saved runs (toy transformer, designed task, H = 16).

    python analysis/deck_plots.py        -> figures/deck/*.png

Final success = mean of the last five evaluations of a run. Speed = iterations until success covers
90% of the exact per-step run's gain on the same seed (same definition as audit_then_train.py).
Dots are individual seeds; bars are their mean.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from audit_then_train import ROWS, SPEED, crossing  # noqa: E402

OUT = "figures/deck"
INK, MUTED, GREY, BLUE = "#111111", "#444444", "#B8BEC9", "#1F5FBF"
plt.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans"], "font.size": 20, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "figure.facecolor": "white", "savefig.facecolor": "white",
})
LABELS = ["Per-step", "Trajectory-\naverage", "Audit-gated"]
COLORS = [GREY, GREY, BLUE]


def final(path):
    return float(np.load(path)["success"][-5:].mean())


def bars(ax, groups, fmt, ylabel, ref=None, ref_label=None, labels=LABELS, colors=COLORS):
    means = [float(np.mean(g)) for g in groups]
    x = np.arange(len(groups))
    ax.bar(x, means, width=0.62, color=colors, zorder=2)
    top = max(max(means), ref or 0)
    for i, g in enumerate(groups):
        if len(g) > 1:
            ax.scatter(np.full(len(g), i) + np.linspace(-0.12, 0.12, len(g)), g, s=42, color=INK, zorder=3)
        ax.text(i, max(g) + 0.03 * top, fmt(means[i]), ha="center", va="bottom", fontsize=22, fontweight="bold", color=INK)
    if ref is not None:
        ax.axhline(ref, color=INK, lw=1.6, ls=(0, (5, 4)), zorder=1)
        ax.text(-0.45, ref + 0.015 * top, ref_label, ha="left", va="bottom", fontsize=16, color=MUTED)
    ax.set_xticks(x, labels)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, top * 1.2)
    ax.tick_params(axis="x", length=0)


def lagging(ax):
    cells = [("lagging 1.0", "per-step"), ("lagging 1.0", "trajectory-average"), ("lagging 1.0", "gated, outcome at switch steps")]
    groups = [[final(SPEED[c].format(s)) for s in range(3)] for c in cells]
    ref = np.mean([final(SPEED[("exact", "per-step")].format(s)) for s in range(3)])
    bars(ax, groups, "{:.2f}".format, "Task success after training", ref, f"correct checker, {ref:.2f}")
    ax.set_title("Blind spot after a hint change", fontsize=22, fontweight="bold", color=INK, pad=14)


def late(ax):
    _, ps, tr, gt = ROWS["placed, last four"]
    groups = [[final(p)] for p in (ps, tr, gt)]
    ref = final(ROWS["exact"][1])
    bars(ax, groups, "{:.2f}".format, "Task success after training", ref, f"correct checker, {ref:.2f}")
    ax.set_title("Blind spot on the last 4 of 16 steps", fontsize=22, fontweight="bold", color=INK, pad=14)


def speed(ax):
    ref = [np.load(SPEED[("exact", "per-step")].format(s)) for s in range(3)]
    tgt = [float(h["success"][0]) + 0.9 * (float(h["success"][-5:].mean()) - float(h["success"][0])) for h in ref]
    cells = [("exact", "per-step"), ("exact", "trajectory-average"), ("lagging 1.0", "gated, outcome at switch steps")]
    groups = [[crossing(np.load(SPEED[c].format(s)), t) for s, t in enumerate(tgt)] for c in cells]
    bars(ax, groups, "{:.0f}".format, "Training iterations",
         labels=["Per-step,\ncorrect checker", "Trajectory-average,\ncorrect checker", "Audit-gated,\nblind spot"], colors=[GREY, GREY, BLUE])
    ax.set_title("Iterations to reach 90% of the improvement", fontsize=22, fontweight="bold", color=INK, pad=14)


def curves(ax):
    runs = [("Per-step, correct checker", ("exact", "per-step"), INK, (0, (5, 4))),
            ("Per-step, blind spot", ("lagging 1.0", "per-step"), GREY, "-"),
            ("Trajectory-average, blind spot", ("lagging 1.0", "trajectory-average"), "#7A8494", "-"),
            ("Audit-gated, blind spot", ("lagging 1.0", "gated, outcome at switch steps"), BLUE, "-")]
    for label, cell, color, ls in runs:
        hs = [np.load(SPEED[cell].format(s)) for s in range(3)]
        ax.plot(hs[0]["iter"], np.mean([h["success"] for h in hs], axis=0), color=color, ls=ls, lw=3, label=label)
    ax.set_xlabel("Training iteration")
    ax.set_ylabel("Task success")
    ax.set_ylim(0, None)
    ax.legend(frameon=False, fontsize=17, loc="lower right")
    ax.set_title("Task success during training, blind spot after a hint change", fontsize=22, fontweight="bold", color=INK, pad=14)


def main():
    os.makedirs(OUT, exist_ok=True)
    for name, fn, size in [("success_hint_change", lagging, (8, 6)), ("success_late_blind_spot", late, (8, 6)),
                           ("speed_to_90", speed, (9.5, 6)), ("training_curves", curves, (10, 6))]:
        fig, ax = plt.subplots(figsize=size)
        fn(ax)
        fig.tight_layout()
        fig.savefig(f"{OUT}/{name}.png", dpi=200)
        plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(27, 6.4), gridspec_kw={"width_ratios": [1, 1, 1.2]})
    for ax, fn in zip(axes, (lagging, late, speed)):
        fn(ax)
    fig.tight_layout(w_pad=4)
    fig.savefig(f"{OUT}/results_all.png", dpi=200)
    print("wrote", sorted(os.listdir(OUT)))


if __name__ == "__main__":
    main()
