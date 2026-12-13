"""Presentation versions of existing charts, written to length_gen2/results/pres_figs.

    uv run --no-project --with matplotlib --with numpy python -m length_gen2.plot_pres

J: same runs, metric (greedy task success on held-out 8-swap problems) and colours as figs/compare2/J_long_training_H8.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from length_gen2.plot_compare2 import LINES, evals, style, task

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "pres_figs")
J_LABELS = [
    "Final answer only",
    "Per-step verifier",
    "Per-step verifier + partial credit + final answer",
    "Per-step verifier, longer training",
    "Per-step verifier + partial credit + final answer, longer training",
    "Final answer only, second starting model",
    "Per-step verifier, second starting model",
    "Per-step verifier + partial credit + final answer, second starting model",
    "Per-step verifier, longer training on 8–12 swaps",
    "Per-step verifier + planted errors, longer training on 8–12 swaps",
    "Per-step verifier + planted errors, longer training on 8–16 swaps",
]


def chart_J():
    series = LINES["J"][3]
    assert len(series) == len(J_LABELS)
    fig, ax = plt.subplots(figsize=(13, 7))
    for (old, runs, col), label in zip(series, J_LABELS):
        ev = [evals(r) for r in runs]
        n = min(map(len, ev))
        y = np.array([[task(r) for r in e[:n]] for e in ev])
        it = [r["iter"] for r in ev[0][:n]]
        print(f"{old}  ->  {label}  [{len(ev)} seeds, {it[-1]} iters, final {y.mean(0)[-1]:.0%}]")
        ax.plot(it, y.mean(0), color=col, lw=2.8, label=label)
        if len(ev) > 1:
            ax.fill_between(it, y.min(0), y.max(0), color=col, alpha=.15, lw=0)
    style(ax)
    ax.tick_params(labelsize=13)
    ax.set_xlabel("GRPO iteration", fontsize=15)
    ax.set_ylabel("Final answer correct", fontsize=15)
    ax.set_title("Per-step verifier recovery (steps 1-3 corrupted, H = 8)", fontsize=18, pad=14)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.12), ncol=2, frameon=False, fontsize=12)
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "J_per_step_verifier_recovery.png")
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    print("wrote", path)


if __name__ == "__main__":
    chart_J()
