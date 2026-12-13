"""Presentation versions of existing charts, written to length_gen2/results/pres_figs.

    uv run --no-project --with matplotlib --with numpy python -m length_gen2.plot_pres [J I K]

J: same runs, metric (greedy task success on held-out 8-swap problems) and colours as figs/compare2/J_long_training_H8.
I: five lines of recovery_lowgate/gate1/figs_iter400/I_verifier_types_H16 (sampled task success on held-out 16-swap
problems), cut at 400 iterations even where a run has since been extended.
K: panels (b) and (d) of recovery_lowgate/gate1/figs_iter400/fig2_format on one set of axes, same metric and cut as I.
   Colour is which steps are corrupted; solid is per-step credit, dashed is trajectory-average credit.
"""
import json
import os
import sys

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
    finish(fig, ax, "Per-step verifier recovery (steps 1-3 corrupted, H = 8)", "J_per_step_verifier_recovery")


I_LINES = [("Outcome only", "rep_O_s0", "#1f77e0"), ("Global state (S)", "rep_E4-M_s0", "#f0a500"),
           ("Local transition (L)", "rep_L-E4-M_s0", "#7f7f7f"), ("2-step window (W2)", "rep_W2-E4-M_s0", "#2a9d3a"),
           ("3-step window (W3)", "rep_W3-E4-M_s0", "#8c2d19")]


K_LINES = [("No corruption, per-step", "rep_P-M_s0", "#7f7f7f", "-"),
           ("Steps 1-4, per-step", "rep_E4-M_s0", "#f0a500", "-"),
           ("Steps 1-4, trajectory average", "rep_E4-T_s0", "#f0a500", "--"),
           ("4 random steps, per-step", "rep_R4-M_s0", "#2a9d3a", "-"),
           ("4 random steps, trajectory average", "rep_R4-T_s0", "#2a9d3a", "--"),
           ("Steps 12-15, per-step", "rep_L4-M_s0", "#1f77e0", "-"),
           ("Steps 12-15, trajectory average", "rep_L4-T_s0", "#1f77e0", "--")]


def lowgate_lines(ax, lines, last):
    runs = os.path.join(os.path.dirname(OUT), "recovery_lowgate", "gate1", "runs")
    for label, run, col, ls in lines:
        with open(os.path.join(runs, run, "history.jsonl")) as f:
            ev = [r for r in map(json.loads, f) if r["kind"] == "eval" and r["iter"] <= last]
        assert ev[-1]["iter"] == last, run
        y = [r["sampled"]["uniform_H16"]["final_acc"] for r in ev]
        print(f"{run}  ->  {label}  [{len(y)} evaluations, final {y[-1]:.0%}]")
        ax.plot([r["iter"] for r in ev], y, color=col, lw=2.8, ls=ls, label=label)


def chart_I(last=400):
    fig, ax = plt.subplots(figsize=(13, 7))
    lowgate_lines(ax, [(*line, "-") for line in I_LINES], last)
    finish(fig, ax, "Per-step verifier types (steps 1-4 corrupted, H = 16)", "I_per_step_verifier_types", ncol=3)


def chart_K(last=400):
    fig, ax = plt.subplots(figsize=(13, 7))
    lowgate_lines(ax, K_LINES, last)
    finish(fig, ax, "Corrupted steps: per-step vs trajectory-average credit (H = 16)", "K_corruption_position_credit")


def finish(fig, ax, title, name, ncol=2):
    style(ax)
    ax.tick_params(labelsize=13)
    ax.set_xlabel("GRPO iteration", fontsize=15)
    ax.set_ylabel("Final answer correct", fontsize=15)
    ax.set_title(title, fontsize=18, pad=14)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.12), ncol=ncol, frameon=False, fontsize=12 if ncol == 2 else 14)
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name + ".png")
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", path)


if __name__ == "__main__":
    for k in sys.argv[1:] or "JIK":
        {"J": chart_J, "I": chart_I, "K": chart_K}[k]()
