"""Comparison training-curve charts for PROGRESS.md (layout of figs/compare/A-G).

Solid = greedy task success (final answer correct), dashed = avg step success (state correct given the previous
emitted state), both on held-out 8-swap problems. Configurations with several runs show the mean and a min-max band.

    python -m length_gen2.plot_compare H I J
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "recovery_v2")
RUNS, OUT = os.path.join(ROOT, "runs"), os.path.join(ROOT, "figs", "compare")
PRE = "sweep_fixrep2_h64_"
SFT = "sweep_fixrep2_h64_s0"

# (label, run tags, colour); tags are run dirs without PRE and without the trailing _s<seed>
O = ("Outcome only (λ=0)", ["O_s0", "O_s1", "O_s2"], "#1f77e0")
S_BEST = ("S, per-step, graded + outcome (λ=0.5)", [f"B3-M-graded-mix_s{s}" for s in (0, 1, 2)], "#f26b38")
S_PLAIN = ("S, per-step (λ=1)", ["B3-M_s0"], "#f0a500")
CHARTS = {
    "H": ("H_window_verifier_H8", "Window verifier (W2) vs global-state verifier (S), steps 1-3 corrupted, per-step credit", [
        O, S_BEST, S_PLAIN,
        ("W2, graded to own window + outcome (λ=0.5)", ["W2-B3-M-graded-mix_s0"], "#2a9d3a"),
        ("W2, graded to truth + outcome (λ=0.5)", ["W2-B3-M-gradedtruth-mix_s0"], "#6a4fe0"),
        ("W2, outcome mix (λ=0.5)", ["W2-B3-M-mix_s0"], "#17becf"),
        ("W2, per-step (λ=1)", ["W2-B3-M_s0"], "#8c2d19")]),
    "I": ("I_verifier_mixes_H8", "Verifier type and per-window mixes, steps 1-3 corrupted, per-step credit (λ=1 unless noted)", [
        O, S_PLAIN,
        ("L (local transition)", ["L-B3-M_s0"], "#7f7f7f"),
        ("M[S]: 2-step global-state windows", ["MS2-B3-M_s0"], "#2a9d3a"),
        ("M[L]: 2-step local windows", ["ML2-B3-M_s0"], "#bcbd22"),
        ("M[SL]: random S/L per window", ["MSL2-B3-M_s0"], "#17becf"),
        ("M[SW]: random S/W per window", ["MSW2-B3-M_s0"], "#6a4fe0"),
        ("M[SLW]: random S/L/W per window", ["MSLW2-B3-M_s0"], "#e377c2"),
        ("M[SW] + outcome (λ=0.5)", ["MSW2-B3-M-mix_s0"], "#3b2a8c"),
        ("M[SLW] + outcome (λ=0.5)", ["MSLW2-B3-M-mix_s0"], "#9c1f6e"),
        ("W3 (self-anchored 3-step windows)", ["W3-B3-M_s0"], "#8c2d19"),
        ("W4 (self-anchored 4-step windows)", ["W4-B3-M_s0"], "#d62728")]),
    "J": ("J_long_training_H8", "Longer GRPO (2000 iterations), a second stage-2 SFT seed, and forced substitute errors; steps 1-3 corrupted, per-step credit", [
        O, S_PLAIN, S_BEST,
        ("S, per-step (λ=1), 2000 iters", [f"B3-M_i2000_s{s}" for s in (0, 1, 2)], "#8c5a00"),
        ("S, per-step, graded + outcome, 2000 iters", ["B3-M-graded-mix_i2000_s0"], "#a83300"),
        ("Outcome only, SFT seed 1", ["O_sft1_s0"], "#7fb2ef"),
        ("S, per-step (λ=1), SFT seed 1", ["B3-M_sft1_s0"], "#2a9d3a"),
        ("S, per-step, graded + outcome, SFT seed 1", ["B3-M-graded-mix_sft1_s0"], "#6a4fe0"),
        ("S, per-step, 2000 iters, GRPO on 8-12", ["B3-M_i2000_r8-12_s0"], "#17becf"),
        ("S, per-step + forced substitute errors, 2000 iters, GRPO on 8-12", ["B3-M-injsub_i2000_r8-12_s0"], "#e377c2"),
        ("S, per-step + forced substitute errors, 2000 iters, GRPO on 8-16", ["B3-M-injsub_i2000_r8-16_s0"], "#9c1f6e")]),
    "K": ("K_corruption_position_H8-12", "Corruption position, verifier S, per-step credit (λ=1), GRPO on 8-12 swaps", [
        ("Outcome only (λ=0)", ["O_r8-12_s0"], "#1f77e0"),
        ("S corrupted at steps 1-3", ["B3-M_r8-12_s0"], "#f0a500"),
        ("S corrupted at steps 4-6", ["M3-M_r8-12_s0"], "#d62728"),
        ("S corrupted at steps 5-7", ["E3-M_r8-12_s0"], "#8c2d19"),
        ("S corrupted at steps 1, 3, 5", ["S3G1-M_r8-12_s0"], "#2a9d3a"),
        ("S corrupted at steps 1, 4, 7", ["S3G2-M_r8-12_s0"], "#6a4fe0"),
        ("S corrupted at step 1 only", ["B1-M_r8-12_s0"], "#e377c2")]),
    "L": ("L_trajectory_block_length_H8-12", "Longer early corrupted blocks under trajectory credit (λ=1), verifier S, GRPO on 8-12 swaps", [
        ("Outcome only (λ=0)", ["O_r8-12_s0"], "#1f77e0"),
        ("S corrupted at steps 1-3, per-step credit (reference)", ["B3-M_r8-12_s0"], "#f0a500"),
        ("S corrupted at steps 1-3, trajectory credit", ["B3-T_r8-12_s0"], "#2a9d3a"),
        ("S corrupted at steps 1-4, trajectory credit", ["B4-T_r8-12_s0"], "#6a4fe0"),
        ("S corrupted at steps 1-5, trajectory credit", ["B5-T_r8-12_s0"], "#d62728")]),
    "M": ("M_forced_error_batches_H8-12", "25% forced-error batches (honest prefix + one injected wrong state, prefix masked), GRPO on 8-12 swaps", [
        ("Outcome only (λ=0)", ["O_r8-12_s0"], "#1f77e0"),
        ("Outcome only + forced substitute-swap error", ["O-injsub_r8-12_s0"], "#17becf"),
        ("Outcome only + forced random wrong state", ["O-injrand_r8-12_s0"], "#7f7f7f"),
        ("Clean S, trajectory credit + forced random wrong state", ["P-T-injrand_r8-12_s0"], "#2a9d3a"),
        ("S corrupted at steps 1-3, per-step credit", ["B3-M_r8-12_s0"], "#f0a500"),
        ("S corrupted at steps 1-3, per-step credit + forced random wrong state", ["B3-M-injrand_r8-12_s0"], "#d62728")]),
}


def curves(tag):
    f = os.path.join(RUNS, PRE + tag, "history.jsonl")
    if not os.path.exists(f):
        return None
    ev = [json.loads(l) for l in open(f) if '"kind": "eval"' in l]
    it = np.array([r["iter"] for r in ev])
    g = [r["greedy"]["uniform_H8"] for r in ev]
    iters = json.load(open(os.path.join(RUNS, PRE + tag, "config.json")))["iters"]
    return it, np.array([x["final_acc"] for x in g]), np.array([x["local_acc"] for x in g]), iters


def chart(key):
    fname, title, series = CHARTS[key]
    fig, ax = plt.subplots(figsize=(15, 9))
    ax2 = ax.twinx()
    handles = []
    for label, tags, col in series:
        cs = [c for c in map(curves, tags) if c is not None]
        if not cs:
            continue
        n = min(len(c[0]) for c in cs)
        it = cs[0][0][:n]
        task, step = (np.stack([c[i][:n] for c in cs]) for i in (1, 2))
        ax.plot(it, task.mean(0), color=col, lw=2.5)
        ax2.plot(it, step.mean(0), color=col, lw=1.6, ls="--")
        if len(cs) > 1:
            ax.fill_between(it, task.min(0), task.max(0), color=col, alpha=.15, lw=0)
            ax2.fill_between(it, step.min(0), step.max(0), color=col, alpha=.15, lw=0)
        seeds = f"mean of {len(cs)} GRPO seeds" if len(cs) > 1 else "1 seed"
        partial = "" if it[-1] >= min(c[3] for c in cs) else f", in progress: iter {it[-1]}"
        handles.append(Line2D([], [], color=col, lw=2.5,
                              label=f"{label}  [{seeds}{partial}]  final: task {task.mean(0)[-1]:.0%}, step {step.mean(0)[-1]:.0%}"))
    for a in (ax, ax2):
        a.set_ylim(0, 1.03)
        a.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        a.spines["top"].set_visible(False)
    ax.set_xlabel("GRPO iteration")
    ax.set_ylabel("Task success: final answer correct (solid)")
    ax2.set_ylabel("Avg step success: state correct given previous emitted state (dashed)")
    ax.grid(axis="y", alpha=.3)
    ax.set_title(f"{title}\nSFT init: {SFT} (repair-selected) unless noted. Held-out 8-swap problems, greedy. "
                 "Shaded band = min-max across seeds.", loc="left", fontsize=12)
    ax.legend(handles=[Line2D([], [], color="#555", lw=2.5, label="Task success (left axis)"),
                       Line2D([], [], color="#555", lw=1.6, ls="--", label="Avg step success (right axis)")],
              loc="lower right", frameon=False)
    fig.legend(handles=handles, loc="lower center", ncol=1, frameon=False, fontsize=10.5)
    fig.subplots_adjust(bottom=0.1 + 0.028 * len(handles), top=0.9)
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, fname + ".png")
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print("wrote", path)


if __name__ == "__main__":
    for k in sys.argv[1:] or sorted(CHARTS):
        chart(k)
