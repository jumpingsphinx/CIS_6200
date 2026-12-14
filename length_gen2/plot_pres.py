"""Presentation versions of existing charts, written to length_gen2/results/pres_figs.

    uv run --no-project --with matplotlib --with numpy python -m length_gen2.plot_pres [J I K I1600 K1600 K400all K1600large I1600large SFT]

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
           ("Steps 12-15, trajectory average", "rep_L4-T_s0", "#1f77e0", "--"),
           ("Steps 1-4, per-step + audit fix", "rep_E4-M-gate_s0", "#f0a500", ":")]
RUNS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "recovery_lowgate", "gate1", "runs")


def k_lines_1600():
    """K_LINES as their 1600-iteration copies; lines with no such copy (the audit-fix run, 800 iterations) are left out."""
    lines = [(label, run.replace("_s0", "_i1600_s0"), col, ls) for label, run, col, ls in K_LINES]
    return [line for line in lines if os.path.isdir(os.path.join(RUNS, line[1]))]


# trajectory credit with more corrupted steps (lowgate.py kdose); drawn on the 1600-iteration chart K once finished
K_DOSE = [(f"Steps 1-{k}, trajectory average", f"rep_E{k}-T_i1600_s0", col, "--")
          for k, col in ((8, "#e0559a"), (10, "#b3202c"), (12, "#5b2a9d"))]
# steps 13-16, the final step included (lowgate.py klast)
K_LAST = [("Steps 13-16 (incl. final), per-step", "rep_F4-M_i1600_s0", "#111111", "-"),
          ("Steps 13-16 (incl. final), trajectory average", "rep_F4-T_i1600_s0", "#111111", "--")]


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


def chart_I1600(last=1600):
    """Chart I over 1600 iterations, from the continued copies (lowgate.py chartI)."""
    fig, ax = plt.subplots(figsize=(13, 7))
    lowgate_lines(ax, [(label, run.replace("_s0", "_i1600_s0"), col, "-") for label, run, col in I_LINES], last)
    finish(fig, ax, "Per-step verifier types (steps 1-4 corrupted, H = 16)", "I_per_step_verifier_types_1600", ncol=3)


def chart_K(last=400):
    """Large type, so the chart stays readable at half a text width (two side by side)."""
    fig, ax = plt.subplots(figsize=(13, 9))
    lowgate_lines(ax, K_LINES, last)
    for line in ax.lines:
        line.set_linewidth(4.5)
    ax.set_xticks(range(0, last + 1, 100))
    finish(fig, ax, "Per-step vs trajectory-average credit (H = 16)", "K_corruption_position_credit",
           ylabel=r"Final answer correct ($\alpha_\theta$)", sizes=K_SIZES)


def chart_K_norep(last=400):
    """Chart K from the SFT without repair demos (norep.pt). Its audit-fix line is the audit.py gate (audit_gate.py),
    the only steps 1-4 fix that was run to completion for this start model with the whole block gated."""
    fig, ax = plt.subplots(figsize=(13, 9))
    swap = {"rep_E4-M-gate_s0": "norep_E4-M-agate_s0"}
    lowgate_lines(ax, [(label, swap.get(run, run.replace("rep_", "norep_", 1)), col, ls) for label, run, col, ls in K_LINES], last)
    for line in ax.lines:
        line.set_linewidth(4.5)
    ax.set_xticks(range(0, last + 1, 100))
    finish(fig, ax, "Per-step vs trajectory credit, no repair demos (H = 16)",
           "K_corruption_position_credit_norep" + ("" if last == 400 else f"_{last}"),
           ylabel=r"Final answer correct ($\alpha_\theta$)", sizes=K_SIZES)


def chart_K1600(last=1600, name="K_corruption_position_credit_1600"):
    """Chart K over 1600 iterations, from the continued copies (lowgate.py chartK), plus the K_DOSE and K_LAST lines."""
    fig, ax = plt.subplots(figsize=(13, 7))
    lowgate_lines(ax, k_lines_1600(), last)
    runs = os.path.join(os.path.dirname(OUT), "recovery_lowgate", "gate1", "runs")
    lowgate_lines(ax, [line for line in K_DOSE + K_LAST if os.path.exists(os.path.join(runs, line[1], "DONE"))], last)
    finish(fig, ax, "Corrupted steps: per-step vs trajectory-average credit (H = 16)", name)


def chart_K400_all():
    """All the lines of chart_K1600, cut at 400 iterations, as a separate file."""
    chart_K1600(400, "K_corruption_position_credit_all_400")


def chart_K1600_large(last=1600):
    """The seven lines of chart K over 1600 iterations in the large type of chart_K, as a separate file."""
    fig, ax = plt.subplots(figsize=(13, 9))
    lowgate_lines(ax, k_lines_1600(), last)
    for line in ax.lines:
        line.set_linewidth(4.5)
    ax.set_xticks(range(0, last + 1, 400))
    finish(fig, ax, "Per-step vs trajectory-average credit (H = 16)", "K_corruption_position_credit_1600_large",
           ylabel=r"Final answer correct ($\alpha_\theta$)", sizes=K_SIZES)


def chart_I1600_large(last=1600):
    """Chart I over 1600 iterations in the large type of chart_K, as a separate file."""
    fig, ax = plt.subplots(figsize=(13, 9))
    lowgate_lines(ax, [(label, run.replace("_s0", "_i1600_s0"), col, "-") for label, run, col in I_LINES], last)
    for line in ax.lines:
        line.set_linewidth(4.5)
    ax.set_xticks(range(0, last + 1, 400))
    finish(fig, ax, "Verifier types (steps 1-4 corrupted, H = 16)", "I_per_step_verifier_types_1600_large",
           ylabel=r"Final answer correct ($\alpha_\theta$)", sizes={**K_SIZES, "legend": 28})


SIZES = {"tick": 13, "label": 15, "title": 18, "legend": None}
K_SIZES = {"tick": 30, "label": 34, "title": 34, "legend": 25}


SFT_LINES = [("Outcome only", "O", "#1f77e0", "-"), ("Clean verifier, per-step", "P-M", "#6a4fe0", "-"),
             ("Steps 1-4 corrupted, per-step", "E4-M", "#f0a500", "-"),
             ("Steps 12-15 corrupted, per-step", "L4-M", "#8c2d19", "-"),
             ("Steps 1-4 corrupted, trajectory", "E4-T", "#d6408a", "--")]


def chart_SFT(last=800):
    """Repair vs no-repair SFT, one panel each, for full text width (same print size as the half-width large charts)."""
    fig, axes = plt.subplots(1, 2, figsize=(25, 8), sharey=True)
    for ax, sft, title in zip(axes, ("rep", "norep"), ("SFT with repair demos", "SFT without repair demos")):
        lowgate_lines(ax, [(label, f"{sft}_{tag}_s0", col, ls) for label, tag, col, ls in SFT_LINES], last)
        for line in ax.lines:
            line.set_linewidth(4.5)
        style(ax)
        ax.set_xticks(range(0, last + 1, 200))
        ax.tick_params(labelsize=K_SIZES["tick"])
        ax.set_xlabel("GRPO iteration", fontsize=K_SIZES["label"])
        ax.set_title(title, fontsize=K_SIZES["title"], pad=14)
    axes[0].set_ylabel(r"Final answer correct ($\alpha_\theta$)", fontsize=K_SIZES["label"])
    fig.subplots_adjust(wspace=.08)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5, -.04), ncol=3, frameon=False,
               fontsize=28, columnspacing=1.2, handlelength=1.6)
    path = os.path.join(OUT, "SFT_repair_vs_norepair_wide.png")
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", path)


def finish(fig, ax, title, name, ncol=2, ylabel="Final answer correct", sizes=SIZES):
    style(ax)
    ax.tick_params(labelsize=sizes["tick"])
    ax.set_xlabel("GRPO iteration", fontsize=sizes["label"])
    ax.set_ylabel(ylabel, fontsize=sizes["label"])
    ax.set_title(title, fontsize=sizes["title"], pad=14)
    big = sizes["legend"] is not None
    ax.legend(loc="upper center", bbox_to_anchor=(.45 if big else .5, -.16 if big else -.12), ncol=ncol, frameon=False,
              fontsize=sizes["legend"] or (12 if ncol == 2 else 14), **({"columnspacing": 1.0, "handlelength": 1.6} if big else {}))
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name + ".png")
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", path)


if __name__ == "__main__":
    for k in sys.argv[1:] or "JIK":
        {"J": chart_J, "I": chart_I, "K": chart_K, "Knorep": chart_K_norep, "Knorep800": lambda: chart_K_norep(800), "I1600": chart_I1600, "K1600": chart_K1600, "K400all": chart_K400_all,
         "K1600large": chart_K1600_large, "I1600large": chart_I1600_large, "SFT": chart_SFT}[k]()
