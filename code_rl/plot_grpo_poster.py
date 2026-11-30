"""Poster versions of two GRPO figures, in the audit figure's palette, saved as SVG / PDF / PNG.

    .venv/bin/python -m code_rl.plot_grpo_poster     # writes figures/grpo/poster_*.svg|pdf|png

Reads the same run histories as code_rl.plot_grpo (history.jsonl under runs/modal, runs/colab/grpo and
runs/), so it has to run where those directories are. Only the floor_div runs are used: oracle and wrong
under both credits at H = 4/8/16, plus flips23 at H = 4.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from code_rl.plot_grpo import OUT, final, load

INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
C_ORACLE, C_FLIP, C_BLIND = "#1a2432", "#3d6eb5", "#c2553a"          # as in analysis/plot_audit.py
CREDIT = {"ps": "per-step", "eo": "trajectory-average"}
DASH = (0, (4, 2))
STYLE = {
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "font.size": 12,
    "axes.titlesize": "large", "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "axes.axisbelow": True, "svg.fonttype": "path", "pdf.fonttype": 42,      # text as outlines: no font needed
}


def save(fig, name):
    for ext in ("svg", "pdf", "png"):
        fig.savefig(f"{OUT}/{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT}/{name}.svg|pdf|png")


def fig_bars(runs):
    arms = [("oracle", "oracle", C_ORACLE), ("wrong", "blind spot", C_BLIND), ("flips23", "random flips 0.23", C_FLIP)]
    base = runs[(4, "oracle", "floordiv", "ps")]["ev"][0]["truth_success"]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 5.6), sharey=True)
    for ax, c in zip(axes, ("ps", "eo")):
        for x, (arm, label, colour) in enumerate(arms):
            v = final(runs[(4, arm, "floordiv", c)])
            ax.bar(x, v, 0.62, color=colour)
            ax.text(x, v + 0.015, f"{v:.2f}", ha="center", va="bottom", color=INK)
        ax.axhline(base, color=INK2, lw=1, ls=":")
        # label in a strip right of the last bar, so it never sits on a bar
        ax.text(len(arms) - 0.5 + 0.22, base + 0.012, f"base\n{base:.2f}", ha="center", va="bottom",
                fontsize=9.5, color=INK2, linespacing=1.1)
        ax.set_xticks(range(len(arms)), [a[1].replace("flips ", "flips\n") for a in arms])
        ax.set(xlim=(-0.5, len(arms) - 0.5 + 0.45), ylim=(0, 1), title=f"H = 4, {CREDIT[c]} credit")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("truth success (final)")
    fig.tight_layout()
    save(fig, "poster_h4_verifiers")


def fig_curves(runs):
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.4), sharex=True)
    rows = [("truth_success", "truth success"), ("blind_o", "blind-spot rate (other reading)")]
    for j, H in enumerate((4, 8, 16)):
        for i, (key, ylabel) in enumerate(rows):
            ax = axes[i, j]
            for arm, colour in (("oracle", C_ORACLE), ("wrong", C_BLIND)):
                for c, ls in (("ps", "-"), ("eo", DASH)):
                    ev = runs[(H, arm, "floordiv", c)]["ev"]
                    ax.plot([e["it"] for e in ev], [e[key] for e in ev], color=colour, ls=ls, lw=2.2,
                            solid_capstyle="round", clip_on=False, zorder=3)
            ax.set(ylim=(0, 1), xlim=(0, 100))
            if i == 0:
                ax.set_title(f"H = {H}")
            else:
                ax.set_xlabel("iteration")
            if j == 0:
                ax.set_ylabel(ylabel)
    line = lambda **k: Line2D([], [], lw=2.4, **k)
    blank = Line2D([], [], lw=0)
    fig.legend([blank, line(color=C_ORACLE), line(color=C_BLIND), blank, line(color=INK, ls="-"), line(color=INK, ls=DASH)],
               ["verifier (colour):", "oracle", "blind spot", "     credit (line style):", CREDIT["ps"], CREDIT["eo"]],
               loc="upper center", ncol=6, frameon=False, fontsize=11, handlelength=2.4, columnspacing=1.2,
               bbox_to_anchor=(0.5, 1.035))
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, "poster_curves")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    plt.rcParams.update(STYLE)
    runs = load()
    fig_bars(runs)
    fig_curves(runs)
