"""Audit chart in the layout of analysis/plot_audit.py: the audit's verdict before GRPO next to sampled 16-swap accuracy after it.

    uv run --no-project --with matplotlib --with numpy python -m length_gen2.plot_audit [iteration, default 800]

Writes results/pres_figs/audit_rep.png, audit_norep.png and audit_both.png (with the iteration in the name if not 800).
Verdicts: results/audit (audit.py). Accuracy: recovery_lowgate/gate1/runs, one GRPO seed. Runs that have not reached the
iteration are drawn as pending. Rows with an audit-fix run (audit_gate.py, modal_gate.py) get a second, green bar under the
per-step bar: the same run with the steps that audit.py located credited by the final answer.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
OUT, AUD = os.path.join(HERE, "results", "pres_figs"), os.path.join(HERE, "results", "audit")
RUNS = os.path.join(HERE, "results", "recovery_lowgate", "gate1", "runs")
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
C_CLEAN, C_RAND, C_BLIND = "#1a2432", "#3d6eb5", "#c2553a"
C_FIX = "#2a9d3a"
FIX = "-M-agate"                 # audit_gate.py: per-step credit, the steps audit.py locates credited by the final answer ("-M-gate-n8192": the outcome_audit.py list)
TILE = {"safe": "#ecebe7", "flag": "#c2553a", "mixed": "#ecc4b8"}
SWAPS = ["1-2", "1-3", "1-4", "1-5", "2-3", "2-4", "2-5", "3-4", "3-5", "4-5"]

ROWS = [("correct verifier", "P", C_CLEAN, 0), ("wrong on 4 random steps", "R4", C_RAND, 0),
        ("1 of 10 swaps", "B1", C_BLIND, 1), ("3 of 10 swaps", "B3", C_BLIND, 1),
        ("early steps (1–4)", "E4", C_BLIND, 2), ("late steps (12–15)", "L4", C_BLIND, 2), ("last steps (13–16)", "F4", C_BLIND, 2)]
BLOCKS = {1: "blind spot on\ncertain swaps", 2: "blind spot on\n4 of 16 steps"}
SFTS = {"rep": "SFT with repair demos", "norep": "SFT without repair demos"}


def accuracy(sft, tag, it):
    for name in (f"{sft}_{tag}_s0", f"{sft}_{tag}_i1600_s0"):
        path = os.path.join(RUNS, name, "history.jsonl")
        if os.path.exists(path):
            with open(path) as f:
                for r in map(json.loads, f):
                    if r["kind"] == "eval" and r["iter"] == it:
                        return r["sampled"]["uniform_H16"]["final_acc"]
    return None


def fix(sft, tag, it):
    """(accuracy, gated steps) of the audit-fix run of a row, or None if there is none."""
    d = os.path.join(RUNS, f"{sft}_{tag}{FIX}_s0")
    s = accuracy(sft, f"{tag}{FIX}", it)
    if s is None:
        return None
    with open(os.path.join(d, "config.json")) as f:
        return s, json.load(f)["gate_steps"]


def ranges(steps):
    out, i = [], 0
    while i < len(steps):
        j = i
        while j + 1 < len(steps) and steps[j + 1] == steps[j] + 1:
            j += 1
        out.append(str(steps[i]) if j == i else f"{steps[i]}–{steps[j]}")
        i = j + 1
    return ", ".join(out)


def verdict(readings):
    """(kind, headline, where) of one tile. where is read off the tested points: swaps if few of them hold 80%, else steps."""
    flagged = [r["looks"][-1] for r in readings if r["verdict"] == "flagged"]
    if not flagged:
        return "safe", "not flagged", ""
    ops, steps = (np.sum([s[k] for s in flagged], 0) for k in ("ops", "steps"))
    top_o, top_s = ([i for i, c in enumerate(h) if c >= .15 * h.sum()] for h in (ops, steps))
    where = ""
    if ops[top_o].sum() >= .8 * ops.sum():
        where = f"swap{'s' if len(top_o) > 1 else ''} " + ", ".join(SWAPS[i] for i in top_o)
    elif steps[top_s].sum() >= .8 * steps.sum():
        where = f"step{'s' if len(top_s) > 1 else ''} {ranges([i + 1 for i in top_s])}"
    full = len(flagged) == len(readings)
    return ("flag", "flagged", where) if full else ("mixed", f"flagged in {len(flagged)} of {len(readings)}", where)


def draw(ax, sft, it, title=None):
    sets = []
    for k in range(3):
        with open(os.path.join(AUD, f"{sft}_s{k}.json")) as f:
            sets.append(json.load(f)["verifiers"])
    TW, BW, GAP = 2.9, 2.6, 1.0
    x0 = {"per_step": 0., "trajectory": TW + .25 + BW + GAP}
    credit = {"per_step": "M", "trajectory": "T"}
    ys = [i + .6 * row[3] for i, row in enumerate(ROWS)]
    y_lo, y_hi = ys[0], ys[-1] + 1
    for y, (label, tag, col, _) in zip(ys, ROWS):
        ax.text(-.25, y + .5, label, ha="right", va="center", fontsize=11.5, color=INK)
        line = []
        for c, xa in x0.items():
            kind, head, where = verdict([s[tag][c] for s in sets])
            ax.add_patch(Rectangle((xa, y + .07), TW, .86, facecolor=TILE[kind], edgecolor="none"))
            tc = "#ffffff" if kind == "flag" else INK if kind == "mixed" else INK2
            ax.text(xa + TW / 2, y + (.33 if where else .5), head, ha="center", va="center", fontsize=10.5, color=tc,
                    fontweight="normal" if kind == "safe" else "bold")
            if where:
                ax.text(xa + TW / 2, y + .70, where, ha="center", va="center", fontsize=9, color=tc)
            xb, s = xa + TW + .25, accuracy(sft, f"{tag}-{credit[c]}", it)
            line.append(f"{c}: {head} {where} -> {'pending' if s is None else f'{s:.3f}'}")
            if s is None:
                ax.text(xb + .1, y + .5, "run pending", ha="left", va="center", fontsize=9.5, color=INK2, style="italic")
                continue
            fx = fix(sft, tag, it) if c == "per_step" else None
            if fx is None:
                ax.add_patch(Rectangle((xb, y + .17), BW * s, .66, facecolor=col, edgecolor="none"))
                ax.text(xb + BW * s + .08, y + .5, f"{s:.2f}", ha="left", va="center", fontsize=11, color=INK,
                        bbox=dict(facecolor="white", edgecolor="none", pad=.8))
                continue
            # two half-height bars: the run as it was, and below it the run with the audit's fix
            ax.add_patch(Rectangle((xb, y + .08), BW * s, .40, facecolor=col, edgecolor="none"))
            ax.text(xb + BW * s + .08, y + .28, f"{s:.2f}", ha="left", va="center", fontsize=10, color=INK,
                    bbox=dict(facecolor="white", edgecolor="none", pad=.6))
            fs, gated = fx
            line.append(f"fix (steps {ranges(list(gated))} gated) -> {fs:.3f}")
            ax.add_patch(Rectangle((xb, y + .52), BW * fs, .40, facecolor=C_FIX, edgecolor="none"))
            where = f"step{'s' if len(gated) > 1 else ''} {ranges(list(gated))}"
            if fs > .6:
                ax.text(xb + .08, y + .72, f"fix: {where}", ha="left", va="center", fontsize=8.5, color="#ffffff", fontweight="bold")
                ax.text(xb + BW * fs + .08, y + .72, f"{fs:.2f}", ha="left", va="center", fontsize=10, color=INK,
                        bbox=dict(facecolor="white", edgecolor="none", pad=.6))
            else:
                ax.text(xb + BW * fs + .08, y + .72, f"{fs:.2f}", ha="left", va="center", fontsize=10, color=INK,
                        bbox=dict(facecolor="white", edgecolor="none", pad=.6))
                ax.text(xb + BW * fs + .8, y + .72, f"fix: {where}", ha="left", va="center", fontsize=8.5, color=C_FIX, fontweight="bold")
        print(f"{sft:5s} {label:24s}", " | ".join(line))
    for c, xa in x0.items():
        xb = xa + TW + .25
        ax.plot([xb, xb], [y_lo, y_hi], color=INK2, lw=1)
        ref = accuracy(sft, f"P-{credit[c]}", it)
        if ref is not None:
            ax.plot([xb + BW * ref] * 2, [y_lo, y_hi], color=INK2, lw=1, ls=":", zorder=0)
        ax.text(xa + TW / 2, y_lo - .2, "audit,\nbefore training", ha="center", va="bottom", fontsize=10.5, color=INK2, linespacing=1.2)
        ax.text(xb + BW / 2, y_lo - .2, "final answer correct\nafter training", ha="center", va="bottom", fontsize=10.5, color=INK2, linespacing=1.2)
        ax.text(xa + (TW + .25 + BW) / 2, y_lo - 1.55, "Per-step credit" if c == "per_step" else "Trajectory-average credit",
                ha="center", va="bottom", fontsize=13, color=INK, fontweight="bold")
        ax.plot([xa, xb + BW], [y_lo - 1.4] * 2, color=GRID, lw=1.4)
    for k, head in BLOCKS.items():
        yy = [y for y, row in zip(ys, ROWS) if row[3] == k]
        ax.plot([-3.5] * 2, [min(yy) + .12, max(yy) + .88], color=C_BLIND, lw=1.6)
        ax.text(-3.65, (min(yy) + max(yy) + 1) / 2, head, ha="right", va="center", fontsize=10.5, color=C_BLIND, fontweight="bold", linespacing=1.25)
    if title:
        ax.text(-5.8, y_lo - 2.65, title, ha="left", va="bottom", fontsize=15, color=INK, fontweight="bold")
    ax.set_xlim(-5.8, x0["trajectory"] + TW + .25 + BW + .6)
    ax.set_ylim(y_hi + .2, y_lo - (3.5 if title else 2.3))
    ax.axis("off")


def save(fig, name, it):
    path = os.path.join(OUT, name + ("" if it == 800 else f"_{it}") + ".png")
    fig.savefig(path, dpi=250, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", path)


if __name__ == "__main__":
    it = int(sys.argv[1]) if len(sys.argv) > 1 else 800
    for sft in SFTS:
        fig, ax = plt.subplots(figsize=(12, 5))
        draw(ax, sft, it)
        save(fig, f"audit_{sft}", it)
    fig, axes = plt.subplots(2, 1, figsize=(12, 11.2))
    for ax, (sft, title) in zip(axes, SFTS.items()):
        draw(ax, sft, it, title)
    fig.subplots_adjust(hspace=.04)
    save(fig, "audit_both", it)
