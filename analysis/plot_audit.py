"""Poster figure for the outcome audit (toy track, H = 16).

    python -m analysis.plot_audit          # writes figures/audit/audit_poster.png|pdf (wide) and
                                           # audit_poster_column.png|pdf (one poster column, larger text)

One row per verifier, two blocks, one per way of giving credit in training:
  per-step credit             the audit reads the verifier by its verdict on the single step
  trajectory-average credit   the audit reads it by its average verdict over the whole finished game
In each block the tile is the audit's verdict on the untrained model (analysis/trajectory_audit.py: the steps to
look at are learned from what is visible at a step; flagged = in the group it finds, the verifier's score prefers
the step that ends in a correct final answer less often, each by 3 standard errors) and the bar is truth success
after training with that credit (1500 iterations, seed 0).

Audit: results/audit/credit_audit_s<seed>.json, one file per independent set of 500 games. Training histories:
results/audit, results/followup (E23), results/designed/tf_H16, results/designed/fig2_tf (E27), and
results/audit/endonly_* (analysis/train_trajectory_credit.py).
Colours follow the other poster figures: navy = oracle, blue = random flips, rust = blind spot, white background.
"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

OUT = "figures/audit"
AUD, FOL, TF, FIG2 = "results/audit", "results/followup", "results/designed/tf_H16", "results/designed/fig2_tf"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
C_ORACLE, C_FLIP, C_BLIND = "#1a2432", "#3d6eb5", "#c2553a"     # verifier colours of the other poster figures
C_SAFE, C_FLAG, C_MIXED = "#ecebe7", "#c2553a", "#ecc4b8"        # tiles: nothing found / flagged / flagged in some sets
IT = 1500

# rows: (label, name in credit_audit_*.json, per-step history, trajectory-average history, colour, block)
ROWS = [
    ("oracle", "bayes", f"{AUD}/bayes_s0.npz", f"{TF}/end_only__bayes__s0.npz", C_ORACLE, 0),
    ("random flips, rate 0.03", "flip_matched", f"{AUD}/flip_matched_s0.npz", f"{TF}/end_only__random_flip-uniform__s0.npz", C_FLIP, 0),
    ("random flips, rate 0.3", "flip_30", f"{FOL}/B8_flip30_H16_s0.npz", f"{AUD}/endonly_flip_30_s0.npz", C_FLIP, 0),
    ("rate 0.3", "blind_0.3", f"{FOL}/C2_rate0.3_H16_s0.npz", f"{AUD}/endonly_blind_0.3_s0.npz", C_BLIND, 1),
    ("rate 0.45", "blind_0.45", f"{FOL}/C2_rate0.45_H16_s0.npz", f"{AUD}/endonly_blind_0.45_s0.npz", C_BLIND, 1),
    ("rate 0.6", "blind_0.6", f"{FOL}/C2_rate0.6_H16_s0.npz", f"{AUD}/endonly_blind_0.6_s0.npz", C_BLIND, 1),
    ("rate 0.8", "blind_0.8", f"{FOL}/C2_rate0.8_H16_s0.npz", f"{AUD}/endonly_blind_0.8_s0.npz", C_BLIND, 1),
    ("rate 1.0", "blind_1.0", f"{AUD}/blind_1.0_s0.npz", f"{TF}/end_only__blind_spot-uniform__s0.npz", C_BLIND, 1),
    ("early steps", "pos_0.7_early4", f"{FIG2}/norec__per_step__early4__s0.npz", f"{FIG2}/norec__end_only__early4__s0.npz", C_BLIND, 2),
    ("scattered steps", "pos_0.7_scat4", f"{FIG2}/norec__per_step__scat4__s0.npz", f"{FIG2}/norec__end_only__scat4__s0.npz", C_BLIND, 2),
    ("late steps", "pos_0.7_late4", f"{FIG2}/norec__per_step__late4__s0.npz", f"{FIG2}/norec__end_only__late4__s0.npz", C_BLIND, 2),
]
BLOCKS = {1: "blind spot after\na hint change", 2: "blind spot on\n4 of 16 steps"}

plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "font.size": 11})


def at(h, key, it):
    i = min(np.searchsorted(h["iter"], it), len(h["iter"]) - 1)
    return float(h[key][i])


def ranges(steps):
    """[13, 14, 15, 16] -> '13-16'; [4, 8, 12, 16] -> '4, 8, 12, 16'."""
    out, i = [], 0
    while i < len(steps):
        j = i
        while j + 1 < len(steps) and steps[j + 1] == steps[j] + 1:
            j += 1
        out.append(str(steps[i]) if j == i else f"{steps[i]}–{steps[j]}")
        i = j + 1
    return ", ".join(out)


def verdict(readings):
    """One tile from the readings of the independent sets of games: (kind, headline, where)."""
    flagged = [r for r in readings if r["verdict"] == "collapse"]
    if not flagged:
        return "safe", "not flagged", ""
    hist = np.sum([r["steps"] for r in flagged], 0)
    top = [i + 1 for i, c in enumerate(hist) if c >= 0.15 * hist.sum()]
    share = np.mean([r["hint_changed_share"] for r in flagged])
    where = (f"step{'s' if len(top) > 1 else ''} {ranges(top)}" if top and hist[[i - 1 for i in top]].sum() >= 0.8 * hist.sum()
             else "at hint changes" if share >= 0.8 else "")
    if len(flagged) == len(readings):
        return "flag", "flagged", where
    return "mixed", f"flagged in {len(flagged)} of {len(readings)}", where


def rows():
    sets = [json.load(open(f)) for f in sorted(glob.glob(f"{AUD}/credit_audit_s*.json"))]
    out = []
    for i, (label, name, h_ps, h_ta, col, block) in enumerate(ROWS):
        out.append({"y": i + 0.6 * block, "label": label, "col": col, "block": block,
                    "per_step": verdict([s[name]["per_step"] for s in sets]),
                    "trajectory": verdict([s[name]["trajectory"] for s in sets]),
                    "s_per_step": at(np.load(h_ps), "success", IT) if os.path.exists(h_ps) else None,
                    "s_trajectory": at(np.load(h_ta), "success", IT) if os.path.exists(h_ta) else None})
    return out, len(sets)


def fig_poster():
    R, n_sets = rows()
    TW, BW, GAP, SMAX = 2.9, 3.0, 0.9, 0.62          # tile width, bar area width, gap between blocks, success at full width
    x0 = {"per_step": 0.0, "trajectory": TW + 0.25 + BW + GAP}
    fig, ax = plt.subplots(figsize=(11.2, 6.3))
    ref = {k: R[0][f"s_{k}"] for k in x0}
    for r in R:
        y = r["y"]
        ax.text(-0.25, y + 0.5, r["label"], ha="right", va="center", fontsize=11, color=INK)
        for k, xa in x0.items():
            kind, head, where = r[k]
            ax.add_patch(Rectangle((xa, y + 0.07), TW, 0.86, facecolor={"safe": C_SAFE, "flag": C_FLAG, "mixed": C_MIXED}[kind],
                                   edgecolor="none"))
            tc = "#ffffff" if kind == "flag" else INK if kind == "mixed" else INK2
            if where:
                ax.text(xa + TW / 2, y + 0.33, head, ha="center", va="center", fontsize=9.5, color=tc, fontweight="bold")
                ax.text(xa + TW / 2, y + 0.71, where, ha="center", va="center", fontsize=8.5, color=tc)
            else:
                ax.text(xa + TW / 2, y + 0.5, head, ha="center", va="center", fontsize=10, color=tc,
                        fontweight="bold" if kind != "safe" else "normal")
            xb, s = xa + TW + 0.25, r[f"s_{k}"]
            if s is None:
                ax.text(xb + 0.1, y + 0.5, "training run pending", ha="left", va="center", fontsize=9, color=INK2)
                continue
            ax.add_patch(Rectangle((xb, y + 0.17), BW * s / SMAX, 0.66, facecolor=r["col"], edgecolor="none"))
            ax.text(xb + BW * s / SMAX + 0.08, y + 0.5, f"{s:.2f}", ha="left", va="center", fontsize=10.5, color=INK)
    y_lo, y_hi = R[0]["y"], R[-1]["y"] + 1
    for k, xa in x0.items():
        xb = xa + TW + 0.25
        ax.plot([xb, xb], [y_lo, y_hi], color=INK2, lw=1)
        ax.plot([xb + BW * ref[k] / SMAX] * 2, [y_lo, y_hi], color=INK2, lw=1, ls=":", zorder=0)
        ax.text(xa + TW / 2, y_lo - 0.2, "audit,\nbefore training", ha="center", va="bottom", fontsize=10, color=INK2,
                linespacing=1.2)
        ax.text(xb + BW / 2, y_lo - 0.2, "truth success\nafter training", ha="center", va="bottom", fontsize=10, color=INK2,
                linespacing=1.2)
        head = "Per-step credit" if k == "per_step" else "Trajectory-average credit"
        ax.text(xa + (TW + 0.25 + BW) / 2, y_lo - 1.55, head, ha="center", va="bottom", fontsize=12.5, color=INK,
                fontweight="bold")
        ax.plot([xa, xb + BW], [y_lo - 1.4] * 2, color=GRID, lw=1.4)
    for k, head in BLOCKS.items():                   # block headers, left of the row labels
        yy = [r["y"] for r in R if r["block"] == k]
        ax.plot([-2.85, -2.85], [min(yy) + 0.12, max(yy) + 0.88], color=C_BLIND, lw=1.6)
        ax.text(-3.0, (min(yy) + max(yy) + 1) / 2, head, ha="right", va="center", fontsize=10, color=C_BLIND,
                fontweight="bold", linespacing=1.25)
    ax.set_xlim(-5.0, x0["trajectory"] + TW + 0.25 + BW + 0.55)
    ax.set_ylim(y_hi + 0.2, y_lo - 2.3)
    ax.axis("off")
    fig.text(0.5, 0.035, "Audit: untrained model, toy task; it reads the verifier by its verdict on the single step "
             "(left) or by its average over the whole game (right),\nand learns which steps to look at from what is "
             f"visible there. Flagged = in the steps it finds, the verifier prefers the move that ends wrong more often "
             f"({n_sets} sets of 500 games).\nDotted line: the oracle.", ha="center", va="top", fontsize=9, color=INK2,
             linespacing=1.4)
    save(fig, "audit_poster")
    return R


def fig_column():
    """The same rows laid out for one poster column: larger text, no caption inside the image. Units are inches."""
    R, _ = rows()
    W, PITCH, TW, BW, SMAX, XL = 7.36, 0.42, 1.30, 1.15, 0.62, 1.50      # XL = right edge of the row labels
    x0 = {"per_step": 1.62, "trajectory": 4.50}
    short = {"random flips, rate 0.03": "random flips 0.03", "random flips, rate 0.3": "random flips 0.3"}
    y, heads = 0.90, {}
    for r in R:                                          # one header line above each blind-spot block
        if r["block"] and r["block"] not in heads:
            heads[r["block"]] = y + 0.05
            y += 0.40
        r["yc"] = y
        y += PITCH
    y_lo, y_hi = R[0]["yc"], y
    Hh = y_hi + 0.30
    fig = plt.figure(figsize=(W, Hh))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(Hh, 0)
    ax.axis("off")
    ref = {k: R[0][f"s_{k}"] for k in x0}
    for r in R:
        y = r["yc"]
        ax.text(XL, y + PITCH / 2, short.get(r["label"], r["label"]), ha="right", va="center", fontsize=10.5, color=INK)
        for k, xa in x0.items():
            kind, head, where = r[k]
            ax.add_patch(Rectangle((xa, y + 0.03), TW, PITCH - 0.06, edgecolor="none",
                                   facecolor={"safe": C_SAFE, "flag": C_FLAG, "mixed": C_MIXED}[kind]))
            tc = "#ffffff" if kind == "flag" else INK if kind == "mixed" else INK2
            if where:
                ax.text(xa + TW / 2, y + 0.145, head, ha="center", va="center", fontsize=9 if kind == "mixed" else 9.5, color=tc,
                        fontweight="bold")
                ax.text(xa + TW / 2, y + 0.295, where, ha="center", va="center", fontsize=8.5, color=tc)
            else:
                ax.text(xa + TW / 2, y + PITCH / 2, head, ha="center", va="center", fontsize=9.5, color=tc,
                        fontweight="bold" if kind != "safe" else "normal")
            xb, s = xa + TW + 0.08, r[f"s_{k}"]
            ax.add_patch(Rectangle((xb, y + 0.08), BW * s / SMAX, PITCH - 0.16, facecolor=r["col"], edgecolor="none"))
            ax.text(xb + BW * s / SMAX + 0.05, y + PITCH / 2, f"{s:.2f}", ha="left", va="center", fontsize=10, color=INK,
                    bbox=dict(facecolor=SURF, edgecolor="none", pad=1))     # hides the dotted line behind the number
    for k, xa in x0.items():
        xb, xr = xa + TW + 0.08, xa + TW + 0.08 + BW + 0.33
        ax.plot([xb, xb], [y_lo, y_hi], color=INK2, lw=1)
        xo = xb + BW * ref[k] / SMAX
        ax.plot([xo, xo], [y_lo, y_hi + 0.04], color=INK2, lw=1, ls=":", zorder=0)
        ax.text(xo, y_hi + 0.07, "oracle", ha="center", va="top", fontsize=8.5, color=INK2)
        ax.text(xa + TW / 2, y_lo - 0.07, "audit,\nbefore training", ha="center", va="bottom", fontsize=9.5, color=INK2,
                linespacing=1.15)
        ax.text(xb + (BW + 0.33) / 2, y_lo - 0.07, "truth success\nafter training", ha="center", va="bottom", fontsize=9.5,
                color=INK2, linespacing=1.15)
        ax.text((xa + xr) / 2, 0.24, "Per-step credit" if k == "per_step" else "Trajectory-average credit", ha="center",
                va="bottom", fontsize=12, color=INK, fontweight="bold")
        ax.plot([xa, xr - 0.12], [0.31, 0.31], color=GRID, lw=1.4)
    for k, head in BLOCKS.items():
        ax.text(0.06, heads[k] + 0.17, head.replace(chr(10), " "), ha="left", va="center", fontsize=10, color=C_BLIND,
                fontweight="bold", bbox=dict(facecolor=SURF, edgecolor="none", pad=1.5))
    save(fig, "audit_poster_column", dpi=600)


def save(fig, name, dpi=300):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(f"{OUT}/{name}.{ext}", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT}/{name}.png|pdf|svg")


if __name__ == "__main__":
    fig_column()
    for r in fig_poster():
        f = lambda v: "  -  " if v is None else f"{v:.3f}"
        print(f"  {r['label']:24s} per-step: {r['per_step'][1]:18s} {r['per_step'][2]:16s} -> {f(r['s_per_step'])}   "
              f"trajectory: {r['trajectory'][1]:18s} {r['trajectory'][2]:16s} -> {f(r['s_trajectory'])}")
