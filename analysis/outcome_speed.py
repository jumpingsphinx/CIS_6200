"""Outcome-only credit on the toy transformer: how fast the 0/1 final result trains next to the verifier's signals.

    python -m analysis.outcome_speed --run [--seeds 0 1 2]   trains the missing runs -> results/followup/F3_outcome_H16_s*.npz
    python -m analysis.outcome_speed                         -> results/credit/outcome_speed.md, figures/deck/outcome_speed.png

Outcome credit (bench.credit_advantages, credit="outcome"): reward 1 if the final arrangement equals the truth, else 0,
group-normalised and put on every step. It never reads the verifier, so one set of runs stands for every verifier.
Same cell as the other transformer runs: designed, H = 16, 1500 iterations, evaluation every 25, seeds 0-2.
Speed as in analysis/audit_then_train.py: iterations until success covers 50% / 90% of the exact per-step run's gain
over the base model on the same seed, interpolated between evaluations.
"""
import argparse
import os

import numpy as np

from analysis.audit_then_train import SPEED, crossing

FU = "results/followup"
OUTCOME = ("any (not read)", "final result only, 0/1")
CELLS = {**SPEED, OUTCOME: f"{FU}/F3_outcome_H16_s{{}}.npz"}
CURVES = {"per-step, correct checker": (("exact", "per-step"), "#1B2433", "-"),
          "trajectory-average, correct checker": (("exact", "trajectory-average"), "#1B2433", (0, (5, 3))),
          "final result only, 0/1": (OUTCOME, "#4F8A5B", "-")}


def train(seeds):
    import followup
    import grpo
    from pipeline import keep_awake
    os.makedirs(FU, exist_ok=True)
    with keep_awake():
        for s in seeds:   # the verifier only feeds the logged verdict error; the outcome credit does not read it
            followup.job(f"F3_outcome_H16_s{s}", grpo.GRPOConfig(H=16, verifier="bayes", rate=0.0, credit="outcome", iters=1500,
                                                                 eval_every=25, ckpt=followup.CK.format(16), seed=s))


def load(cell, seeds):
    return [np.load(CELLS[cell].format(s)) for s in range(seeds)]


def table(seeds=3):
    gain = [(float(h["success"][0]), float(h["success"][-5:].mean())) for h in load(("exact", "per-step"), seeds)]
    fmt = lambda xs: " / ".join("never" if np.isnan(x) else f"{x:.0f}" for x in xs)
    mean = lambda xs: "never" if np.isnan(xs).any() else f"{np.mean(xs):.0f}"
    lines = [f"## Outcome-only credit next to the verifier's signals (toy transformer, designed, H = 16, 1500 iterations, {seeds} seeds)",
             "Iterations until success covers 50% and 90% of the exact per-step run's gain over the base model on the same seed,",
             "interpolated between evaluations 25 iterations apart. Seeds 0 / 1 / 2, then the mean. The outcome credit is the 0/1",
             "final result on every step; it does not read the verifier, so its row holds for every verifier above it.", "",
             "| verifier | credit | to 50% | mean | to 90% | mean | final success | mean |", "|---|---|---|---|---|---|---|---|"]
    for (ver, credit) in CELLS:
        hs = load((ver, credit), seeds)
        c = {f: [crossing(h, b + f * (e - b)) for h, (b, e) in zip(hs, gain)] for f in (0.5, 0.9)}
        fin = [float(h["success"][-5:].mean()) for h in hs]
        lines.append(f"| {ver} | {credit} | {fmt(c[0.5])} | {mean(c[0.5])} | {fmt(c[0.9])} | {mean(c[0.9])} | "
                     f"{' / '.join(f'{x:.3f}' for x in fin)} | {np.mean(fin):.3f} |")
    os.makedirs("results/credit", exist_ok=True)
    with open("results/credit/outcome_speed.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def figure(seeds=3):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from style import MUTED, RC
    plt.rcParams.update({**RC, "font.family": ["Arial", "DejaVu Sans"], "font.size": 13})
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    ref = load(("exact", "per-step"), seeds)
    base, top = np.mean([h["success"][0] for h in ref]), np.mean([h["success"][-5:].mean() for h in ref])
    ax.axhline(base + 0.9 * (top - base), color=MUTED, lw=0.9, ls=(0, (1, 3)), zorder=1)
    ax.text(1495, base + 0.9 * (top - base) - 0.012, "90% of the per-step gain", ha="right", va="top", fontsize=10.5, color=MUTED)
    for label, (cell, color, ls) in CURVES.items():
        hs = load(cell, seeds)
        for h in hs:
            ax.plot(h["iter"], h["success"], color=color, lw=0.8, alpha=0.25, ls=ls, zorder=2)
        ax.plot(hs[0]["iter"], np.mean([h["success"] for h in hs], 0), color=color, lw=2.4, ls=ls, label=label, zorder=3)
    ax.set_xlabel("Training iteration")
    ax.set_ylabel("Task success")
    ax.set_xlim(0, 1500)
    ax.set_ylim(0, 0.6)
    ax.set_title("Learning speed by reward signal (H = 16)", fontsize=14, fontweight="bold", loc="left", pad=10)
    ax.legend(loc="lower right", fontsize=11, handlelength=2.6)
    os.makedirs("figures/deck", exist_ok=True)
    fig.savefig("figures/deck/outcome_speed.png", dpi=200, bbox_inches="tight")
    print("wrote figures/deck/outcome_speed.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    a = ap.parse_args()
    if a.run:
        train(a.seeds)
    else:
        table()
        figure()
