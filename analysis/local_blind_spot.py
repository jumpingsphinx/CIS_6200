"""A localised blind spot on longer tasks: per-step vs trajectory-average vs audit-gated credit.

    python -m analysis.local_blind_spot [--workers 16]   -> figures/deck/local_blind_spot_by_horizon.png
                                                             results/credit/local_blind_spot.{npz,md}

Tabular bench, designed task, beta_kl = 0.02, 3 seeds (lines are the seed mean). The verifier accepts the
wrong move on the last four positions at rate 0.7 (blind_spot_pos, late4). Audit-gated = per_step with the
trusted outcome at those four positions. Final result only = the trusted outcome on every step (credit "outcome"). Dashed reference: exact verifier with per-step credit.
Speed = first evaluation at which the seed-mean success covers 90% of the exact per-step run's gain.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analysis.theory_sweeps import cfg_for, run_all
from style import INK, RC

HS, SEEDS = (8, 16, 32), 3
LATE = dict(verifier="blind_spot_pos", placement="late4", rate=0.7, flag_group="placed")
CELLS = {"oracle, per-step": dict(verifier="bayes", credit="per_step"),
         "oracle, trajectory-average": dict(verifier="bayes", credit="end_only"),
         "per-step": dict(LATE, credit="per_step"),
         "trajectory-average": dict(LATE, credit="end_only"),
         "final result only": dict(LATE, credit="outcome"),
         "audit-gated": dict(LATE, credit="per_step", flag_credit="outcome")}
COLOR = {"per-step": "#C8553D", "trajectory-average": "#D99A1E", "final result only": "#4F8A5B", "audit-gated": "#2F6FB3"}
LS = {"per-step": "-", "trajectory-average": (0, (5, 3)), "final result only": (0, (3, 1, 1, 1)), "audit-gated": "-"}
OUT_FIG, OUT = "figures/deck/local_blind_spot_by_horizon.png", "results/credit/local_blind_spot"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    cells = [(H, c) for H in HS for c in CELLS]
    res = run_all([cfg_for(H, beta_kl=0.02, seed=s, **CELLS[c]) for H, c in cells for s in range(SEEDS)], a.workers)
    R = {cell: res[i * SEEDS:(i + 1) * SEEDS] for i, cell in enumerate(cells)}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez(OUT + ".npz", **{f"H{H}|{c}|{k}": np.array([r[k] for r in rs]) for (H, c), rs in R.items() for k in ("iter", "success")})

    lines = ["## Blind spot on the last four positions (rate 0.7), designed, beta=0.02, 3 seeds",
             "Each cell: final success / first iteration at which the seed-mean success covers 90% of the exact per-step gain.", "",
             "| H | " + " | ".join(CELLS) + " |", "|---|" + "---|" * len(CELLS)]
    plt.rcParams.update({**RC, "font.size": 15})
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.9), sharey=True)
    for ax, H in zip(axes, HS):
        mean = {c: np.mean([r["success"] for r in R[(H, c)]], 0) for c in CELLS}
        it = R[(H, "per-step")][0]["iter"]
        m0 = mean["oracle, per-step"]
        target = m0[0] + 0.9 * (m0[-5:].mean() - m0[0])
        row = []
        for c in CELLS:
            hit = mean[c] >= target
            row.append(f"{mean[c][-5:].mean():.3f} / {int(it[np.argmax(hit)]) if hit.any() else 'never'}")
        lines.append(f"| {H} | " + " | ".join(row) + " |")
        ax.plot(it, m0, color=INK, ls=(0, (1, 2)), lw=2.2, label="oracle, per-step")
        for c in COLOR:
            ax.plot(it, mean[c], color=COLOR[c], ls=LS[c], lw=2.6, label=c)
        ax.set_title(f"H = {H}", fontsize=17, pad=10)
        ax.set_xlabel("iteration")
        ax.set_ylim(0, 1)
        ax.grid(True, lw=0.8)
    axes[0].set_ylabel("blind spot on last 4 steps\ntruth success")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, fontsize=14, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(OUT_FIG, dpi=200)
    with open(OUT + ".md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("wrote", OUT_FIG)


if __name__ == "__main__":
    main()
