"""Truth success during training on the toy task at H = 4, 8, 16, by reward rule.

    python -m analysis.horizon_curves [--workers 16]     -> figures/deck/toy_success_by_horizon.png
                                                             results/credit/horizon_curves.npz

Tabular bench, designed task, beta_kl = 0.02, 3 seeds (lines are the seed mean). Top row: lagging blind
spot (e = 1). Bottom row: exact (oracle) verifier. Three reward rules per panel: per-step,
trajectory-average (end_only) and audit-gated (per_step, trusted outcome at the switch steps).
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analysis.theory_sweeps import cfg_for, run_all
from style import GRID, INK, MUTED, RC

HS, SEEDS = (4, 8, 16), 3
VERIFIERS = {"blind spot": dict(verifier="blind_spot", rate=1.0), "oracle": dict(verifier="bayes")}
CREDITS = {"per-step": dict(credit="per_step"), "trajectory-average": dict(credit="end_only"),
           "audit-gated": dict(credit="per_step", flag_credit="outcome")}
COLOR = {"per-step": "#C8553D", "trajectory-average": "#D99A1E", "audit-gated": "#2F6FB3"}
LS = {"per-step": "-", "trajectory-average": (0, (5, 3)), "audit-gated": "-"}
OUT_FIG, OUT_NPZ = "figures/deck/toy_success_by_horizon.png", "results/credit/horizon_curves.npz"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    cells = [(v, H, c) for v in VERIFIERS for H in HS for c in CREDITS]
    cfgs = [cfg_for(H, beta_kl=0.02, seed=s, **{**VERIFIERS[v], **CREDITS[c]}) for v, H, c in cells for s in range(SEEDS)]
    res = run_all(cfgs, a.workers)
    R = {cell: res[i * SEEDS:(i + 1) * SEEDS] for i, cell in enumerate(cells)}
    os.makedirs(os.path.dirname(OUT_NPZ), exist_ok=True)
    np.savez(OUT_NPZ, **{f"{v}|H{H}|{c}|{k}": np.array([r[k] for r in rs]) for (v, H, c), rs in R.items() for k in ("iter", "success")})

    plt.rcParams.update({**RC, "font.size": 15})
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.6), sharey=True)
    for i, v in enumerate(VERIFIERS):
        for j, H in enumerate(HS):
            ax = axes[i, j]
            for c in CREDITS:
                rs = R[(v, H, c)]
                m = np.mean([r["success"] for r in rs], 0)
                ax.plot(rs[0]["iter"], m, color=COLOR[c], ls=LS[c], lw=2.6, label=c)
                print(f"{v:10s} H={H:2d} {c:19s} final {m[-5:].mean():.3f}")
            ax.set_ylim(0, 1)
            ax.grid(True, lw=0.8)
            if i == 0:
                ax.set_title(f"H = {H}", fontsize=17, pad=10)
            if i == 1:
                ax.set_xlabel("iteration")
            if j == 0:
                ax.set_ylabel(f"{v} verifier\ntruth success")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, fontsize=15, bbox_to_anchor=(0.5, 1.0), title="reward rule:", title_fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    os.makedirs(os.path.dirname(OUT_FIG), exist_ok=True)
    fig.savefig(OUT_FIG, dpi=200)
    print("wrote", OUT_FIG)


if __name__ == "__main__":
    main()
