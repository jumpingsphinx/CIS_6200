"""Why is the per-step blind-spot collapse only partial at H=32?

Hypothesis: the signal that pushes OTHER at a switch step t comes from rollouts still on
the filter's track at t-1 (only they can be accepted by the lagging verifier), and late
positions at long H have few of them.

What moves pi(OTHER | t, switch) is the advantage gap E[A | OTHER] - E[A | FOLLOW] at switch
steps. Split by on-track status at t-1, measured over the first quarter of training:
  net gap ~= on_share * gap_on + (1 - on_share) * gap_off
Result on the rebuild task (see results/diag_partial_collapse.log): on-track rollouts push OTHER hard at every
position, but their share falls from ~1 to ~0.05 by t=31, while off-track rollouts push
mildly the other way (they are rejected either way and take the group baseline; an
off-track FOLLOW occasionally rejoins the filter's track after it revises). The net gap
goes to ~0 at late positions and the KL holds them near base. Note: the share of groups
with any verdict variance is NOT a usable proxy, since a position that has collapsed
stops producing variance.
"""
import os
import sys
from dataclasses import replace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bench import BASE, advantages, rollout, softmax
from bench import run as bench_run
from run import conditions
from task import INIT, task_config
from verifiers import make_pool, verdicts

G = 8


def gap_stats(thetas, pool, rng):
    """Advantage sums/counts at switch steps per (on/off track, kind), per position."""
    n = len(pool.switch)
    idx = np.arange(n)
    prev_map = np.concatenate([np.full((n, 1), INIT), pool.map_a[:, :-1]], -1)
    sums = {key: [0.0, 0.0] for key in [(o, k) for o in ("on", "off") for k in (0, 1)]}
    for th in thetas:
        k, c, _, _ = rollout(th, pool, idx, G, rng)
        A = advantages(verdicts("blind_spot", pool, idx, c, 1.0, rng), "per_step")
        prev_c = np.concatenate([np.full(c.shape[:2] + (1,), INIT), c[..., :-1]], -1)
        on = prev_c == prev_map[:, None]
        sw = np.broadcast_to(pool.switch[:, None], c.shape)
        for name, m in (("on", on), ("off", ~on)):
            for kk in (0, 1):
                sel = sw & m & (k == kk)
                sums[(name, kk)][0] = sums[(name, kk)][0] + np.where(sel, A, 0).sum((0, 1))
                sums[(name, kk)][1] = sums[(name, kk)][1] + sel.sum((0, 1))
    mean = {key: s / np.maximum(c, 1) for key, (s, c) in sums.items()}
    gap_on = mean[("on", 1)] - mean[("on", 0)]
    gap_off = mean[("off", 1)] - mean[("off", 0)]
    n_on = sums[("on", 0)][1] + sums[("on", 1)][1]
    on_share = n_on / np.maximum(n_on + sums[("off", 0)][1] + sums[("off", 1)][1], 1)
    return on_share, gap_on, gap_off, on_share * gap_on + (1 - on_share) * gap_off


def analyse(H, seeds, rng, task):
    cfg = conditions(H, "per_step", task)[0]["blind_spot/uniform"]
    pool = make_pool(task_config(task, H), 2000, rng)
    pis, stats = [], []
    for s in range(seeds):
        hist, theta = bench_run(replace(cfg, seed=s))
        pis.append(softmax(theta)[:, 1, 1])
        stats.append(gap_stats(hist["theta"][: len(hist["theta"]) // 4 + 1], pool, rng))
    return np.mean(pis, 0), [np.mean([s[i] for s in stats], 0) for i in range(4)]


def main(task="original"):
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, H in zip(axes, (8, 32)):
        pi, (on_share, gap_on, gap_off, net) = analyse(H, 3, rng, task)
        t = np.arange(1, H)
        print(f"\nH={H}  (base pi_other = {BASE[1]:.2f}; gaps over first quarter of training)")
        print("   t  on_share   gap_on  gap_off      net  pi_other_final")
        for i in t:
            print(f"  {i:2d}  {on_share[i]:8.3f}  {gap_on[i]:+7.3f}  {gap_off[i]:+7.3f}  {net[i]:+7.3f}"
                  f"  {pi[i]:14.3f}")
        print(f"  corr(net gap, final pi_other) = {np.corrcoef(net[1:], pi[1:])[0, 1]:.3f}")
        ax.plot(t, pi[1:], "C3-o", ms=3, label="final pi(OTHER | t, switch)")
        ax.plot(t, on_share[1:], "C0:", label="on-track share at switch steps")
        ax.plot(t, net[1:], "k--", label="net advantage gap OTHER - FOLLOW")
        ax.axhline(BASE[1], color="0.6", lw=0.8)
        ax.axhline(0, color="0.8", lw=0.6)
        ax.set_title(f"H={H}, per_step, blind_spot")
        ax.set_xlabel("position t")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    out = f"results/{task}/diag_partial_collapse.png"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=120)
    print(f"wrote {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "original")
