"""Theory prediction from an audited sample of base-model outputs, overlaid on training.

Inputs, all measured on BASE-model rollouts before any training (the paper's audit):
  p0[k, m]    share of kind m (FOLLOW / OTHER / STALE) at context k (stable / filter-switch step)
  a[v][k, m]  acceptance of kind m at context k by verifier v, on rollouts still on the
              filter's track (off-track rollouts are rejected whatever they do)
Model: the paper's per-position model (Appendix D): at every position t and context k a copy
of the replicator flow (eq. 1) runs at its own clock,
  dp_{t,k,m}/dtau = f_{t,k} S_{t,k} kappa(g_{t,k}) p_{t,k,m} (a_{k,m} - abar_{t,k}),
  abar_{t,k} = sum_m p_{t,k,m} a_{k,m}
  f_{t,k} = share of episodes in context k at position t; S_{t,k} = on-track share there
  (product of FOLLOW shares at earlier positions, averaged over held-out episodes);
  kappa(g) = 1 / sqrt(g (1 - g)) is GRPO's clock (paper Table 1), with g = S_{t,k} abar_{t,k} the
  group's acceptance rate (off-track rollouts are rejected).
Positions are independent copies, as in the tabular bench; the transformer shares parameters
across positions, so it is not expected to follow the timing.
Readout: truth success of the policy whose kind probabilities are p[k, :], simulated on held-out
episodes. One free constant per learner, tau -> iterations, fitted on that learner's bayes curve
only and then used unchanged for blind_spot and random_flip.

  python -m analysis.theory_overlay --H 16
"""
import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import grpo
from bench import rollout
from model import generate
from task import prev_arrangement, task_config
from teacher import policy_kinds
from verifiers import make_pool, verdicts

KINDS = ("follow", "other", "stale")
VERIFIERS = ("bayes", "blind_spot", "random_flip")
COLORS = {"bayes": "k", "blind_spot": "C3", "random_flip": "C0"}


def audit(H, task, n=2000, G=8, seed=11):
    """p0 [2, 3] and acceptance a[v] [2, 3] from base-model rollouts (CPU, no training)."""
    dev = torch.device("cpu")
    policy, tcfg = grpo.load_base(f"checkpoints/{task}/base_H{H}.pt", dev)
    rng = np.random.default_rng(seed)
    pool = make_pool(tcfg, n, rng)
    idx = np.arange(n)
    _, arrs = generate(policy, pool.offers, pool.hints, G, torch.Generator().manual_seed(seed), reveal=pool.reveal)
    kinds = policy_kinds(pool, idx, arrs)
    ctx = np.broadcast_to(pool.switch[:, None], arrs.shape).astype(int)
    on = prev_arrangement(arrs, pool.reveal[:, None]) == prev_arrangement(pool.map_a, pool.reveal)[:, None]
    flip_rate = json.load(open(f"results/{task}/tf_H{H}/meta.json"))["blind_err"]
    rate = {"bayes": 0.0, "blind_spot": 1.0, "random_flip": flip_rate}
    p0 = np.array([[np.mean(kinds[ctx == k] == m) for m in range(3)] for k in range(2)])
    p0 /= p0.sum(1, keepdims=True)
    acc = {}
    for v in VERIFIERS:
        ver = verdicts(v, pool, idx, arrs, rate[v], rng)
        acc[v] = np.array([[ver[(ctx == k) & on & (kinds == m)].mean() for m in range(3)] for k in range(2)])
    w = np.array([np.mean(pool.switch[:, 1:] == k) for k in range(2)])
    return dict(p0=p0, acc=acc, w=w, flip_rate=flip_rate, tcfg=tcfg)


def flow(p0, a, pool, taus, dtau=0.01):
    """Integrate the per-position replicator; return kind shares [len(taus), H, 2, 3]."""
    ctx = pool.switch.astype(int)                                       # [N, H]
    N, H = ctx.shape
    freq = np.stack([np.mean(ctx == k, 0) for k in range(2)], 1)        # [H, 2]
    p = np.broadcast_to(p0, (H, 2, 3)).copy()
    tau, out, j = 0.0, [], 0
    while j < len(taus):
        if tau >= taus[j] - 1e-12:
            out.append(p.copy())
            j += 1
            continue
        pf = p[np.arange(H), ctx, 0]                                    # [N, H] FOLLOW share
        surv = np.concatenate([np.ones((N, 1)), np.cumprod(pf[:, :-1], 1)], 1)
        S = np.stack([np.where(ctx == k, surv, 0).sum(0) / np.maximum((ctx == k).sum(0), 1)
                      for k in range(2)], 1)                            # [H, 2]
        abar = (p * a).sum(-1)                                          # [H, 2]
        g = np.clip(S * abar, 0.02, 0.98)
        clock = freq * S / np.sqrt(g * (1 - g))
        p = p + dtau * clock[..., None] * p * (a - abar[..., None])
        p = np.clip(p, 1e-9, None)
        p /= p.sum(-1, keepdims=True)
        tau += dtau
    return np.array(out)


def readout(shares, pool, rng, G=16):
    """Truth success of the policy with kind probabilities shares[t, k, :], per tau."""
    idx = np.arange(len(pool.switch))
    succ = []
    for p in shares:
        theta = np.log(p)
        _, cands, _, _ = rollout(theta, pool, idx, G, rng)
        succ.append(np.mean(cands[..., -1] == pool.states[idx][:, None, -1]))
    return np.array(succ)


def observed(pattern):
    runs = [np.load(f) for f in sorted(glob.glob(pattern))]
    return runs[0]["iter"], np.mean([r["success"] for r in runs], 0)


def fit_scale(taus, pred, iters, obs):
    """Iterations per unit of tau, by least squares over a log grid."""
    best = None
    for alpha in np.geomspace(1, 1e5, 400):
        err = np.mean((np.interp(iters / alpha, taus, pred) - obs) ** 2)
        if best is None or err < best[1]:
            best = (alpha, err)
    return best[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--H", type=int, default=16)
    ap.add_argument("--task", default="designed")
    ap.add_argument("--tau_max", type=float, default=150.0)
    args = ap.parse_args()
    H, task = args.H, args.task
    au = audit(H, task)
    print(f"audit (base model, H={H}): FOLLOW/OTHER/STALE shares stable {np.round(au['p0'][0], 3)}, "
          f"switch {np.round(au['p0'][1], 3)}; step share stable/switch {np.round(au['w'], 3)}")
    for v in VERIFIERS:
        print(f"  acceptance on track, {v:11s} stable {np.round(au['acc'][v][0], 3)}  switch {np.round(au['acc'][v][1], 3)}")
    rng = np.random.default_rng(0)
    pool = make_pool(au["tcfg"], 2000, rng)
    taus = np.linspace(0, args.tau_max, 151)
    pred = {v: readout(flow(au["p0"], au["acc"][v], pool, taus), pool, rng) for v in VERIFIERS}

    learners = {"transformer": f"results/{task}/tf_H{H}/per_step__{{}}__s*.npz",
                "tabular bench": None}
    bench_file = f"results/{task}/sweep_H_curves_H{H}.npz"
    obs, scale = {}, {}
    it, y = observed(learners["transformer"].format("bayes"))
    scale["transformer"] = fit_scale(taus, pred["bayes"], it, y)
    obs["transformer"] = {v: observed(learners["transformer"].format(v + ("-uniform" if v != "bayes" else "")))
                          for v in VERIFIERS}
    if os.path.exists(bench_file):
        b = np.load(bench_file)
        obs["tabular bench"] = {v: (b[f"per_step|{v}{'/uniform' if v != 'bayes' else ''}|iter"],
                                    b[f"per_step|{v}{'/uniform' if v != 'bayes' else ''}|success"].mean(0))
                                for v in VERIFIERS}
        scale["tabular bench"] = fit_scale(taus, pred["bayes"], *obs["tabular bench"]["bayes"])
    print("fitted iterations per unit tau:", {k: round(v, 1) for k, v in scale.items()})

    fig, axes = plt.subplots(1, len(obs), figsize=(6 * len(obs), 4), squeeze=False)
    for ax, (learner, curves) in zip(axes[0], obs.items()):
        for v in VERIFIERS:
            it, y = curves[v]
            ax.plot(it / scale[learner], y, color=COLORS[v], lw=2, label=f"{v} (observed)")
            ax.plot(taus, pred[v], color=COLORS[v], ls="--", lw=1.2, label=f"{v} (predicted from audit)")
        ax.set_title(f"{learner}, H={H}, per-step credit")
        ax.set_xlabel(f"replicator time  (1 unit = {scale[learner]:.0f} iterations)")
        ax.set_xlim(0, max(it.max() / scale[learner], 1))
    axes[0, 0].set_ylabel("success")
    axes[0, -1].legend(fontsize=7)
    fig.tight_layout()
    out = f"results/{task}/theory_overlay_H{H}"
    fig.savefig(out + ".png", dpi=130)
    np.savez(out + ".npz", taus=taus, **{f"pred_{v}": pred[v] for v in VERIFIERS},
             p0=au["p0"], w=au["w"], **{f"acc_{v}": au["acc"][v] for v in VERIFIERS})
    for learner, curves in obs.items():
        for v in VERIFIERS:
            it, y = curves[v]
            pv = np.interp(it / scale[learner], taus, pred[v])
            print(f"  {learner:13s} {v:11s} final observed {y[-5:].mean():.3f}  predicted {pv[-5:].mean():.3f}"
                  f"  peak observed {y.max():.3f} predicted {pv.max():.3f}")
    print(f"wrote {out}.png")


if __name__ == "__main__":
    main()
