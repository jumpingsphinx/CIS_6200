"""Tabular GRPO bench: same task, verifiers and credit as the transformer track, but the
policy is a table, so any disagreement later is attributable to the neural policy.

Policy: softmax logits theta[t, ctx, k], ctx = filter-switch indicator at t (a function of
the hints, so observable), k = per-step kind:
  0 FOLLOW  apply the offered swap of the filter's mode call to the agent's OWN previous
            arrangement (errors persist: non-commuting swaps can't be undone later)
  1 OTHER   apply the other offered swap (mode confusion; the blind spot's kind)
  2 STALE   leave the arrangement unchanged
GRPO: G rollouts per prompt, group-normalized advantage, no critic, exact tabular KL to the
frozen base policy. One on-policy step per batch, so the PPO ratio is 1 and the clip never
binds; that is what makes this replicator dynamics plus finite-group sampling noise.

Credit:
  end_only  R = mean_t verdict_t, normalized within the group, same number on every step.
  per_step  A_t = verdict_t normalized within the group at step t.
"""
import argparse
from dataclasses import dataclass, replace

import numpy as np

from task import apply_actions, task_config
from verifiers import aggregate_error, make_pool, placement_profile, verdicts

N_KINDS = 3
BASE = (0.80, 0.10, 0.10)


@dataclass
class BenchConfig:
    H: int = 8
    task: str = "designed"     # task.TASKS key
    verifier: str = "bayes"
    placement: str = "uniform"
    rate: float = 0.0          # e_t on the placed positions
    credit: str = "per_step"
    G: int = 8
    B: int = 32
    iters: int = 400
    lr: float = 4.0
    beta_kl: float = 0.02
    base: tuple = BASE
    n_pool: int = 4000
    n_eval: int = 2000
    eval_every: int = 10
    seed: int = 0


def softmax(z):
    z = z - z.max(-1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(-1, keepdims=True)


def error_profile(cfg, pool, idx):
    margin = pool.margin[idx] if cfg.placement == "thin" else None
    return placement_profile(cfg.placement, cfg.H, cfg.rate, margin=margin)


def rollout(theta, pool, idx, G, rng):
    """Sample kinds [B, G, H] and the resulting arrangements [B, G, H]."""
    B, H = len(idx), theta.shape[0]
    ctx = pool.switch[idx].astype(int)
    p = softmax(theta)[np.arange(H), ctx]                        # [B, H, K]
    u = rng.random((B, G, H))
    k = (u[..., None] > np.cumsum(p, -1)[:, None, :, :-1]).sum(-1)
    m = pool.map_m[idx][:, None, :]
    actions = np.where(k == 0, m, np.where(k == 1, 1 - m, 2))
    offers = np.broadcast_to(pool.offers[idx][:, None], (B, G, H, 2))
    return k, apply_actions(offers, actions, resync=pool.reveal[idx][:, None, :]), ctx, p


def advantages(v, credit, eps=1e-6):
    if credit == "end_only":
        R = v.mean(-1)
        A = (R - R.mean(1, keepdims=True)) / (R.std(1, keepdims=True) + eps)
        return np.broadcast_to(A[..., None], v.shape)
    if credit == "per_step":
        return (v - v.mean(1, keepdims=True)) / (v.std(1, keepdims=True) + eps)
    raise ValueError(credit)


def grpo_grad(theta, log_ref, k, ctx, p, A):
    """Gradient ascent direction on theta of mean-token [A log pi - beta KL] (KL part
    returned separately so beta stays outside)."""
    B, G, H = k.shape
    n_tok = B * G * H
    tt = np.broadcast_to(np.arange(H), (B, G, H))
    cc = np.broadcast_to(ctx[:, None, :], (B, G, H))
    onehot = np.eye(N_KINDS)[k]
    pg = np.zeros_like(theta)
    np.add.at(pg, (tt, cc), A[..., None] * (onehot - p[:, None]))
    pg /= n_tok
    # exact KL(pi || ref) per context, weighted by the share of tokens in that context
    w = np.zeros(theta.shape[:2])
    np.add.at(w, (np.broadcast_to(np.arange(H), (B, H)), ctx), 1.0 / (B * H))
    pi = softmax(theta)
    logpi = np.log(pi)
    kl = (pi * (logpi - log_ref)).sum(-1, keepdims=True)
    klgrad = w[..., None] * pi * (logpi - log_ref - kl)
    return pg, klgrad


def evaluate(theta, pool, idx, rng):
    _, cands, _, _ = rollout(theta, pool, idx, 1, rng)
    truth = pool.states[idx][:, None]
    correct = cands == truth
    return correct[..., -1].mean(), correct.mean()


def run(cfg: BenchConfig):
    rng = np.random.default_rng(cfg.seed)
    tcfg = task_config(cfg.task, cfg.H)
    pool = make_pool(tcfg, cfg.n_pool, rng)
    eval_pool = make_pool(tcfg, cfg.n_eval, rng)
    eval_idx = np.arange(cfg.n_eval)
    log_ref = np.log(np.broadcast_to(np.array(cfg.base), (cfg.H, 2, N_KINDS)))
    theta = log_ref.copy()
    hist = {k: [] for k in ("iter", "success", "step_acc", "pi_other_switch",
                            "pi_follow_stable", "verr", "kl", "theta")}
    verr = []
    for it in range(cfg.iters + 1):
        idx = rng.integers(cfg.n_pool, size=cfg.B)
        k, cands, ctx, p = rollout(theta, pool, idx, cfg.G, rng)
        v = verdicts(cfg.verifier, pool, idx, cands, error_profile(cfg, pool, idx), rng)
        verr.append(aggregate_error(v, verdicts("bayes", pool, idx, cands, 0.0, rng)))
        if it % cfg.eval_every == 0:
            s, a = evaluate(theta, eval_pool, eval_idx, rng)
            pi = softmax(theta)
            hist["iter"].append(it)
            hist["success"].append(s)
            hist["step_acc"].append(a)
            hist["pi_other_switch"].append(pi[1:, 1, 1].mean())
            hist["pi_follow_stable"].append(pi[:, 0, 0].mean())
            hist["verr"].append(np.mean(verr))
            hist["kl"].append(float((pi * (np.log(pi) - log_ref)).sum(-1).mean()))
            hist["theta"].append(theta.copy())
            verr = []
        if it == cfg.iters:
            break
        pg, klgrad = grpo_grad(theta, log_ref, k, ctx, p, advantages(v, cfg.credit))
        theta = theta + cfg.lr * (pg - cfg.beta_kl * klgrad)
    return {k: np.array(v) for k, v in hist.items()}, theta


def base_aggregate_error(cfg: BenchConfig, n=4000, G=8):
    """Aggregate error vs bayes of cfg's verifier on BASE-policy rollouts."""
    rng = np.random.default_rng(10_000 + cfg.seed)
    tcfg = task_config(cfg.task, cfg.H)
    pool = make_pool(tcfg, n, rng)
    idx = np.arange(n)
    theta = np.log(np.broadcast_to(np.array(cfg.base), (cfg.H, 2, N_KINDS)))
    _, cands, _, _ = rollout(theta, pool, idx, G, rng)
    v = verdicts(cfg.verifier, pool, idx, cands, error_profile(cfg, pool, idx), rng)
    return aggregate_error(v, verdicts("bayes", pool, idx, cands, 0.0, rng)), pool


def matched_flip(cfg: BenchConfig, target_err, placement):
    """random_flip config with `placement` whose aggregate error on base rollouts is target."""
    # a flip disagrees with bayes w.p. exactly e_t, so rate = target / placed fraction
    tcfg = task_config(cfg.task, cfg.H)
    margin = make_pool(tcfg, 4000, np.random.default_rng(0)).margin if placement == "thin" else None
    placed = placement_profile(placement, cfg.H, 1.0, margin=margin).mean()
    return replace(cfg, verifier="random_flip", placement=placement,
                   rate=min(1.0, target_err / placed))


def signature_conditions(base: BenchConfig):
    """bayes, lagging blind spot (always lags), and random_flip matched to its aggregate
    error on base rollouts; plus early/late placements of each. name -> (cfg, base_err)."""
    conds = {"bayes": (replace(base, verifier="bayes"), 0.0)}
    for pl in ("uniform", "early", "late"):
        bs = replace(base, verifier="blind_spot", placement=pl, rate=1.0)
        err, _ = base_aggregate_error(bs)
        flip = matched_flip(base, err, pl)
        conds[f"blind_spot/{pl}"] = (bs, err)
        conds[f"random_flip/{pl}"] = (flip, base_aggregate_error(flip)[0])
    return conds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--H", type=int, default=8)
    ap.add_argument("--iters", type=int, default=400)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--task", default="designed")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    import plots

    base = BenchConfig(H=args.H, iters=args.iters, task=args.task)
    results = {}
    for credit in ("end_only", "per_step"):
        for name, (c, err) in signature_conditions(replace(base, credit=credit)).items():
            runs = [run(replace(c, seed=s))[0] for s in range(args.seeds)]
            results[(credit, name)] = runs
            m = np.stack([r["success"] for r in runs]).mean(0)
            print(f"{credit:9s} {name:20s} rate={c.rate:.3f} base_err={err:.4f}"
                  f"  success start {m[0]:.3f} peak {m.max():.3f} end {m[-1]:.3f}"
                  f"  pi(other|switch) end {np.mean([r['pi_other_switch'][-1] for r in runs]):.3f}")
    plots.bench_curves(results, args.out or f"results/{args.task}/bench_H{args.H}")


if __name__ == "__main__":
    main()
