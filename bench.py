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
  end_only    R = mean_t verdict_t, normalized within the group, same number on every step.
  per_step    A_t = verdict_t normalized within the group at step t.
  end_binary  R = the LAST step's verdict (0/1), same number on every step (the paper's
              binary end verdict; fades like c^H).
  to_go       R_t = sum_{s >= t} gamma^(s-t) verdict_s, normalized within the group at step t
              (reward-to-go; gamma = 0 is per_step).
  future      to_go without the step's own verdict.
  outcome     the trusted end result (final arrangement = truth), same number on every step.
Gating: flag_credit replaces credit at the steps of flag_group (what an audit flagged).
Estimator (the group weight applied to R; Appendix B of the paper): grpo (standardized),
reinforce (raw R), mean_baseline (R - group mean), rloo (R - mean of the others),
maxrl (G R / K, 0 if no success in the group).
Moving blind spot (Appendix D): moving_dwell > 0 makes the blind spot's firing follow a two-state
chain over ITERATIONS with stationary blind fraction moving_frac and mean cycle ~ moving_dwell.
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
    estimator: str = "grpo"
    gamma: float = 1.0         # discount of the later verdicts under to_go / future credit
    flag_credit: str = ""      # credit used at flagged steps instead of `credit` ("" = no gating)
    flag_group: str = "switch"  # which steps are flagged: switch | placed | audit | last (flag_mask)
    moving_dwell: float = 0.0   # 0 = static blind spot
    moving_frac: float = 1.0    # stationary fraction of iterations the blind spot is on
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


def group_weight(R, estimator, eps=1e-6):
    """Weight of each rollout's reward R [B, G, ...] within its group (axis 1)."""
    G = R.shape[1]
    R = R.astype(float)  # verdicts arrive as int8; G * R overflows at G = 128
    if estimator == "grpo":
        return (R - R.mean(1, keepdims=True)) / (R.std(1, keepdims=True) + eps)
    if estimator == "reinforce":
        return R.astype(float)
    if estimator == "mean_baseline":
        return R - R.mean(1, keepdims=True)
    if estimator == "rloo":
        return R - (R.sum(1, keepdims=True) - R) / (G - 1)
    if estimator == "maxrl":
        K = R.sum(1, keepdims=True)     # R may be fractional (end_only: mean verdict), so K in (0, 1)
        return np.where(K > 0, G * R / np.where(K > 0, K, 1.0), 0.0)   # is divided by, not clamped to 1
    raise ValueError(estimator)


def reward_to_go(v, gamma=1.0):
    """R_t = sum_{s >= t} gamma^(s-t) v_s along the last axis."""
    R = np.zeros(v.shape, dtype=float)
    acc = np.zeros(v.shape[:-1])
    for t in reversed(range(v.shape[-1])):
        acc = v[..., t] + gamma * acc
        R[..., t] = acc
    return R


def advantages(v, credit, estimator="grpo", eps=1e-6, gamma=1.0):
    if credit == "to_go":       # own verdict plus the discounted later ones; gamma = 0 is per_step
        return group_weight(reward_to_go(v, gamma), estimator, eps)
    if credit == "future":      # the later verdicts only: the step's own verdict is not trusted
        return group_weight(reward_to_go(v, gamma) - v, estimator, eps)
    if credit == "end_only":
        A = group_weight(v.mean(-1), estimator, eps)
        return np.broadcast_to(A[..., None], v.shape)
    if credit == "end_binary":
        A = group_weight(v[..., -1], estimator, eps)
        return np.broadcast_to(A[..., None], v.shape)
    if credit == "per_step":
        return group_weight(v, estimator, eps)
    raise ValueError(credit)


def flag_mask(cfg, pool, idx):
    """[B, H] bool: the steps of the group an audit flagged. 'switch' = the filter's mode call
    changed (the outcome audit's hint-change group); 'placed' = the positions where the error
    profile is on (the answer key: an audit that located the blind spot exactly)."""
    if cfg.flag_group == "switch":
        return pool.switch[idx]
    if cfg.flag_group == "placed":
        return np.broadcast_to(np.asarray(error_profile(cfg, pool, idx)) > 0, (len(idx), cfg.H))
    if cfg.flag_group == "audit":       # the group the audit's own network learned; cfg.flag_net is written by analysis/audit_gate.py
        from analysis.audit_gate import group
        return group(cfg.flag_net, pool)[idx]
    if cfg.flag_group == "last":        # the last step only: no verdict follows it, so trajectory-average credit cannot correct it
        return np.broadcast_to(np.arange(cfg.H) == cfg.H - 1, (len(idx), cfg.H))
    raise ValueError(cfg.flag_group)


def credit_advantages(cfg, v, pool, idx, cands):
    """cfg.credit everywhere; at flagged steps cfg.flag_credit instead (if set). 'outcome' is the
    trusted end result (final arrangement equals the truth), the same number on every step."""
    def adv(credit):
        if credit == "outcome":
            ok = cands[..., -1] == pool.states[idx][:, None, -1]
            return np.broadcast_to(group_weight(ok, cfg.estimator)[..., None], v.shape)
        return advantages(v, credit, cfg.estimator, gamma=cfg.gamma)
    A = adv(cfg.credit)
    if cfg.flag_credit:
        A = np.where(flag_mask(cfg, pool, idx)[:, None, :], adv(cfg.flag_credit), A)
    return A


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
    blind_on = True  # moving blind spot: state of the firing chain (starts on)
    for it in range(cfg.iters + 1):
        idx = rng.integers(cfg.n_pool, size=cfg.B)
        k, cands, ctx, p = rollout(theta, pool, idx, cfg.G, rng)
        e = error_profile(cfg, pool, idx)
        if cfg.moving_dwell > 0:
            if blind_on and rng.random() < (1 - cfg.moving_frac) / cfg.moving_dwell:
                blind_on = False
            elif not blind_on and rng.random() < cfg.moving_frac / cfg.moving_dwell:
                blind_on = True
            if not blind_on:
                e = np.zeros_like(np.asarray(e, dtype=float))
        v = verdicts(cfg.verifier, pool, idx, cands, e, rng)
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
        pg, klgrad = grpo_grad(theta, log_ref, k, ctx, p, credit_advantages(cfg, v, pool, idx, cands))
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
