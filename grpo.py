"""GRPO on the pretrained transformer.

Same task, verifiers and credit as bench.py (advantages() and verdicts() are imported, not
re-implemented); only the policy class differs. Per iteration:
  sample B prompts x G rollouts -> verdicts [B, G, H] -> group-relative advantage (no
  critic; end_only or per_step) -> ppo_epochs passes of the PPO-clipped surrogate on the
  ARR tokens + beta * exact KL(pi || pi_ref) over the 24 arrangements at every action
  position, pi_ref the frozen base model. The KL term stays: the predicted equilibrium
  share of the blind spot depends on it.

  python grpo.py --verifier blind_spot --credit per_step
  python grpo.py --verifier random_flip --match blind_spot   # rate matched on base rollouts
"""
import argparse
import copy
import os
import time
from dataclasses import dataclass, replace

import numpy as np
import torch

from bench import credit_advantages, error_profile
from model import Policy, device, generate
from task import SWAP_TABLE, prev_arrangement
from teacher import ARR, act_pos, policy_kinds
from verifiers import aggregate_error, make_pool, verdicts


@dataclass
class GRPOConfig:
    H: int = 8
    verifier: str = "bayes"
    placement: str = "uniform"
    rate: float = 0.0
    credit: str = "per_step"
    G: int = 8
    B: int = 32
    iters: int = 300
    lr: float = 3e-5
    beta_kl: float = 0.02
    clip: float = 0.2
    ppo_epochs: int = 2
    n_pool: int = 4000
    n_eval: int = 1000
    eval_every: int = 10
    seed: int = 0
    ckpt: str = "checkpoints/designed/base_H8.pt"
    mask_stable: bool = False   # zero the advantage at non-switch steps (dip-mechanism test)
    mask_switch: bool = False   # zero the advantage at switch steps: does stable-step learning alone drive pi(OTHER|switch) down?
    estimator: str = "grpo"    # group weight: grpo | reinforce | mean_baseline | rloo | maxrl (bench.group_weight)
    gamma: float = 1.0          # discount of the later verdicts under to_go / future credit
    flag_credit: str = ""       # credit at flagged steps instead of `credit` (bench.credit_advantages)
    flag_group: str = "switch"  # switch | placed | audit (the audit's own network, flag_net) | last (the last step only)
    flag_net: str = ""         # flag_group='audit': the network file from analysis/audit_gate.py
    save_every: int = 0       # > 0: save the policy every this many iterations (and at the end) into save_dir
    save_dir: str = ""          # checkpoints land in <save_dir>/it<iteration>.pt, loadable with load_base


def load_base(path, dev):
    ck = torch.load(path, map_location=dev, weights_only=False)
    policy = Policy(ck["model_cfg"]).to(dev)
    policy.load_state_dict(ck["model"])
    return policy, ck["task_cfg"]


def save_policy(policy, tcfg, path):
    """Checkpoint in the same format as the base model (load_base reads it)."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({"model": policy.state_dict(), "model_cfg": policy.cfg, "task_cfg": tcfg}, path)


def action_logp(policy, tok, pos):
    """log pi over the 24 arrangements at each action position [N, H, 24] and the
    log-prob of the action actually taken [N, H]."""
    logp = torch.log_softmax(policy.arr_logits(tok, pos).float(), -1)
    a = tok[:, pos + 1] - ARR
    return logp, logp.gather(-1, a[..., None])[..., 0]


@torch.no_grad()
def evaluate(policy, pool, gen):
    """Truth success / step accuracy and the policy's mass on OTHER at switch steps and on
    FOLLOW at stable steps, all on its own sampled trajectories."""
    idx = np.arange(len(pool.switch))
    tok, arrs = generate(policy, pool.offers, pool.hints, 1, gen, reveal=pool.reveal)
    truth = pool.states[:, None]
    H = pool.cfg.H
    logp, _ = action_logp(policy, tok, act_pos(H))
    p = logp.exp().cpu().numpy()                                   # [N, H, 24]
    # probability the policy puts on each kind's arrangement, given its own prefix
    prev = prev_arrangement(arrs[:, 0], pool.reveal)
    m = pool.map_m
    follow = SWAP_TABLE[prev, np.take_along_axis(pool.offers, m[..., None], -1)[..., 0]]
    other = SWAP_TABLE[prev, np.take_along_axis(pool.offers, (1 - m)[..., None], -1)[..., 0]]
    p_follow = np.take_along_axis(p, follow[..., None], -1)[..., 0]
    p_other = np.take_along_axis(p, other[..., None], -1)[..., 0]
    sw = pool.switch
    kinds = policy_kinds(pool, idx, arrs)
    on = prev == prev_arrangement(pool.map_a, pool.reveal)      # on the filter's track at t
    sw1 = sw.copy()
    sw1[:, 0] = False
    by_pos = np.array([p_other[:, t][sw1[:, t]].mean() if sw1[:, t].any() else np.nan for t in range(H)])
    return dict(success=np.mean(arrs[..., -1] == truth[..., -1]), step_acc=np.mean(arrs == truth),
                pi_other_switch=p_other[:, 1:][sw[:, 1:]].mean(), pi_follow_stable=p_follow[~sw].mean(),
                invalid=np.mean(kinds == 3),
                pi_other_switch_on=p_other[sw1 & on].mean(), pi_other_switch_off=p_other[sw1 & ~on].mean(),
                on_share_switch=on[sw1].mean(), pi_other_switch_pos=by_pos)


def base_blind_error(policy, tcfg, n=1000, G=8, seed=7):
    """Aggregate error vs bayes of the always-lagging blind spot on BASE-model rollouts."""
    rng = np.random.default_rng(seed)
    pool = make_pool(tcfg, n, rng)
    gen = torch.Generator(device=next(policy.parameters()).device).manual_seed(seed)
    _, arrs = generate(policy, pool.offers, pool.hints, G, gen, reveal=pool.reveal)
    idx = np.arange(n)
    return aggregate_error(verdicts("blind_spot", pool, idx, arrs, 1.0, rng),
                           verdicts("bayes", pool, idx, arrs, 0.0, rng))


def run(cfg: GRPOConfig, verbose=True):
    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)
    dev = device()
    policy, tcfg = load_base(cfg.ckpt, dev)
    assert tcfg.H == cfg.H, (tcfg.H, cfg.H)
    ref = copy.deepcopy(policy).eval().requires_grad_(False)
    pool, eval_pool = make_pool(tcfg, cfg.n_pool, rng), make_pool(tcfg, cfg.n_eval, rng)
    gen = torch.Generator(device=dev).manual_seed(cfg.seed)
    opt = torch.optim.Adam(policy.parameters(), lr=cfg.lr)
    pos = act_pos(cfg.H)
    hist = {k: [] for k in ("iter", "success", "step_acc", "pi_other_switch", "pi_follow_stable",
                            "invalid", "verr", "kl", "pi_other_switch_on", "pi_other_switch_off",
                            "on_share_switch", "pi_other_switch_pos")}
    verr, kls, t0 = [], [], time.time()
    for it in range(cfg.iters + 1):
        if it % cfg.eval_every == 0:
            policy.eval()
            ev = evaluate(policy, eval_pool, gen)
            hist["iter"].append(it)
            for k, v in ev.items():
                hist[k].append(v)
            hist["verr"].append(np.mean(verr) if verr else np.nan)
            hist["kl"].append(np.mean(kls) if kls else 0.0)
            verr, kls = [], []
            if verbose:
                print(f"  it {it:4d}  success {ev['success']:.3f}  step_acc {ev['step_acc']:.3f}"
                      f"  pi(other|switch) {ev['pi_other_switch']:.3f}  invalid {ev['invalid']:.3f}"
                      f"  verr {hist['verr'][-1]:.3f}  kl {hist['kl'][-1]:.4f}  {time.time() - t0:.0f}s",
                      flush=True)
        if cfg.save_every > 0 and (it % cfg.save_every == 0 or it == cfg.iters):
            save_policy(policy, tcfg, os.path.join(cfg.save_dir, f"it{it:05d}.pt"))
        if it == cfg.iters:
            break
        idx = rng.integers(cfg.n_pool, size=cfg.B)
        policy.eval()
        tok, arrs = generate(policy, pool.offers[idx], pool.hints[idx], cfg.G, gen, reveal=pool.reveal[idx])
        v = verdicts(cfg.verifier, pool, idx, arrs, error_profile(cfg, pool, idx), rng)
        verr.append(aggregate_error(v, verdicts("bayes", pool, idx, arrs, 0.0, rng)))
        A_np = credit_advantages(cfg, v, pool, idx, arrs)
        if cfg.mask_stable:
            A_np = A_np * pool.switch[idx][:, None, :]
        if cfg.mask_switch:
            A_np = A_np * (1 - pool.switch[idx][:, None, :])
        A = torch.tensor(A_np, dtype=torch.float32, device=dev).reshape(-1, cfg.H)
        with torch.no_grad():
            _, old = action_logp(policy, tok, pos)
            ref_logp, _ = action_logp(ref, tok, pos)
        policy.train()
        for _ in range(cfg.ppo_epochs):
            logp, new = action_logp(policy, tok, pos)
            ratio = torch.exp(new - old)
            surr = torch.minimum(ratio * A, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * A)
            kl = (logp.exp() * (logp - ref_logp)).sum(-1).mean()
            loss = -surr.mean() + cfg.beta_kl * kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
        kls.append(kl.item())
    return {k: np.array(v) for k, v in hist.items()}, policy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--H", type=int, default=8)
    ap.add_argument("--verifier", default="bayes")
    ap.add_argument("--credit", default="per_step")
    ap.add_argument("--rate", type=float, default=None)
    ap.add_argument("--match", default=None, help="blind_spot: set random_flip rate to its base error")
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--estimator", default="grpo", help="grpo | reinforce | mean_baseline | rloo | maxrl")
    ap.add_argument("--task", default="designed")
    ap.add_argument("--save_every", type=int, default=0, help="save the policy every N iterations into --save_dir")
    ap.add_argument("--save_dir", default="")
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--flag_credit", default="", help="credit at flagged steps: future | outcome | to_go")
    ap.add_argument("--flag_group", default="switch")
    args = ap.parse_args()
    cfg = GRPOConfig(H=args.H, verifier=args.verifier, credit=args.credit, iters=args.iters, lr=args.lr,
                     gamma=args.gamma, flag_credit=args.flag_credit, flag_group=args.flag_group,
                     seed=args.seed, estimator=args.estimator, ckpt=f"checkpoints/{args.task}/base_H{args.H}.pt",
                     save_every=args.save_every, save_dir=args.save_dir)
    if args.verifier == "blind_spot":
        cfg = replace(cfg, rate=1.0 if args.rate is None else args.rate)
    elif args.verifier == "random_flip":
        if args.match == "blind_spot":
            policy, tcfg = load_base(cfg.ckpt, device())
            err = base_blind_error(policy, tcfg)
            print(f"blind_spot aggregate error on base-model rollouts: {err:.4f}")
            cfg = replace(cfg, rate=err)
        else:
            cfg = replace(cfg, rate=args.rate)
    print(cfg)
    run(cfg)


if __name__ == "__main__":
    main()
