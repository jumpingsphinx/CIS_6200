"""Pretrain the tiny transformer on the imperfect teacher, then audit the base model.

  python pretrain.py --H 8 [--task designed]   -> checkpoints/<task>/base_H8.pt

Reference point: the teacher's three kinds always give three distinct arrangements, so
the best achievable per-step cross-entropy is H(BASE) = teacher_entropy() exactly; a model
that tracks state perfectly reaches it, and none can go below it.

Audit on base rollouts (sampled from the model, own outputs fed back):
  - per-kind rates (follow / other / stale / invalid) by context vs the teacher's;
  - per-kind acceptance by bayes / blind_spot / matched random_flip (the audited-sample
    quantity), truth success and per-step accuracy vs the teacher's.
"""
import argparse
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from bench import BASE
from model import ModelConfig, Policy, device, generate, n_params
from task import task_config
from teacher import ARR, KINDS, act_pos, encode, policy_kinds, teacher_entropy, teacher_rollouts
from verifiers import (KINDS as TRUTH_KINDS, acceptance_table, aggregate_error, classify_kinds,
                       make_pool, placement_profile, verdicts)


def batches(pool, rng, bs):
    """One epoch of (tokens, targets) with fresh teacher noise."""
    n = len(pool.switch)
    arrs, _ = teacher_rollouts(pool, np.arange(n), rng)
    tok = encode(pool.offers, pool.hints, arrs[:, 0], pool.reveal)
    perm = rng.permutation(n)
    for i in range(0, n - bs + 1, bs):
        j = perm[i:i + bs]
        yield tok[j], arrs[j, 0]


def eval_ce(policy, pool, rng, dev, bs=1000):
    policy.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for tok, tgt in batches(pool, rng, bs):
            lg = policy.arr_logits(torch.tensor(tok, device=dev), act_pos(pool.cfg.H))
            tot += F.cross_entropy(lg.reshape(-1, lg.shape[-1]), torch.tensor(tgt, device=dev).reshape(-1),
                                   reduction="sum").item()
            n += tgt.size
    policy.train()
    return tot / n


def pretrain(H, steps, bs=256, lr=1e-3, n_train=100_000, seed=0, log_every=250, policy=None,
             task="designed"):
    """Train from scratch, or continue training `policy` (fresh data and lr schedule).
    Returns the policy, task config and final val CE."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    dev = device()
    tcfg = task_config(task, H)
    t0 = time.time()
    train, val = make_pool(tcfg, n_train, rng), make_pool(tcfg, 5000, rng)
    print(f"data: {n_train} train / 5000 val episodes at H={H} ({time.time() - t0:.1f}s)")
    policy = Policy(ModelConfig()).to(dev) if policy is None else policy
    print(f"model: {n_params(policy) / 1e6:.2f}M params on {dev}")
    opt = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    pos = act_pos(H)
    floor = teacher_entropy()
    step, t0 = 0, time.time()
    while step < steps:
        for tok, tgt in batches(train, rng, bs):
            lg = policy.arr_logits(torch.tensor(tok, device=dev), pos)
            loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), torch.tensor(tgt, device=dev).reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % log_every == 0 or step == steps:
                print(f"step {step:5d}  train CE {loss.item():.4f}  val CE {eval_ce(policy, val, rng, dev):.4f}"
                      f"  (floor {floor:.4f})  {time.time() - t0:.0f}s", flush=True)
            if step == steps:
                break
    return policy, tcfg, eval_ce(policy, val, rng, dev)


def audit(policy, tcfg, n=4000, G=8, seed=123):
    """Per-kind rates and per-kind acceptance on base rollouts, vs the teacher."""
    rng = np.random.default_rng(seed)
    pool = make_pool(tcfg, n, rng)
    idx = np.arange(n)
    gen = torch.Generator(device=next(policy.parameters()).device).manual_seed(seed)
    policy.eval()
    out = {}
    for who in ("teacher", "model"):
        if who == "teacher":
            cands, _ = teacher_rollouts(pool, idx, rng, G=G)
        else:
            cands = np.concatenate([generate(policy, pool.offers[i:i + 500], pool.hints[i:i + 500], G, gen,
                                             reveal=pool.reveal[i:i + 500])[1]
                                    for i in range(0, n, 500)])
        kinds = policy_kinds(pool, idx, cands)
        ctx = np.broadcast_to(pool.switch[idx][:, None], cands.shape)
        print(f"\n[{who}] per-kind rates (follow / other / stale / invalid)   target {BASE}")
        for cname, m in (("stable", ~ctx), ("switch", ctx)):
            r = np.bincount(kinds[m].ravel(), minlength=4) / m.sum()
            print(f"  {cname:7s} " + "  ".join(f"{k} {v:.3f}" for k, v in zip(KINDS, r)))
        truth = pool.states[idx][:, None]
        print(f"  truth success {np.mean(cands[..., -1] == truth[..., -1]):.3f}"
              f"  step acc {np.mean(cands == truth):.3f}")
        tk = classify_kinds(pool, idx, cands)
        vb = verdicts("bayes", pool, idx, cands, 0.0, rng)
        vs = verdicts("blind_spot", pool, idx, cands, 1.0, rng)
        err = aggregate_error(vs, vb)
        vf = verdicts("random_flip", pool, idx, cands, placement_profile("uniform", tcfg.H, err), rng)
        print(f"  blind_spot aggregate error {err:.4f}; matched random_flip {aggregate_error(vf, vb):.4f}")
        print("  acceptance at switch steps by TRUTH kind: " + " ".join(f"{k:>11s}" for k in TRUTH_KINDS))
        for vname, v in (("bayes", vb), ("blind_spot", vs), ("random_flip", vf)):
            tab = acceptance_table(v, tk, ctx)
            print(f"    {vname:12s}" + " ".join(f"{tab[('switch', k)][0]:11.3f}" for k in TRUTH_KINDS))
        out[who] = dict(kinds=kinds, err=err)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--H", type=int, default=8)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--task", default="designed")
    args = ap.parse_args()
    policy, tcfg, _ = pretrain(args.H, args.steps, seed=args.seed, task=args.task)
    os.makedirs(f"checkpoints/{args.task}", exist_ok=True)
    path = f"checkpoints/{args.task}/base_H{args.H}.pt"
    torch.save({"model": policy.state_dict(), "model_cfg": policy.cfg, "task_cfg": tcfg}, path)
    print(f"saved {path}")
    audit(policy, tcfg)


if __name__ == "__main__":
    main()
