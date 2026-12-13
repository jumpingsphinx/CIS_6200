"""Outcome-only GRPO on the direct-answer model (direct.py): one answer token, reward 1 if it is the true final state.

    .venv/bin/python -m length_gen2.direct_grpo            # 1600 iterations from direct/final.pt; resumes if interrupted

Same problems, batch, group size, learning rate, KL weight and PPO update as chart E's outcome-only run
(rep_O_r2-6_10-16_s0): the per-iteration seeds draw the same lengths and problems. The one difference is the
completion, a single answer token with no written steps.
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from length_gen2.direct import OUT as SFT, score, targets
from length_gen2.evaluate import heldout_pools
from length_gen2.grpo import GRPOConfig, _append, eval_due, group_advantages, ppo_step, read_jsonl
from length_gen2.lengthgap import H_ALL
from length_gen2.model import default_device, generate, load_checkpoint, save_checkpoint
from length_gen2.task import encode_prompts, sample_episodes


def run(a):
    cfg = GRPOConfig(ckpt=a.ckpt, out=a.out, kind="O", lam=0., iters=a.iters, G=16, B=32, seed=a.seed, H_eval=H_ALL,
                     H_train=(2, 3, 4, 5, 6, 10, 11, 12, 13, 14, 15, 16), eval_dense_every=10, eval_dense_until=200)
    hist, latest = os.path.join(a.out, "history.jsonl"), os.path.join(a.out, "ckpt_latest.pt")
    os.makedirs(a.out, exist_ok=True)
    dev = default_device()
    policy, vocab, base = load_checkpoint(cfg.ckpt, dev)
    assert base["mode"] == "direct", "needs a direct-answer checkpoint"
    ref, _, _ = load_checkpoint(cfg.ckpt, dev)
    ref.eval().requires_grad_(False)
    opt = torch.optim.Adam(policy.parameters(), lr=cfg.lr)
    start = 0
    if os.path.exists(latest):
        s = torch.load(latest, map_location=dev, weights_only=False)
        policy.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        start = s["iter"]
        rows = read_jsonl(hist)
        with open(hist, "w") as f:      # drop rows logged after the saved iteration
            f.writelines(json.dumps(r) + "\n" for r in rows if r["iter"] < start or (r["kind"] == "eval" and r["iter"] == start))
    else:
        open(hist, "w").close()
    with open(os.path.join(a.out, "config.json"), "w") as f:
        json.dump(vars(cfg), f, indent=1)
    drawn = heldout_pools(H_ALL, cfg.n_eval, vocab.n_items, vocab.n_ptrs)
    pools = {H: drawn[f"uniform_H{H}"] for H in sorted(H_ALL)}
    print(f"[direct-grpo] from iter {start} on {dev}", flush=True)
    t0 = time.time()
    for it in range(start, cfg.iters + 1):
        if eval_due(cfg, it) and not (it == start > 0):
            ev = score(policy, pools, vocab, cfg.seed)
            _append(hist, {"kind": "eval", "iter": it, "elapsed_s": round(time.time() - t0, 1), **ev})
            print(f"[direct-grpo] {it}/{cfg.iters} {time.time() - t0:.0f}s sampled", {H: round(v, 3) for H, v in ev["sampled"].items()}, flush=True)
        if it > start and (it % cfg.save_every == 0 or it == cfg.iters):
            torch.save({"iter": it, "model": policy.state_dict(), "opt": opt.state_dict()}, latest + ".tmp")
            os.replace(latest + ".tmp", latest)
        if it == cfg.iters:
            break
        rng = np.random.default_rng([cfg.seed, it])
        gen = torch.Generator(device=dev).manual_seed(cfg.seed * 1_000_003 + it)
        H = int(rng.choice(cfg.H_train))
        ep = sample_episodes(cfg.B, H, rng, vocab.n_items, vocab.n_ptrs)
        prompts = torch.tensor(encode_prompts(ep, vocab), device=dev)
        policy.eval()
        comps = generate(policy, prompts, 1, vocab.PAD, vocab.EOS, G=cfg.G, temperature=cfg.temperature, gen=gen)
        right = (comps.cpu().numpy().reshape(cfg.B, cfg.G) == targets(ep, vocab)[:, :1]).astype(float)
        adv = torch.tensor(group_advantages(right).reshape(-1, 1), device=dev)
        policy.train()
        stats = ppo_step(policy, ref, opt, prompts.repeat_interleave(cfg.G, 0), comps, adv, torch.ones_like(adv), cfg)
        if not np.isfinite(stats["loss"]):
            raise FloatingPointError(f"non-finite loss at iter {it}")
        _append(hist, {"kind": "train", "iter": it, "H": H, "reward": float(right.mean()),
                       "frac_zero_var_groups": float((right.std(1) < 1e-6).mean()), **stats})
    save_checkpoint(os.path.join(a.out, "final.pt"), policy, vocab, mode="direct", pretrain=base["pretrain"])
    with open(os.path.join(a.out, "DONE"), "w") as f:
        f.write("done\n")
    print("[direct-grpo] DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default=os.path.join(SFT, "final.pt"))
    ap.add_argument("--out", default=os.path.join(SFT, "grpo_O_i1600_s0"))
    ap.add_argument("--iters", type=int, default=1600)
    ap.add_argument("--seed", type=int, default=0)
    run(ap.parse_args())
