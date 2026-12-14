"""Chart E baseline with no written steps: the same transformer, trained from scratch on (problem, final state) only.

    .venv/bin/python -m length_gen2.direct                 # train, then score on chart E's held-out problems
    .venv/bin/python -m length_gen2.direct --device cpu

    prompt:      BOS STATE(s0) OP(a1) ... OP(aH) THINK      (unchanged)
    completion:  STATE(s*_H) EOS                            (no swaps or intermediate states)

Supervised only: labels are the exact final states, so there is no format SFT and no GRPO. Lengths default to 2-16,
every length the chart E models saw across SFT (2-16) and GRPO (2-6, 10-16).
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from length_gen2.evaluate import heldout_pools
from length_gen2.lengthgap import GAP, H_ALL
from length_gen2.model import ModelConfig, Policy, default_device, generate, save_checkpoint
from length_gen2.task import Vocab, encode_prompts, sample_episodes

OUT = os.path.join(GAP, "direct")


def targets(ep, vocab):
    return np.stack([vocab.STATE + ep.states[:, -1], np.full(len(ep.s0), vocab.EOS)], 1).astype(np.int64)


@torch.no_grad()
def score(policy, pools, vocab, seed=0):
    """Share of problems whose answer token is the right state: greedy, and sampled at temperature 1 as in chart E."""
    policy.eval()
    dev = next(policy.parameters()).device
    gen = torch.Generator(device=dev).manual_seed(seed)
    out = {}
    for mode, temp in (("greedy", 0.), ("sampled", 1.)):
        out[mode] = {}
        for H, ep in pools.items():
            got = generate(policy, torch.tensor(encode_prompts(ep, vocab)), 1, vocab.PAD, vocab.EOS, temperature=temp, gen=gen)
            out[mode][str(H)] = float((got.cpu().numpy()[:, 0] == targets(ep, vocab)[:, 0]).mean())
    policy.train()
    return out


def train(a):
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    dev = torch.device(a.device) if a.device else default_device()
    vocab = Vocab(5, 0)
    policy = Policy(ModelConfig(vocab.size)).to(dev)
    opt = torch.optim.AdamW(policy.parameters(), lr=a.lr, weight_decay=.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / a.warmup) * .5 * (1 + math.cos(math.pi * s / a.steps)))
    drawn = heldout_pools(H_ALL, 256, 5, 0)
    pools = {H: drawn[f"uniform_H{H}"] for H in sorted(H_ALL)}
    print("[direct] device", dev, flush=True)
    history, t0 = [], time.time()
    for step in range(1, a.steps + 1):
        ep = sample_episodes(a.batch_size, int(rng.choice(a.H_train)), rng)
        prompt = torch.tensor(encode_prompts(ep, vocab), device=dev)
        comp = torch.tensor(targets(ep, vocab), device=dev)
        logits = policy(torch.cat([prompt, comp], 1))[:, prompt.shape[1] - 1:-1]
        loss = F.cross_entropy(logits.reshape(-1, vocab.size), comp.reshape(-1))
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.)
        opt.step()
        sched.step()
        if step % a.eval_every == 0 or step == a.steps:
            rec = {"step": step, "problems": step * a.batch_size, "elapsed_s": round(time.time() - t0), **score(policy, pools, vocab)}
            history.append(rec)
            print(f"[direct] {step}/{a.steps} {rec['elapsed_s']}s sampled", {H: round(v, 3) for H, v in rec["sampled"].items()}, flush=True)
            result = {"config": vars(a), "final": {k: rec[k] for k in ("greedy", "sampled")}, "done": step == a.steps, "history": history}
            os.makedirs(a.out, exist_ok=True)
            with open(os.path.join(a.out, "eval.json.tmp"), "w") as f:
                json.dump(result, f, indent=1)
            os.replace(os.path.join(a.out, "eval.json.tmp"), os.path.join(a.out, "eval.json"))
    save_checkpoint(os.path.join(a.out, "final.pt"), policy, vocab, mode="direct", pretrain=vars(a))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--H-train", type=int, nargs="+", default=list(range(2, 17)))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="")
    train(ap.parse_args())
