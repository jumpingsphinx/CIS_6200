"""Quick device timing for the transformer GRPO loop at H=8 (designed task).

Builds a fresh (untrained) base checkpoint -- per-iteration cost is independent of
whether the weights are trained -- then times grpo.run on a chosen device. Compare the
per-iteration seconds against the logged 3050 Ti number (0.16 s/iter at H=8).

  python scratch_bench_mps.py <mps|cpu> [iters]
"""
import os
import sys
import time

import torch

import model as M
from model import Policy
from pretrain import ModelConfig, task_config
import grpo
from grpo import GRPOConfig


def build_ckpt(path, H=8, task="designed"):
    tcfg = task_config(task, H)
    policy = Policy(ModelConfig())
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"model": policy.state_dict(), "model_cfg": policy.cfg, "task_cfg": tcfg}, path)
    return path


def main():
    want = sys.argv[1] if len(sys.argv) > 1 else "mps"
    iters = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    H = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    forced = torch.device(want)

    # Force the device for this process regardless of what device() would pick.
    M.device = lambda: forced
    grpo.device = lambda: forced

    ckpt = build_ckpt(f"checkpoints/designed/base_H{H}.pt", H=H)
    cfg = GRPOConfig(H=H, verifier="blind_spot", credit="per_step", rate=1.0,
                     iters=iters, eval_every=iters + 1, ckpt=ckpt)  # skip eval, time the train loop

    print(f"device={forced}  H={H}  iters={iters}  B={cfg.B} G={cfg.G} ppo_epochs={cfg.ppo_epochs}", flush=True)
    t0 = time.time()
    grpo.run(cfg, verbose=False)
    if forced.type == "mps":
        torch.mps.synchronize()
    dt = time.time() - t0
    print(f"total {dt:.1f}s  ->  {dt / iters * 1000:.0f} ms/iter  ({dt / iters:.3f} s/iter)", flush=True)


if __name__ == "__main__":
    main()
