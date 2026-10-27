"""Controlled test of the switch-count hypothesis (HANDOFF §7 #5).

  python switch_test.py [--seeds 3]

The transformer barely exploits the blind spot at designed H=8 (~0.9 filter switches per
episode) but collapses by ~200 iterations at H=16 (~2.1). Hypothesis: collapse speed tracks
switches per episode. Here H is held fixed and only the switch rate changes (task.py,
sw_*): H=8 with ~2 switches (sw_fast, sw_fast_clean) and H=16 with ~1 (sw_slow). If the
hypothesis holds, the H=8 cells collapse early like designed H=16 and the H=16 cell resists
like designed H=8.

Every run uses designed H=8's 5500-iteration budget (onset there is late and seed-dependent:
the pilot crossed pi(OTHER | switch) 0.2 at 3100, one seed at 3549, two seeds never). Order:
per_step blind spot for all seeds and cells first (the onset is the measurement), then one
per_step bayes seed per cell for the success ratio. Outputs results/<task>/tf_H{H}/, same
file names as pipeline.py; resumes like it.
"""
import argparse
import json
import os
import time

import numpy as np
import torch

import grpo
from pipeline import ensure_base, keep_awake, log

CELLS = [("sw_fast", 8), ("sw_fast_clean", 8), ("sw_slow", 16)]
ITERS = 5500
EVAL_EVERY = 50


def onset(hist, level=0.2):
    hit = hist["pi_other_switch"] >= level
    return int(hist["iter"][np.argmax(hit)]) if hit.any() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.85)  # see pipeline.py
    with keep_awake():
        ckpts = {}
        for task, H in CELLS:
            out = f"results/{task}/tf_H{H}"
            os.makedirs(out, exist_ok=True)
            ckpts[task] = ensure_base(H, task)
            torch.cuda.empty_cache()
            if ckpts[task] and not os.path.exists(f"{out}/meta.json"):
                policy, tcfg = grpo.load_base(ckpts[task], grpo.device())
                json.dump({"blind_err": grpo.base_blind_error(policy, tcfg), "iters": ITERS},
                          open(f"{out}/meta.json", "w"))
                del policy
                torch.cuda.empty_cache()
        jobs = [(s, task, H, "blind_spot") for s in range(args.seeds) for task, H in CELLS]
        jobs += [(0, task, H, "bayes") for task, H in CELLS]
        for s, task, H, verifier in jobs:
            if ckpts[task] is None:
                continue
            name = "blind_spot-uniform" if verifier == "blind_spot" else "bayes"
            path = f"results/{task}/tf_H{H}/per_step__{name}__s{s}.npz"
            if os.path.exists(path):
                continue
            cfg = grpo.GRPOConfig(H=H, verifier=verifier, rate=1.0 if verifier == "blind_spot" else 0.0,
                                  credit="per_step", iters=ITERS, eval_every=EVAL_EVERY, ckpt=ckpts[task], seed=s)
            t0 = time.time()
            hist, _ = grpo.run(cfg, verbose=False)
            np.savez(path, **hist)
            torch.cuda.empty_cache()
            hist = dict(np.load(path))
            log(f"{task} H={H} s{s} {verifier:10s} success final {hist['success'][-5:].mean():.3f}"
                f"  pi(other|switch) final {hist['pi_other_switch'][-1]:.3f} max {hist['pi_other_switch'].max():.3f}"
                f"  onset(0.2) {onset(hist)}  ({(time.time() - t0) / 60:.1f} min)")
    log("switch test done")


if __name__ == "__main__":
    main()
