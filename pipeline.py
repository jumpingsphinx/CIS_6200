"""Unattended transformer pipeline: for each H, pretrain -> pilot -> signature runs.

  python pipeline.py --H 16 32 8 --seeds 3 [--task designed]

Per H (outputs in results/<task>/tf_H{H}/):
  1. base model: checkpoints/<task>/base_H{H}.pt, pretrained if missing; one continuation if the
     val CE is not within FLOOR_TOL of the teacher-entropy floor; then the base audit.
  2. pilot: one per_step blind_spot run of PILOT_ITERS to see when the collapse happens.
     Budget = 1.5x the iteration where pi(OTHER | switch) first reaches 90% of its pilot
     peak, rounded up to 500 and clipped to [ITERS_MIN, ITERS_MAX]; ITERS_MAX if there is
     no collapse (peak < 0.2). A 400-iteration budget at H=8 stopped right at the turning
     point, which is why the budget is sized from data.
  3. signature runs: bayes / blind_spot / random_flip matched to the blind spot's aggregate
     error on base rollouts, per_step then end_only, seed-major (all conditions for seed 0
     before seed 1), one .npz per finished run.
Re-running resumes: finished checkpoints, pilots and runs are skipped. While it runs,
Windows is asked not to idle-sleep (released on exit; settings untouched; a closed lid
still sleeps).
"""
import argparse
import json
import math
import os
import time
from contextlib import contextmanager
from dataclasses import replace

import numpy as np
import torch

import grpo
import plots
from model import device
from teacher import teacher_entropy

PRETRAIN_STEPS = {4: 4000, 8: 4000, 16: 6000, 32: 8000}
FLOOR_TOL = 0.03
PILOT_ITERS = 4000
ITERS_MIN, ITERS_MAX = 1500, 3000
CREDITS = ("per_step", "end_only")


@contextmanager
def keep_awake():
    try:
        import ctypes
        set_state = ctypes.windll.kernel32.SetThreadExecutionState
    except (ImportError, AttributeError):
        yield
        return
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
    set_state(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    try:
        yield
    finally:
        set_state(ES_CONTINUOUS)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def ensure_base(H, task):
    path = f"checkpoints/{task}/base_H{H}.pt"
    if os.path.exists(path):
        log(f"H={H}: base model exists ({path})")
        return path
    import pretrain as pt
    steps = PRETRAIN_STEPS.get(H, 4000)
    log(f"H={H}: pretraining {steps} steps")
    policy, tcfg, ce = pt.pretrain(H, steps, task=task)
    floor = teacher_entropy()
    if ce > floor + FLOOR_TOL:
        log(f"H={H}: val CE {ce:.4f} > floor {floor:.4f} + {FLOOR_TOL}; continuing {steps} steps at lr 3e-4")
        policy, tcfg, ce = pt.pretrain(H, steps, lr=3e-4, seed=1, policy=policy, task=task)
    log(f"H={H}: final val CE {ce:.4f} (floor {floor:.4f})")
    pt.audit(policy, tcfg)
    os.makedirs(f"checkpoints/{task}", exist_ok=True)
    if ce > floor + FLOOR_TOL:
        # GRPO on a base model that cannot track state is uninterpretable: skip this H
        torch.save({"model": policy.state_dict(), "model_cfg": policy.cfg, "task_cfg": tcfg},
                   f"checkpoints/{task}/base_H{H}_FAILED.pt")
        log(f"H={H}: base model did not reach the floor; skipping H={H} (saved as base_H{H}_FAILED.pt)")
        return None
    torch.save({"model": policy.state_dict(), "model_cfg": policy.cfg, "task_cfg": tcfg}, path)
    return path


def size_budget(H, ckpt, out):
    path = f"{out}/pilot.npz"
    if os.path.exists(path):
        hist = dict(np.load(path))
    else:
        log(f"H={H}: pilot, per_step blind_spot, {PILOT_ITERS} iterations")
        cfg = grpo.GRPOConfig(H=H, verifier="blind_spot", rate=1.0, credit="per_step", iters=PILOT_ITERS,
                              eval_every=50, ckpt=ckpt, seed=100)
        hist, _ = grpo.run(cfg, verbose=True)
        np.savez(path, **hist)
    pi, it = hist["pi_other_switch"], hist["iter"]
    peak = pi.max()
    if peak < 0.2:
        n, why = ITERS_MAX, f"no collapse in pilot (peak pi(OTHER|switch) {peak:.2f})"
    else:
        t90 = int(it[np.argmax(pi >= 0.9 * peak)])
        n = int(np.clip(math.ceil(1.5 * t90 / 500) * 500, ITERS_MIN, ITERS_MAX))
        why = f"pilot peak pi(OTHER|switch) {peak:.2f}, 90% of it by iteration {t90}"
    log(f"H={H}: budget {n} iterations ({why})")
    return n


def signature(H, ckpt, iters, seeds, out):
    meta_path = f"{out}/meta.json"
    if os.path.exists(meta_path):
        meta = json.load(open(meta_path))
    else:
        policy, tcfg = grpo.load_base(ckpt, device())
        meta = {"blind_err": grpo.base_blind_error(policy, tcfg), "iters": iters}
        json.dump(meta, open(meta_path, "w"))
        del policy
        torch.cuda.empty_cache()
    err = meta["blind_err"]
    log(f"H={H}: blind_spot aggregate error on base rollouts {err:.4f}; {iters} iterations per run")
    conds = []
    for credit in CREDITS:
        base = grpo.GRPOConfig(H=H, credit=credit, iters=iters, eval_every=max(10, iters // 60), ckpt=ckpt)
        conds += [(credit, "bayes", base),
                  (credit, "blind_spot/uniform", replace(base, verifier="blind_spot", rate=1.0)),
                  (credit, "random_flip/uniform", replace(base, verifier="random_flip", rate=err))]
    for s in range(seeds):
        for credit, name, cfg in conds:
            path = f"{out}/{credit}__{name.replace('/', '-')}__s{s}.npz"
            if os.path.exists(path):
                continue
            t0 = time.time()
            hist, _ = grpo.run(replace(cfg, seed=s), verbose=False)
            np.savez(path, **hist)
            torch.cuda.empty_cache()
            log(f"H={H} s{s} {credit:9s} {name:20s} success peak {hist['success'].max():.3f}"
                f" final {hist['success'][-5:].mean():.3f}  pi(other|switch) {hist['pi_other_switch'][-1]:.3f}"
                f"  ({(time.time() - t0) / 60:.1f} min)")
        plot(seeds, out, conds)


def plot(seeds, out, conds):
    results = {}
    for credit, name, _ in conds:
        runs = [dict(np.load(p)) for s in range(seeds)
                if os.path.exists(p := f"{out}/{credit}__{name.replace('/', '-')}__s{s}.npz")]
        if runs:
            results[(credit, name)] = runs
    plots.bench_curves(results, f"{out}_curves")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--H", type=int, nargs="+", default=[16, 32])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--task", default="designed")
    ap.add_argument("--iters_max", type=int, default=ITERS_MAX,
                    help="cap on the pilot-sized budget; raise it when the pilot plateaus past the cap")
    args = ap.parse_args()
    globals()["ITERS_MAX"] = args.iters_max
    if torch.cuda.is_available():
        # Windows drivers fall back to system RAM instead of raising OOM, and a run whose
        # tensors land there is >2x slower. Capping the allocator makes it free its cache
        # and retry inside VRAM instead (runs need <2 GB; H=32 peak measured 1.7 GB).
        torch.cuda.set_per_process_memory_fraction(0.85)
    with keep_awake():
        for H in args.H:
            out = f"results/{args.task}/tf_H{H}"
            os.makedirs(out, exist_ok=True)
            ckpt = ensure_base(H, args.task)
            torch.cuda.empty_cache()
            if ckpt is not None:
                signature(H, ckpt, size_budget(H, ckpt, out), args.seeds, out)
    log("pipeline done")


if __name__ == "__main__":
    main()
