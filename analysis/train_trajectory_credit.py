"""Trajectory-average ("end_only") training runs for the verifiers of the audit figure that had none.

    python -m analysis.train_trajectory_credit     # writes results/audit/endonly_<verifier>_s0.npz, skips finished ones

Same settings as the per-step runs they are compared with (followup.py B8 / C2: H = 16, 1500 iterations, seed 0,
checkpoints/designed/base_H16.pt); only credit="end_only" differs. The other verifiers already have such runs in
results/designed/tf_H16 (oracle, random flips, blind spot rate 1.0) and results/designed/fig2_tf (four positions).
"""
import os

import numpy as np

import grpo

RUNS = [("flip_30", "random_flip", 0.30), ("blind_0.3", "blind_spot", 0.3), ("blind_0.45", "blind_spot", 0.45),
        ("blind_0.6", "blind_spot", 0.6), ("blind_0.8", "blind_spot", 0.8)]

if __name__ == "__main__":
    for name, verifier, rate in RUNS:
        path = f"results/audit/endonly_{name}_s0.npz"
        if os.path.exists(path):
            print(f"{path}: done, skipping", flush=True)
            continue
        cfg = grpo.GRPOConfig(H=16, verifier=verifier, rate=rate, credit="end_only", iters=1500, eval_every=25, seed=0,
                              ckpt="checkpoints/designed/base_H16.pt")
        hist, _ = grpo.run(cfg, verbose=False)
        np.savez(path, **hist)
        print(f"{name}: success {hist['success'][0]:.3f} -> {hist['success'][-1]:.3f}, wrong step at switches "
              f"{hist['pi_other_switch'][-1]:.2f}", flush=True)
