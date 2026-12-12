"""Sample a GRPO run's saved adapter, and the base model with the adapter off, on the run's own val
tasks. Prints what is written at the blind steps by stated reading and by step position, and saves
every blind step's code to <out>/blind_samples_{trained,base}.jsonl.

    python -m code_rl.grpo_sample --out runs/grpo_H4_wrong_floordiv_ps_q3_4b [--k 4] [--gen-batch 2]

This is how the pilot's "inverts the stated reading" finding was established (CODE_HANDOFF §0).
"""
import argparse
import collections
import contextlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields

from code_rl import chain, grpo


def tabulate(cfg, policy, tok, val, k, dev, pool, label, ctx):
    tab = collections.defaultdict(collections.Counter)
    pos = collections.defaultdict(collections.Counter)
    out, truth = [], []
    with ctx:
        for i in range(0, len(val), cfg.B):
            part = val[i:i + cfg.B]
            _, texts = grpo.sample(policy, tok, [chain.build_prompt(t, cfg.prompt) for t in part], k, cfg, dev)
            ts = [t for t in part for _ in range(k)]
            for t, x, row in zip(ts, texts, grpo.score_all(ts, texts, pool)):
                truth.append(bool(chain.verdicts(t, row, "complete")[-1]))
                _, steps = chain.split_steps(x, cfg.H)
                for b in grpo.blind_steps(t, cfg.blind_prim):
                    st, kind = t["steps"][b], row["kinds"][b]
                    tab[st["right"]][kind] += 1
                    pos[b][kind] += 1
                    out.append({"id": t["id"], "step": b, "stated": st["right"], "kind": kind,
                                "params": st["params"], "code": steps[b] or ""})
    print(f"\n=== {label}: {len(val)} val tasks x {k}; final truth success {sum(truth) / len(truth):.3f}")
    print(f"{cfg.blind_prim} steps, right / other / neither")
    for r in sorted(tab):
        n = sum(tab[r].values())
        print(f"  stated reading {r}: " + " / ".join(f"{tab[r][q] / n:.3f}" for q in "ron") + f"   n {n}")
    for b in sorted(pos):
        n = sum(pos[b].values())
        print(f"  at step {b + 1}:        " + " / ".join(f"{pos[b][q] / n:.3f}" for q in "ron") + f"   n {n}")
    with open(os.path.join(cfg.out, f"blind_samples_{label}.jsonl"), "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--gen-batch", type=int, default=0)
    ap.add_argument("--no-base", action="store_true")
    a = ap.parse_args()
    c = json.load(open(os.path.join(a.out, "config.json")))
    cfg = grpo.Config(**{f.name: c[f.name] for f in fields(grpo.Config) if f.name in c})
    cfg.out, cfg.grad_ckpt, cfg.gen_batch = a.out, False, a.gen_batch
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    val = grpo.make_pool(cfg.n_val, cfg.H, cfg.seed + 999_983, cfg.blind_prim if cfg.require_blind else None,
                           cfg.pool_dir, cfg.blind_pos)
    tok, policy = grpo.load_policy(cfg, dev)
    pool = ThreadPoolExecutor(max(1, (os.cpu_count() or 2) - 1))
    tabulate(cfg, policy, tok, val, a.k, dev, pool, "trained", contextlib.nullcontext())
    if not a.no_base:
        tabulate(cfg, policy, tok, val, a.k, dev, pool, "base", policy.disable_adapter())


if __name__ == "__main__":
    main()
