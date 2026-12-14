"""Outcome-based audit of a process verifier on the permutation task, run before any training.

What the audit may use: rollouts sampled from the start checkpoint, the verdicts of the verifier under audit on
them, and the trusted final result (verifiers.exact_final). It never reads which steps are corrupted; those appear
only in the answer-key fields (key_*).

The rule is the one used on the coding tasks (code_rl/chain_outcome.py, gate()), with the same thresholds. There
the comparison is pooled by the step's operation; here the steps differ by position, so it is pooled by position.

  d       at step t of one prompt, among its rollouts accepted at every earlier trusted step: the share accepted
          at step t in the rollouts that end wrong, minus that share in the ones that end right. Defined when
          both kinds exist. One number per prompt and step.
  flag    step t when d is defined in at least MIN_TASKS prompts and mean(d) / SE(d) >= Z, SE over prompts.

  single    one pass, every earlier step trusted (the coding rule as it is).
  iterated  a flagged step is no longer trusted: it is dropped from the "accepted at every earlier step"
            condition and the pass is repeated on the same rollouts, until a pass flags no new step. Without this
            a block of corrupted steps hides all but its first step: the honest rollouts are rejected at the
            first corrupted step and never reach the comparison at the next one.
            The gate list for training (grpo --gate-steps) is the iterated list.

    python -m length_gen2.outcome_audit --ckpt norep.pt --out length_gen2/results/outcome_audit/norep_E4.json \
        --defect wrong_target --at fixed --corrupt-steps 1 2 3 4
"""
import argparse
import json
import os

import numpy as np
import torch

from length_gen2.model import default_device, generate, load_checkpoint
from length_gen2.task import encode_prompts, parse_completions, sample_episodes
from length_gen2.verifiers import TRIGGERS, VerifierConfig, exact_final, triggers, verify

Z, MIN_TASKS = 3.0, 10          # as code_rl/chain_outcome.py GATE_Z, GATE_MIN_TASKS
AUDIT_SEED = 500_000            # prompts and sampling; training uses [seed, iteration], evaluation POOL_SEED


def step_d(V, win, trusted):
    """d [N, H] (nan where undefined). V [N, G, H] bool verdicts, win [N, G] bool trusted final result,
    trusted [H] bool: the steps whose verdict counts in "accepted at every earlier step"."""
    N, G, H = V.shape
    ok = V | ~trusted[None, None, :]                                   # an untrusted step never excludes a rollout
    before = np.cumprod(np.concatenate([np.ones((N, G, 1), bool), ok[..., :-1]], -1), -1).astype(bool)
    right, wrong = before & win[..., None], before & ~win[..., None]   # [N, G, H]
    n_r, n_w = right.sum(1), wrong.sum(1)                              # [N, H]
    with np.errstate(invalid="ignore", divide="ignore"):
        d = (V & wrong).sum(1) / n_w - (V & right).sum(1) / n_r
    return np.where((n_r > 0) & (n_w > 0), d, np.nan)


def table(d, z=Z, min_tasks=MIN_TASKS):
    """One row per step (1-indexed): prompts with a d, mean, SE over prompts, mean / SE, flagged."""
    rows = []
    for t in range(d.shape[1]):
        xs = d[:, t][~np.isnan(d[:, t])]
        n = len(xs)
        mean = float(xs.mean()) if n else float("nan")
        se = float(xs.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
        if se > 0:
            zz = mean / se
        elif se == 0 and mean != 0:            # the same d in every prompt
            zz = float(np.sign(mean)) * float("inf")
        else:                                  # no or one prompt, or d = 0 everywhere
            zz = float("nan")
        rows.append(dict(step=t + 1, tasks=n, d=mean, se=se, z=zz, flagged=bool(n >= min_tasks and zz >= z)))
    return rows


def audit(V, win, z=Z, min_tasks=MIN_TASKS):
    """Single-pass and iterated flags (1-indexed steps) from verdicts V [N, G, H] and final results win [N, G]."""
    V, win = np.asarray(V, bool), np.asarray(win, bool)
    H = V.shape[-1]
    trusted, passes, flagged = np.ones(H, bool), [], []
    while True:
        rows = table(step_d(V, win, trusted), z, min_tasks)
        new = [r["step"] for r in rows if r["flagged"] and r["step"] not in flagged]
        passes.append(dict(untrusted=list(flagged), new=new, table=rows))
        if not new:
            break
        flagged = sorted(flagged + new)
        trusted[np.asarray(new) - 1] = False
    return dict(z=z, min_tasks=min_tasks, single=[r["step"] for r in passes[0]["table"] if r["flagged"]],
                iterated=flagged, gate_steps=" ".join(map(str, flagged)), passes=passes)


def sample(policy, vocab, n, G, H, seed, temperature=1.0):
    dev = next(policy.parameters()).device
    ep = sample_episodes(n, H, np.random.default_rng(seed), vocab.n_items, vocab.n_ptrs)
    gen = torch.Generator(device=dev).manual_seed(seed)
    policy.eval()
    with torch.no_grad():
        comp = generate(policy, torch.tensor(encode_prompts(ep, vocab), device=dev), vocab.layout(H).comp_len, vocab.PAD,
                        vocab.EOS, G=G, temperature=temperature, gen=gen)
    return ep, parse_completions(comp.cpu().numpy().reshape(n, G, -1), H, vocab, ep.ptr0[:, None])


def run(a):
    if a.kind not in "ASLJP":
        raise ValueError("one check per step is needed: kind A, S, L, J or P")
    dev = torch.device(a.device) if a.device else default_device()
    policy, vocab, base = load_checkpoint(a.ckpt, dev)
    vcfg = VerifierConfig(a.kind, 2, a.defect, (0,), None, a.at, "SLW", tuple(a.corrupt_steps), 0)
    ep, p = sample(policy, vocab, a.n, a.G, a.H, a.seed, a.temperature)
    v = verify(vcfg, ep, p)
    if not v.mask.all():
        raise ValueError("every check must be graded")
    V, win = v.scores > 0.5, exact_final(ep, p) > 0.5
    res = audit(V, win)
    trig = triggers(ep, vcfg.blind_ops, vcfg.at, vcfg.corrupt_steps) if a.defect != "none" else np.zeros(ep.ops.shape, bool)
    out = dict(ckpt=os.path.basename(a.ckpt), base_mode=base.get("mode"), verifier=vcfg.name, kind=a.kind, defect=a.defect, at=a.at,
               corrupt_steps=list(a.corrupt_steps), H=a.H, n=a.n, G=a.G, seed=a.seed, temperature=a.temperature, device=str(dev),
               success=float(win.mean()), prompts_with_a_success=float(win.any(1).mean()),
               prompts_with_both=float((win.any(1) & ~win.all(1)).mean()), verdict_error=float((V != v.truth).mean()),
               key_corrupt_share_by_step=[float(x) for x in trig.mean(0)], **res)
    key = [t + 1 for t in range(a.H) if trig[:, t].all()]
    out["key_fixed_corrupt_steps"] = key
    out["key_flags_equal_fixed_corrupt_steps"] = bool(res["iterated"] == key)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)
    print(f"[audit] {out['ckpt']} {vcfg.name}: success {out['success']:.3f}, prompts with both kinds {out['prompts_with_both']:.3f}")
    for i, ps in enumerate(res["passes"]):
        rows = "  ".join(f"{r['step']}:{r['d']:+.2f}/{r['z']:+.1f}/{r['tasks']}{'*' if r['flagged'] else ''}" for r in ps["table"])
        print(f"[audit] pass {i + 1} (untrusted {ps['untrusted']}): step:d/z/prompts  {rows}")
    print(f"[audit] single pass flags {res['single']}; iterated flags {res['iterated']}; corrupted (key) {key}", flush=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--kind", default="S")
    ap.add_argument("--defect", default="none", choices=("none", "wrong_target"))
    ap.add_argument("--at", default="ops", choices=TRIGGERS)
    ap.add_argument("--corrupt-steps", type=int, nargs="*", default=[])
    ap.add_argument("--H", type=int, default=16)
    ap.add_argument("--n", type=int, default=2048)
    ap.add_argument("--G", type=int, default=16)
    ap.add_argument("--seed", type=int, default=AUDIT_SEED)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--device", default="")
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
