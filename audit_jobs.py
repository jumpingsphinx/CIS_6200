"""Runs for the outcome audit (outcome_audit.py), toy track, H = 16. Sequential and resumable:
a finished file is skipped, so a crashed or interrupted call can simply be repeated.

  python audit_jobs.py base      before training: audit the base model under each verifier (no training,
                                 minutes). Verifiers: exact, random flips (matched to the blind spot's
                                 aggregate error, and 30%), blind spot at rates 0.3 / 0.45 / 0.6 / 0.8 / 1.0.
  python audit_jobs.py train     exact / matched flips / blind spot (rate 1), --seeds seeds, per-step credit,
                                 1500 iterations, the policy saved every --save_every iterations.
  python audit_jobs.py during    audit every saved checkpoint under the verifier that run trained on.
  python audit_jobs.py summary   the tables: what the audit said before training, and when it first
                                 flags a group during training against when true success peaks.

Outputs: results/audit/base_<verifier>.json, results/audit/<run>_s<seed>.npz (training curves),
results/audit/<run>_s<seed>_audit.json; checkpoints under checkpoints/audit/ (git-ignored).
"""
import argparse
import glob
import json
import os

import numpy as np

OUT = "results/audit"
CKDIR = "checkpoints/audit"
H = 16
BASE = f"checkpoints/designed/base_H{H}.pt"
BLIND_RATES = (0.3, 0.45, 0.6, 0.8, 1.0)


def matched_rate(dev):
    """Random-flip rate equal to the rate-1 blind spot's aggregate error on base rollouts."""
    import grpo
    path = f"{OUT}/matched_rate.json"
    if os.path.exists(path):
        return json.load(open(path))["rate"]
    policy, tcfg = grpo.load_base(BASE, dev)
    rate = float(grpo.base_blind_error(policy, tcfg))
    json.dump({"rate": rate}, open(path, "w"))
    return rate


def base_verifiers(dev):
    v = [("bayes", "bayes", 0.0), ("flip_matched", "random_flip", matched_rate(dev)), ("flip_30", "random_flip", 0.30)]
    return v + [(f"blind_{r}", "blind_spot", r) for r in BLIND_RATES]


def train_runs(dev):
    return [("bayes", "bayes", 0.0), ("flip_matched", "random_flip", matched_rate(dev)), ("blind_1.0", "blind_spot", 1.0)]


def run_audit(ckpts, verifier, rate, out, args, dev):
    import grpo
    import outcome_audit as oa
    from verifiers import make_pool
    if os.path.exists(out):
        print(f"{out}: done, skipping")
        return
    results, pool = [], None
    for path in ckpts:
        policy, tcfg = grpo.load_base(path, dev)
        if pool is None:
            pool = make_pool(tcfg, args.games, np.random.default_rng(args.audit_seed))
        r = oa.audit(policy, pool, verifier, rate, K=args.K, queries=args.queries, seed=args.audit_seed, z_min=args.z)
        r["ckpt"] = path
        results.append(r)
        print(oa.line(os.path.basename(path), r), flush=True)
    json.dump(results, open(out, "w"), indent=1)


def do_base(args, dev):
    for name, verifier, rate in base_verifiers(dev):
        print(f"== base model, {name} (rate {rate:.3f})")
        run_audit([BASE], verifier, rate, f"{OUT}/base_{name}.json", args, dev)


def do_train(args, dev):
    import grpo
    for seed in range(args.seeds):
        for name, verifier, rate in train_runs(dev):
            path = f"{OUT}/{name}_s{seed}.npz"
            if os.path.exists(path):
                print(f"{path}: done, skipping")
                continue
            cfg = grpo.GRPOConfig(H=H, verifier=verifier, rate=rate, credit="per_step", iters=args.iters, eval_every=25,
                                  seed=seed, ckpt=BASE, save_every=args.save_every, save_dir=f"{CKDIR}/{name}_s{seed}")
            print(f"== train {name} seed {seed}: {cfg}", flush=True)
            hist, _ = grpo.run(cfg, verbose=False)
            np.savez(path, **hist)


def do_during(args, dev):
    for seed in range(args.seeds):
        for name, verifier, rate in train_runs(dev):
            ckpts = sorted(glob.glob(f"{CKDIR}/{name}_s{seed}/it*.pt"))
            if not ckpts:
                print(f"{name}_s{seed}: no checkpoints (run `train` first)")
                continue
            print(f"== during training, {name} seed {seed}")
            run_audit(ckpts, verifier, rate, f"{OUT}/{name}_s{seed}_audit.json", args, dev)


def iteration(path):
    return int(os.path.basename(path)[2:-3])


def do_summary(args, dev=None):
    print("Before training (base model), pooled over the points where the hint just changed.")
    print("accept / outcome: the policy's usual step minus the rival the verifier likes best. Opposite signs = collapse.")
    print(f"{'verifier':>14} {'points':>7} {'accept':>8} {'z':>7} {'outcome':>8} {'z':>6}  {'audit says':<11} elsewhere")
    for path in sorted(glob.glob(f"{OUT}/base_*.json")):
        r = json.load(open(path))[0]
        ob = r.get("observable", {})
        hc, hs = ob.get("hint_changed", {}), ob.get("hint_same", {})
        print(f"{os.path.basename(path)[5:-5]:>14} {hc.get('points', 0):7d} {hc.get('d_accept', float('nan')):+8.3f} {hc.get('z_accept', float('nan')):+7.1f}"
              f" {hc.get('d_outcome', float('nan')):+8.3f} {hc.get('z_outcome', float('nan')):+6.1f}  {hc.get('verdict', '-'):<11} {hs.get('verdict', '-')}")
    print("\nDuring training. flag = first saved checkpoint where some observable group reads `collapse`.")
    print(f"{'run':>18} {'flag at':>8} {'group':>14} {'success peak at':>16} {'peak':>6} {'final':>6}")
    for path in sorted(glob.glob(f"{OUT}/*_audit.json")):
        rs = json.load(open(path))
        run = os.path.basename(path)[:-len("_audit.json")]
        hit = next(((iteration(r["ckpt"]), r["flagged_groups"]) for r in rs if r.get("flagged_groups")), (None, []))
        hp = f"{OUT}/{run}.npz"
        if os.path.exists(hp):
            h = np.load(hp)
            peak_it, peak, final = int(h["iter"][np.argmax(h["success"])]), float(h["success"].max()), float(h["success"][-5:].mean())
        else:
            peak_it, peak, final = -1, float("nan"), float("nan")
        print(f"{run:>18} {str(hit[0]):>8} {','.join(hit[1])[:14]:>14} {peak_it:16d} {peak:6.3f} {final:6.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("base", "train", "during", "summary"))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--iters", type=int, default=1500)
    ap.add_argument("--save_every", type=int, default=50)
    ap.add_argument("--games", type=int, default=500)
    ap.add_argument("--K", type=int, default=64)
    ap.add_argument("--queries", type=int, default=256)
    ap.add_argument("--audit_seed", type=int, default=0)
    ap.add_argument("--z", type=float, default=3.0)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if args.what == "summary":
        return do_summary(args)
    from model import device
    from pipeline import ensure_base
    dev = device()
    assert ensure_base(H, "designed"), "no base model"
    {"base": do_base, "train": do_train, "during": do_during}[args.what](args, dev)


if __name__ == "__main__":
    main()
