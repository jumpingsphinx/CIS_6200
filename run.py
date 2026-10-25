"""Sweeps on the tabular bench.

  python run.py flip30   random_flip at 30% error vs bayes / blind_spot at H=8
  python run.py sweep    H in {4,8,16,32}: bayes / blind_spot / matched random_flip,
                         both credit schemes

lr scales with H (lr = LR_PER_STEP * H): the update is a per-token mean, so each
position's logits get a 1/H share of the gradient; a fixed lr would make long horizons
learn slower and show up as a fake horizon effect.

Iterations also scale with H: at 400 iterations the bayes verifier at H=32 is far from its
ceiling (0.05 of 0.25 under end_only), so a fixed budget measures speed, not outcome.
"""
import argparse
from dataclasses import replace

import numpy as np

import plots
from bench import BenchConfig, base_aggregate_error, matched_flip, run
from task import TaskConfig, apply_actions
from verifiers import make_pool

LR_PER_STEP = 0.5
ITERS = {4: 400, 8: 400, 16: 1600, 32: 4000}
CREDITS = ("end_only", "per_step")


def ceiling(H, n=4000):
    """Truth success of always following the filter's mode call (what training can reach)."""
    p = make_pool(TaskConfig(H=H), n, np.random.default_rng(5))
    c = apply_actions(p.offers, p.map_m)
    return float(np.mean(c[:, -1] == p.states[:, -1]))


def conditions(H, credit):
    iters = ITERS.get(H, 400)
    base = BenchConfig(H=H, credit=credit, lr=LR_PER_STEP * H, iters=iters,
                       eval_every=max(10, iters // 40))
    bs = replace(base, verifier="blind_spot", placement="uniform", rate=1.0)
    err, _ = base_aggregate_error(bs)
    flip = matched_flip(base, err, "uniform")
    return {"bayes": base, "blind_spot/uniform": bs, "random_flip/uniform": flip}, err


def summarize(runs):
    s = np.stack([r["success"] for r in runs])
    return s[:, 0].mean(), s.max(1).mean(), s[:, -5:].mean(1)  # start, peak, final per seed


def run_conditions(conds, seeds):
    return {name: [run(replace(c, seed=s))[0] for s in range(seeds)] for name, c in conds.items()}


def flip30(seeds, out):
    results = {}
    for credit in CREDITS:
        conds, err = conditions(8, credit)
        conds["random_flip/30pct"] = replace(conds["bayes"], verifier="random_flip", rate=0.30)
        for name, runs in run_conditions(conds, seeds).items():
            results[(credit, name)] = runs
            st, pk, fin = summarize(runs)
            rate = conds[name].rate
            print(f"{credit:9s} {name:20s} rate={rate:.3f}  success start {st:.3f} peak {pk:.3f}"
                  f" final {fin.mean():.3f} +- {fin.std():.3f}")
        print(f"  (blind_spot aggregate error on base rollouts: {err:.4f})")
    plots.bench_curves(results, out)


def sweep(Hs, seeds, out):
    table = {}
    for H in Hs:
        results = {}
        for credit in CREDITS:
            conds, err = conditions(H, credit)
            for name, runs in run_conditions(conds, seeds).items():
                results[(credit, name)] = runs
                st, pk, fin = summarize(runs)
                table[(credit, name, H)] = fin
                print(f"H={H:2d} {credit:9s} {name:20s} err={conds[name].rate if name.startswith('random') else err:.4f}"
                      f"  start {st:.3f} peak {pk:.3f} final {fin.mean():.3f} +- {fin.std():.3f}", flush=True)
        plots.bench_curves(results, f"{out}_curves_H{H}")
    ceil = [ceiling(H) for H in Hs]
    print("ceiling (always follow filter):", dict(zip(Hs, np.round(ceil, 3))))
    plots.success_vs_H(table, Hs, out, ceiling=ceil)


def transformer(H, seeds, out, iters=400, lr=3e-5):
    """Transformer GRPO under bayes / blind_spot / random_flip matched to the blind spot's
    aggregate error on BASE-model rollouts; both credit schemes."""
    import grpo
    from model import device

    policy, tcfg = grpo.load_base(f"checkpoints/base_H{H}.pt", device())
    err = grpo.base_blind_error(policy, tcfg)
    print(f"blind_spot aggregate error on base-model rollouts: {err:.4f}")
    del policy
    results = {}
    for credit in CREDITS:
        base = grpo.GRPOConfig(H=H, credit=credit, iters=iters, lr=lr, ckpt=f"checkpoints/base_H{H}.pt")
        conds = {"bayes": base,
                 "blind_spot/uniform": replace(base, verifier="blind_spot", rate=1.0),
                 "random_flip/uniform": replace(base, verifier="random_flip", rate=err)}
        for name, c in conds.items():
            runs = [grpo.run(replace(c, seed=s), verbose=False)[0] for s in range(seeds)]
            results[(credit, name)] = runs
            st, pk, fin = summarize(runs)
            print(f"{credit:9s} {name:20s} rate={c.rate:.4f}  success start {st:.3f} peak {pk:.3f}"
                  f" final {fin.mean():.3f} +- {fin.std():.3f}"
                  f"  pi(other|switch) end {np.mean([r['pi_other_switch'][-1] for r in runs]):.3f}", flush=True)
    plots.bench_curves(results, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["flip30", "sweep", "transformer"])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--H", type=int, nargs="+", default=[4, 8, 16, 32])
    args = ap.parse_args()
    if args.what == "flip30":
        flip30(args.seeds, "results/flip30_H8")
    elif args.what == "transformer":
        for H in args.H:
            transformer(H, args.seeds, f"results/tf_H{H}")
    else:
        sweep(args.H, args.seeds, "results/sweep_H")


if __name__ == "__main__":
    main()
