"""Sweeps on the tabular bench.

  python run.py flip30 [--task designed]   random_flip at 30% error vs bayes / blind_spot, H=8
  python run.py sweep  [--task designed]   H in {4,8,16,32}: bayes / blind_spot / matched
                                           random_flip, both credit schemes
Outputs go to results/<task>/. (Transformer runs: pipeline.py.)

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
from task import apply_actions, task_config
from verifiers import make_pool

LR_PER_STEP = 0.5
ITERS = {4: 400, 8: 400, 16: 1600, 32: 4000, 64: 8000}
CREDITS = ("end_only", "per_step")


def ceiling(H, task="designed", n=4000):
    """Reference success levels: (always apply the filter's mode call to your own previous
    arrangement, output the filter's MAP arrangement). The second is the Bayes-optimal
    success; the first is the best a pure FOLLOW policy (the bench's action set) can do."""
    p = make_pool(task_config(task, H), n, np.random.default_rng(5))
    c = apply_actions(p.offers, p.map_m, resync=p.reveal)
    return float(np.mean(c[:, -1] == p.states[:, -1])), float(np.mean(p.map_a[:, -1] == p.states[:, -1]))


def conditions(H, credit, task="designed"):
    iters = ITERS.get(H, 400)
    base = BenchConfig(H=H, credit=credit, task=task, lr=LR_PER_STEP * H, iters=iters,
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


def flip30(seeds, out, task):
    results = {}
    for credit in CREDITS:
        conds, err = conditions(8, credit, task)
        conds["random_flip/30pct"] = replace(conds["bayes"], verifier="random_flip", rate=0.30)
        for name, runs in run_conditions(conds, seeds).items():
            results[(credit, name)] = runs
            st, pk, fin = summarize(runs)
            rate = conds[name].rate
            print(f"{credit:9s} {name:20s} rate={rate:.3f}  success start {st:.3f} peak {pk:.3f}"
                  f" final {fin.mean():.3f} +- {fin.std():.3f}")
        print(f"  (blind_spot aggregate error on base rollouts: {err:.4f})")
    plots.bench_curves(results, out)


def sweep(Hs, seeds, out, task):
    table = {}
    for H in Hs:
        results = {}
        for credit in CREDITS:
            conds, err = conditions(H, credit, task)
            for name, runs in run_conditions(conds, seeds).items():
                results[(credit, name)] = runs
                st, pk, fin = summarize(runs)
                table[(credit, name, H)] = fin
                print(f"H={H:2d} {credit:9s} {name:20s} err={conds[name].rate if name.startswith('random') else err:.4f}"
                      f"  start {st:.3f} peak {pk:.3f} final {fin.mean():.3f} +- {fin.std():.3f}", flush=True)
        plots.bench_curves(results, f"{out}_curves_H{H}")
    ceil = np.array([ceiling(H, task) for H in Hs])
    print("always follow filter:", dict(zip(Hs, np.round(ceil[:, 0], 3))))
    print("filter MAP (Bayes-optimal):", dict(zip(Hs, np.round(ceil[:, 1], 3))))
    plots.success_vs_H(table, Hs, out, refs={"always follow filter": ceil[:, 0],
                                             "filter MAP (Bayes-optimal)": ceil[:, 1]})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["flip30", "sweep"])
    ap.add_argument("--task", default="designed")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--H", type=int, nargs="+", default=[4, 8, 16, 32])
    args = ap.parse_args()
    if args.what == "flip30":
        flip30(args.seeds, f"results/{args.task}/flip30_H8", args.task)
    else:
        sweep(args.H, args.seeds, f"results/{args.task}/sweep_H", args.task)


if __name__ == "__main__":
    main()
