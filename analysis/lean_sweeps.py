"""Two checks of the lean audit with its rule unchanged (analysis/lean_audit.py, rule 2, commit e337a25).

  horizon   the same rule on the H = 8 and H = 32 base models, fresh pools (seeds >= 132), against the training runs at
            those horizons (results/designed/tf_H{8,32}: exact, matched random flips, lagging at rate 1.0; 3 seeds).
            Lagging 0.45 and 0.6 and 30% random flips are audited too; they have no training run there.
  queries   fewer verifier queries per candidate move (the rule uses 256) on H = 16 pools that were already used
            (seeds 116-121): development, not a test.
Cost is given in generated games and in verifier calls (one call = the verdict on one step of one rollout), both in
training iterations: one GRPO iteration generates 256 games and asks for 256 * H step verdicts.

    python -m analysis.lean_sweeps horizon --H 8 --seeds 132 133 ...   -> results/audit/sweeps/H8/s<seed>.json
    python -m analysis.lean_sweeps queries --Q 64 --seeds 116 117 ...  -> results/audit/sweeps/q64/s<seed>.json
    python -m analysis.lean_sweeps table                               -> results/audit/sweeps.md
"""
import argparse
import json
import os
import time

import numpy as np

import analysis.lean_audit as L
from verifiers import make_pool

OUT = "results/audit/sweeps"
TRAIN = {"bayes": "bayes", "flip_matched": "random_flip-uniform", "blind_1.0": "blind_spot-uniform"}


def verifiers(H):
    if H == 16:
        return L.runs()
    matched = json.load(open(f"results/designed/tf_H{H}/meta.json"))["blind_err"]      # the flip rate those training runs used
    return [("bayes", "bayes", 0.0, "uniform"), ("flip_matched", "random_flip", matched, "uniform"), ("flip_30", "random_flip", 0.3, "uniform"),
            ("blind_0.45", "blind_spot", 0.45, "uniform"), ("blind_0.6", "blind_spot", 0.6, "uniform"), ("blind_1.0", "blind_spot", 1.0, "uniform")]


def run(tag, H, Q, seeds):
    L.CKPT, L.Q = f"checkpoints/designed/base_H{H}.pt", Q
    policy, tcfg = L.setup()
    out = f"{OUT}/{tag}"
    os.makedirs(out, exist_ok=True)
    for seed in seeds:
        path = f"{out}/s{seed}.json"
        if os.path.exists(path):
            continue
        pool, res, t0 = make_pool(tcfg, L.LOOKS[-1], np.random.default_rng(seed)), {}, time.time()
        for name, ver, rate, place in verifiers(H):
            t1 = time.time()
            r, a = L.sequential(policy, pool, ver, rate, place, seed)
            rows = sum(len(b.n_i) for b in a.blocks)                                   # candidate moves asked about
            scored = sum(int((~np.isnan(b.d_traj)).sum()) for b in a.blocks)           # points whose two rollouts were scored
            r.update(H=H, Q=Q, games=a.n, calls=rows * Q + scored * 2 * a.H * L.Q2, games_generated=a.cost(),
                     greedy_success=float(np.mean(np.concatenate([b.path[:, -1] == b.sub.states[:, -1] for b in a.blocks]))))
            res[name] = r
            ps, tr = r["per_step"], r.get("trajectory")
            print(f"{tag} pool {seed} {name:16s} per-step: {ps['verdict']:13s} at {ps['stop']:4d} games, {ps['looks'][-1]['n']:5d} pts, d_outcome {ps['looks'][-1]['d_outcome']:+.3f}, "
                  f"z {ps['looks'][-1]['z']:+5.1f}" + (f"   trajectory: {tr['verdict']:13s} {tr['looks'][-1]['n']:5d} pts, z {tr['looks'][-1]['z']:+5.1f}" if tr else "")
                  + f"   games {r['games_generated'] / 256:5.1f} it, calls {r['calls'] / (256 * H):7.1f} it, most likely path wins {r['greedy_success']:.2f}   ({time.time() - t1:.0f}s)", flush=True)
        json.dump(res, open(path, "w"), indent=1)
        print(f"{tag} pool {seed} done in {(time.time() - t0) / 60:.1f} min", flush=True)


def trained(H, name):
    """Final success with per-step and with trajectory-average credit, mean of the 3 training seeds; None if not run."""
    if name not in TRAIN:
        return None
    f = lambda credit: float(np.mean([np.load(f"results/designed/tf_H{H}/{credit}__{TRAIN[name]}__s{s}.npz")["success"][-5:].mean() for s in range(3)]))
    return f("per_step"), f("end_only")


def table():
    lines = ["## Lean audit, rule 2 unchanged: other base models, and fewer verifier queries",
             "Each verdict cell: pools ending flagged / safe / cleared / nothing found / inconclusive. Training = final success, mean of 3 seeds",
             "(H = 16 rows without a 3-seed run: seed 0). Cost = mean over pools, in training iterations, for both readings together:",
             "games generated, and verifier calls (one iteration = 256 * H step verdicts).", ""]
    for tag in sorted(os.listdir(OUT), key=lambda t: (t[0] != "H", int(t[1:]) if t[0] == "H" else -int(t[1:]))):
        R = [json.load(open(f"{OUT}/{tag}/{f}")) for f in sorted(os.listdir(f"{OUT}/{tag}")) if f.endswith(".json")]
        if not R:
            continue
        first = next(iter(R[0].values()))
        H, Q = first["H"], first["Q"]
        seed0 = L.training() if H == 16 else {}
        lines += [f"### {tag}: base model H = {H}, {Q} queries per candidate move, {len(R)} pools; the most likely path wins {np.mean([v['greedy_success'] for r in R for v in r.values()]):.2f} of games",
                  "| verifier | training, per-step | per-step verdicts | stop, median (range) | training, trajectory-average | trajectory verdicts | games, iterations | verifier calls, iterations |",
                  "|---|---|---|---|---|---|---|---|"]
        for name in R[0]:
            ps = [r[name]["per_step"] for r in R]
            tr = [r[name]["trajectory"] for r in R if "trajectory" in r[name]]
            t = trained(H, name)
            t = (f"{t[0]:.3f}", f"{t[1]:.3f}") if t else seed0.get(name, ("not run", "not run"))
            cnt = lambda rs: " / ".join(str(sum(x["verdict"] == v for x in rs)) for v in L.VERDICTS)
            stop = [p["stop"] for p in ps]
            lines.append(f"| {name} | {t[0]} | {cnt(ps)} | {int(np.median(stop))} ({min(stop)}-{max(stop)}) | {t[1]} | {cnt(tr) if tr else 'not read'} | "
                         f"{np.mean([r[name]['games_generated'] for r in R]) / 256:.1f} | {np.mean([r[name]['calls'] for r in R]) / (256 * H):.1f} |")
        lines.append("")
    with open(f"{OUT}.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("horizon", "queries", "table"))
    ap.add_argument("--H", type=int, default=16)
    ap.add_argument("--Q", type=int, default=256)
    ap.add_argument("--seeds", type=int, nargs="*", default=[])
    a = ap.parse_args()
    table() if a.cmd == "table" else run(f"H{a.H}", a.H, 256, a.seeds) if a.cmd == "horizon" else run(f"q{a.Q}", 16, a.Q, a.seeds)
