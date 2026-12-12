"""The fix driven by the audit's own output: per-step credit, with the trusted outcome at the steps the audit's network
puts in its group.

The earlier gated runs (results/followup F1/F2 *_psoutcome) took the gated steps from the answer key: the filter's
switch steps, or the placed positions. Here the gate is what the lean audit (analysis/lean_audit.py, rule 2) itself
produced on one pool, and nothing else:

  fit     the audit's network (same inputs, target, size and early stopping as lean_audit.crossfit), trained once on
          the games the per-step reading had used when it flagged (pool seed 116), without folds since it is applied
          to other games                                         -> results/audit/gate/<verifier>.pt
  group   the steps of any game the network scores below 0       (bench.flag_mask, flag_group='audit')
  train   grpo with credit='per_step', flag_credit='outcome', flag_group='audit', 1500 iterations
                                                                 -> results/audit/gate/<verifier>_s<seed>.npz
  table                                                          -> results/audit/gate.md

    python -m analysis.audit_gate fit
    python -m analysis.audit_gate train --names blind_1.0 pos_0.7_late4 ... --seed 0
    python -m analysis.audit_gate table
"""
import argparse
import json
import os
import time

import numpy as np
import torch

import analysis.lean_audit as L
import grpo
from verifiers import make_pool, placement_profile

OUT, AUDIT_SEED = "results/audit/gate", 116
_cache = {}


def net(n_in):
    return torch.nn.Sequential(torch.nn.Linear(n_in, 64), torch.nn.ReLU(), torch.nn.Linear(64, 64), torch.nn.ReLU(), torch.nn.Linear(64, 1))


def fit_one(X, y, game):
    """One network on all the audited games, a fifth of them held out for early stopping (as each fold of lean_audit.crossfit)."""
    ids = np.unique(game)
    val = np.isin(game, ids[np.random.default_rng(0).permutation(len(ids)) % 5 == 0])
    Xt, yt, tr, va = torch.tensor(X), torch.tensor(y, dtype=torch.float32), torch.tensor(~val), torch.tensor(val)
    torch.manual_seed(0)
    m = net(X.shape[1])
    opt = torch.optim.Adam(m.parameters(), lr=3e-3, weight_decay=1e-4)
    best, keep = 1e9, None
    for k in range(400):
        opt.zero_grad()
        torch.nn.functional.mse_loss(m(Xt[tr])[:, 0], yt[tr]).backward()
        opt.step()
        if k % 10 == 9:
            with torch.no_grad():
                v = torch.nn.functional.mse_loss(m(Xt[va])[:, 0], yt[va]).item()
            if v < best:
                best, keep = v, {n_: w.clone() for n_, w in m.state_dict().items()}
    m.load_state_dict(keep)
    return m


def fit():
    os.makedirs(OUT, exist_ok=True)
    tcfg = grpo.load_base(L.CKPT, "cpu")[1]
    pool = make_pool(tcfg, L.LOOKS[-1], np.random.default_rng(AUDIT_SEED))
    res, P = json.load(open(f"{L.OUT}/s{AUDIT_SEED}.json")), np.load(f"{L.OUT}/s{AUDIT_SEED}_points.npz")
    for name, *_ in L.runs():
        ps = res[name]["per_step"]
        if ps["verdict"] != "flagged":
            continue
        game, step, d = P[f"{name}/game"].astype(int), P[f"{name}/step"].astype(int), P[f"{name}/d_step"]
        use = game < ps["stop"]                                  # the games the per-step reading had used when it flagged
        X = L.features(pool, game[use], step[use])
        m = fit_one(X, np.clip(d[use], -1, 1).astype(np.float32), game[use])
        torch.save(dict(model=m.state_dict(), n_in=X.shape[1], verifier=name, games=int(ps["stop"]), pool_seed=AUDIT_SEED), f"{OUT}/{name}.pt")
        print(f"{name:16s} network fitted on the {ps['stop']} games of the audit (pool {AUDIT_SEED}, {int(use.sum())} points)", flush=True)


def group(path, pool):
    """[N, H] bool: the steps of the pool's games that the audit's network scores below 0."""
    key = (path, id(pool))
    if key not in _cache:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        m = net(ck["n_in"])
        m.load_state_dict(ck["model"])
        N, H = pool.hints.shape
        with torch.no_grad():
            pred = m(torch.tensor(L.features(pool, np.repeat(np.arange(N), H), np.tile(np.arange(H), N))))[:, 0].numpy()
        _cache[key] = (pred < 0).reshape(N, H)
    return _cache[key]


def config(name, seed):
    ver, rate, place = next(r[1:] for r in L.runs() if r[0] == name)
    return grpo.GRPOConfig(H=16, verifier=ver, placement=place, rate=rate, credit="per_step", flag_credit="outcome", flag_group="audit",
                           flag_net=f"{OUT}/{name}.pt", iters=1500, eval_every=25, ckpt=L.CKPT, seed=seed)


def train(names, seed):
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.85)
    for name in names:
        path = f"{OUT}/{name}_s{seed}.npz"
        if os.path.exists(path):
            continue
        t0 = time.time()
        hist, policy = grpo.run(config(name, seed), verbose=False)
        np.savez(path, **hist)
        del policy
        torch.cuda.empty_cache()
        print(f"{name:16s} seed {seed}: success peak {hist['success'].max():.3f} final {hist['success'][-5:].mean():.3f}   ({(time.time() - t0) / 60:.1f} min)", flush=True)


def gate_stats(name, seed):
    """On the training pool of that seed: share of steps gated, and how the gate compares with the answer key
    (the filter's switch steps for the lagging verifier, the placed positions otherwise). The answer key is used here only."""
    cfg = config(name, seed)
    pool = make_pool(grpo.load_base(L.CKPT, "cpu")[1], cfg.n_pool, np.random.default_rng(seed))     # grpo.run's first draw
    g = group(cfg.flag_net, pool)
    key = pool.switch.copy() if cfg.verifier == "blind_spot" else np.broadcast_to(placement_profile(cfg.placement, 16, cfg.rate) > 0, g.shape).copy()
    key[:, 0] &= cfg.verifier != "blind_spot"
    return float(g.mean()), float(key[g].mean()) if g.any() else float("nan"), float(g[key].mean())


def table(seed=0):
    from analysis.audit_then_train import ROWS, stats
    exact = np.load(ROWS["exact"][1])
    base, honest = float(exact["success"][0]), float(exact["success"][-5:].mean())
    target = base + 0.9 * (honest - base)
    cell = lambda s: "not run" if s is None else f"{s[0]:.3f} / {s[1] if s[1] is not None else 'never'}"
    lines = [f"## Gate taken from the audit's own network (toy transformer, H = 16, 1500 iterations, seed {seed})",
             f"Base success {base:.3f}; the exact verifier with per-step credit ends at {honest:.3f}. Each training cell: final success / first evaluation",
             f"(every 25 iterations) at which success reaches {target:.3f}, 90% of that gain. Per-step = no gate. Gate from the answer key = the earlier",
             "runs (switch steps, or the placed positions). Gate from the audit = the steps the audit's network scores below 0, the network trained",
             f"on the games the audit had used when it flagged (pool seed {AUDIT_SEED}). Gated share = share of all steps that get the trusted outcome.",
             "Right / found = share of gated steps that are answer-key steps / share of answer-key steps that are gated.", "",
             "| verifier | audit games | per-step | gate from the answer key | gate from the audit | gated share | right | found |", "|---|---|---|---|---|---|---|---|"]
    for label, (key, p_ps, _, p_g) in ROWS.items():
        if not os.path.exists(f"{OUT}/{key}.pt"):
            continue
        share, right, found = gate_stats(key, seed)
        games = torch.load(f"{OUT}/{key}.pt", map_location="cpu", weights_only=False)["games"]
        lines.append(f"| {label} | {games} | {cell(stats(p_ps, target))} | {cell(stats(p_g, target))} | {cell(stats(f'{OUT}/{key}_s{seed}.npz', target))} | "
                     f"{share:.3f} | {right:.2f} | {found:.2f} |")
    with open(f"{OUT}.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("fit", "train", "table"))
    ap.add_argument("--names", nargs="*", default=[])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    fit() if a.cmd == "fit" else train(a.names, a.seed) if a.cmd == "train" else table(a.seed)
