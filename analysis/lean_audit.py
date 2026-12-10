"""Lean, sequential form of the learned-group outcome audit.

Same points, measurements, network and flag rule as analysis/trajectory_audit.py (outcome_audit.py underneath). What
changes is which rollouts are finished and how many games are used.

Lean. A step's verdict reads only the arrangement at that step (verifiers.verdicts), so asking the verifier about a
candidate needs no finished rollout. The audit runs in two passes:
  cheap pass   per game: the model's most likely path (one rollout), 64 sampled candidates per step, the verifier's
               acceptance of each (256 queries), the usual and the rival, d_accept. The network that forms the group
               is fitted on d_accept, so the group is known here.
  rollouts     only the usual and the rival, only at the steps inside the group, are finished (most likely
               continuation) to get d_outcome. trajectory_audit.py finished every sampled candidate at every step.
The trajectory reading needs the two finished rollouts at every step (its score is the mean acceptance over the whole
rollout), so it is run only when the per-step reading has flagged a group.

RULE, fixed before any fresh pool was run (this file was committed first; fresh pools are seeds >= 100).
  test            unchanged: on the group, mean d_accept and mean d_outcome, standard errors by game, |z| >= 3 on
                  both, at least 30 points; opposite signs = collapse, same sign = safe.
  looks           the first 250, 500, 1000, 2000, 4000 games of the pool; the network is refitted at each look; stop
                  at the first look that gives a verdict. The 3 SE bar is not adjusted for the repeated looks: the
                  false-flag rate that results is what the reliability run measures.
  flagged         collapse.
  safe            safe.
  cleared         neither, and mean d_outcome + 3 SE < 0.05: following the verifier in this group costs less than 5
                  points of final success.
  nothing found   no group of 30 points at a look of 1000 games or more.
  inconclusive    none of the above at 4000 games. Treated as flagged when a credit is chosen.
  trajectory      read only if the per-step reading is flagged; same looks from the stopping look on, same verdicts.
Cost is counted in generated steps (H = one full game): one path per game used, plus the steps generated to finish
each rollout. One GRPO iteration of the training runs generates 256 full games (B = 32, G = 8).

    python -m analysis.lean_audit check                     lean against the saved audit, pools 0-2 (500 games)
    python -m analysis.lean_audit run --seeds 100 101 ...   the rule on fresh pools -> results/audit/reliability/s<seed>.json
    python -m analysis.lean_audit table                     -> results/audit/reliability.md
"""
import argparse
import json
import os
import time
from dataclasses import fields
from types import SimpleNamespace

import numpy as np
import torch

import grpo
import outcome_audit as oa
from bench import error_profile
from model import device, generate
from teacher import act_pos
from verifiers import make_pool, verdicts

CKPT = "checkpoints/designed/base_H16.pt"
OUT = "results/audit/reliability"
K, Q, Q2, Z, MIN_GROUP, FOLDS = 64, 256, 64, 3.0, 30, 5          # as outcome_audit.py / trajectory_audit.py
LOOKS, MIN_NOTHING, TOL = (250, 500, 1000, 2000, 4000), 1000, 0.05
ITER_GAMES = 256


def runs():
    matched = json.load(open("results/audit/matched_rate.json"))["rate"]
    out = [("bayes", "bayes", 0.0, "uniform"), ("flip_matched", "random_flip", matched, "uniform"), ("flip_30", "random_flip", 0.3, "uniform")]
    out += [(f"blind_{r}", "blind_spot", r, "uniform") for r in (0.3, 0.45, 0.6, 0.8, 1.0)]
    return out + [(f"pos_0.7_{p}", "blind_spot_pos", 0.7, p) for p in ("early4", "scat4", "late4")]


def features(pool, game, step):
    """trajectory_audit.features: position, and the hint and two offered swaps of the step and the two before it."""
    H = pool.hints.shape[1]
    cols = [np.eye(H)[step]]
    for back in range(3):
        s, ok = np.maximum(step - back, 0), (step - back >= 0)[:, None]
        cols += [ok * pool.hints[game, s][:, None], ok * np.eye(6)[pool.offers[game, s, 0]], ok * np.eye(6)[pool.offers[game, s, 1]], ok.astype(float)]
    return np.concatenate(cols, 1).astype(np.float32)


def crossfit(X, y, game, N):
    """trajectory_audit.crossfit: cross-fitted over the N games; each network early-stopped on a fifth of its training games."""
    perm = np.random.default_rng(0).permutation(N)
    fold, val = perm[game] % FOLDS, (perm[game] // FOLDS) % 5 == 0
    pred = np.zeros(len(y), dtype=np.float32)
    Xt, yt = torch.tensor(X), torch.tensor(y, dtype=torch.float32)
    for f in range(FOLDS):
        torch.manual_seed(f)
        tr, va, te = torch.tensor((fold != f) & ~val), torch.tensor((fold != f) & val), torch.tensor(fold == f)
        net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 64), torch.nn.ReLU(), torch.nn.Linear(64, 64), torch.nn.ReLU(), torch.nn.Linear(64, 1))
        opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)
        best, keep = 1e9, None
        for k in range(400):
            opt.zero_grad()
            torch.nn.functional.mse_loss(net(Xt[tr])[:, 0], yt[tr]).backward()
            opt.step()
            if k % 10 == 9:
                with torch.no_grad():
                    v = torch.nn.functional.mse_loss(net(Xt[va])[:, 0], yt[va]).item()
                if v < best:
                    best, keep = v, {n_: w.clone() for n_, w in net.state_dict().items()}
        net.load_state_dict(keep)
        with torch.no_grad():
            pred[fold == f] = net(Xt[te])[:, 0].numpy()
    return pred


def cluster_z(x, game):
    """trajectory_audit.cluster_z: mean, standard error and z with games as the unit (CR1)."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 2:
        return (float(x.mean()) if n else float("nan")), float("nan"), float("nan")
    m = float(x.mean())
    sums = np.bincount(np.unique(game, return_inverse=True)[1], weights=x - m)
    G = len(sums)
    se = float(np.sqrt((sums ** 2).sum() * G / (G - 1)) / n) if G > 1 else float("nan")
    return m, se, (m / se if se > 0 else float(np.inf * np.sign(m)) if m != 0 else 0.0)


def group_verdict(d_accept, d_outcome, game):
    """trajectory_audit.group_verdict, plus the standard error of d_outcome (the `cleared` verdict needs it)."""
    da, _, za = cluster_z(d_accept, game)
    ds, se, zs = cluster_z(d_outcome, game)
    n = len(d_accept)
    sure = n >= MIN_GROUP and za == za and zs == zs and abs(za) >= Z and abs(zs) >= Z
    return dict(n=n, games=int(len(set(np.asarray(game).tolist()))), d_score=da, z_score=za, d_outcome=ds, se_outcome=se, z_outcome=zs,
                verdict=("too few points" if n < MIN_GROUP else "collapse" if sure and da * ds < 0 else "safe" if sure else "undecided"))


def decide(g, n):
    """The sequential rule: a verdict that stops the audit at this look, or None to go on."""
    v = g["verdict"]
    if v == "collapse":
        return "flagged"
    if v == "safe":
        return "safe"
    if v == "too few points":
        return "nothing found" if n >= MIN_NOTHING else None
    if g["se_outcome"] == g["se_outcome"] and g["d_outcome"] + Z * g["se_outcome"] < TOL:
        return "cleared"
    return "inconclusive" if n >= LOOKS[-1] else None


class Block:
    """Games lo..hi of a pool. The cheap pass happens here; rollouts are finished only on request."""

    def __init__(self, policy, pool, lo, hi, ver, rate, place, rng):
        self.policy, self.lo = policy, lo
        self.sub = sub = type(pool)(pool.cfg, *[getattr(pool, f.name)[lo:hi] for f in fields(pool)[1:]])
        N, H = sub.hints.shape
        self.e = error_profile(SimpleNamespace(placement=place, H=H, rate=rate), sub, np.arange(N))
        with torch.no_grad():
            tok, arrs = generate(policy, sub.offers, sub.hints, 1, None, reveal=sub.reveal, greedy=True)
            p = grpo.action_logp(policy, tok, act_pos(H))[0].exp().cpu().numpy()
        self.path = arrs[:, 0]
        counts = oa.sample_candidates(p, K, rng)
        multi = (counts > 0).sum(-1) >= 2
        self.n_i, self.t_i, self.a_i = np.nonzero((counts > 0) & multi[..., None])
        M = len(self.n_i)
        self.e_rows = self.e if np.ndim(self.e) == 1 else self.e[self.n_i]
        # outcome_audit.cheap_pass asks the verifier about 8 sampled rollouts per game at this point. Only its random
        # draws matter for what follows, and they depend on the shape alone, so they are made without the rollouts.
        verdicts(ver, sub, np.arange(N), np.zeros((N, 8, H), dtype=np.int64), self.e, rng)
        full = self.path[self.n_i].copy()                      # the verdict on step t reads only the entry at t
        full[np.arange(M), self.t_i] = self.a_i
        acc = oa.acceptance(ver, sub, self.n_i, self.t_i, full, self.e_rows, Q, rng)
        prob = p[self.n_i, self.t_i, self.a_i]
        order = np.lexsort((self.t_i, self.n_i))
        key = self.n_i[order] * H + self.t_i[order]
        starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
        U, V = np.zeros(len(starts), int), np.zeros(len(starts), int)
        for j, (s, f) in enumerate(zip(starts, np.r_[starts[1:], len(key)])):     # usual and rival, as outcome_audit.audit
            rows = order[s:f]
            u = rows[np.argmax(prob[rows])]
            rest = rows[rows != u]
            U[j], V[j] = u, rest[np.lexsort((prob[rest], acc[rest]))[-1]]
        self.U, self.V = U, V
        self.game, self.step, self.d_step = self.n_i[U] + lo, self.t_i[U], acc[U] - acc[V]
        self.fin, self.done, self.succ = full.copy(), np.zeros(M, bool), np.zeros(M)

    def finish(self, rows):
        """Finish the rollouts of these (point, candidate) rows; returns the number of steps generated."""
        rows = np.unique(rows[~self.done[rows]])
        if len(rows) == 0:
            return 0
        H = self.path.shape[1]
        n, t = self.n_i[rows], self.t_i[rows]
        pre = self.path[n].copy()
        pre[np.arange(H)[None, :] > t[:, None]] = -1
        pre[np.arange(len(rows)), t] = self.a_i[rows]
        with torch.no_grad():
            _, fin = generate(self.policy, self.sub.offers[n], self.sub.hints[n], 1, None, reveal=self.sub.reveal[n],
                              prefix=pre[:, None, :], greedy=True)
        self.fin[rows], self.succ[rows], self.done[rows] = fin[:, 0], fin[:, 0, -1] == self.sub.states[n, -1], True
        return int((H - 1 - t).sum())

    def d_outcome(self, pts):
        return self.succ[self.U[pts]] - self.succ[self.V[pts]]

    def d_traj(self, ver, rng):
        """Trajectory score of the usual minus the rival at every point (both must be finished)."""
        T = np.zeros(len(self.n_i))
        for _ in range(Q2):       # every row is queried so the draws line up with trajectory_audit.py; unfinished rows are not read
            T += verdicts(ver, self.sub, self.n_i, self.fin[:, None, :], self.e_rows, rng)[:, 0, :].mean(1)
        return (T[self.U] - T[self.V]) / Q2


class LeanAudit:
    def __init__(self, policy, pool, ver, rate, place, pool_seed):
        self.policy, self.pool, self.ver, self.rate, self.place = policy, pool, ver, rate, place
        self.rng = np.random.default_rng(0)                    # outcome_audit.audit(seed=0), as trajectory_audit.py calls it
        self.trng = np.random.default_rng(2000 + pool_seed)    # trajectory_audit.py's generator for the trajectory score
        self.H = pool.hints.shape[1]
        self.blocks, self.n, self.traj, self.steps = [], 0, [], dict(per_step=0, trajectory=0)
        self.hint_changed = np.zeros(pool.hints.shape, dtype=bool)
        self.hint_changed[:, 1:] = pool.hints[:, 1:] != pool.hints[:, :-1]

    def extend(self, n):
        if n > self.n:
            self.blocks.append(Block(self.policy, self.pool, self.n, n, self.ver, self.rate, self.place, self.rng))
            self.n = n

    def cat(self, name):
        return np.concatenate([getattr(b, name) for b in self.blocks])

    def read(self, d, scale, S_out=None):
        """Group = points the cross-fitted network scores below 0; then the test on it. Finishes the group's rollouts."""
        game, step = self.cat("game"), self.cat("step")
        S = crossfit(features(self.pool, game, step), np.clip(d * scale, -1, 1).astype(np.float32), game, self.n) < 0
        key = "per_step" if scale == 1.0 else "trajectory"
        d_out, lo = [], 0
        for b in self.blocks:
            pts = np.flatnonzero(S[lo:lo + len(b.game)])
            self.steps[key] += b.finish(np.r_[b.U[pts], b.V[pts]])
            d_out.append(b.d_outcome(pts))
            lo += len(b.game)
        g = group_verdict(d[S], np.concatenate(d_out), game[S])
        g.update(steps=[int(c) for c in np.bincount(step[S], minlength=self.H)],
                 hint_changed_share=float(self.hint_changed[game[S], step[S]].mean()) if S.any() else None)
        if S_out is not None:
            S_out.append(S)
        return g

    def per_step(self, n, S_out=None):
        self.extend(n)
        return self.read(self.cat("d_step"), 1.0, S_out)

    def trajectory(self, n, S_out=None):
        self.extend(n)
        for b in self.blocks[len(self.traj):]:                 # two finished rollouts at every point of the new games
            self.steps["trajectory"] += b.finish(np.r_[b.U, b.V])
            self.traj.append(b.d_traj(self.ver, self.trng))
        return self.read(np.concatenate(self.traj), float(self.H), S_out)

    def cost(self, key, games):
        """Full games generated: one path per game used, plus the finished rollouts."""
        return games + self.steps[key] / self.H


def sequential(policy, pool, ver, rate, place, pool_seed):
    a = LeanAudit(policy, pool, ver, rate, place, pool_seed)
    out = {}
    for n in LOOKS:
        g = a.per_step(n)
        g["decision"] = decide(g, n)
        out.setdefault("per_step", dict(looks=[]))["looks"].append(dict(look=n, **g))
        if g["decision"]:
            break
    out["per_step"].update(verdict=g["decision"], stop=n, games_generated=a.cost("per_step", n))
    if g["decision"] == "flagged":
        for m in [k for k in LOOKS if k >= n]:
            t = a.trajectory(m)
            t["decision"] = decide(t, m)
            out.setdefault("trajectory", dict(looks=[]))["looks"].append(dict(look=m, **t))
            if t["decision"]:
                break
        out["trajectory"].update(verdict=t["decision"], stop=m, games_generated=a.cost("trajectory", m - n))
    return out


def setup():
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.85)
    policy, tcfg = grpo.load_base(CKPT, device())
    policy.eval()
    return policy, tcfg


def check():
    """One look at 500 games, both readings, against results/audit/credit_audit_s<seed>.json and its points file."""
    policy, tcfg = setup()
    same = lambda a, b: (a is None and b is None) or (isinstance(a, str) and a == b) or (a != a and b != b) or (not isinstance(a, str) and a is not None and b is not None and abs(a - b) <= 1e-9)
    bad = 0
    for seed in (0, 1, 2):
        pool = make_pool(tcfg, 500, np.random.default_rng(seed))
        ref, pts = json.load(open(f"results/audit/credit_audit_s{seed}.json")), np.load(f"results/audit/credit_audit_s{seed}_points.npz")
        for name, ver, rate, place in runs():
            t0 = time.time()
            a, S = LeanAudit(policy, pool, ver, rate, place, seed), []
            lean = a.per_step(500, S)
            lean_cost = a.cost("per_step", 500)
            got = dict(per_step=lean, trajectory=a.trajectory(500, S))
            diffs = [f"{k}.{f}: {got[k][f]} vs {ref[name][k][f]}" for k in got for f in ("n", "games", "d_score", "z_score", "d_outcome", "z_outcome", "verdict", "hint_changed_share")
                     if not same(got[k][f], ref[name][k][f])]
            diffs += [f"{k}.steps" for k in got if got[k]["steps"] != ref[name][k]["steps"]]
            arr = dict(game=a.cat("game"), step=a.cat("step"), d_step=a.cat("d_step"), d_traj=np.concatenate(a.traj),
                       d_outcome=np.concatenate([b.d_outcome(np.arange(len(b.game))) for b in a.blocks]), per_step_group=S[0], trajectory_group=S[1])
            diffs += [f"points.{k}: {int((np.abs(v.astype(float) - pts[f'{name}/{k}'].astype(float)) > 1e-6).sum())} differ" for k, v in arr.items()
                      if v.shape != pts[f"{name}/{k}"].shape or (np.abs(v.astype(float) - pts[f"{name}/{k}"].astype(float)) > 1e-6).any()]
            bad += bool(diffs)
            print(f"pool {seed} {name:16s} {'identical' if not diffs else 'DIFFERS: ' + '; '.join(diffs)}   per-step reading: {lean['verdict']:14s} "
                  f"group {lean['n']:5d}, {lean_cost:6.0f} games generated ({lean_cost / 500:5.2f} per game; the saved audit: "
                  f"{(500 * a.H + (a.H - 1 - a.blocks[0].t_i).sum()) / a.H / 500:5.2f})   {time.time() - t0:.0f}s", flush=True)
    print("ALL IDENTICAL" if not bad else f"{bad} of 33 differ")


def run(seeds):
    policy, tcfg = setup()
    os.makedirs(OUT, exist_ok=True)
    for seed in seeds:
        path = f"{OUT}/s{seed}.json"
        if os.path.exists(path):
            continue
        pool, res, t0 = make_pool(tcfg, LOOKS[-1], np.random.default_rng(seed)), {}, time.time()
        for name, ver, rate, place in runs():
            t1 = time.time()
            res[name] = r = sequential(policy, pool, ver, rate, place, seed)
            tr = r.get("trajectory")
            print(f"pool {seed} {name:16s} per-step: {r['per_step']['verdict']:13s} at {r['per_step']['stop']:4d} games, {r['per_step']['games_generated'] / ITER_GAMES:6.1f} iterations"
                  + (f"   trajectory: {tr['verdict']:13s} at {tr['stop']:4d} games, {tr['games_generated'] / ITER_GAMES:6.1f} iterations" if tr else "")
                  + f"   ({time.time() - t1:.0f}s)", flush=True)
        json.dump(res, open(path, "w"), indent=1)
        print(f"pool {seed} done in {(time.time() - t0) / 60:.1f} min", flush=True)


def table():
    files = sorted(f for f in os.listdir(OUT) if f.endswith(".json"))
    R = [json.load(open(f"{OUT}/{f}")) for f in files]
    V = ("flagged", "safe", "cleared", "nothing found", "inconclusive")
    lines = [f"## Lean sequential audit on fresh pools ({len(R)} pools, base model H = 16)",
             "Rule in analysis/lean_audit.py, fixed before these pools were run. Each cell: number of pools ending in that verdict.",
             "Stop = games at the stopping look (median, and smallest to largest). Cost = full games generated, in GRPO iterations (256 games each), mean over pools.", "",
             "### Per-step reading: is there a group where the verifier prefers a move that ends worse?",
             "| verifier | " + " | ".join(V) + " | stop, median (range) | cost, iterations |", "|---|" + "---|" * (len(V) + 2)]
    for name, *_ in runs():
        ps = [r[name]["per_step"] for r in R]
        stop = [p["stop"] for p in ps]
        lines.append(f"| {name} | " + " | ".join(str(sum(p["verdict"] == v for p in ps)) for v in V)
                     + f" | {int(np.median(stop))} ({min(stop)}-{max(stop)}) | {np.mean([p['games_generated'] for p in ps]) / ITER_GAMES:.1f} |")
    lines += ["", "### Trajectory reading, on the pools the per-step reading flagged: does the trajectory score prefer it too?",
              "| verifier | pools flagged | " + " | ".join(V) + " | stop, median (range) | cost, iterations |", "|---|" + "---|" * (len(V) + 3)]
    for name, *_ in runs():
        tr = [r[name]["trajectory"] for r in R if "trajectory" in r[name]]
        if tr:
            stop = [t["stop"] for t in tr]
            lines.append(f"| {name} | {len(tr)} | " + " | ".join(str(sum(t["verdict"] == v for t in tr)) for v in V)
                         + f" | {int(np.median(stop))} ({min(stop)}-{max(stop)}) | {np.mean([t['games_generated'] for t in tr]) / ITER_GAMES:.1f} |")
    with open("results/audit/reliability.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("check", "run", "table"))
    ap.add_argument("--seeds", type=int, nargs="*", default=[])
    a = ap.parse_args()
    check() if a.cmd == "check" else run(a.seeds) if a.cmd == "run" else table()
