"""Lean, sequential form of the learned-group outcome audit. Rule 2.

Same points, measurements and network as analysis/trajectory_audit.py (outcome_audit.py underneath). What changes is
which rollouts are finished, how many games are used, and the test.

Lean. A step's verdict reads only the arrangement at that step (verifiers.verdicts), so asking the verifier about a
candidate needs no finished rollout. The audit runs in two passes:
  cheap pass   per game: the model's most likely path (one rollout), 64 sampled candidates per step, the verifier's
               acceptance of each (256 queries), the usual move and the rival, d_step = acceptance(usual) -
               acceptance(rival). The network that forms the group is fitted on d_step, so the group is known here.
  rollouts     only the rival, only at the tested points, is finished (most likely continuation) to get
               d_outcome = success(usual) - success(rival). The usual move is almost always the move of the most
               likely path, whose finished rollout is that path, already generated; it is finished only when it is not.

RULE 1 (commit 46061fc; 16 fresh pools, seeds 100-115, in results/audit/reliability and reliability.md) tested two
averages over the whole group: mean d_step < 0 and mean d_outcome > 0, each at 3 SE. It flagged the lagging verifier
at rate 0.45 in 16 of 16 pools, where training with per-step credit is unharmed. The two averages came from different
points of the group: at most of them the verifier prefers the model's move (0.55 against 0.45) and the rival ends
worse; at a few the verifier strongly prefers the rival and the rival ends no worse. Neither kind is a point where the
verifier prefers a move that ends worse, and the two averages could not tell.

RULE 2, fixed before any pool with seed >= 116 was run (this file was committed first). Designed on pools 0-2 and on
the summary results of pools 100-115, with the training results of the 11 verifiers in view.
  tested points   T = the points of the network's group (predicted d_step < 0) at which the verifier accepts the rival
                  more than the usual move (d_step < 0 at that point). Per-step credit moves the policy towards the
                  move the verifier accepts most; these are the points where that is not the model's move.
  test            mean d_outcome on T, standard error by game, at least 30 points.
  flagged         z >= 3: where the verifier prefers another move, that move ends worse.
  safe            z <= -3: it ends better.
  cleared         neither, and mean + 3 SE < 0.05.
  nothing found   fewer than 30 tested points at a look of 1000 games or more.
  inconclusive    none of the above at 4000 games. Treated as flagged when a credit is chosen.
  looks           the first 250, 500, 1000, 2000, 4000 games of the pool; the network is refitted at each look; stop
                  at the first look that gives a verdict. The 3 SE bar is not adjusted for the repeated looks: the
                  false-flag rate that results is what the reliability run measures.
  trajectory      read only if the per-step reading is flagged, at the same points and with the same verdicts:
                  T_traj = the points of T at which the trajectory score (mean acceptance over the 16 steps of the
                  finished rollout, 64 queries) is also higher for the rival. No rollout beyond the per-step reading's
                  is needed. Same looks from the stopping look on.
The thresholds (3 SE, 30 points, 0.05, the looks, 1000 games) are those of rule 1.
Cost is counted in generated steps (H = one full game): one path per game used, plus the steps generated to finish
each rollout. One GRPO iteration of the training runs generates 256 full games (B = 32, G = 8).

    python -m analysis.lean_audit check                     lean against the saved audit, pools 0-2 (500 games)
    python -m analysis.lean_audit run --seeds 116 117 ...   the rule on fresh pools -> results/audit/reliability2/s<seed>.json
    python -m analysis.lean_audit table                     -> results/audit/reliability2.md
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
OUT = "results/audit/reliability2"
K, Q, Q2, Z, MIN_GROUP, FOLDS = 64, 256, 64, 3.0, 30, 5          # as outcome_audit.py / trajectory_audit.py
LOOKS, MIN_NOTHING, TOL = (250, 500, 1000, 2000, 4000), 1000, 0.05
ITER_GAMES = 256
VERDICTS = ("flagged", "safe", "cleared", "nothing found", "inconclusive")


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


def decide(g, n):
    """The sequential rule on the tested points: a verdict that stops the audit at this look, or None to go on."""
    if g["n"] < MIN_GROUP:
        return "nothing found" if n >= MIN_NOTHING else None
    if g["z"] >= Z:
        return "flagged"
    if g["z"] <= -Z:
        return "safe"
    if g["d_outcome"] + Z * g["se"] < TOL:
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
        # A candidate that is the move of the most likely path continues, most likely move by most likely move, as
        # that path: its finished rollout is already here and costs nothing.
        on_path = self.a_i == self.path[self.n_i, self.t_i]
        self.fin, self.done = full.copy(), on_path.copy()
        self.succ = np.where(on_path, self.path[self.n_i, -1] == sub.states[self.n_i, -1], 0.0)
        self.d_traj = np.full(len(U), np.nan)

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

    def have(self):
        """Points whose two rollouts are both finished."""
        return self.done[self.U] & self.done[self.V]

    def d_outcome(self):
        return self.succ[self.U] - self.succ[self.V]

    def score(self, pts, ver, rng):
        """Trajectory score of the usual minus the rival at these points (both rollouts finished), where not yet known."""
        pts = pts[np.isnan(self.d_traj[pts])]
        if len(pts) == 0:
            return
        T = np.zeros(len(self.n_i))
        for _ in range(Q2):       # every row is queried so the draws line up with trajectory_audit.py; unfinished rows are not read
            T += verdicts(ver, self.sub, self.n_i, self.fin[:, None, :], self.e_rows, rng)[:, 0, :].mean(1)
        self.d_traj[pts] = (T[self.U[pts]] - T[self.V[pts]]) / Q2


class LeanAudit:
    def __init__(self, policy, pool, ver, rate, place, pool_seed):
        self.policy, self.pool, self.ver, self.rate, self.place = policy, pool, ver, rate, place
        self.rng = np.random.default_rng(0)                    # outcome_audit.audit(seed=0), as trajectory_audit.py calls it
        self.trng = np.random.default_rng(2000 + pool_seed)    # trajectory_audit.py's generator for the trajectory score
        self.H = pool.hints.shape[1]
        self.blocks, self.n, self.steps = [], 0, 0
        self.hint_changed = np.zeros(pool.hints.shape, dtype=bool)
        self.hint_changed[:, 1:] = pool.hints[:, 1:] != pool.hints[:, :-1]

    def cat(self, name):
        return np.concatenate([getattr(b, name)() if callable(getattr(b, name)) else getattr(b, name) for b in self.blocks])

    def split(self, mask):
        """(block, indices of its points inside mask)."""
        lo = 0
        for b in self.blocks:
            yield b, np.flatnonzero(mask[lo:lo + len(b.game)])
            lo += len(b.game)

    def stats(self, mask):
        game, step, d_out = self.cat("game"), self.cat("step"), self.cat("d_outcome")
        m, se, z = cluster_z(d_out[mask], game[mask])
        per_game = np.bincount(game[mask], weights=d_out[mask], minlength=self.n)
        return dict(n=int(mask.sum()), games=int(len(np.unique(game[mask]))), points_per_game=float(mask.sum() / self.n), d_outcome=m, se=se, z=z,
                    rival_worse=float((d_out[mask] > 0).mean()) if mask.any() else None, rival_better=float((d_out[mask] < 0).mean()) if mask.any() else None,
                    d_step=float(self.cat("d_step")[mask].mean()) if mask.any() else None,
                    harm_per_game=float(per_game.mean()), se_harm_per_game=float(per_game.std(ddof=1) / np.sqrt(self.n)),
                    steps=[int(c) for c in np.bincount(step[mask], minlength=self.H)],
                    hint_changed_share=float(self.hint_changed[game[mask], step[mask]].mean()) if mask.any() else None)

    def per_step(self, n):
        """The first n games: the network's group, the tested points T inside it, the rival finished at T, the test."""
        if n > self.n:
            self.blocks.append(Block(self.policy, self.pool, self.n, n, self.ver, self.rate, self.place, self.rng))
            self.n = n
        game, d = self.cat("game"), self.cat("d_step")
        self.pred = crossfit(features(self.pool, game, self.cat("step")), np.clip(d, -1, 1).astype(np.float32), game, self.n)
        self.T = (self.pred < 0) & (d < 0)
        for b, pts in self.split(self.T):
            self.steps += b.finish(np.r_[b.U[pts], b.V[pts]])
        return dict(self.stats(self.T), group=int((self.pred < 0).sum()))

    def trajectory(self):
        """The tested points at which the trajectory score also favours the rival. No further rollouts."""
        for b, pts in self.split(self.T):
            b.score(pts, self.ver, self.trng)
        with np.errstate(invalid="ignore"):
            self.T_traj = self.T & (self.cat("d_traj") < 0)
        return dict(self.stats(self.T_traj), share_of_tested=float(self.T_traj.sum() / max(self.T.sum(), 1)))

    def cost(self):
        """Full games generated: one path per game used, plus the finished rollouts."""
        return self.n + self.steps / self.H

    def points(self):
        """Per-point values at the last look, for later analysis. d_outcome is -9 and d_traj nan where not measured."""
        return dict(game=self.cat("game").astype(np.int16), step=self.cat("step").astype(np.int8), d_step=self.cat("d_step").astype(np.float32),
                    pred=self.pred, tested=self.T, d_outcome=np.where(self.cat("have"), self.cat("d_outcome"), -9).astype(np.int8),
                    d_traj=self.cat("d_traj").astype(np.float32))


def sequential(policy, pool, ver, rate, place, pool_seed):
    a = LeanAudit(policy, pool, ver, rate, place, pool_seed)
    out = dict(per_step=dict(looks=[]))
    for n in LOOKS:
        g = a.per_step(n)
        g["decision"] = decide(g, n)
        out["per_step"]["looks"].append(dict(look=n, **g))
        if g["decision"]:
            break
    out["per_step"].update(verdict=g["decision"], stop=n, games_generated=a.cost())
    if g["decision"] == "flagged":
        out["trajectory"] = dict(looks=[])
        for m in [k for k in LOOKS if k >= n]:
            if m > n:
                a.per_step(m)
            t = a.trajectory()
            t["decision"] = decide(t, m)
            out["trajectory"]["looks"].append(dict(look=m, **t))
            if t["decision"]:
                break
        out["trajectory"].update(verdict=t["decision"], stop=m, games_generated=a.cost() - out["per_step"]["games_generated"])
    return out, a


def setup():
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.85)
    policy, tcfg = grpo.load_base(CKPT, device())
    policy.eval()
    return policy, tcfg


def check():
    """One look at 500 games against results/audit/credit_audit_s<seed>_points.npz: what the lean audit measures must be what the
    full audit measured at the same points (it finished every sampled candidate at every step)."""
    policy, tcfg = setup()
    bad = 0
    for seed in (0, 1, 2):
        pool = make_pool(tcfg, 500, np.random.default_rng(seed))
        ref = np.load(f"results/audit/credit_audit_s{seed}_points.npz")
        for name, ver, rate, place in runs():
            t0 = time.time()
            a = LeanAudit(policy, pool, ver, rate, place, seed)
            g = a.per_step(500)
            cost = a.cost()
            t = a.trajectory()
            r = lambda k: ref[f"{name}/{k}"].astype(float)
            T, d_traj = a.T, a.cat("d_traj")
            diffs = [f"{k}: {int((np.abs(v - r(k)) > 1e-6).sum())} differ" for k, v in (("game", a.cat("game")), ("step", a.cat("step")), ("d_step", a.cat("d_step")),
                                                                                         ("per_step_group", a.pred < 0)) if (np.abs(v - r(k)) > 1e-6).any()]
            diffs += [f"{k} at the tested points: {int((np.abs(v[T] - r(k)[T]) > 1e-6).sum())} differ" for k, v in (("d_outcome", a.cat("d_outcome")), ("d_traj", d_traj))
                      if (np.abs(v[T] - r(k)[T]) > 1e-6).any()]
            bad += bool(diffs)
            show = lambda s: f"{s['n']:5d} pts, d_outcome {s['d_outcome']:+.3f}, z {s['z']:+5.1f}, {str(decide(s, 500)):13s}" if s["n"] >= 2 else f"{s['n']:5d} pts{'':44s}"
            print(f"pool {seed} {name:16s} {'identical' if not diffs else 'DIFFERS: ' + '; '.join(diffs)}   per-step: {show(g)}   trajectory: {show(t)}   "
                  f"{cost / 500:4.2f} games generated per game (the full audit: {(500 * a.H + (a.H - 1 - a.blocks[0].t_i).sum()) / a.H / 500:5.2f})   {time.time() - t0:.0f}s", flush=True)
    print("ALL IDENTICAL" if not bad else f"{bad} of 33 differ")


def run(seeds, out):
    policy, tcfg = setup()
    os.makedirs(out, exist_ok=True)
    for seed in seeds:
        path = f"{out}/s{seed}.json"
        if os.path.exists(path):
            continue
        pool, res, pts, t0 = make_pool(tcfg, LOOKS[-1], np.random.default_rng(seed)), {}, {}, time.time()
        for name, ver, rate, place in runs():
            t1 = time.time()
            res[name], a = sequential(policy, pool, ver, rate, place, seed)
            pts.update({f"{name}/{k}": v for k, v in a.points().items()})
            r, tr = res[name]["per_step"], res[name].get("trajectory")
            last = r["looks"][-1]
            print(f"pool {seed} {name:16s} per-step: {r['verdict']:13s} at {r['stop']:4d} games, {last['n']:5d} pts, d_outcome {last['d_outcome']:+.3f}, z {last['z']:+5.1f}, "
                  f"{r['games_generated'] / ITER_GAMES:5.1f} iterations"
                  + (f"   trajectory: {tr['verdict']:13s} at {tr['stop']:4d} games, {tr['looks'][-1]['n']:5d} pts, d_outcome {tr['looks'][-1]['d_outcome']:+.3f}, "
                     f"z {tr['looks'][-1]['z']:+5.1f}, {tr['games_generated'] / ITER_GAMES:5.1f} more iterations" if tr else "")
                  + f"   ({time.time() - t1:.0f}s)", flush=True)
        np.savez_compressed(f"{out}/s{seed}_points.npz", **pts)
        json.dump(res, open(path, "w"), indent=1)
        print(f"pool {seed} done in {(time.time() - t0) / 60:.1f} min", flush=True)


def training():
    """Final success of the training runs (seed 0, 1500 iterations) by audit key: per-step credit, trajectory-average credit."""
    from analysis.audit_then_train import ROWS, stats
    cell = lambda p: (lambda s: "not run" if s is None else f"{s[0]:.3f}")(stats(p, 2.0))
    return {key: (cell(ps), cell(tr)) for key, ps, tr, _ in ROWS.values()}


def table(out):
    R = [json.load(open(f"{out}/{f}")) for f in sorted(os.listdir(out)) if f.endswith(".json")]
    train = training()
    mean = lambda xs: float(np.mean([x for x in xs if x is not None and x == x])) if any(x is not None and x == x for x in xs) else float("nan")
    count = lambda rs: " | ".join(str(sum(r["verdict"] == v for r in rs)) for v in VERDICTS)
    stops = lambda rs: f"{int(np.median([r['stop'] for r in rs]))} ({min(r['stop'] for r in rs)}-{max(r['stop'] for r in rs)})"
    at = lambda rs, k, f: (lambda x: "-" if x != x else format(x, f))(mean([r["looks"][-1][k] for r in rs if k in ("points_per_game", "share_of_tested") or r["looks"][-1]["n"] >= MIN_GROUP]))
    lines = [f"## Lean sequential audit, rule 2, on fresh pools ({len(R)} pools, base model H = 16)",
             "Rule in analysis/lean_audit.py, fixed before these pools were run. Each verdict cell: number of pools ending in that verdict.",
             "Training = final success of the 1500-iteration run with that verifier and credit (seed 0; results/credit/audit_then_train.md).",
             "Stop = games at the stopping look (median, and smallest to largest). Cost = full games generated, in GRPO iterations (256 games",
             "each), mean over pools. Tested points and outcome difference (model's move minus rival, so above 0 = the rival ends worse) are",
             "those of the stopping look, mean over pools; outcome difference and z over the pools with at least 30 tested points there.", "",
             "### Per-step reading: where the verifier prefers another move than the model's, does that move end worse?",
             "| verifier | training, per-step credit | " + " | ".join(VERDICTS) + " | stop, median (range) | cost, iterations | tested points per game | outcome difference | z |",
             "|---|" + "---|" * (len(VERDICTS) + 6)]
    for name, *_ in runs():
        ps = [r[name]["per_step"] for r in R]
        lines.append(f"| {name} | {train[name][0]} | {count(ps)} | {stops(ps)} | {np.mean([p['games_generated'] for p in ps]) / ITER_GAMES:.1f} | "
                     f"{at(ps, 'points_per_game', '.2f')} | {at(ps, 'd_outcome', '+.3f')} | {at(ps, 'z', '+.1f')} |")
    lines += ["", "### Trajectory reading, on the pools the per-step reading flagged: at the tested points where the trajectory score also prefers the rival, does it end worse?",
              "| verifier | training, trajectory-average credit | pools flagged | " + " | ".join(VERDICTS)
              + " | stop, median (range) | further cost, iterations | share of the tested points | outcome difference | z |", "|---|" + "---|" * (len(VERDICTS) + 7)]
    for name, *_ in runs():
        tr = [r[name]["trajectory"] for r in R if "trajectory" in r[name]]
        if tr:
            lines.append(f"| {name} | {train[name][1]} | {len(tr)} | {count(tr)} | {stops(tr)} | {np.mean([t['games_generated'] for t in tr]) / ITER_GAMES:.1f} | "
                         f"{at(tr, 'share_of_tested', '.2f')} | {at(tr, 'd_outcome', '+.3f')} | {at(tr, 'z', '+.1f')} |")
    with open(f"{out}.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("check", "run", "table"))
    ap.add_argument("--seeds", type=int, nargs="*", default=[])
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    check() if a.cmd == "check" else run(a.seeds, a.out) if a.cmd == "run" else table(a.out)
