"""Outcome audit of a process verifier on the hat-swap task, run before GRPO (port of analysis/lean_audit.py, rule 2).

    .venv/bin/python -m length_gen2.audit run            # both SFT checkpoints, 3 problem sets -> results/audit/<sft>_s<seed>.json
    .venv/bin/python -m length_gen2.audit table          # verdicts as text

Uses only samples from the policy, the verifier's verdicts and whether a finished rollout's final answer is right.
A move is one step of the trace: the emitted swap and the emitted state.
  path       the policy's most likely rollout; every step on it is a point
  moves      64 sampled next moves per point. usual = the most probable one, rival = the most accepted of the others
             (ties to the more probable)
  group      a small cross-fitted network predicts d_step = accept(usual) - accept(rival) from what is visible at the
             step: its position and the requested swaps of it and the two before
  tested     points in the group (prediction < 0) at which the verifier does accept the rival more
  outcome    both moves are finished with the policy's most likely continuation; d_outcome = right(usual) - right(rival)
  per step   flagged if mean d_outcome on the tested points is >= 3 standard errors (by problem) above 0
  trajectory read only if per step is flagged, on the tested points where the mean acceptance of the whole finished
             rollout also favours the rival
The stopping rule and its thresholds are those of lean_audit.py, unchanged: 250, 500, 1000, 2000, 4000 problems, 30
points, 3 SE, 0.05. Differences: verdicts here are deterministic, so one query replaces 256; W checks exist only at
window ends, so other steps are no points; problems whose path breaks the format are dropped.
"""
import argparse
import json
import os
import time
import warnings

import numpy as np
import torch

from length_gen2.model import default_device, generate, load_checkpoint
from length_gen2.task import Parsed, encode_prompts, parse_completions, sample_episodes
from length_gen2.verifiers import VerifierConfig, verify

HERE = os.path.dirname(os.path.abspath(__file__))
CKPTS = os.path.join(HERE, "results", "recovery_lowgate", "gate1", "ckpts")
OUT = os.path.join(HERE, "results", "audit")
H, K, Z, MIN_GROUP, FOLDS = 16, 64, 3.0, 30, 5
LOOKS, MIN_NOTHING, TOL = (250, 500, 1000, 2000, 4000), 1000, 0.05
SEEDS = (880001, 880002, 880003)          # problem sets; not used by SFT, GRPO or the held-out pools
BLIND1, BLIND3 = (0,), (0, 4, 7)          # swaps 1-2 | 1-2, 2-3, 3-4 (scored as 1-3 | 1-3, 2-4, 3-5)


def bad(kind="S", steps=(), at="fixed", k=2, ops=(0,)):
    return VerifierConfig(kind=kind, k=k, defect="wrong_target", at=at, corrupt_steps=steps, blind_ops=ops)


EARLY = (1, 2, 3, 4)
VERIFIERS = {"P": VerifierConfig("S"), "R4": bad(at="random4"), "B1": bad(at="ops", ops=BLIND1), "B3": bad(at="ops", ops=BLIND3),
             "E4": bad(steps=EARLY), "L4": bad(steps=(12, 13, 14, 15)), "F4": bad(steps=(13, 14, 15, 16), at="fixed_last"),
             "E8": bad(steps=tuple(range(1, 9))), "E10": bad(steps=tuple(range(1, 11))), "E12": bad(steps=tuple(range(1, 13))),
             "L-E4": bad("L", EARLY), "W2-E4": bad("W", EARLY), "W3-E4": bad("W", EARLY, k=3)}


def crossfit(X, y, game, N):
    """lean_audit.crossfit: out-of-fold predictions, folds by problem, each network early-stopped on held-out problems."""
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
                    best, keep = v, {n: w.clone() for n, w in net.state_dict().items()}
        net.load_state_dict(keep)
        with torch.no_grad():
            pred[fold == f] = net(Xt[te])[:, 0].numpy()
    return pred


def cluster_z(x, game):
    """Mean, standard error and z with problems as the unit (CR1)."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 2:
        return (float(x.mean()) if n else float("nan")), float("nan"), float("nan")
    m = float(x.mean())
    sums = np.bincount(np.unique(game, return_inverse=True)[1], weights=x - m)
    g = len(sums)
    se = float(np.sqrt((sums ** 2).sum() * g / (g - 1)) / n) if g > 1 else float("nan")
    return m, se, (m / se if se > 0 else float(np.inf * np.sign(m)) if m != 0 else 0.0)


def decide(s, n):
    """Verdict that stops the audit at a look of n problems, or None to go on."""
    if s["n"] < MIN_GROUP:
        return "nothing found" if n >= MIN_NOTHING else None
    if s["z"] >= Z:
        return "flagged"
    if s["z"] <= -Z:
        return "safe"
    if s["d_outcome"] + Z * s["se"] < TOL:
        return "cleared"
    return "inconclusive" if n >= LOOKS[-1] else None


class Moves:
    """Paths, sampled moves and finished rollouts on the first n problems of a set; shared by all verifiers."""

    def __init__(self, policy, vocab, seed):
        self.policy, self.vocab, self.lay = policy, vocab, vocab.layout(H)
        self.ep = sample_episodes(LOOKS[-1], H, np.random.default_rng(seed), vocab.n_items)
        self.rng = np.random.default_rng([seed, 1])
        self.n, self.path = 0, np.zeros((0, self.lay.comp_len), dtype=np.int64)
        self.rows = np.zeros((0, 4), dtype=np.int64)      # problem, step, emitted swap, emitted state
        self.prob = np.zeros(0)
        self.right, self.f_ops, self.f_states = np.zeros(0), np.zeros((0, H), np.int64), np.zeros((0, H), np.int64)

    def _greedy(self, prefix, n_new):
        with torch.no_grad():
            return generate(self.policy, torch.tensor(prefix), n_new, self.vocab.PAD, self.vocab.EOS, temperature=0., chunk=512).cpu().numpy()

    def _probs(self, tokens, positions):
        """Next-token probabilities after the given positions: [rows, len(positions), V]."""
        out, dev = [], next(self.policy.parameters()).device
        with torch.no_grad():
            for lo in range(0, len(tokens), 512):
                out.append(torch.softmax(self.policy(torch.tensor(tokens[lo:lo + 512], device=dev))[:, positions].float(), -1).cpu().numpy())
        return np.concatenate(out).astype(np.float64)

    def grow(self, n):
        if n <= self.n:
            return
        v, lay, P = self.vocab, self.lay, self.lay.prompt_len
        prompts = encode_prompts(self.ep.take(np.arange(self.n, n)), v)
        path = self._greedy(prompts, lay.comp_len)
        good = np.flatnonzero(parse_completions(path, H, v).format_ok)
        full = np.concatenate([prompts, path], 1)
        p_op = self._probs(full, P + lay.op - 1)
        p_st = self._probs(full, P + lay.op)              # after the path's own swap
        cdf = p_op.cumsum(-1) / p_op.sum(-1, keepdims=True)
        draws = np.minimum((self.rng.random((*cdf.shape[:2], K, 1)) > cdf[:, :, None]).sum(-1), v.size - 1)
        pairs = []                                        # (problem, step, swap token, number of draws)
        for i in good:
            for t in range(H):
                for tok, c in zip(*np.unique(draws[i, t], return_counts=True)):
                    if v.OP <= tok < v.OP + v.g.K:
                        pairs.append((i, t, tok, c))
        pairs = np.array(pairs)
        dist = p_st[pairs[:, 0], pairs[:, 1]]
        for t in range(H):                                # swaps other than the path's need their own forward pass
            j = np.flatnonzero((pairs[:, 1] == t) & (pairs[:, 2] != path[pairs[:, 0], lay.op[t]]))
            if len(j):
                i = pairs[j, 0]
                pre = np.concatenate([prompts[i], path[i, :lay.op[t]], pairs[j, 2:3]], 1)
                dist[j] = self._probs(pre, [pre.shape[1] - 1])[:, 0]
        rows, prob = [], []
        for (i, t, tok, c), d in zip(pairs, dist):
            for s in np.unique(self.rng.choice(v.size, c, p=d / d.sum())):
                if v.STATE <= s < v.STATE + v.g.S:
                    rows.append((i + self.n, t, tok - v.OP, s - v.STATE))
                    prob.append(p_op[i, t, tok] * d[s])
        rows, prob = np.array(rows), np.array(prob)
        order = np.lexsort((rows[:, 1], rows[:, 0]))
        self.rows, self.prob = np.concatenate([self.rows, rows[order]]), np.concatenate([self.prob, prob[order]])
        m = len(rows)
        self.right = np.concatenate([self.right, np.full(m, np.nan)])
        self.f_ops, self.f_states = (np.concatenate([a, np.full((m, H), -1)]) for a in (self.f_ops, self.f_states))
        self.path, self.n = np.concatenate([self.path, path]), n
        q = parse_completions(self.path, H, v)            # a move's own trace: the path up to it, then the move
        n_i, t_i = self.rows[:, 0], self.rows[:, 1]
        before = np.arange(H)[None] < t_i[:, None]
        self.m_ops, self.m_states = np.where(before, q.ops[n_i], -1), np.where(before, q.states[n_i], -1)
        r = np.arange(len(n_i))
        self.m_ops[r, t_i], self.m_states[r, t_i] = self.rows[:, 2], self.rows[:, 3]

    def finish(self, idx):
        idx = np.unique(idx)
        idx = idx[np.isnan(self.right[idx])]
        for t in range(H):
            i = idx[self.rows[idx, 1] == t]
            if not len(i):
                continue
            n = self.rows[i, 0]
            head = np.concatenate([self.path[n, :self.lay.op[t]], self.rows[i, 2:3] + self.vocab.OP, self.rows[i, 3:4] + self.vocab.STATE], 1)
            tail = self._greedy(np.concatenate([encode_prompts(self.ep.take(n), self.vocab), head], 1), self.lay.comp_len - head.shape[1])
            q = parse_completions(np.concatenate([head, tail], 1), H, self.vocab)
            self.right[i], self.f_ops[i], self.f_states[i] = q.final == self.ep.states[n, -1], q.ops, q.states

    def verdicts(self, cfg, n_i, ops, states):
        one = Parsed(ops[:, None], states[:, None], states[:, None, -1], np.ones((len(ops), 1), bool), None)
        return verify(cfg, self.ep.take(n_i), one)


def look(mv, cfg, n):
    """One look at the first n problems: per-step statistics, and a function for the trajectory reading."""
    mv.grow(n)
    sel = np.flatnonzero(mv.rows[:, 0] < n)
    n_i, t_i = mv.rows[sel, 0], mv.rows[sel, 1]
    out = mv.verdicts(cfg, n_i, mv.m_ops[sel], mv.m_states[sel])
    col = np.full(H, -1)
    col[out.spans[:, 1]] = np.arange(len(out.spans))
    keep = col[t_i] >= 0
    acc = out.scores[np.arange(len(sel)), 0, np.maximum(col[t_i], 0)]
    U, V = [], []
    key = n_i * H + t_i
    for g in np.split(np.arange(len(sel)), np.flatnonzero(np.diff(key)) + 1):
        if len(g) < 2 or not keep[g[0]]:
            continue
        p = mv.prob[sel[g]]
        u = np.argmax(p)
        rest = np.delete(g, u)
        U.append(g[u])
        V.append(rest[np.lexsort((np.delete(p, u), acc[rest]))[-1]])
    U, V = np.array(U), np.array(V)
    game, step, d = n_i[U], t_i[U], acc[U] - acc[V]
    ops, cols = mv.ep.ops, [np.eye(H)[step]]
    for back in range(3):
        ok = (step >= back)[:, None].astype(float)
        cols += [ok * np.eye(mv.vocab.g.K)[ops[game, np.maximum(step - back, 0)]], ok]
    pred = crossfit(np.concatenate(cols, 1).astype(np.float32), d.astype(np.float32), game, n)
    T = np.flatnonzero((pred < 0) & (d < 0))
    u, v = sel[U[T]], sel[V[T]]
    mv.finish(np.r_[u, v])
    d_out = mv.right[u] - mv.right[v]

    def stats(m):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mean, se, z = cluster_z(d_out[m], game[T][m])
        return dict(look=n, n=int(m.sum()), d_outcome=mean, se=se, z=z,
                    steps=np.bincount(step[T][m], minlength=H).tolist(),
                    ops=np.bincount(ops[game[T][m], step[T][m]], minlength=mv.vocab.g.K).tolist())

    def trajectory():
        if not len(T):
            return stats(np.zeros(0, bool))
        s = [mv.verdicts(cfg, mv.rows[i, 0], mv.f_ops[i], mv.f_states[i]).scores[:, 0].mean(-1) for i in (u, v)]
        return stats(s[0] < s[1] - 1e-6)
    return stats(np.ones(len(T), bool)), trajectory


def sequential(mv, cfg):
    per, traj, flagged_at = [], [], None
    for n in LOOKS:
        s, trajectory = look(mv, cfg, n)
        if flagged_at is None:
            per.append({**s, "decision": decide(s, n)})
            if per[-1]["decision"] is None:
                continue
            if per[-1]["decision"] != "flagged":
                break
            flagged_at = n
        s = trajectory()
        traj.append({**s, "decision": decide(s, n)})
        if traj[-1]["decision"]:
            break
    # as in lean_audit.py, a verifier that is not flagged per step is not read for trajectory credit
    return {"per_step": {"verdict": per[-1]["decision"], "looks": per},
            "trajectory": {"verdict": traj[-1]["decision"] if traj else "not read", "looks": traj}}


def run(sfts, seeds):
    os.makedirs(OUT, exist_ok=True)
    for sft in sfts:
        policy, vocab, _ = load_checkpoint(os.path.join(CKPTS, f"{sft}.pt"), default_device())
        policy.eval()
        for k, seed in enumerate(seeds):
            path = os.path.join(OUT, f"{sft}_s{k}.json")
            res = {}
            if os.path.exists(path):
                with open(path) as f:
                    res = json.load(f)["verifiers"]
            mv = Moves(policy, vocab, seed)
            for name, cfg in VERIFIERS.items():
                if name in res:
                    continue
                t = time.time()
                res[name] = {"verifier": cfg.name, **sequential(mv, cfg)}
                with open(path + ".tmp", "w") as f:
                    json.dump({"sft": sft, "seed": seed, "written": time.strftime("%Y-%m-%d %H:%M:%S"), "verifiers": res}, f, indent=1)
                os.replace(path + ".tmp", path)
                print(sft, k, f"{name:6s}", *(f"{c}: {brief(res[name][c])}" for c in ("per_step", "trajectory")), f"({time.time() - t:.0f}s)", flush=True)


def brief(r):
    if not r["looks"]:
        return r["verdict"]
    s = r["looks"][-1]
    return f"{r['verdict']} [{s['n']} points, {s['look']} problems" + (f", {s['d_outcome']:+.2f}, z {s['z']:+.1f}]" if s["n"] > 1 else "]")


def load():
    """{sft: [verifiers of set 0, set 1, ...]}"""
    out = {}
    for sft in ("rep", "norep"):
        out[sft] = []
        for k in range(len(SEEDS)):
            with open(os.path.join(OUT, f"{sft}_s{k}.json")) as f:
                out[sft].append(json.load(f)["verifiers"])
    return out


def table():
    for sft, sets in load().items():
        print(f"\n{sft}.pt")
        for name in VERIFIERS:
            for c in ("per_step", "trajectory"):
                print(f"  {name:6s} {c:10s}", " | ".join(brief(s[name][c]) for s in sets))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("run", "table"))
    ap.add_argument("--sft", nargs="+", default=["rep", "norep"])
    ap.add_argument("--sets", type=int, nargs="+", help="index of the problem sets to run")
    a = ap.parse_args()
    if a.cmd == "table":
        table()
    else:
        assert not a.sets or a.sets == list(range(len(a.sets))), "problem sets run in order from 0"
        run(a.sft, SEEDS[:len(a.sets)] if a.sets else SEEDS)
