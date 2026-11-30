"""Outcome audit with learned groups, read two ways: by the verifier's verdict on the single step, and by its
TRAJECTORY score. The audit's points, measurements and flag rule (outcome_audit.py) are unchanged; the hand-written
list of groups (hint just changed, thirds of the episode) is replaced by a search.

Trajectory-average credit (bench.advantages, credit="end_only") rewards a rollout by the mean of its step verdicts.
So at each decision point, for the model's usual step and the rival (as the audit defines them), the rollout is
finished and scored by the mean acceptance over all 16 steps (64 queries per step); d_traj = score(usual) -
score(rival). Per-step credit rewards the verdict on the step itself: d_step = accept(usual) - accept(rival).

For each of the two differences d:
  x     what is visible at a step: its position, and the hint and the two offered swaps of that step and the two
        before it. Nothing about the verifier, the truth, or which steps are special.
  fit   a small network predicts d from x (target clipped to one step's worth), cross-fitted over games (5 folds)
        and early-stopped on a fifth of the training games, so every point is scored by a network that never saw
        its game.
  S     the points with predicted d < 0: the kinds of step where the verifier's score prefers a different step
        from the model's own.
  read  outcome_audit.group_stats on S, unchanged: `collapse` if d < 0 and d_outcome > 0, each by 3 SE (at least
        30 points).

    python -m analysis.trajectory_audit <pool seed> <games>     # writes results/audit/credit_audit_s<seed>.json

Verifiers: the eight of audit_jobs.py base, plus the position-placed blind spot of fig2_tf.py (blind_spot_pos,
e = 0.7 on four positions). `switch` and the placement are never used; `hint_changed` only describes a found group.
"""
import json
import sys
import numpy as np
import torch
import grpo
import outcome_audit as oa
from model import device
from verifiers import make_pool, placement_profile, verdicts

seed, games = int(sys.argv[1]), int(sys.argv[2])
matched = json.load(open("results/audit/matched_rate.json"))["rate"]
RUNS = [("bayes", "bayes", 0.0, "uniform"), ("flip_matched", "random_flip", matched, "uniform"),
        ("flip_30", "random_flip", 0.3, "uniform")]
RUNS += [(f"blind_{r}", "blind_spot", r, "uniform") for r in (0.3, 0.45, 0.6, 0.8, 1.0)]
RUNS += [(f"pos_0.7_{p}", "blind_spot_pos", 0.7, p) for p in ("early4", "scat4", "late4")]
Q, Q2, Z, FOLDS = 256, 64, 3.0, 5
cap, o_gs, o_acc, o_sc = {}, oa.group_stats, oa.acceptance, oa.sample_candidates
oa.group_stats = lambda recs, z, m: (cap.setdefault("recs", recs), o_gs(recs, z, m))[1]


def acc_patch(verifier, pool, n_i, t_i, full, e, queries, rng):
    a = o_acc(verifier, pool, n_i, t_i, full, e, queries, rng)
    cap.update(n_i=n_i, t_i=t_i, full=full, e=e, acc=a)
    return a


oa.acceptance = acc_patch
oa.sample_candidates = lambda p, K, rng: (cap.update(p=p), o_sc(p, K, rng))[1]
policy, tcfg = grpo.load_base("checkpoints/designed/base_H16.pt", device())
pool = make_pool(tcfg, games, np.random.default_rng(seed))
N, H = pool.hints.shape


def features(game, step):
    cols = [np.eye(H)[step]]
    for back in range(3):
        s, ok = np.maximum(step - back, 0), (step - back >= 0)[:, None]
        cols += [ok * pool.hints[game, s][:, None], ok * np.eye(6)[pool.offers[game, s, 0]], ok * np.eye(6)[pool.offers[game, s, 1]], ok.astype(float)]
    return np.concatenate(cols, 1).astype(np.float32)


def crossfit(X, y, game):
    """Cross-fitted over games; each network is early-stopped on a fifth of its training games."""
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


def read(recs, d, game, step, scale):
    S = crossfit(features(game, step), np.clip(d * scale, -1, 1).astype(np.float32), game) < 0   # one step's worth at most
    g = o_gs([dict(r, d_accept=float(x)) for r, x, s in zip(recs, d, S) if s], Z, 30)
    pos = np.bincount(step[S], minlength=H)
    return g, S, pos


print(f"pool seed {seed}, {games} games")
out = {}
for name, ver, rate, place in RUNS:
    cap.clear()
    oa.audit(policy, pool, ver, rate, placement=place, K=64, queries=Q, seed=0, z_min=Z)
    recs, n_i, t_i, full, acc, p = cap["recs"], cap["n_i"], cap["t_i"], cap["full"], cap["acc"], cap["p"]
    M = len(n_i)
    prob = p[n_i, t_i, full[np.arange(M), t_i]]
    rng = np.random.default_rng(2000 + seed)
    T = np.zeros(M)
    for _ in range(Q2):
        T += verdicts(ver, pool, n_i, full[:, None, :], cap["e"], rng)[:, 0, :].mean(1)
    T /= Q2
    order = np.lexsort((t_i, n_i))
    key = n_i[order] * H + t_i[order]
    starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    U, V = np.zeros(len(starts), int), np.zeros(len(starts), int)
    for j, (s, e) in enumerate(zip(starts, np.r_[starts[1:], len(key)])):
        r = order[s:e]
        u = r[np.argmax(prob[r])]
        rest = r[r != u]
        U[j], V[j] = u, rest[np.lexsort((prob[rest], acc[rest]))[-1]]
    assert all(abs(recs[j]["usual_accept"] - acc[U[j]]) < 1e-12 for j in range(0, len(U), 41))
    game, step = n_i[U], t_i[U]
    d_step = np.array([r["d_accept"] for r in recs])
    d_traj = T[U] - T[V]
    for label, d, scale in (("per-step verdict", d_step, 1.0), ("trajectory score", d_traj, float(H))):
        g, S, pos = read(recs, d, game, step, scale)
        where = " ".join(f"{i + 1}:{c}" for i, c in enumerate(pos) if c >= 0.08 * max(S.sum(), 1))
        out.setdefault(name, {})["per_step" if scale == 1.0 else "trajectory"] = dict(
            n=int(S.sum()), d_score=g["d_accept"], z_score=g["z_accept"], d_outcome=g["d_outcome"], z_outcome=g["z_outcome"],
            verdict=g["verdict"], steps=[int(c) for c in pos],
            hint_changed_share=float(np.mean([r["hint_changed"] for r, k in zip(recs, S) if k])) if S.any() else None)
        print(f"{name:24s} {label:17s} group n {int(S.sum()):5d}  d_score {100 * g['d_accept']:+7.2f} (z {g['z_accept']:+6.1f})  "
              f"d_outcome {100 * g['d_outcome']:+6.1f} (z {g['z_outcome']:+5.1f})  {g['verdict']:9s} | steps: {where}", flush=True)
json.dump(out, open(f"results/audit/credit_audit_s{seed}.json", "w"), indent=1)
