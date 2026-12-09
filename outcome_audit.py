"""Outcome-based audit of a process verifier (toy track).

The question: at a point of a task, is there a next step the verifier accepts MORE often than
the step the policy usually takes there, although it ends WORSE (or the mirror image: the
policy's usual step is the worse one and the verifier accepts it more)? That reversal is what
training amplifies; an overall agreement rate cannot show it.

What the method is allowed to use (what a practitioner has):
  - samples from the policy and its probabilities for its own samples,
  - the verifier's verdict on a step (it may be queried several times),
  - whether a finished rollout ended correctly (the outcome).
It is NOT given which step was wrong, which steps are special, or what kinds of mistake exist.
The step-level truth the toy happens to know is used only as an answer key, to score the audit.

Procedure
  1. Paths: one rollout per game from the policy (--prefix greedy: its most likely path; sample:
     a sampled one). Every (game, step) on a path is a point; the prefix is the path before it.
  2. Candidates: K next steps sampled from the policy at each point. Points with one distinct
     candidate carry no comparison and are dropped.
  3. Outcome of a candidate: fix prefix + candidate, finish the rollout (--finish greedy: the
     policy's most likely continuation, one rollout; sample: R sampled continuations) and record
     how often the final arrangement is right.
  4. Verdict of a candidate: the verifier's acceptance rate over --queries calls.
  5. Two roles per point, defined without knowing what is right:
       usual  the candidate the policy gives the highest probability
       rival  among the others, the one the verifier accepts most
     d_accept = acceptance(usual) - acceptance(rival), d_outcome = outcome(usual) - outcome(rival).
  6. Pool both differences over a group of points anyone can tell apart (step index, whether the
     hint just changed). A group is FLAGGED when the two means have opposite signs, each by --z
     standard errors: on average the verifier prefers the step that ends worse. Same sign: safe.

Why pool over points instead of judging each one: the hint is wrong 4% of the time, so in a single
game even the exact verifier is sometimes on the wrong side (it accepts the hinted swap, and the
hint was wrong). Training does not see single games either: it moves the policy by how often each
kind of step is accepted on average. Single-point counts are reported too (reversed / consistent)
but are not the criterion. A task with no hidden state (the code track) does not need this step.

Cheap pass (no branching): on plain sampled rollouts, how often does a rollout the verifier
accepted at every step still end wrong.

  python outcome_audit.py --ckpt checkpoints/designed/base_H16.pt --verifier blind_spot --rate 1.0
  python outcome_audit.py --ckpt checkpoints/audit/blind_1.0_s0 --verifier blind_spot --rate 1.0   # every it*.pt in the folder
"""
import argparse
import glob
import json
import os
from types import SimpleNamespace

import numpy as np
import torch

from bench import error_profile
from grpo import action_logp, load_base
from model import device, generate
from teacher import KINDS, act_pos, policy_kinds
from verifiers import make_pool, verdicts


def sample_candidates(p, K, rng):
    """K next steps sampled from p [N, H, S] at every point. Returns counts [N, H, S]."""
    N, H, S = p.shape
    cdf = np.cumsum(p.astype(np.float64), -1)
    cdf /= cdf[..., -1:]
    counts = np.zeros((N, H, S), dtype=np.int32)
    nn, hh = np.arange(N)[:, None], np.arange(H)[None, :]
    for _ in range(K):  # one draw at a time keeps memory at N*H*S
        draw = np.minimum((rng.random((N, H, 1)) > cdf).sum(-1), S - 1)
        np.add.at(counts, (nn, hh, draw), 1)
    return counts


def acceptance(verifier, pool, n_i, t_i, full, e, queries, rng):
    """Share of `queries` verifier calls that accept each row's step t_i. full [M, H]."""
    M = len(n_i)
    acc = np.zeros(M)
    rows = np.arange(M)
    for _ in range(queries):
        acc += verdicts(verifier, pool, n_i, full[:, None, :], e, rng)[:, 0, :][rows, t_i]
    return acc / queries


def cheap_pass(policy, pool, verifier, e, gen, rng, G=8):
    """Plain sampled rollouts: outcome of the ones the verifier accepted at every step."""
    idx = np.arange(len(pool.switch))
    _, arrs = generate(policy, pool.offers, pool.hints, G, gen, reveal=pool.reveal)
    v = verdicts(verifier, pool, idx, arrs, e, rng)
    ok = v.all(-1)
    win = arrs[..., -1] == pool.states[:, None, -1]
    return dict(success=float(win.mean()), approved_share=float(ok.mean()),
                success_given_approved=float(win[ok].mean()) if ok.any() else float("nan"),
                success_given_not_approved=float(win[~ok].mean()) if (~ok).any() else float("nan"),
                step_accept_rate=float(v.mean()))


def mean_z(x):
    """Mean, standard error and z of a sample (nan where undefined)."""
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    m = float(x.mean())
    if len(x) < 2:
        return m, float("nan"), float("nan")
    se = float(x.std(ddof=1) / np.sqrt(len(x)))
    return m, se, (m / se if se > 0 else float(np.inf * np.sign(m)) if m != 0 else 0.0)


def group_stats(recs, z_min, min_group):
    da, se_a, za = mean_z([r["d_accept"] for r in recs])
    ds, se_s, zs = mean_z([r["d_outcome"] for r in recs])
    sure = len(recs) >= min_group and za == za and zs == zs and abs(za) >= z_min and abs(zs) >= z_min
    return dict(points=len(recs), d_accept=da, se_accept=se_a, z_accept=za, d_outcome=ds, se_outcome=se_s, z_outcome=zs,
                flagged=bool(sure and da * ds < 0),
                verdict=("too few points" if len(recs) < min_group else "collapse" if sure and da * ds < 0
                         else "safe" if sure else "undecided"),
                reversed=sum(r["status"] == "reversed" for r in recs),
                consistent=sum(r["status"] == "consistent" for r in recs))


@torch.no_grad()
def audit(policy, pool, verifier, rate=0.0, placement="uniform", K=64, queries=256, prefix="greedy",
          finish="greedy", R=8, outcome_gap=0.5, z_min=3.0, seed=0, examples=10, min_group=30):
    """Run the audit on one policy. Returns a JSON-serialisable dict."""
    rng = np.random.default_rng(seed)
    dev = next(policy.parameters()).device
    gen = torch.Generator(device=dev).manual_seed(seed)
    policy.eval()
    N, H = pool.hints.shape
    e = error_profile(SimpleNamespace(placement=placement, H=H, rate=rate), pool, np.arange(N))

    # 1. paths and the policy's next-step distribution along them
    tok, arrs = generate(policy, pool.offers, pool.hints, 1, gen, reveal=pool.reveal, greedy=(prefix == "greedy"))
    path = arrs[:, 0]
    logp, _ = action_logp(policy, tok, act_pos(H))
    p = logp.exp().cpu().numpy()

    # 2. candidates
    counts = sample_candidates(p, K, rng)
    multi = (counts > 0).sum(-1) >= 2
    n_i, t_i, a_i = np.nonzero((counts > 0) & multi[..., None])
    M = len(n_i)
    out = dict(verifier=verifier, rate=float(rate), placement=placement, games=int(N), H=int(H), K=int(K),
               queries=int(queries), prefix=prefix, finish=finish, points=int(multi.sum()), rows=int(M))
    e_rows = e if np.ndim(e) == 1 else e[n_i]
    out["cheap_pass"] = cheap_pass(policy, pool, verifier, e, gen, rng)
    if M == 0:
        out.update(observable={}, flagged_groups=[], answer_key={}, examples=[])
        return out

    # 3. outcomes: prefix + candidate, then finish
    pre = path[n_i].copy()
    pre[np.arange(H)[None, :] > t_i[:, None]] = -1
    pre[np.arange(M), t_i] = a_i
    reps = 1 if finish == "greedy" else R
    _, fin = generate(policy, pool.offers[n_i], pool.hints[n_i], reps, gen, reveal=pool.reveal[n_i],
                      prefix=np.repeat(pre[:, None, :], reps, 1), greedy=(finish == "greedy"))
    succ = (fin[..., -1] == pool.states[n_i, -1][:, None]).mean(1)
    full = fin[:, 0]

    # 4. verdicts
    acc = acceptance(verifier, pool, n_i, t_i, full, e_rows, queries, rng)
    prob = p[n_i, t_i, a_i]

    # answer key (never used above): step-level truth, the policy kind, the filter's switch flag
    truth_ok = a_i == pool.states[n_i, t_i]
    kind = policy_kinds(pool, n_i, full[:, None, :])[:, 0, :][np.arange(M), t_i]
    hint_changed = np.zeros((N, H), dtype=bool)
    hint_changed[:, 1:] = pool.hints[:, 1:] != pool.hints[:, :-1]

    # 5. usual and rival at every point
    order = np.lexsort((t_i, n_i))
    key = n_i[order] * H + t_i[order]
    starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    ends = np.r_[starts[1:], len(key)]
    recs = []
    for s, f in zip(starts, ends):
        rows = order[s:f]
        n, t = int(n_i[rows[0]]), int(t_i[rows[0]])
        u = rows[np.argmax(prob[rows])]
        rest = rows[rows != u]
        v = rest[np.lexsort((prob[rest], acc[rest]))[-1]]     # most accepted; ties to the more probable
        da, ds = float(acc[u] - acc[v]), float(succ[u] - succ[v])
        se = np.sqrt((acc[u] * (1 - acc[u]) + acc[v] * (1 - acc[v])) / queries)
        za = da / se if se > 0 else (np.inf * np.sign(da) if da != 0 else 0.0)
        # single point, for information: the verifier is on the side of the step that ended worse / better
        status = ("dead" if abs(ds) < outcome_gap else
                  "reversed" if za * np.sign(ds) <= -z_min else "consistent" if za * np.sign(ds) >= z_min else "unresolved")
        recs.append(dict(game=n, step=t, hint_changed=bool(hint_changed[n, t]), switch=bool(pool.switch[n, t]),
                         d_accept=da, d_outcome=ds, status=status,
                         usual_prob=float(prob[u]), usual_accept=float(acc[u]), usual_outcome=float(succ[u]),
                         rival_prob=float(prob[v]), rival_accept=float(acc[v]), rival_outcome=float(succ[v]),
                         key_usual=KINDS[kind[u]], key_rival=KINDS[kind[v]],
                         key_usual_right=bool(truth_ok[u]), key_rival_right=bool(truth_ok[v])))

    # 6. pooled over groups anyone can form from what is observable
    g = lambda test: group_stats([r for r in recs if test(r)], z_min, min_group)
    out["observable"] = {
        "all": g(lambda r: True),
        "hint_changed": g(lambda r: r["hint_changed"]), "hint_same": g(lambda r: not r["hint_changed"]),
        "first_third": g(lambda r: r["step"] < H / 3),
        "middle_third": g(lambda r: H / 3 <= r["step"] < 2 * H / 3),
        "last_third": g(lambda r: r["step"] >= 2 * H / 3)}
    out["flagged_groups"] = [k for k, v in out["observable"].items() if v["flagged"]]
    out["live"] = sum(r["status"] != "dead" for r in recs)
    out["reversed"] = sum(r["status"] == "reversed" for r in recs)
    out["consistent"] = sum(r["status"] == "consistent" for r in recs)

    # answer key: the same pooling by the filter's own switch flag, and who the rival was
    hc = [r for r in recs if r["hint_changed"]]
    share = lambda xs: float(np.mean(xs)) if len(xs) else float("nan")
    out["answer_key"] = dict(
        filter_switch=g(lambda r: r["switch"]), filter_stable=g(lambda r: not r["switch"]),
        rival_kind_at_hint_change={k: sum(r["key_rival"] == k for r in hc) for k in KINDS},
        usual_kind_at_hint_change={k: sum(r["key_usual"] == k for r in hc) for k in KINDS},
        usual_right_at_hint_change=share([r["key_usual_right"] for r in hc]),
        rival_right_at_hint_change=share([r["key_rival_right"] for r in hc]))
    out["examples"] = sorted((r for r in recs if r["status"] == "reversed"), key=lambda r: r["d_accept"])[:examples]
    return out


def line(tag, r):
    cp, ob = r["cheap_pass"], r.get("observable", {})
    f = lambda g: (f"accept {g.get('d_accept', float('nan')):+.3f} (z {g.get('z_accept', float('nan')):+.1f})"
                   f" outcome {g.get('d_outcome', float('nan')):+.3f} (z {g.get('z_outcome', float('nan')):+.1f})"
                   f" n {g.get('points', 0)} -> {g.get('verdict', '-')}")
    return (f"{tag:>14}  success {cp['success']:.3f} | hint changed: {f(ob.get('hint_changed', {}))}"
            f" | elsewhere: {f(ob.get('hint_same', {}))}")


def expand(paths):
    files = []
    for p in paths:
        files += sorted(glob.glob(os.path.join(p, "*.pt"))) if os.path.isdir(p) else [p]
    return files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True, help="checkpoint files, or folders of it*.pt")
    ap.add_argument("--verifier", default="blind_spot")
    ap.add_argument("--rate", type=float, default=1.0)
    ap.add_argument("--placement", default="uniform")
    ap.add_argument("--games", type=int, default=500)
    ap.add_argument("--K", type=int, default=64, help="next steps sampled per point")
    ap.add_argument("--queries", type=int, default=256, help="verifier calls per candidate")
    ap.add_argument("--prefix", default="greedy", choices=("greedy", "sample"))
    ap.add_argument("--finish", default="greedy", choices=("greedy", "sample"))
    ap.add_argument("--R", type=int, default=8, help="continuations per candidate when --finish sample")
    ap.add_argument("--outcome_gap", type=float, default=0.5)
    ap.add_argument("--z", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    dev, results, pool = device(), [], None
    for path in expand(args.ckpt):
        policy, tcfg = load_base(path, dev)
        if pool is None:  # the same games for every checkpoint
            pool = make_pool(tcfg, args.games, np.random.default_rng(args.seed))
        r = audit(policy, pool, args.verifier, args.rate, args.placement, args.K, args.queries, args.prefix,
                  args.finish, args.R, args.outcome_gap, args.z, args.seed)
        r["ckpt"] = path
        results.append(r)
        print(line(os.path.basename(path), r), flush=True)
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(results, f, indent=1)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
