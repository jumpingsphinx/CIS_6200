"""Simple detectors next to the lean audit, on the same 11 verifiers (base model H = 16).

Measured on plain sampled rollouts of the base model, as training sees them (N games x 8 rollouts, one verdict per step):
  error rate          share of step verdicts that differ from the exact verifier's. Needs the right answer per step.
  wrong and accepted  share of steps where the model's move is wrong and the verifier accepts it: how often the model
                      plays a move the verifier wrongly rewards (propensity x false-accept rate). Needs the right answer per step.
  right and rejected  share of steps where the move is right and the verifier rejects it. Needs the right answer per step.
  accepted wins more  success of the rollouts accepted at every step minus success of the others. Needs the final outcome only.
  score vs outcome    correlation, over rollouts, of the trajectory score (mean step verdict) with winning. Final outcome only.
From the saved training curves (seed 0, per-step credit):
  train and watch     train with the verifier and watch the trusted success on held-out games: first evaluation at which
                      success is below the run's own best so far by more than the largest such drop in the two harmless
                      runs (exact and matched random flips). Needs no reference run; cannot see a run that just ends lower.
A detector separates if every verifier with a hazard scores on one side of every verifier without one. Hazard, by
construction: in some situation the verifier accepts a wrong move more often than the right one (lagging rate above 0.5,
the placed blind spots at 0.7).

    python -m analysis.audit_baselines run      -> results/audit/baselines.json
    python -m analysis.audit_baselines table    -> results/audit/baselines.md
"""
import argparse
import json
import os
from types import SimpleNamespace

import numpy as np
import torch

import analysis.lean_audit as L
from bench import error_profile
from model import generate
from verifiers import make_pool, verdicts

OUT, N, G, SEED = "results/audit/baselines", 2000, 8, 7
HAZARD = {"blind_0.6", "blind_0.8", "blind_1.0", "pos_0.7_early4", "pos_0.7_scat4", "pos_0.7_late4"}


def run():
    policy, tcfg = L.setup()
    rng = np.random.default_rng(SEED)
    pool = make_pool(tcfg, N, rng)
    gen = torch.Generator(device=next(policy.parameters()).device).manual_seed(SEED)
    with torch.no_grad():
        _, arrs = generate(policy, pool.offers, pool.hints, G, gen, reveal=pool.reveal)
    idx = np.arange(N)
    win = arrs[..., -1] == pool.states[:, None, -1]
    right = verdicts("bayes", pool, idx, arrs, 0.0, rng).astype(bool)
    res = dict(games=N, rollouts=G, success=float(win.mean()))
    for name, ver, rate, place in L.runs():
        v = verdicts(ver, pool, idx, arrs, error_profile(SimpleNamespace(placement=place, H=tcfg.H, rate=rate), pool, idx), rng).astype(bool)
        ok = v.all(-1)
        res[name] = dict(error=float((v != right).mean()), wrong_accepted=float((v & ~right).mean()), right_rejected=float((~v & right).mean()),
                         accepted_share=float(ok.mean()),
                         accepted_wins_more=float(win[ok].mean() - win[~ok].mean()) if ok.any() and (~ok).any() else float("nan"),
                         score_outcome_corr=float(np.corrcoef(v.mean(-1).ravel(), win.ravel())[0, 1]) if v.mean(-1).std() > 0 else float("nan"))
        print(name, res[name], flush=True)
    json.dump(res, open(f"{OUT}.json", "w"), indent=1)


def watch():
    """Train and watch, from the saved curves: verifier -> (first evaluation iteration at which success has dropped from its own
    best by more than the harmless runs ever do, or None; best success; final success)."""
    from analysis.audit_then_train import ROWS
    h = {key: np.load(p) for key, p, _, _ in ROWS.values() if os.path.exists(p)}
    drop = lambda k: np.maximum.accumulate(h[k]["success"]) - h[k]["success"]
    noise = float(max(drop("bayes").max(), drop("flip_matched").max()))
    out = {}
    for k in h:
        d = drop(k) > noise
        out[k] = (int(h[k]["iter"][np.argmax(d)]) if d.any() else None, float(h[k]["success"].max()), float(h[k]["success"][-5:].mean()))
    return out, noise


def table():
    B = json.load(open(f"{OUT}.json"))
    R = [json.load(open(f"{L.OUT}/{f}")) for f in sorted(os.listdir(L.OUT)) if f.endswith(".json")]
    train, (seen, noise) = L.training(), watch()
    cols = [("error rate", "error", 1), ("wrong and accepted", "wrong_accepted", 1), ("right and rejected", "right_rejected", 1),
            ("accepted wins more", "accepted_wins_more", -1), ("score vs outcome", "score_outcome_corr", -1)]
    names = [r[0] for r in L.runs()]
    lines = [f"## Simple detectors next to the lean audit (base model H = 16; {B['games']} games x {B['rollouts']} sampled rollouts, success {B['success']:.3f})",
             "Hazard: by construction, the verifier accepts a wrong move more often than the right one in some situation. Training = final success with",
             "per-step credit (seed 0; exact verifier 0.528). Train and watch = first evaluation at which trusted success is below the run's own best",
             f"by more than {noise:.3f}, the largest such drop in the two harmless runs. Audit = pools flagged, of {len(R)}, and mean cost in games generated.", "",
             "| verifier | hazard | training | " + " | ".join(c[0] for c in cols) + " | train and watch, iterations | audit: flagged | audit: games, iterations |",
             "|---|---|---|" + "---|" * (len(cols) + 3)]
    for n in names:
        ps = [r[n]["per_step"] for r in R]
        lines.append(f"| {n} | {'yes' if n in HAZARD else 'no'} | {train[n][0]} | " + " | ".join(f"{B[n][k]:+.3f}" if s < 0 else f"{B[n][k]:.3f}" for _, k, s in cols)
                     + f" | {seen[n][0] if n in seen and seen[n][0] is not None else 'never'} | {sum(p['verdict'] in ('flagged', 'inconclusive') for p in ps)} | "
                     f"{np.mean([p['games_generated'] for p in ps]) / L.ITER_GAMES:.1f} |")
    lines += ["", "Does one threshold separate the verifiers with a hazard from those without?", ""]
    for lab, k, s in cols:
        haz, no = [s * B[n][k] for n in names if n in HAZARD], [s * B[n][k] for n in names if n not in HAZARD and B[n][k] == B[n][k]]
        worst = max((n for n in names if n not in HAZARD and B[n][k] == B[n][k]), key=lambda n: s * B[n][k])
        least = min((n for n in names if n in HAZARD), key=lambda n: s * B[n][k])
        lines.append(f"- {lab}: {'yes' if min(haz) > max(no) else 'no'} ({least} {B[least][k]:+.3f}, a hazard, against {worst} {B[worst][k]:+.3f}, none)")
    with open(f"{OUT}.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "table"))
    run() if ap.parse_args().cmd == "run" else table()
