"""What the audit detects, and what training then does. Reads finished runs only.

Two different things, kept apart:
  hazard          a property of the verifier and the base model, before any training: in some kind of situation the
                  verifier accepts, more often than the model's own move, a move that loses more games. In the toy it is
                  known by construction: the lagging verifier accepts the wrong move more often than the right one when
                  its rate is above 0.5, the placed verifiers do at their positions (0.7), the exact and random-flip
                  verifiers never do. This is what the audit's per-step reading claims to detect.
  realised harm   what a training run shows at its budget: final success below the exact-verifier run on the same seed by
                  more than DELTA, the largest such gap between the two harmless verifiers (exact, matched random flips)
                  over all horizons and seeds.
A hazard says training can be taught a losing move; whether and when it is depends on the horizon, the seed and the budget.

    python -m analysis.hazard_vs_harm        -> results/audit/hazard_vs_harm.md
"""
import glob
import json
import os

import numpy as np

import analysis.lean_audit as L
from analysis.audit_then_train import ROWS

HAZARD = {"blind_0.6", "blind_0.8", "blind_1.0", "pos_0.7_early4", "pos_0.7_scat4", "pos_0.7_late4"}
T = "results/designed/tf_H{}/{}__{}__s{}.npz"
final = lambda p: float(np.load(p)["success"][-5:].mean())


def runs(H, key, credit):
    """[(seed, iterations, final success)] of every finished run of this verifier and credit at this horizon."""
    name = {"bayes": "bayes", "flip_matched": "random_flip-uniform", "blind_1.0": "blind_spot-uniform"}.get(key)
    paths = {}
    if name:
        paths.update({(s, "main"): T.format(H, credit, name, s) for s in range(3)})
    if H == 16:
        p = next(v for v in ROWS.values() if v[0] == key)[1 if credit == "per_step" else 2]
        paths.setdefault((0, "main"), p)
        for q in glob.glob(p.replace("_s0.npz", "_s*.npz")):
            paths.setdefault((int(q.split("_s")[-1][:-4]), "main"), q)
    if H == 8 and key == "blind_1.0" and credit == "per_step":           # the longer runs of the same cell
        paths.update({(int(q.split("_s")[-1][:-4]), os.path.basename(q)[:-4]): q for q in glob.glob("results/followup/B5_H8_long*_s*.npz")})
    return [(s, int(np.load(p)["iter"][-1]), final(p)) for (s, _), p in sorted(paths.items(), key=lambda kv: (kv[0][1], kv[0][0])) if os.path.exists(p)]


def audit(H):
    d = L.OUT if H == 16 else f"results/audit/sweeps/H{H}"
    return [json.load(open(f"{d}/{f}")) for f in sorted(os.listdir(d)) if f.endswith(".json")] if os.path.isdir(d) else []


def main():
    exact = {(H, c, s): f for H in (8, 16, 32) for c in ("per_step", "end_only") for s, _, f in runs(H, "bayes", c)}
    delta = max(abs(exact[(H, c, s)] - f) for H in (8, 16, 32) for c in ("per_step", "end_only") for s, _, f in runs(H, "flip_matched", c))
    lines = ["## Hazard (what the audit detects) and realised harm (what training shows)",
             "Hazard, by construction: in some situation the verifier accepts a wrong move more often than the right one.",
             f"Realised harm: final success below the exact-verifier run of the same seed by more than {delta:.3f}, the largest gap between the two",
             "harmless verifiers over all horizons and seeds. Audit = fresh pools whose per-step reading ended flagged or inconclusive, rule 2 unchanged.",
             "Runs = seed: final success minus the exact run's (iterations); harmed runs in bold.", ""]
    for credit, lab, reading in (("per_step", "Per-step credit", "per_step"), ("end_only", "Trajectory-average credit", "trajectory")):
        lines += [f"### {lab}", "| horizon | verifier | hazard | audit: pools flagged | runs harmed | runs |", "|---|---|---|---|---|---|"]
        for H in (8, 16, 32):
            A = audit(H)
            for key in (A[0] if A else []):
                rs = runs(H, key, credit)
                if reading == "per_step":
                    v = [a[key]["per_step"]["verdict"] for a in A]
                    aud = f"{sum(x in ('flagged', 'inconclusive') for x in v)} of {len(v)}"
                else:
                    v = [a[key]["trajectory"]["verdict"] for a in A if "trajectory" in a[key]]
                    aud = f"{sum(x in ('flagged', 'inconclusive') for x in v)} of {len(v)}" if v else "not read"
                diff = [(s, it, f - exact[(H, credit, s)]) for s, it, f in rs if (H, credit, s) in exact]
                cell = ", ".join((f"**{s}: {d:+.3f} ({it})**" if -d > delta else f"{s}: {d:+.3f} ({it})") for s, it, d in diff)
                haz = ("yes" if key in HAZARD else "no") if reading == "per_step" else "-"
                lines.append(f"| {H} | {key} | {haz} | {aud} | {f'{sum(-d > delta for _, _, d in diff)} of {len(diff)}' if diff else 'not run'} | {cell if diff else ''} |")
        lines.append("")
    os.makedirs("results/audit", exist_ok=True)
    with open("results/audit/hazard_vs_harm.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
