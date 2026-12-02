"""Audit first, then choose the credit: what the rule picks for each verifier, and what that costs in speed.

    python -m analysis.audit_then_train          # writes results/credit/audit_then_train.md

Reads only finished runs (toy transformer, designed, H = 16, 1500 iterations, seed 0) and the trajectory audit of the
base model (analysis/trajectory_audit.py, results/audit/credit_audit_s{0,1,2}.json: three audit pools).

Rule, applied before any training:
  per-step reading is not `collapse` in any audit pool            -> per-step credit
  per-step reads `collapse`, trajectory reading never does        -> trajectory-average credit (end_only)
  both read `collapse`                                            -> per-step, with the trusted outcome at the
                                                                     positions the per-step reading flags (gated)
Flagged positions: those holding at least a tenth of the flagged points in every audit pool.
Speed: first evaluation at which success has covered 90% of the honest per-step run's gain over the base model.
"""
import json
import os

import numpy as np

A, D, F, FU = "results/audit", "results/designed/tf_H16", "results/designed/fig2_tf", "results/followup"
# verifier -> (audit key, per-step run, trajectory-average run, gated run or None)
ROWS = {
    "exact": ("bayes", f"{D}/per_step__bayes__s0.npz", f"{D}/end_only__bayes__s0.npz", f"{FU}/F1_bayes_psoutcome_H16_s0.npz"),
    "random flips, matched": ("flip_matched", f"{D}/per_step__random_flip-uniform__s0.npz", f"{D}/end_only__random_flip-uniform__s0.npz", None),
    "random flips, 30%": ("flip_30", f"{FU}/B8_flip30_H16_s0.npz", f"{A}/endonly_flip_30_s0.npz", None),
    "lagging 0.3": ("blind_0.3", f"{FU}/C2_rate0.3_H16_s0.npz", f"{A}/endonly_blind_0.3_s0.npz", None),
    "lagging 0.45": ("blind_0.45", f"{FU}/C2_rate0.45_H16_s0.npz", f"{A}/endonly_blind_0.45_s0.npz", None),
    "lagging 0.6": ("blind_0.6", f"{FU}/C2_rate0.6_H16_s0.npz", f"{A}/endonly_blind_0.6_s0.npz", None),
    "lagging 0.8": ("blind_0.8", f"{FU}/C2_rate0.8_H16_s0.npz", f"{A}/endonly_blind_0.8_s0.npz", None),
    "lagging 1.0": ("blind_1.0", f"{D}/per_step__blind_spot-uniform__s0.npz", f"{D}/end_only__blind_spot-uniform__s0.npz", f"{FU}/F1_psoutcome_H16_s0.npz"),
    "placed, first four": ("pos_0.7_early4", f"{F}/norec__per_step__early4__s0.npz", f"{F}/norec__end_only__early4__s0.npz", f"{FU}/F2_early4_psoutcome_H16_s0.npz"),
    "placed, scattered": ("pos_0.7_scat4", f"{F}/norec__per_step__scat4__s0.npz", f"{F}/norec__end_only__scat4__s0.npz", f"{FU}/F2_scat4_psoutcome_H16_s0.npz"),
    "placed, last four": ("pos_0.7_late4", f"{F}/norec__per_step__late4__s0.npz", f"{F}/norec__end_only__late4__s0.npz", f"{FU}/F1_late4_psoutcome_H16_s0.npz"),
}


def flagged_positions(audits, key, reading="per_step"):
    keep = None
    for a in audits:
        steps = np.array(a[key][reading]["steps"], float)
        pos = set(np.flatnonzero(steps >= 0.1 * max(steps.sum(), 1)).tolist()) if steps.sum() else set()
        keep = pos if keep is None else keep & pos
    return sorted(keep)


def choose(audits, key):
    ps = [a[key]["per_step"]["verdict"] for a in audits]
    tr = [a[key]["trajectory"]["verdict"] for a in audits]
    if "collapse" not in ps:
        return "per-step", ps, tr
    return ("gated" if "collapse" in tr else "trajectory"), ps, tr


def stats(path, target):
    if not path or not os.path.exists(path):
        return None
    h = np.load(path)
    hit = h["success"] >= target
    return float(h["success"][-5:].mean()), (int(h["iter"][np.argmax(hit)]) if hit.any() else None)


def short(vs):
    m = {"collapse": "C", "undecided": "u", "safe": "s", "too few points": "-"}
    return "".join(m[v] for v in vs)


def main():
    audits = [json.load(open(f"{A}/credit_audit_s{s}.json")) for s in range(3)]
    h0 = np.load(ROWS["exact"][1])
    base, honest = float(h0["success"][0]), float(h0["success"][-5:].mean())
    target = base + 0.9 * (honest - base)
    cell = lambda s: "not run" if s is None else f"{s[0]:.3f} / {s[1] if s[1] is not None else 'never'}"
    lines = ["## Audit first, then choose the credit (toy transformer, designed, H = 16, 1500 iterations, seed 0)",
             f"Base success {base:.3f}; the exact verifier with per-step credit ends at {honest:.3f}. Each credit cell: final success / first",
             f"evaluation (every 25 iterations) at which success reaches {target:.3f}, 90% of that gain. Audit columns: the reading in each of",
             "three audit pools (C collapse, u undecided, s safe, - too few points to read). Gated = per-step with the trusted outcome",
             "at the flagged positions. The speed mark is a first crossing: a run that reaches it and collapses afterwards shows a",
             "low final success next to an iteration (lagging 0.8 per-step, scattered trajectory). The placed-blind-spot per-step and",
             "trajectory runs were evaluated every 10 iterations, the rest every 25.", "",
             "| verifier | audit, per-step | audit, trajectory | rule picks | flagged positions | per-step | trajectory | gated | picked |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, (key, p_ps, p_tr, p_g) in ROWS.items():
        pick, ps, tr = choose(audits, key)
        pos = flagged_positions(audits, key) if "collapse" in ps else []
        share = [a[key]["per_step"]["hint_changed_share"] for a in audits if a[key]["per_step"]["verdict"] == "collapse"]
        if share and min(share) > 0.9:
            pos = "steps where the hint changed"
        s = {"per-step": stats(p_ps, target), "trajectory": stats(p_tr, target), "gated": stats(p_g, target)}
        lines.append(f"| {name} | {short(ps)} | {short(tr)} | {pick} | {pos if pos else '–'} | {cell(s['per-step'])} | {cell(s['trajectory'])} | "
                     f"{cell(s['gated'])} | {cell(s[pick])} |")
    os.makedirs("results/credit", exist_ok=True)
    with open("results/credit/audit_then_train.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines).replace("–", "-"))


if __name__ == "__main__":
    main()
