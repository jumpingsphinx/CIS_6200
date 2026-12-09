"""Credit as the learning-algorithm knob: where the blind-spot gradient comes from and which credit removes it.

  python -m analysis.credit_sweeps [--only C1 C3 ...] [--workers 16]

Tabular bench, designed task. Each experiment writes results/credit/<exp>.md (prediction first, then the
observation) and summary.md concatenates them. Credits (bench.advantages / bench.credit_advantages):

  per_step   the step's own verdict                          (the process-reward default; gamma = 0)
  to_go      own verdict + later verdicts, discounted by gamma (reward-to-go)
  end_only   mean of all verdicts, same number on every step  (standard GRPO with a trajectory reward)
  outcome    trusted end result (final arrangement = truth), same number on every step
  ps+future  per_step, but at flagged steps the later verdicts only (own verdict dropped)
  ps+outcome per_step, but at flagged steps the trusted outcome

Flagged steps are the group an outcome audit would return: switch steps for the lagging verifiers, the placed
positions for the position-placed one (the answer key; an audit that located the blind spot exactly).

  C1  drift of the blind-spot logit at the base policy, split into the own-verdict and the later-verdict part
  C2  verifier x recovery x credit, H = 16: is the blind spot exploited, and what does success come to
  C3  gamma sweep under the lagging blind spot: how much of the future is needed
  C4  price with an honest verifier: speed and final success by horizon
"""
import argparse
import glob
import os
from dataclasses import replace

import numpy as np

from analysis.theory_sweeps import ITERS, cfg_for, onset, run_all
from bench import BenchConfig, advantages, error_profile, rollout
from task import task_config
from verifiers import make_pool, verdicts

OUT = "results/credit"
SEEDS = 3
CREDITS = {"per_step": dict(credit="per_step"), "end_only": dict(credit="end_only"), "to_go": dict(credit="to_go"),
           "outcome": dict(credit="outcome"), "ps+future": dict(credit="per_step", flag_credit="future"),
           "ps+outcome": dict(credit="per_step", flag_credit="outcome")}
VERIFIERS = {"bayes": dict(verifier="bayes"),
             "lag e=1": dict(verifier="blind_spot", rate=1.0),
             "lag e=0.6": dict(verifier="blind_spot", rate=0.6),
             "lag, truth-wrong e=1": dict(verifier="blind_spot_true", rate=1.0),
             "placed early4 e=0.7": dict(verifier="blind_spot_pos", placement="early4", rate=0.7, flag_group="placed"),
             "placed scat4 e=0.7": dict(verifier="blind_spot_pos", placement="scat4", rate=0.7, flag_group="placed"),
             "placed late4 e=0.7": dict(verifier="blind_spot_pos", placement="late4", rate=0.7, flag_group="placed")}
POS = {"early4": [1, 2, 3, 4], "scat4": [3, 7, 11, 15], "late4": [12, 13, 14, 15]}


def write_md(name, lines):
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/{name}.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def final(rs, key="success"):
    return float(np.mean([r[key][-5:].mean() for r in rs]))


# ------------------------------------------------------------------------------------------------ C1
def drift(task, vkw, H=16, n=20000, G=8, seed=0):
    """Expected update direction of the OTHER logit at switch steps, per position, at the base policy,
    under the additive weight R - group mean: own-verdict part, later-verdict part, and the end_only value.
    Per switch-step token: mean of A * (1[k = OTHER] - p_OTHER)."""
    cfg = BenchConfig(H=H, task=task, **vkw)
    rng = np.random.default_rng(seed)
    pool = make_pool(task_config(task, H), n, rng)
    idx = np.arange(n)
    theta = np.log(np.broadcast_to(np.array(cfg.base), (H, 2, 3)))
    k, cands, ctx, p = rollout(theta, pool, idx, G, rng)
    v = verdicts(cfg.verifier, pool, idx, cands, error_profile(cfg, pool, idx), rng)
    score = (k == 1) - p[:, None, :, 1]                               # [n, G, H]
    mask = np.broadcast_to(pool.switch[idx][:, None, :], k.shape)
    out = {}
    for name in ("per_step", "future", "end_only"):
        A = advantages(v, name, "mean_baseline")
        out[name] = np.array([(A[..., t] * score[..., t])[mask[..., t]].mean() if mask[..., t].any() else np.nan
                              for t in range(H)])
    return out


def C1(workers):
    lines = ["## C1  where the blind-spot gradient comes from (base policy, H=16, 20 000 prompts x 8, weight = R - group mean)",
             "Per switch-step token, the expected push on the OTHER logit, x100. `own` is per-step credit's push; `later` is what the",
             "later verdicts add; `own + later` is reward-to-go's push (exactly additive under this weight); `end-only` is the mean",
             "verdict's push (to_go / H plus the earlier verdicts, which carry no signal).",
             "Prediction: under a blind spot `own` > 0 at every position (that is the collapse); `later` < 0 and grows with the",
             "number of steps left, so `own + later` < 0 except at the last one or two positions; under the honest verifier both",
             "are < 0. With recovery every step the off-track cost is repaired, `later` -> 0 and reward-to-go has the sign of `own`.", ""]
    for task in ("designed", "designed_r1"):
        for vname in ("bayes", "lag e=1", "lag e=0.6", "lag, truth-wrong e=1"):
            d = drift(task, VERIFIERS[vname])
            tot = d["per_step"] + d["future"]
            ts = [t for t in range(1, 16)]
            lines += [f"**{task}, {vname}**", "", "| position | " + " | ".join(str(t) for t in ts) + " |", "|---|" + "---|" * len(ts)]
            for lab, arr in (("own", d["per_step"]), ("later", d["future"]), ("own + later", tot), ("end-only", d["end_only"])):
                lines.append(f"| {lab} | " + " | ".join(f"{100 * arr[t]:+.2f}" for t in ts) + " |")
            pos = [t for t in ts if tot[t] > 0]
            lines += ["", f"positions where reward-to-go still pushes toward OTHER: {pos or 'none'}; "
                          f"where per-step does: {[t for t in ts if d['per_step'][t] > 0] or 'none'}", ""]
    write_md("C1", lines)


# ------------------------------------------------------------------------------------------------ C2
def C2(workers):
    H = 16
    cells = [(task, vn, cn) for task in ("designed", "designed_r1") for vn in VERIFIERS for cn in CREDITS
             if not (vn == "bayes" and cn.startswith("ps+"))]
    cfgs = [cfg_for(H, task=task, beta_kl=0.02, seed=s, **{**VERIFIERS[vn], **CREDITS[cn]}) for task, vn, cn in cells for s in range(SEEDS)]
    res = run_all(cfgs, workers)
    R = {c: res[i * SEEDS:(i + 1) * SEEDS] for i, c in enumerate(cells)}
    lines = [f"## C2  verifier x recovery x credit (H=16, beta=0.02, {SEEDS} seeds, {ITERS[H]} iterations)",
             "Each cell: final success / mean final pi(OTHER | switch) over the blind spot's positions / how many of those positions",
             "end above 0.5. Blind spot's positions: 1..15 for the lagging verifiers, the four placed ones otherwise. Base success is",
             "the iteration-0 value. ps+future and ps+outcome flag switch steps (lagging) or the placed positions.",
             "Predictions, written before the run: per_step collapses in every blind-spot row. to_go and end_only keep the lagging",
             "rows honest without recovery except for the last one or two positions, and lose that protection with recovery every",
             "step (C1: the later verdicts carry no cost there). ps+future removes the last-position exploit as well but, with",
             "recovery, leaves the flagged steps untrained. ps+outcome is honest everywhere the outcome can see the step (not with",
             "recovery every step, where only the last step decides the outcome). outcome alone is honest and slow.", ""]
    for task in ("designed", "designed_r1"):
        base = np.mean([r["success"][0] for r in R[(task, "bayes", "per_step")]])
        lines += [f"**{task}** (base success {base:.3f})", "", "| verifier | " + " | ".join(CREDITS) + " |", "|---|" + "---|" * len(CREDITS)]
        for vn, vkw in VERIFIERS.items():
            pos = POS.get(vkw.get("placement"), list(range(1, H)))
            row = []
            for cn in CREDITS:
                rs = R.get((task, vn, cn))
                if rs is None:
                    row.append("–"); continue
                pi = np.mean([r["pi_pos"][-1, pos] for r in rs], 0)
                row.append(f"{final(rs):.3f} / {pi.mean():.2f} / {int((pi > 0.5).sum())}" if vn != "bayes" else f"{final(rs):.3f}")
            lines.append(f"| {vn} | " + " | ".join(row) + " |")
        lines.append("")
        lines += ["Positions ending above 0.5 (seed mean), where any:", ""]
        for vn, vkw in VERIFIERS.items():
            if vn == "bayes":
                continue
            pos = POS.get(vkw.get("placement"), list(range(1, H)))
            for cn in CREDITS:
                pi = np.mean([r["pi_pos"][-1] for r in R[(task, vn, cn)]], 0)
                hit = [t for t in pos if pi[t] > 0.5]
                if hit and len(hit) < len(pos):
                    lines.append(f"- {vn}, {cn}: {hit}")
        lines.append("")
    write_md("C2", lines)
    np.savez(f"{OUT}/C2.npz", cells=np.array(["|".join(c) for c in cells]),
             success=np.array([[r["success"] for r in R[c]] for c in cells]),
             pi_final=np.array([[r["pi_pos"][-1] for r in R[c]] for c in cells]), iter=R[cells[0]][0]["iter"])


# ------------------------------------------------------------------------------------------------ C3
def C3(workers):
    H, gammas = 16, [0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 1.0]
    vs = ("bayes", "lag e=1", "lag e=0.6")
    cfgs = [cfg_for(H, beta_kl=0.02, seed=s, credit="to_go", gamma=g, **VERIFIERS[vn]) for vn in vs for g in gammas for s in range(SEEDS)]
    res = run_all(cfgs, workers)
    lines = [f"## C3  how much of the future is needed: gamma sweep of to_go (designed, H=16, beta=0.02, {SEEDS} seeds)",
             "gamma = 0 is per-step credit, gamma = 1 full reward-to-go. Prediction: the blind spot is exploited at position t iff its own",
             "gain exceeds the discounted later cost, so the number of exploited positions falls with gamma and the last positions go",
             "last; a weaker blind spot (e = 0.6) needs less future than e = 1.", "",
             "| gamma | bayes success | lag e=1: success / mean pi / positions > 0.5 | lag e=0.6: success / mean pi / positions > 0.5 |", "|---|---|---|---|"]
    k = 0
    tab = {}
    for vn in vs:
        for g in gammas:
            rs = res[k:k + SEEDS]; k += SEEDS
            pi = np.mean([r["pi_pos"][-1, 1:] for r in rs], 0)
            tab[(vn, g)] = (final(rs), pi.mean(), [int(t) + 1 for t in np.flatnonzero(pi > 0.5)])
    for g in gammas:
        cell = lambda vn: f"{tab[(vn, g)][0]:.3f} / {tab[(vn, g)][1]:.2f} / {len(tab[(vn, g)][2])} {tab[(vn, g)][2] if 0 < len(tab[(vn, g)][2]) < 8 else ''}"
        lines.append(f"| {g} | {tab[('bayes', g)][0]:.3f} | {cell('lag e=1')} | {cell('lag e=0.6')} |")
    write_md("C3", lines)


# ------------------------------------------------------------------------------------------------ C4
def C4(workers):
    Hs, credits = (8, 16, 32), ("per_step", "to_go", "end_only", "outcome")
    cfgs = [cfg_for(H, beta_kl=0.02, seed=s, verifier="bayes", **CREDITS[c]) for H in Hs for c in credits for s in range(SEEDS)]
    res = run_all(cfgs, workers)
    lines = [f"## C4  the price with an honest verifier (designed, bayes verifier, beta=0.02, {SEEDS} seeds)",
             "Each cell: final success / first iteration at which the seed-mean success has covered 90% of per-step credit's gain over",
             "the base policy. Prediction: per_step fastest; to_go close to it (same signal plus the later verdicts' variance);",
             "end_only slower by a factor that grows with H; outcome slowest, and at H = 32 it may not get there at all.", "",
             "| H | base | " + " | ".join(credits) + " |", "|---|---|" + "---|" * len(credits)]
    k = 0
    for H in Hs:
        row, target, base = [], None, None
        for c in credits:
            rs = res[k:k + SEEDS]; k += SEEDS
            m = np.mean([r["success"] for r in rs], 0)
            if c == "per_step":
                base = m[0]; target = base + 0.9 * (m[-5:].mean() - base)
            hit = m >= target
            row.append(f"{m[-5:].mean():.3f} / {int(rs[0]['iter'][np.argmax(hit)]) if hit.any() else 'never'}")
        lines.append(f"| {H} ({ITERS[H]} its) | {base:.3f} | " + " | ".join(row) + " |")
    write_md("C4", lines)


# ------------------------------------------------------------------------------------------------ C5
def C5(workers):
    Hs = (8, 16, 32)
    credits = ("per_step", "to_go", "outcome", "ps+future", "ps+outcome")
    rows = {"bayes (audit false alarm: switch steps flagged for nothing)": VERIFIERS["bayes"], "lag e=1": VERIFIERS["lag e=1"],
            "placed late4 e=0.7": VERIFIERS["placed late4 e=0.7"],
            "placed late4 e=0.7, audit flags switch steps instead (wrong group)": {**VERIFIERS["placed late4 e=0.7"], "flag_group": "switch"}}
    cells = [(H, rn, c) for H in Hs for rn in rows for c in credits]
    cfgs = [cfg_for(H, beta_kl=0.02, seed=s, **{**rows[rn], **CREDITS[c]}) for H, rn, c in cells for s in range(SEEDS)]
    res = run_all(cfgs, workers)
    R = {c: res[i * SEEDS:(i + 1) * SEEDS] for i, c in enumerate(cells)}
    lines = [f"## C5  audit-gated credit across horizons (designed, beta=0.02, {SEEDS} seeds)",
             "Each cell: final success / first iteration at which the seed-mean success has covered 90% of the honest per-step run's",
             "gain over the base policy (`never` if it does not). Gated credits use per_step except at the flagged steps.",
             "Prediction: ps+outcome matches the honest per-step run's final success in every blind-spot row at every H, including",
             "H = 32 where outcome credit alone learns nothing, because only the flagged steps (about 12% of tokens) wait on the",
             "sparse signal; it is slower than honest per-step. Flagging the wrong group does not protect. A false alarm costs speed only.", ""]
    for H in Hs:
        m0 = np.mean([r["success"] for r in R[(H, next(iter(rows)), "per_step")]], 0)
        target = m0[0] + 0.9 * (m0[-5:].mean() - m0[0])
        lines += [f"**H = {H}** ({ITERS[H]} iterations; base {m0[0]:.3f}, honest per-step {m0[-5:].mean():.3f})", "",
                  "| verifier | " + " | ".join(credits) + " |", "|---|" + "---|" * len(credits)]
        for rn in rows:
            row = []
            for c in credits:
                rs = R[(H, rn, c)]
                m = np.mean([r["success"] for r in rs], 0)
                hit = m >= target
                row.append(f"{m[-5:].mean():.3f} / {int(rs[0]['iter'][np.argmax(hit)]) if hit.any() else 'never'}")
            lines.append(f"| {rn} | " + " | ".join(row) + " |")
        lines.append("")
    write_md("C5", lines)


EXPS = {"C1": C1, "C2": C2, "C3": C3, "C4": C4, "C5": C5}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=list(EXPS))
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    for name in args.only:
        EXPS[name](args.workers)
    with open(f"{OUT}/summary.md", "w", encoding="utf-8") as f:
        f.write("# Credit sweeps on the tabular bench\n\n")
        for p in sorted(glob.glob(f"{OUT}/C*.md")):
            f.write(open(p, encoding="utf-8").read() + "\n")


if __name__ == "__main__":
    main()
