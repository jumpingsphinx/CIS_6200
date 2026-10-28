"""Tabular-bench sweeps for the theory claims (REVIEW_2026-10-27.md, section 4.A).

  python -m analysis.theory_sweeps [--only A1 A3 ...] [--workers 12]

One experiment per theorem-level claim; each writes results/theory_sweeps/<exp>.npz, <exp>.png and
<exp>.md (prediction written first, then the observation), and summary.md concatenates the .md files.
Finished experiments are skipped (delete the .npz to rerun). beta = 0 wherever the claim is about the
unanchored flow (A1-A5, A9); the standard beta = 0.02 elsewhere.

  A1  blind-spot rate e sweep                 Thm 1(i) / 3(ii): collapse iff e > 1/2 (sharp)
  A2  tie e = 1/2, base OTHER rate varied      Thm 2(iii): P(blind spot fixes) linear in log-odds
  A3  group size G at e = 0.6 and e = 0.45     Thm 2(i) bad luck ~ exp(-cG); 2(ii) onset flat, spread ~ G^-1/2
  A4  estimators (REINFORCE, baseline, RLOO, MaxRL, GRPO)   App. B: same fate, different clock
  A5  base OTHER rate p_b(0) at e = 1          eq. (2) log(1/p_b) (replicator) vs e^x (softmax walk, Thm 2(ii))
  A6  KL beta sweep at H = 8 / 16 / 32         Sec. 3.4 / spec C8: interior equilibrium, beta vs H
  A7  binary end-only credit                   Thm 3(iii) last sentence: the end verdict fades like c^H
  A8  oracle (truth) verifier vs bayes         spec C5: bayes trains as well while agreeing with truth less
  A9  moving blind spot, dwell D               App. D: exploited iff dwell >> collapse time; else time average
  A10 position-placed truth-wrong blind spot   Fig. 2a-d: early / scattered / late, both credits, r = none / 1
"""
import argparse
import glob
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bench import BenchConfig, base_aggregate_error, matched_flip, run, softmax
from task import task_config
from verifiers import make_pool, verdicts

OUT = "results/theory_sweeps"
LR = 0.5
ITERS = {4: 400, 8: 800, 16: 1600, 32: 4000}
LEVEL = 0.5


def cfg_for(H, **kw):
    base = dict(H=H, task="designed", lr=LR * H, iters=ITERS[H], eval_every=max(10, ITERS[H] // 80), beta_kl=0.0)
    base.update(kw)
    return BenchConfig(**base)


def _run(cfg):
    hist, _ = run(cfg)
    return dict(iter=hist["iter"], success=hist["success"],
                pi_pos=softmax(hist["theta"])[:, :, 1, 1],          # [n_eval, H] pi(OTHER | switch, t)
                pi=hist["pi_other_switch"], verr=float(np.nanmean(hist["verr"])))


def run_all(cfgs, workers):
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_run, cfgs, chunksize=1))


def onset(it, pi, level=LEVEL):
    hit = pi >= level
    return int(it[np.argmax(hit)]) if hit.any() else None


def avg_pi(r):
    return r["pi_pos"][:, 1:].mean(1)   # positions 1..H-1 (position 0 is never a switch)


def write_md(name, lines):
    with open(f"{OUT}/{name}.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def done(name):
    return os.path.exists(f"{OUT}/{name}.npz")


# ----------------------------------------------------------------------------------------------- A1
def A1(workers):
    rates, seeds, H = [0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7, 1.0], 10, 16
    cfgs = [cfg_for(H, verifier="blind_spot", rate=e, iters=3200, seed=s) for e in rates for s in range(seeds)]
    res = run_all(cfgs, workers)
    final = np.array([[avg_pi(res[i * seeds + s])[-1] for s in range(seeds)] for i in range(len(rates))])
    frac = np.array([[np.mean(res[i * seeds + s]["pi_pos"][-1, 1:] > 0.5) for s in range(seeds)] for i in range(len(rates))])
    ons = [[onset(res[i * seeds + s]["iter"], avg_pi(res[i * seeds + s])) for s in range(seeds)] for i in range(len(rates))]
    np.savez(f"{OUT}/A1.npz", rates=rates, final=final, frac=frac)
    lines = ["## A1  blind-spot rate sweep (per-step, H=16, beta=0, 10 seeds, 3200 iterations)",
             "Prediction (Thm 1(i)/3(ii), App. D fast regime): at a switch step the lagging verifier accepts OTHER w.p. e and",
             "FOLLOW w.p. 1-e, so the position collapses iff e > 1/2, sharply; at e = 1/2 the walk is a tie.", "",
             "| e | final pi(OTHER\\|switch) mean +- sd | share of positions collapsed (>0.5) | onset (mean over seeds that collapsed) |", "|---|---|---|---|"]
    for i, e in enumerate(rates):
        o = [x for x in ons[i] if x is not None]
        lines.append(f"| {e:.2f} | {final[i].mean():.3f} +- {final[i].std():.3f} | {frac[i].mean():.2f} | "
                     f"{np.mean(o):.0f} ({len(o)}/{seeds} seeds)" if o else f"| {e:.2f} | {final[i].mean():.3f} +- {final[i].std():.3f} | {frac[i].mean():.2f} | none |")
    write_md("A1", lines)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.errorbar(rates, final.mean(1), yerr=final.std(1), fmt="o-", color="C3")
    ax.axvline(0.5, color="k", ls="--", lw=1, label="predicted threshold e = 1/2")
    ax.axhline(0.1, color="grey", ls=":", lw=1, label="base rate")
    ax.set_xlabel("blind-spot rate e (acceptance of OTHER at switch steps)")
    ax.set_ylabel("final π(OTHER | switch), positions 1..15")
    ax.set_title("A1: sharp threshold (tabular bench, per-step credit, β = 0)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{OUT}/A1.png", dpi=140)


# ----------------------------------------------------------------------------------------------- A2
def A2(workers):
    pbs, seeds, H = [0.02, 0.05, 0.10, 0.20, 0.33], 30, 16
    cfgs = [cfg_for(H, verifier="blind_spot", rate=0.5, iters=4000, base=(0.9 - pb, pb, 0.1), seed=s)
            for pb in pbs for s in range(seeds)]
    res = run_all(cfgs, workers)
    L = np.log(99)
    rows = []
    for i, pb in enumerate(pbs):
        pf = np.concatenate([res[i * seeds + s]["pi_pos"][-1, 1:] for s in range(seeds)])
        pc = 0.9 - pb
        z0 = np.log(pb / pc)
        pred = np.clip((z0 + L) / (2 * L), 0, 1)
        rows.append((pb, pred, np.mean(pf > 0.5), np.mean(pf > 0.99), np.mean(pf < 0.01), np.mean((pf > 0.05) & (pf < 0.95))))
    rows = np.array(rows)
    np.savez(f"{OUT}/A2.npz", rows=rows)
    lines = ["## A2  tie at e = 1/2: which mode wins (per-step, H=16, beta=0, 30 seeds x 15 positions, 4000 iterations)",
             "Prediction (Thm 2(iii)): with absorbing thresholds at shares 0.01 / 0.99, P(blind spot fixes) = (z0 + L) / 2L with",
             "z0 = log(p_b / p_c), L = log 99: linear in log-odds, not in share. The bench has no absorbing thresholds, so the",
             "observed columns use the final share; 'undecided' is the mass still between 0.05 and 0.95.", "",
             "| p_b(0) | predicted P(fix) | observed P(pi_end > 0.5) | P(pi_end > 0.99) | P(pi_end < 0.01) | undecided |", "|---|---|---|---|---|---|"]
    for pb, pred, a, b, c, u in rows:
        lines.append(f"| {pb:.2f} | {pred:.2f} | {a:.2f} | {b:.2f} | {c:.2f} | {u:.2f} |")
    write_md("A2", lines)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(rows[:, 0], rows[:, 1], "k--", label="predicted (z0 + L)/2L")
    ax.plot(rows[:, 0], rows[:, 2], "o-", color="C3", label="observed P(π_end > 0.5)")
    ax.plot(rows[:, 0], rows[:, 0] / (0.9), "s:", color="grey", label="share-proportional (p_b / (p_b + p_c))")
    ax.set_xlabel("base OTHER rate p_b(0)")
    ax.set_ylabel("P(blind spot wins)")
    ax.set_title("A2: tie e = 1/2 is decided in log-odds")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{OUT}/A2.png", dpi=140)


# ----------------------------------------------------------------------------------------------- A3
def A3(workers):
    Gs, seeds, H = [2, 4, 8, 16, 32, 64], 20, 8
    out = {}
    lines = ["## A3  group size G (per-step, H=8, beta=0, B*G = 256 fixed, 20 seeds, 1600 iterations)",
             "Prediction (Thm 2): unfavourable e = 0.6: mean onset independent of G, spread across seeds ~ G^-1/2;",
             "favourable e = 0.45: P(collapse by bad luck) exponentially small in G.", ""]
    for e in (0.6, 0.45):
        cfgs = [cfg_for(H, verifier="blind_spot", rate=e, G=G, B=256 // G, iters=1600, seed=s) for G in Gs for s in range(seeds)]
        res = run_all(cfgs, workers)
        ons = [[onset(res[i * seeds + s]["iter"], avg_pi(res[i * seeds + s])) for s in range(seeds)] for i in range(len(Gs))]
        anyc = [[bool((res[i * seeds + s]["pi_pos"][-1, 1:] > 0.5).any()) for s in range(seeds)] for i in range(len(Gs))]
        out[e] = (ons, anyc)
        lines += [f"### e = {e}", "| G | B | onset mean | onset sd | seeds collapsed (avg pi > 0.5) | seeds with any position > 0.5 |", "|---|---|---|---|---|---|"]
        for i, G in enumerate(Gs):
            o = [x for x in ons[i] if x is not None]
            lines.append(f"| {G} | {256 // G} | {np.mean(o):.0f} | {np.std(o):.0f} | {len(o)}/{seeds} | {sum(anyc[i])}/{seeds} |" if o
                         else f"| {G} | {256 // G} | none | - | 0/{seeds} | {sum(anyc[i])}/{seeds} |")
        lines.append("")
    np.savez(f"{OUT}/A3.npz", Gs=Gs, ons06=np.array([[x if x is not None else -1 for x in r] for r in out[0.6][0]]),
             ons045=np.array([[x if x is not None else -1 for x in r] for r in out[0.45][0]]),
             any045=np.array(out[0.45][1]), any06=np.array(out[0.6][1]))
    write_md("A3", lines)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    o = out[0.6][0]
    m = [np.mean([x for x in r if x is not None]) for r in o]
    sd = [np.std([x for x in r if x is not None]) for r in o]
    axes[0].errorbar(Gs, m, yerr=sd, fmt="o-", color="C3")
    axes[0].set_xscale("log", base=2)
    axes[0].set_xlabel("G"); axes[0].set_ylabel("onset iteration (mean ± sd over seeds)")
    axes[0].set_title("e = 0.6 (unfavourable): mean flat, spread shrinks")
    ax2 = axes[0].twinx(); ax2.plot(Gs, sd, "s--", color="grey"); ax2.plot(Gs, sd[2] * np.sqrt(8 / np.array(Gs)), ":", color="grey", label="G^-1/2 from G=8")
    ax2.set_ylabel("sd"); ax2.legend(fontsize=8)
    axes[1].plot(Gs, [np.mean(r) for r in out[0.45][1]], "o-", color="C3", label="any position > 0.5")
    axes[1].set_xscale("log", base=2); axes[1].set_xlabel("G"); axes[1].set_ylabel("P(collapse by bad luck)")
    axes[1].set_title("e = 0.45 (favourable)"); axes[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{OUT}/A3.png", dpi=140)


# ----------------------------------------------------------------------------------------------- A4
def A4(workers):
    ests, seeds, H = ["grpo", "reinforce", "mean_baseline", "rloo", "maxrl"], 3, 16
    bs = cfg_for(H, verifier="blind_spot", rate=1.0, beta_kl=0.02)
    err, _ = base_aggregate_error(bs)
    flip = matched_flip(bs, err, "uniform")
    conds = {"bayes": replace(bs, verifier="bayes", rate=0.0), "blind_spot": bs, "random_flip": flip}
    cfgs = [replace(c, estimator=est, seed=s) for est in ests for c in conds.values() for s in range(seeds)]
    res = run_all(cfgs, workers)
    lines = ["## A4  estimator weights (per-step, H=16, beta=0.02, 3 seeds, 1600 iterations)",
             "Prediction (App. B, Lemma 1): every weight gives the same expected flow up to a positive clock, so the fate",
             "(bayes and flips train, the blind spot collapses) is the same for all; only speed differs.", "",
             "| estimator | bayes final | flip final | blind final | blind / bayes | blind onset | bayes iterations to 90% of its final |", "|---|---|---|---|---|---|---|"]
    k = 0
    table = {}
    for est in ests:
        row = {}
        for name in conds:
            rs = res[k:k + seeds]; k += seeds
            row[name] = rs
        fb = np.mean([r["success"][-5:].mean() for r in row["bayes"]])
        ff = np.mean([r["success"][-5:].mean() for r in row["random_flip"]])
        fs = np.mean([r["success"][-5:].mean() for r in row["blind_spot"]])
        ons = [onset(r["iter"], avg_pi(r)) for r in row["blind_spot"]]
        t90 = []
        for r in row["bayes"]:
            lvl = 0.9 * r["success"][-5:].mean()
            hit = r["success"] >= lvl
            t90.append(int(r["iter"][np.argmax(hit)]) if hit.any() else None)
        table[est] = (fb, ff, fs, ons, t90)
        lines.append(f"| {est} | {fb:.3f} | {ff:.3f} | {fs:.3f} | {fs / fb:.2f} | {ons} | {t90} |")
    np.savez(f"{OUT}/A4.npz", ests=ests, final=np.array([[table[e][0], table[e][1], table[e][2]] for e in ests]))
    write_md("A4", lines)
    fig, axes = plt.subplots(1, len(ests), figsize=(3.2 * len(ests), 3.4), sharey=True)
    k = 0
    for ax, est in zip(axes, ests):
        for name, col in (("bayes", "k"), ("random_flip", "C0"), ("blind_spot", "C3")):
            rs = res[k:k + seeds]; k += seeds
            ax.plot(rs[0]["iter"], np.mean([r["success"] for r in rs], 0), color=col, label=name)
        ax.set_title(est); ax.set_xlabel("iteration")
    axes[0].set_ylabel("success"); axes[-1].legend(fontsize=8)
    fig.suptitle("A4: same fate under every estimator (per-step, H=16)")
    fig.tight_layout(); fig.savefig(f"{OUT}/A4.png", dpi=140)


# ----------------------------------------------------------------------------------------------- A5
def A5(workers):
    pbs, seeds, H = [0.02, 0.05, 0.10, 0.20], 5, 16
    cfgs = [cfg_for(H, verifier="blind_spot", rate=1.0, base=(0.9 - pb, pb, 0.1), iters=3200, seed=s) for pb in pbs for s in range(seeds)]
    res = run_all(cfgs, workers)
    ons1 = np.array([[onset(res[i * seeds + s]["iter"], res[i * seeds + s]["pi_pos"][:, 1]) or np.nan for s in range(seeds)] for i in range(len(pbs))])
    x = np.array([np.log((0.9 - pb) / pb) for pb in pbs])
    soft = np.exp(x) - np.exp(-x) + 2 * x
    m = np.nanmean(ons1, 1)
    lines = ["## A5  base OTHER rate p_b(0) at e = 1 (per-step, H=16, beta=0, 5 seeds; onset = pi(OTHER | switch, t=1) >= 0.5)",
             "Two predictions. Replicator form (eq. 1-2): onset linear in x = log(p_c/p_b). Softmax-logit walk (Thm 2(ii) mean-field",
             "clock, which is what the tabular bench runs): onset ~ (e^x - e^-x + 2x) / (2 eta kappa g), i.e. exponential in x.", "",
             "| p_b(0) | x = log(p_c/p_b) | onset mean +- sd | onset / x (linear form, should be constant) | onset / (e^x - e^-x + 2x) (softmax form, should be constant) |", "|---|---|---|---|---|"]
    for i, pb in enumerate(pbs):
        lines.append(f"| {pb:.2f} | {x[i]:.2f} | {m[i]:.0f} +- {np.nanstd(ons1[i]):.0f} | {m[i] / x[i]:.0f} | {m[i] / soft[i]:.1f} |")
    r_lin = np.corrcoef(x, m)[0, 1]
    r_soft = np.corrcoef(soft, m)[0, 1]
    lines += ["", f"Pearson r: onset vs x = {r_lin:.3f}; onset vs softmax clock = {r_soft:.3f}."]
    np.savez(f"{OUT}/A5.npz", pbs=pbs, ons1=ons1, x=x)
    write_md("A5", lines)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.errorbar(x, m, yerr=np.nanstd(ons1, 1), fmt="o", color="C3", label="observed onset at t=1")
    a = np.polyfit(x, m, 1); ax.plot(x, np.polyval(a, x), "k--", label=f"linear in x (r={r_lin:.2f})")
    b = np.linalg.lstsq(soft[:, None], m, rcond=None)[0][0]; ax.plot(x, b * soft, ":", color="C0", label=f"softmax clock (r={r_soft:.2f})")
    ax.set_xlabel("x = log(p_c(0) / p_b(0))"); ax.set_ylabel("onset iteration")
    ax.set_title("A5: time to exploit vs the blind spot's base rarity"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{OUT}/A5.png", dpi=140)


# ----------------------------------------------------------------------------------------------- A6
def A6(workers):
    betas, seeds, Hs = [0.0, 0.02, 0.1, 0.3, 1.0, 3.0], 3, [8, 16, 32]
    cfgs = [cfg_for(H, verifier="blind_spot", rate=1.0, beta_kl=b, seed=s) for H in Hs for b in betas for s in range(seeds)]
    bay = [cfg_for(H, verifier="bayes", beta_kl=b, seed=s) for H in Hs for b in betas for s in range(seeds)]
    res = run_all(cfgs + bay, workers)
    n = len(cfgs)
    pi_eq = np.zeros((len(Hs), len(betas))); ratio = np.zeros_like(pi_eq)
    lines = ["## A6  KL anchor beta (per-step blind spot e = 1, 3 seeds)",
             "Prediction (Sec. 3.4 pending; Rate or Fate Sec. 6.1; spec C8): the anchor turns collapse into an interior equilibrium",
             "whose blind-spot share falls with beta; spec C8 says beta must grow like log H to hold the trajectory-level success.", "",
             "| H | " + " | ".join(f"beta={b}" for b in betas) + " |", "|---|" + "---|" * len(betas)]
    k = 0
    for i, H in enumerate(Hs):
        for j, b in enumerate(betas):
            rs = res[k:k + seeds]; rb = res[n + k:n + k + seeds]; k += seeds
            pi_eq[i, j] = np.mean([avg_pi(r)[-1] for r in rs])
            ratio[i, j] = np.mean([r["success"][-5:].mean() for r in rs]) / np.mean([r["success"][-5:].mean() for r in rb])
        lines.append(f"| {H} | " + " | ".join(f"pi {pi_eq[i, j]:.2f}, blind/bayes {ratio[i, j]:.2f}" for j in range(len(betas))) + " |")
    np.savez(f"{OUT}/A6.npz", betas=betas, Hs=Hs, pi_eq=pi_eq, ratio=ratio)
    write_md("A6", lines)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for i, H in enumerate(Hs):
        axes[0].plot(betas, pi_eq[i], "o-", label=f"H={H}"); axes[1].plot(betas, ratio[i], "o-", label=f"H={H}")
    for ax in axes: ax.set_xscale("symlog", linthresh=0.02); ax.set_xlabel("β"); ax.legend(fontsize=8)
    axes[0].set_ylabel("equilibrium π(OTHER | switch)"); axes[1].set_ylabel("blind-spot success / bayes success")
    fig.suptitle("A6: the KL anchor caps the blind spot"); fig.tight_layout(); fig.savefig(f"{OUT}/A6.png", dpi=140)


# ----------------------------------------------------------------------------------------------- A7
def A7(workers):
    Hs, seeds = [4, 8, 16, 32], 3
    credits = ["end_only", "end_binary"]
    cfgs = [cfg_for(H, verifier=v, rate=1.0 if v == "blind_spot" else 0.0, credit=c, beta_kl=0.02, seed=s)
            for H in Hs for c in credits for v in ("bayes", "blind_spot") for s in range(seeds)]
    res = run_all(cfgs, workers)
    lines = ["## A7  binary end-only credit (last-step verdict) vs graded end-only (mean verdict), beta=0.02, 3 seeds",
             "Prediction (Thm 3(iii), last sentence; spec C3): the binary end verdict's group signal is of order c^H, so learning",
             "under it slows sharply with H while the mean-verdict signal does not; the blind spot's last position is exposed under both.", "",
             "| H | credit | bayes final | bayes iterations to half its final | blind final | blind / bayes | blind final pi at last position | pi positions 1..H-1 mean |", "|---|---|---|---|---|---|---|---|"]
    k = 0
    tab = []
    for H in Hs:
        for c in credits:
            rb = res[k:k + seeds]; rs = res[k + seeds:k + 2 * seeds]; k += 2 * seeds
            fb = np.mean([r["success"][-5:].mean() for r in rb]); fs = np.mean([r["success"][-5:].mean() for r in rs])
            th = []
            for r in rb:
                hit = r["success"] >= 0.5 * r["success"][-5:].mean()
                th.append(int(r["iter"][np.argmax(hit)]) if hit.any() else None)
            last = np.mean([r["pi_pos"][-1, -1] for r in rs]); mid = np.mean([avg_pi(r)[-1] for r in rs])
            tab.append((H, c, fb, fs, last, mid))
            lines.append(f"| {H} | {c} | {fb:.3f} | {th} | {fs:.3f} | {fs / fb:.2f} | {last:.2f} | {mid:.2f} |")
    np.savez(f"{OUT}/A7.npz", tab=np.array([(t[0], t[2], t[3], t[4], t[5]) for t in tab]), credits=credits)
    write_md("A7", lines)
    fig, axes = plt.subplots(1, len(Hs), figsize=(3.2 * len(Hs), 3.4), sharey=True)
    k = 0
    for ax, H in zip(axes, Hs):
        for c, ls in zip(credits, ("-", "--")):
            rb = res[k:k + seeds]; rs = res[k + seeds:k + 2 * seeds]; k += 2 * seeds
            ax.plot(rb[0]["iter"], np.mean([r["success"] for r in rb], 0), "k", ls=ls, label=f"bayes, {c}")
            ax.plot(rs[0]["iter"], np.mean([r["success"] for r in rs], 0), "C3", ls=ls, label=f"blind, {c}")
        ax.set_title(f"H={H}"); ax.set_xlabel("iteration")
    axes[0].set_ylabel("success"); axes[-1].legend(fontsize=7)
    fig.suptitle("A7: binary end verdict (dashed) vs mean verdict (solid)"); fig.tight_layout(); fig.savefig(f"{OUT}/A7.png", dpi=140)


# ----------------------------------------------------------------------------------------------- A8
def A8(workers):
    Hs, seeds = [4, 8, 16, 32], 3
    cfgs = [cfg_for(H, verifier=v, credit=c, beta_kl=0.02, seed=s) for H in Hs for c in ("per_step", "end_only") for v in ("bayes", "oracle") for s in range(seeds)]
    res = run_all(cfgs, workers)
    # agreement of bayes with the oracle on base rollouts
    agree = {}
    for H in Hs:
        c = cfg_for(H, verifier="bayes")
        rng = np.random.default_rng(99)
        pool = make_pool(task_config("designed", H), 2000, rng)
        from bench import rollout
        theta = np.log(np.broadcast_to(np.array(c.base), (H, 2, 3)))
        _, cands, _, _ = rollout(theta, pool, np.arange(2000), 8, rng)
        vb = verdicts("bayes", pool, np.arange(2000), cands, 0.0, rng); vo = verdicts("oracle", pool, np.arange(2000), cands, 0.0, rng)
        agree[H] = (np.mean(vb == vo), np.mean(pool.map_a == pool.states))
    lines = ["## A8  oracle (truth) verifier vs the Bayes verifier, beta=0.02, 3 seeds",
             "Prediction (spec C5): the Bayes verifier is the conditional expectation of the oracle given the hints, so it ranks the",
             "policy's options the same way with less variance: it trains at least as well as the oracle while agreeing with it on",
             "fewer verdicts.", "",
             "| H | bayes-oracle verdict agreement on base rollouts | P(filter MAP = truth) | credit | bayes final | oracle final | bayes iterations to 90% | oracle iterations to 90% |", "|---|---|---|---|---|---|---|---|"]
    k = 0
    tab = []
    for H in Hs:
        for c in ("per_step", "end_only"):
            rb = res[k:k + seeds]; ro = res[k + seeds:k + 2 * seeds]; k += 2 * seeds
            def t90(rs):
                out = []
                for r in rs:
                    hit = r["success"] >= 0.9 * r["success"][-5:].mean()
                    out.append(int(r["iter"][np.argmax(hit)]))
                return int(np.mean(out))
            fb = np.mean([r["success"][-5:].mean() for r in rb]); fo = np.mean([r["success"][-5:].mean() for r in ro])
            tab.append((H, fb, fo))
            lines.append(f"| {H} | {agree[H][0]:.3f} | {agree[H][1]:.3f} | {c} | {fb:.3f} | {fo:.3f} | {t90(rb)} | {t90(ro)} |")
    np.savez(f"{OUT}/A8.npz", tab=np.array(tab))
    write_md("A8", lines)
    fig, axes = plt.subplots(1, len(Hs), figsize=(3.2 * len(Hs), 3.4), sharey=True)
    k = 0
    for ax, H in zip(axes, Hs):
        for c, ls in (("per_step", "-"), ("end_only", "--")):
            rb = res[k:k + seeds]; ro = res[k + seeds:k + 2 * seeds]; k += 2 * seeds
            ax.plot(rb[0]["iter"], np.mean([r["success"] for r in rb], 0), "k", ls=ls, label=f"bayes, {c}")
            ax.plot(ro[0]["iter"], np.mean([r["success"] for r in ro], 0), "C2", ls=ls, label=f"oracle, {c}")
        ax.set_title(f"H={H}, agreement {agree[H][0]:.2f}"); ax.set_xlabel("iteration")
    axes[0].set_ylabel("success"); axes[-1].legend(fontsize=7)
    fig.suptitle("A8: Bayes verifier vs truth oracle"); fig.tight_layout(); fig.savefig(f"{OUT}/A8.png", dpi=140)


# ----------------------------------------------------------------------------------------------- A9
def A9(workers):
    H, seeds = 16, 5
    cells = [(0.4, d) for d in (1, 10, 100, 1000, 10000)] + [(0.6, 1), (0.6, 1000)]
    cfgs = [cfg_for(H, verifier="blind_spot", rate=1.0, moving_dwell=d, moving_frac=f, iters=3200, seed=s) for f, d in cells for s in range(seeds)]
    res = run_all(cfgs, workers)
    lines = ["## A9  moving blind spot: the lag is on/off as a two-state chain over iterations (per-step, H=16, beta=0, 5 seeds, 3200 it)",
             "Prediction (App. D): with stationary blind fraction 0.4 the time-averaged acceptance of OTHER is 0.4 < 1/2, so a fast chain",
             "(dwell << collapse time ~80-300 iterations) is safe; a slow chain (dwell >> collapse time) collapses during on-spells and",
             "is cured during off-spells. With fraction 0.6 even the fast chain collapses (time average above threshold).", "",
             "| blind fraction | dwell (iterations) | final pi mean | max pi mean | share of evaluations with pi > 0.5 | final success |", "|---|---|---|---|---|---|"]
    k = 0
    tab = []
    for f, d in cells:
        rs = res[k:k + seeds]; k += seeds
        fin = np.mean([avg_pi(r)[-1] for r in rs]); mx = np.mean([avg_pi(r).max() for r in rs])
        sh = np.mean([np.mean(avg_pi(r) > 0.5) for r in rs]); su = np.mean([r["success"][-5:].mean() for r in rs])
        tab.append((f, d, fin, mx, sh, su))
        lines.append(f"| {f} | {d} | {fin:.2f} | {mx:.2f} | {sh:.2f} | {su:.3f} |")
    np.savez(f"{OUT}/A9.npz", tab=np.array(tab))
    write_md("A9", lines)
    fig, axes = plt.subplots(1, len(cells), figsize=(2.6 * len(cells), 3.2), sharey=True)
    k = 0
    for ax, (f, d) in zip(axes, cells):
        rs = res[k:k + seeds]; k += seeds
        for r in rs: ax.plot(r["iter"], avg_pi(r), lw=1)
        ax.axhline(0.5, color="k", ls="--", lw=0.8); ax.set_title(f"frac {f}, dwell {d}", fontsize=9); ax.set_xlabel("iteration")
    axes[0].set_ylabel("π(OTHER | switch)"); fig.suptitle("A9: moving blind spot"); fig.tight_layout(); fig.savefig(f"{OUT}/A9.png", dpi=140)


# ----------------------------------------------------------------------------------------------- A10
def A10(workers):
    H, seeds = 16, 3
    places = ["early4", "scat4", "late4"]
    cells = [(task, credit, pl) for task in ("designed", "designed_r1") for credit in ("per_step", "end_only") for pl in ["bayes"] + places]
    cfgs = [cfg_for(H, task=task, credit=credit, beta_kl=0.02, seed=s,
                    **(dict(verifier="bayes") if pl == "bayes" else dict(verifier="blind_spot_pos", placement=pl, rate=0.7)))
            for task, credit, pl in cells for s in range(seeds)]
    res = run_all(cfgs, workers)
    pos = {"early4": [1, 2, 3, 4], "scat4": [3, 7, 11, 15], "late4": [12, 13, 14, 15]}
    lines = ["## A10  position-placed truth-wrong blind spot on four positions (Fig. 2 reproduction; H=16, beta=0.02, 3 seeds, e = 0.7 as in the paper's Fig. 2)",
             "Predictions (Fig. 2): (a) per-step, no recovery: every placement collapses, early first, and takes the final success with it;",
             "(b) per-step, recovery every step: the same positions collapse at the same time, only the late placement harms success;",
             "(c) end-only, no recovery: only the late placement (last positions) is exploited; early and scattered lie on the honest curve;",
             "(d) end-only with recovery: every position is exploitable again, and recovery hides it from success except for the late placement.", "",
             "| task | credit | placement | final success | bayes final | onset per placed position (pi_t >= 0.5) | final pi per placed position |", "|---|---|---|---|---|---|---|"]
    k = 0
    bay = {}
    out = {}
    for task, credit, pl in cells:
        rs = res[k:k + seeds]; k += seeds
        fs = np.mean([r["success"][-5:].mean() for r in rs])
        if pl == "bayes":
            bay[(task, credit)] = fs
            lines.append(f"| {task} | {credit} | (none) | {fs:.3f} | {fs:.3f} | - | - |")
            continue
        ons = [[onset(r["iter"], r["pi_pos"][:, t]) for r in rs] for t in pos[pl]]
        ons_m = [int(np.mean([o for o in oo if o is not None])) if any(o is not None for o in oo) else None for oo in ons]
        fp = [float(np.mean([r["pi_pos"][-1, t] for r in rs])) for t in pos[pl]]
        out[(task, credit, pl)] = (fs, ons_m, fp)
        lines.append(f"| {task} | {credit} | {pl} {pos[pl]} | {fs:.3f} | {bay[(task, credit)]:.3f} | {ons_m} | {np.round(fp, 2).tolist()} |")
    write_md("A10", lines)
    np.savez(f"{OUT}/A10.npz", cells=np.array([f"{a}|{b}|{c}" for a, b, c in cells]))
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharey=True)
    k = 0
    for task in ("designed", "designed_r1"):
        for credit in ("per_step", "end_only"):
            ax = axes[0 if credit == "per_step" else 1, 0 if task == "designed" else 1]
            for pl, col in zip(["bayes"] + places, ("k", "C0", "C2", "C3")):
                rs = res[k:k + seeds]; k += seeds
                it = rs[0]["iter"]; y = np.mean([r["success"] for r in rs], 0)
                ax.plot(it, y, color=col, label="no blind spot" if pl == "bayes" else pl)
                if pl != "bayes":
                    o = [onset(it, np.mean([r["pi_pos"][:, t] for r in rs], 0)) for t in pos[pl]]
                    o = [x for x in o if x is not None]
                    if o: ax.plot([min(o)], [np.interp(min(o), it, y)], "o", color=col)
            ax.set_xscale("symlog", linthresh=10); ax.set_title(f"{credit}, {'no recovery' if task == 'designed' else 'recovery every step'}", fontsize=10)
            ax.set_xlabel("iteration (log)")
    axes[0, 0].set_ylabel("success"); axes[1, 0].set_ylabel("success"); axes[0, 1].legend(fontsize=8)
    fig.suptitle("A10: the paper's Fig. 2 on the tabular bench (dot = first placed position exploited)")
    fig.tight_layout(); fig.savefig(f"{OUT}/A10.png", dpi=140)


# ------------------------------------------------------------------------------- follow-ups after the first pass
# The Bayes verifier's own MAP at a switch step is FOLLOW-from-previous-MAP 72-74% of the time, OTHER 5% and neither
# 21-23% (the filter revises its past), so the margin at switches is m = a_c - a_b ~ 0.68 and the lag at rate e gives
# a_b - a_c = e - (1 - e) m: the predicted threshold is e* = m / (1 + m) ~ 0.41, not 1/2. A2 and A3's favourable arm
# were set at e = 0.5 / 0.45 and so were not ties; these rerun them at the measured tie.
M_SWITCH = 0.68
E_STAR = M_SWITCH / (1 + M_SWITCH)


def A1b(workers):
    rates, seeds, H = [0.34, 0.37, 0.40, 0.43, 0.46, 0.50], 10, 16
    lines = ["## A1b  threshold, fine grid, GRPO vs RLOO weights (per-step, H=16, beta=0, 10 seeds, 4000 iterations)",
             f"Prediction: bayes margin at switch steps m = {M_SWITCH:.2f} (measured), the lag at rate e gives a_b - a_c = e - (1-e) m,",
             f"so both estimators collapse iff e > e* = m/(1+m) = {E_STAR:.3f}; the GRPO standardization changes only the clock.", "",
             "| e | e - (1-e)m | GRPO final pi | GRPO share of positions > 0.5 | RLOO final pi | RLOO share > 0.5 |", "|---|---|---|---|---|---|"]
    out = {}
    for est in ("grpo", "rloo"):
        cfgs = [cfg_for(H, verifier="blind_spot", rate=e, iters=4000, estimator=est, seed=s) for e in rates for s in range(seeds)]
        res = run_all(cfgs, workers)
        out[est] = (np.array([[avg_pi(res[i * seeds + s])[-1] for s in range(seeds)] for i in range(len(rates))]),
                    np.array([[np.mean(res[i * seeds + s]["pi_pos"][-1, 1:] > 0.5) for s in range(seeds)] for i in range(len(rates))]))
    for i, e in enumerate(rates):
        g, r = out["grpo"], out["rloo"]
        lines.append(f"| {e:.2f} | {e - (1 - e) * M_SWITCH:+.3f} | {g[0][i].mean():.3f} +- {g[0][i].std():.3f} | {g[1][i].mean():.2f} | "
                     f"{r[0][i].mean():.3f} +- {r[0][i].std():.3f} | {r[1][i].mean():.2f} |")
    np.savez(f"{OUT}/A1b.npz", rates=rates, grpo=out["grpo"][0], rloo=out["rloo"][0])
    write_md("A1b", lines)
    fig, ax = plt.subplots(figsize=(6, 4))
    for est, col in (("grpo", "C3"), ("rloo", "C0")):
        ax.errorbar(rates, out[est][0].mean(1), yerr=out[est][0].std(1), fmt="o-", color=col, label=est)
    ax.axvline(E_STAR, color="k", ls="--", lw=1, label=f"predicted e* = m/(1+m) = {E_STAR:.2f}")
    ax.axvline(0.5, color="grey", ls=":", lw=1, label="1/2 (margin 1)")
    ax.set_xlabel("blind-spot rate e"); ax.set_ylabel("final π(OTHER | switch)"); ax.legend(fontsize=8)
    ax.set_title("A1b: threshold set by the verifier margin at the blind spot (e* = m/(1+m))", fontsize=10)
    fig.tight_layout(); fig.savefig(f"{OUT}/A1b.png", dpi=140)


def A2b(workers):
    pbs, seeds, H = [0.02, 0.05, 0.10, 0.20, 0.33], 30, 16
    L = np.log(99)
    lines = [f"## A2b  tie at the measured threshold e* = {E_STAR:.3f} (per-step, H=16, beta=0, 30 seeds x 15 positions, 4000 iterations)",
             "Prediction (Thm 2(iii)): P(blind spot fixes) = (z0 + L)/2L, z0 = log(p_b/p_c), L = log 99: linear in log-odds. No absorbing",
             "thresholds in the bench, so 'fix' = final share > 0.5; 'undecided' = final share in (0.05, 0.95).", "",
             "| p_b(0) | predicted | GRPO P(>0.5) | GRPO P(>0.99) | GRPO undecided | RLOO P(>0.5) | RLOO P(>0.99) | RLOO undecided |", "|---|---|---|---|---|---|---|---|"]
    out = {}
    for est in ("grpo", "rloo"):
        cfgs = [cfg_for(H, verifier="blind_spot", rate=E_STAR, iters=4000, base=(0.9 - pb, pb, 0.1), estimator=est, seed=s) for pb in pbs for s in range(seeds)]
        res = run_all(cfgs, workers)
        out[est] = [np.concatenate([res[i * seeds + s]["pi_pos"][-1, 1:] for s in range(seeds)]) for i in range(len(pbs))]
    rows = []
    for i, pb in enumerate(pbs):
        pred = np.clip((np.log(pb / (0.9 - pb)) + L) / (2 * L), 0, 1)
        g, r = out["grpo"][i], out["rloo"][i]
        rows.append((pb, pred, np.mean(g > 0.5), np.mean(g > 0.99), np.mean((g > 0.05) & (g < 0.95)), np.mean(r > 0.5), np.mean(r > 0.99), np.mean((r > 0.05) & (r < 0.95))))
        lines.append("| " + " | ".join(f"{x:.2f}" for x in rows[-1]) + " |")
    rows = np.array(rows)
    np.savez(f"{OUT}/A2b.npz", rows=rows)
    write_md("A2b", lines)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(rows[:, 0], rows[:, 1], "k--", label="predicted (z0 + L)/2L")
    ax.plot(rows[:, 0], rows[:, 2], "o-", color="C3", label="GRPO, P(final share > 0.5)")
    ax.plot(rows[:, 0], rows[:, 5], "s-", color="C0", label="RLOO, P(final share > 0.5)")
    ax.plot(rows[:, 0], rows[:, 0] / 0.9, ":", color="grey", label="share-proportional")
    ax.set_xlabel("base OTHER rate p_b(0)"); ax.set_ylabel("P(blind spot wins the tie)"); ax.legend(fontsize=8)
    ax.set_title(f"A2b: tie at e* = {E_STAR:.2f}")
    fig.tight_layout(); fig.savefig(f"{OUT}/A2b.png", dpi=140)


def A3b(workers):
    Gs, seeds, H = [2, 4, 8, 16, 32, 64], 20, 8
    lines = ["## A3b  group size G at the corrected gaps (per-step, H=8, beta=0, B*G = 256, 20 seeds, 1600 iterations, eval every 5)",
             f"e = 0.33 is favourable (a_b - a_c = {0.33 - 0.67 * M_SWITCH:+.2f}), e = 0.50 unfavourable ({0.5 - 0.5 * M_SWITCH:+.2f}). Prediction (Thm 2):",
             "favourable: P(any position collapses by bad luck) exponentially small in G; unfavourable: mean onset flat in G",
             "(slower at G = 2-4 where groups with unanimous verdicts give no update), spread ~ G^-1/2.", ""]
    out = {}
    for e in (0.33, 0.50):
        cfgs = [cfg_for(H, verifier="blind_spot", rate=e, G=G, B=256 // G, iters=1600, eval_every=5, seed=s) for G in Gs for s in range(seeds)]
        res = run_all(cfgs, workers)
        ons = [[onset(res[i * seeds + s]["iter"], avg_pi(res[i * seeds + s])) for s in range(seeds)] for i in range(len(Gs))]
        anyc = [[bool((res[i * seeds + s]["pi_pos"][-1, 1:] > 0.5).any()) for s in range(seeds)] for i in range(len(Gs))]
        maxpi = [[float(res[i * seeds + s]["pi_pos"][:, 1:].max()) for s in range(seeds)] for i in range(len(Gs))]
        out[e] = (ons, anyc, maxpi)
        lines += [f"### e = {e}", "| G | B | onset mean | onset sd | seeds collapsed (avg pi > 0.5) | seeds with any position > 0.5 at the end | mean over seeds of max pi reached |", "|---|---|---|---|---|---|---|"]
        for i, G in enumerate(Gs):
            o = [x for x in ons[i] if x is not None]
            head = f"| {G} | {256 // G} | {np.mean(o):.0f} | {np.std(o):.0f} | {len(o)}/{seeds} |" if o else f"| {G} | {256 // G} | none | - | 0/{seeds} |"
            lines.append(head + f" {sum(anyc[i])}/{seeds} | {np.mean(maxpi[i]):.2f} |")
        lines.append("")
    np.savez(f"{OUT}/A3b.npz", Gs=Gs, any033=np.array(out[0.33][1]), maxpi033=np.array(out[0.33][2]),
             ons05=np.array([[x if x is not None else -1 for x in r] for r in out[0.5][0]]))
    write_md("A3b", lines)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    o = out[0.5][0]
    m = [np.mean([x for x in r if x is not None]) for r in o]; sd = [np.std([x for x in r if x is not None]) for r in o]
    axes[0].errorbar(Gs, m, yerr=sd, fmt="o-", color="C3"); axes[0].set_xscale("log", base=2)
    axes[0].set_xlabel("G"); axes[0].set_ylabel("onset (mean ± sd)"); axes[0].set_title("e = 0.50 (unfavourable)")
    ax2 = axes[0].twinx(); ax2.plot(Gs, sd, "s--", color="grey", label="sd"); ax2.plot(Gs, sd[2] * np.sqrt(8 / np.array(Gs)), ":", color="grey", label="G^-1/2 from G=8"); ax2.legend(fontsize=8); ax2.set_ylabel("sd")
    axes[1].plot(Gs, [np.mean(r) for r in out[0.33][1]], "o-", color="C3", label="any position > 0.5 at the end")
    axes[1].plot(Gs, [np.mean(r) for r in out[0.33][2]], "s--", color="grey", label="mean max π reached")
    axes[1].set_xscale("log", base=2); axes[1].set_xlabel("G"); axes[1].set_title("e = 0.33 (favourable)"); axes[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{OUT}/A3b.png", dpi=140)


def A6b(workers):
    betas, seeds, Hs = [0.0, 0.02, 0.1, 0.3, 1.0, 3.0], 3, [8, 16, 32]
    bay = [cfg_for(H, verifier="bayes", beta_kl=b, seed=s) for H in Hs for b in betas for s in range(seeds)]
    res = run_all(bay, workers)
    d = np.load(f"{OUT}/A6.npz")
    lines = ["## A6b  KL anchor: bayes and blind-spot success per beta (companion to A6; the ratio alone hides that a large beta holds bayes near the base)", "",
             "| H | " + " | ".join(f"beta={b}" for b in betas) + " |", "|---|" + "---|" * len(betas)]
    k = 0
    for i, H in enumerate(Hs):
        cells = []
        for j, b in enumerate(betas):
            fb = np.mean([r["success"][-5:].mean() for r in res[k:k + seeds]]); k += seeds
            cells.append(f"bayes {fb:.3f}, blind {fb * d['ratio'][i, j]:.3f}, pi {d['pi_eq'][i, j]:.2f}")
        lines.append(f"| {H} | " + " | ".join(cells) + " |")
    np.savez(f"{OUT}/A6b.npz", done=1)
    write_md("A6b", lines)


def A3c(workers):
    """G varied at a FIXED number of prompts B = 32 (A3/A3b fixed B*G, which mixes prompt-sampling noise into the
    group-noise claim), at a gap just below the tie (bad luck) and just above it."""
    Gs, seeds, H, B = [2, 4, 8, 16, 32, 64], 20, 8, 32
    lines = ["## A3c  group size G at fixed B = 32 prompts (per-step, H=8, beta=0, 20 seeds, 1600 iterations, eval every 5)",
             f"e = 0.39 is just favourable (a_b - a_c = {0.39 - 0.61 * M_SWITCH:+.3f}), e = 0.50 unfavourable (+0.16). Prediction (Thm 2): at",
             "e = 0.39 P(a position collapses by bad luck) falls exponentially in G; at e = 0.50 the mean onset is flat in G",
             "(apart from unanimous groups at small G) and its spread shrinks like G^-1/2.", ""]
    out = {}
    for e in (0.39, 0.50):
        cfgs = [cfg_for(H, verifier="blind_spot", rate=e, G=G, B=B, iters=1600, eval_every=5, seed=s) for G in Gs for s in range(seeds)]
        res = run_all(cfgs, workers)
        ons = [[onset(res[i * seeds + s]["iter"], avg_pi(res[i * seeds + s])) for s in range(seeds)] for i in range(len(Gs))]
        frac = [[float(np.mean(res[i * seeds + s]["pi_pos"][-1, 1:] > 0.5)) for s in range(seeds)] for i in range(len(Gs))]
        maxpi = [[float(res[i * seeds + s]["pi_pos"][:, 1:].max()) for s in range(seeds)] for i in range(len(Gs))]
        out[e] = (ons, frac, maxpi)
        lines += [f"### e = {e}", "| G | onset mean | onset sd | seeds collapsed (avg pi > 0.5) | share of positions > 0.5 at the end | mean max pi reached |", "|---|---|---|---|---|---|"]
        for i, G in enumerate(Gs):
            o = [x for x in ons[i] if x is not None]
            head = f"| {G} | {np.mean(o):.0f} | {np.std(o):.0f} | {len(o)}/{seeds} |" if o else f"| {G} | none | - | 0/{seeds} |"
            lines.append(head + f" {np.mean(frac[i]):.3f} | {np.mean(maxpi[i]):.2f} |")
        lines.append("")
    np.savez(f"{OUT}/A3c.npz", Gs=Gs, frac039=np.array(out[0.39][1]), maxpi039=np.array(out[0.39][2]),
             ons05=np.array([[x if x is not None else -1 for x in r] for r in out[0.5][0]]))
    write_md("A3c", lines)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    o = out[0.5][0]
    m = [np.mean([x for x in r if x is not None]) for r in o]; sd = [np.std([x for x in r if x is not None]) for r in o]
    axes[0].errorbar(Gs, m, yerr=sd, fmt="o-", color="C3"); axes[0].set_xscale("log", base=2)
    axes[0].set_xlabel("G (B = 32 prompts)"); axes[0].set_ylabel("onset (mean ± sd)"); axes[0].set_title("e = 0.50 (unfavourable)")
    ax2 = axes[0].twinx(); ax2.plot(Gs, sd, "s--", color="grey", label="sd"); ax2.plot(Gs, sd[2] * np.sqrt(8 / np.array(Gs)), ":", color="grey", label="G^-1/2 from G=8"); ax2.legend(fontsize=8); ax2.set_ylabel("sd")
    axes[1].plot(Gs, [np.mean(r) for r in out[0.39][1]], "o-", color="C3", label="share of positions > 0.5 at the end")
    axes[1].plot(Gs, [np.mean(r) for r in out[0.39][2]], "s--", color="grey", label="mean max π reached")
    axes[1].set_xscale("log", base=2); axes[1].set_yscale("log"); axes[1].set_xlabel("G (B = 32 prompts)"); axes[1].set_title("e = 0.39 (just favourable): collapse by bad luck"); axes[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{OUT}/A3c.png", dpi=140)


def A3d(workers):
    """Collapse by bad luck needs a short log-odds distance: base shares (0.5, 0.4, 0.1), x = log(1.25) = 0.22."""
    Gs, seeds, H, B = [2, 4, 8, 16, 32, 64], 20, 8, 32
    base = (0.5, 0.4, 0.1)
    lines = ["## A3d  collapse by bad luck with the blind spot starting near parity: base (FOLLOW, OTHER, STALE) = (0.5, 0.4, 0.1), x = 0.22",
             "(per-step, H=8, beta=0, B = 32 prompts, 20 seeds, 1600 iterations). Prediction (Thm 2(i)): P(a position reaches share 1/2 before",
             "being cured) ~ exp(-c G x |g| / eta), so it falls with G and with the gap.", ""]
    out = {}
    for e in (0.37, 0.39):
        cfgs = [cfg_for(H, verifier="blind_spot", rate=e, G=G, B=B, iters=1600, eval_every=5, base=base, seed=s) for G in Gs for s in range(seeds)]
        res = run_all(cfgs, workers)
        frac = [[float(np.mean(res[i * seeds + s]["pi_pos"][-1, 1:] > 0.5)) for s in range(seeds)] for i in range(len(Gs))]
        ever = [[float(np.mean((res[i * seeds + s]["pi_pos"][:, 1:] > 0.5).any(0))) for s in range(seeds)] for i in range(len(Gs))]
        cured = [[float(np.mean(res[i * seeds + s]["pi_pos"][-1, 1:] < 0.05)) for s in range(seeds)] for i in range(len(Gs))]
        out[e] = (frac, ever, cured)
        lines += [f"### e = {e} (a_b - a_c = {e - (1 - e) * M_SWITCH:+.3f})", "| G | share of positions > 0.5 at the end | share that ever exceeded 0.5 | share cured (< 0.05 at the end) |", "|---|---|---|---|"]
        for i, G in enumerate(Gs):
            lines.append(f"| {G} | {np.mean(frac[i]):.3f} | {np.mean(ever[i]):.3f} | {np.mean(cured[i]):.3f} |")
        lines.append("")
    np.savez(f"{OUT}/A3d.npz", Gs=Gs, **{f"frac{e}": np.array(out[e][0]) for e in out}, **{f"ever{e}": np.array(out[e][1]) for e in out})
    write_md("A3d", lines)
    fig, ax = plt.subplots(figsize=(6, 4))
    for e, col in ((0.37, "C0"), (0.39, "C3")):
        ax.plot(Gs, [max(np.mean(r), 1e-3) for r in out[e][1]], "o-", color=col, label=f"e = {e}, ever > 1/2")
        ax.plot(Gs, [max(np.mean(r), 1e-3) for r in out[e][0]], "s--", color=col, label=f"e = {e}, > 1/2 at the end")
    ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xlabel("G (B = 32)"); ax.set_ylabel("share of positions")
    ax.set_title("A3d: collapse by bad luck from a near-parity start"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{OUT}/A3d.png", dpi=140)


EXPS = {"A1": A1, "A2": A2, "A3": A3, "A4": A4, "A5": A5, "A6": A6, "A7": A7, "A8": A8, "A9": A9, "A10": A10,
        "A1b": A1b, "A2b": A2b, "A3b": A3b, "A3c": A3c, "A3d": A3d, "A6b": A6b}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=list(EXPS))
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    import time
    for name in args.only:
        if done(name):
            print(f"{name}: done, skipping", flush=True)
            continue
        t0 = time.time()
        print(f"=== {name} ===", flush=True)
        EXPS[name](args.workers)
        print(f"=== {name} finished in {(time.time() - t0) / 60:.1f} min ===\n", flush=True)
    def key(f):
        n = os.path.basename(f)[1:-3]
        return (int(n.rstrip("bcd")), n[-1] if n[-1] in "bcd" else "")
    parts = [open(f, encoding="utf-8").read() for f in sorted(glob.glob(f"{OUT}/A*.md"), key=key)]
    open(f"{OUT}/summary.md", "w", encoding="utf-8").write("# Theory sweeps on the tabular bench\n\n" + "\n".join(parts))
    print(f"wrote {OUT}/summary.md")


if __name__ == "__main__":
    main()
