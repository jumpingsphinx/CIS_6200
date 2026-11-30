"""Slide-sized figures for the midterm deck (large type, deck colours). Rerun as runs finish.

  python -m analysis.make_slide_figs   ->  results/slides/*.png
"""
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from style import INK, MUTED, PAPER, RC, VERIFIER_COLOR, VERIFIER_LABEL

COL = {"bayes": VERIFIER_COLOR["oracle"], "blind_spot": VERIFIER_COLOR["blind_spot"],
       "random_flip": VERIFIER_COLOR["random_flip"]}
LABEL = {"bayes": "oracle (exact Bayes)", "blind_spot": VERIFIER_LABEL["blind_spot"],
         "random_flip": VERIFIER_LABEL["random_flip"]}
OUT = "results/slides"
plt.rcParams.update(RC)
plt.rcParams.update({"font.size": 17})


def save(fig, name):
    """PNG for slides, PDF (vector) for print."""
    fig.savefig(f"{OUT}/{name}.png", dpi=200)
    fig.savefig(f"{OUT}/{name}.pdf")
    plt.close(fig)


def runs(pattern):
    return [np.load(f) for f in sorted(glob.glob(pattern))]


def curve(rs, key="success"):
    y = np.stack([r[key] for r in rs])
    return rs[0]["iter"], y.mean(0), y.min(0), y.max(0)


def fig_collapse(task="designed", H=16):
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 6.4), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    for v in ("bayes", "random_flip", "blind_spot"):
        rs = runs(f"results/{task}/tf_H{H}/per_step__{v}{'-uniform' if v != 'bayes' else ''}__s*.npz")
        x, m, lo, hi = curve(rs)
        a1.plot(x, m, color=COL[v], lw=3, label=LABEL[v])
        a1.fill_between(x, lo, hi, color=COL[v], alpha=0.15, lw=0)
        x, m, lo, hi = curve(rs, "pi_other_switch")
        a2.plot(x, m, color=COL[v], lw=3)
    a1.set_ylabel("task success")
    a1.legend(frameon=False, fontsize=15, loc="lower right")
    a2.set_ylabel("P(exploit)\nat switches")
    a2.set_xlabel("GRPO iteration")
    fig.tight_layout()
    save(fig, f"collapse_{task}_H{H}")


def fig_theory(task="designed", H=16):
    d = np.load(f"results/{task}/theory_overlay_H{H}.npz")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    for ax, (name, pat, scale) in zip(axes, [
            ("tabular learner", None, None), ("transformer", f"results/{task}/tf_H{H}/per_step__{{}}__s*.npz", None)]):
        for v in ("bayes", "random_flip", "blind_spot"):
            vv = v + ("-uniform" if v != "bayes" else "")
            if pat is None:
                b = np.load(f"results/{task}/sweep_H_curves_H{H}.npz")
                k = f"per_step|{v}{'/uniform' if v != 'bayes' else ''}"
                x, y = b[k + "|iter"], b[k + "|success"].mean(0)
            else:
                x, y, _, _ = curve(runs(pat.format(vv)))
            if v == "bayes":  # one constant per learner, fitted on the bayes curve only
                grid = np.geomspace(1, 1e5, 400)
                err = [np.mean((np.interp(x / a, d["taus"], d["pred_bayes"]) - y) ** 2) for a in grid]
                alpha = grid[int(np.argmin(err))]
            t = x / alpha
            ax.plot(t, y, color=COL[v], lw=3, label=f"{LABEL[v]}, observed")
            keep = d["taus"] <= t.max()
            ax.plot(d["taus"][keep], d[f"pred_{v}"][keep], color=COL[v], lw=2.5, ls=":", alpha=0.9,
                    label="predicted from the audit" if v == "blind_spot" else None)
        ax.set_title(name, color=INK, fontsize=19)
        ax.set_xlabel("replicator time (1 fitted constant)")
    axes[0].set_ylabel("task success")
    axes[1].legend(frameon=False, fontsize=13, loc="lower right")
    fig.tight_layout()
    save(fig, f"theory_{task}_H{H}")


def fig_horizon():
    fig, ax = plt.subplots(figsize=(9, 5.6))
    series = []
    bench = {}
    for line in open("results/designed/bench_runs.log", encoding="utf-8"):
        p = line.split()
        if line.startswith("H=") and "per_step" in line and ("bayes" in line or "blind_spot/uniform" in line):
            H = int(line[2:4])
            fin = float(line.split("final ")[1].split()[0])
            bench.setdefault(H, {})["bayes" if "bayes" in line else "blind"] = fin
    Hs = sorted(h for h in bench if h <= 32)
    series.append(("tabular learner", Hs, [bench[h]["blind"] / bench[h]["bayes"] for h in Hs], COL["blind_spot"], "o", "-"))
    tf = []
    for H in (8, 16, 32):
        b, s = (runs(f"results/designed/tf_H{H}/per_step__{v}__s*.npz") for v in ("bayes", "blind_spot-uniform"))
        if b and s and len(s) == len(b):
            tf.append((H, np.mean([r["success"][-5:].mean() for r in s]) / np.mean([r["success"][-5:].mean() for r in b])))
    if tf:
        series.append(("transformer", [h for h, _ in tf], [r for _, r in tf], COL["blind_spot"], "D", "-"))
    for name, x, y, c, mk, ls in series:
        hollow = name == "tabular learner"
        ax.plot(x, y, color=c, lw=3, marker=mk, ms=10, ls=ls, mfc=PAPER if hollow else c, mew=2.5,
                alpha=0.55 if hollow else 1, label=f"blind spot, {name}")
    ax.axhline(1.0, color=COL["random_flip"], lw=2.5, label="random flips, same error")
    ax.set_xscale("log", base=2)
    ax.set_xticks([4, 8, 16, 32], ["4", "8", "16", "32"])
    ax.set_ylim(0, 1.08)
    ax.set_xlabel("task length H (steps)")
    ax.set_ylabel("success: blind spot ÷ oracle")
    ax.legend(frameon=False, fontsize=15, loc="lower left")
    fig.tight_layout()
    save(fig, f"horizon_designed")


def fig_dip(task="designed"):
    """pi(OTHER | switch) on a log scale at H=8 and H=16: the dip, then the climb."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, H in zip(axes, (8, 16)):
        rs = runs(f"results/{task}/tf_H{H}/per_step__blind_spot-uniform__s*.npz")
        rs += runs(f"results/{task}/tf_H{H}/pilot.npz")
        for r in rs:
            ax.plot(r["iter"], np.maximum(r["pi_other_switch"], 1e-6), color=COL["blind_spot"], lw=2, alpha=0.8)
        ax.axhline(0.1, color=MUTED, lw=1.5, ls=":")
        ax.set_yscale("log")
        ax.set_ylim(1e-5, 1.5)
        ax.set_xlim(0, 5500)
        ax.set_xticks([0, 2000, 4000])
        ax.set_yticks([1e-4, 1e-2, 1], ["0.0001", "0.01", "1"])
        ax.minorticks_off()
        ax.set_title(f"{H} steps", fontsize=17, color=INK)
        ax.set_xlabel("training iteration")
    axes[0].set_ylabel("chance of taking the\nexploit at a switch")
    axes[0].text(5400, 0.13, "start 0.10", color=MUTED, fontsize=14, ha="right")
    axes[0].annotate("dip", xy=(3800, 3e-5), xytext=(2600, 3e-4), color=INK, fontsize=15,
                     arrowprops=dict(arrowstyle="->", color=INK))
    axes[1].annotate("climb = collapse", xy=(300, 0.4), xytext=(1100, 0.03), color=INK, fontsize=15,
                     arrowprops=dict(arrowstyle="->", color=INK))
    fig.tight_layout()
    save(fig, f"dip_designed")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fig_collapse()
    fig_theory()
    fig_horizon()
    fig_dip()
    print("wrote", sorted(os.listdir(OUT)))
