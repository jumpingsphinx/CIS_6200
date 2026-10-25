"""Plotting harness. bench_curves: training curves, one panel per credit scheme."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

STYLE = {"bayes": ("k", "-"), "blind_spot": ("C3", None), "random_flip": ("C0", None)}
DASH = {"uniform": "-", "early": "--", "late": ":", "30pct": "-."}


def _style(name):
    v, _, pl = name.partition("/")
    color, ls = STYLE[v]
    return color, ls or DASH.get(pl, "-")


def bench_curves(results, out, metrics=("success", "step_acc", "pi_other_switch")):
    """results: {(credit, condition): [hist per seed]}. Writes <out>.png and <out>.npz."""
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    credits = sorted({c for c, _ in results}, key=["end_only", "per_step"].index)
    fig, axes = plt.subplots(len(metrics), len(credits), figsize=(5.5 * len(credits), 3.2 * len(metrics)),
                             sharex=True, sharey="row", squeeze=False)
    flat = {}
    for (credit, name), runs in results.items():
        j = credits.index(credit)
        for i, metric in enumerate(metrics):
            ax = axes[i, j]
            y = np.stack([r[metric] for r in runs])
            x = runs[0]["iter"]
            color, ls = _style(name)
            ax.plot(x, y.mean(0), color=color, ls=ls, label=name)
            if len(runs) > 1:
                ax.fill_between(x, y.min(0), y.max(0), color=color, alpha=0.1, lw=0)
            ax.set_ylabel(metric)
            flat[f"{credit}|{name}|{metric}"] = y
        flat[f"{credit}|{name}|iter"] = runs[0]["iter"]
    for j, credit in enumerate(credits):
        axes[0, j].set_title(credit)
        axes[-1, j].set_xlabel("GRPO iteration")
    axes[0, -1].legend(fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(out + ".png", dpi=120)
    np.savez(out + ".npz", **flat)
    print(f"wrote {out}.png")


def success_vs_H(table, Hs, out, refs=None, ceiling=None):
    """table: {(credit, condition, H): final success per seed}. Two rows: absolute
    success (with reference curves {label: values}, if given) and success relative to the
    bayes verifier at the same H and credit. `ceiling` is the old single-curve form."""
    if ceiling is not None:
        refs = {"always follow filter": ceiling}
    credits = sorted({c for c, _, _ in table}, key=["end_only", "per_step"].index)
    names = list(dict.fromkeys(n for _, n, _ in table))
    fig, axes = plt.subplots(2, len(credits), figsize=(5.5 * len(credits), 6.4), sharex=True,
                             sharey="row", squeeze=False)
    flat = {"H": np.array(Hs)}
    for j, credit in enumerate(credits):
        bayes = np.array([table[(credit, "bayes", H)].mean() for H in Hs])
        for name in names:
            y = np.stack([table[(credit, name, H)] for H in Hs])  # [nH, seeds]
            color, ls = _style(name)
            for i, (val, lo, hi) in enumerate([(y.mean(1), y.min(1), y.max(1)),
                                               (y.mean(1) / bayes, y.min(1) / bayes, y.max(1) / bayes)]):
                ax = axes[i, j]
                ax.plot(Hs, val, color=color, ls=ls, marker="o", label=name)
                ax.fill_between(Hs, lo, hi, color=color, alpha=0.1, lw=0)
            flat[f"{credit}|{name}"] = y
        for (label, vals), ls in zip((refs or {}).items(), ("--", ":")):
            axes[0, j].plot(Hs, vals, color="0.6", ls=ls, label=label)
            flat[f"ref|{label}"] = np.array(vals)
        axes[0, j].set_title(credit)
        axes[-1, j].set_xlabel("horizon H")
        axes[-1, j].set_xscale("log", base=2)
        axes[-1, j].set_xticks(Hs, [str(h) for h in Hs])
    axes[0, 0].set_ylabel("final success")
    axes[1, 0].set_ylabel("success / bayes")
    axes[0, -1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out + ".png", dpi=120)
    np.savez(out + ".npz", **flat)
    print(f"wrote {out}.png")
