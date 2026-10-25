"""Plotting harness. bench_curves: training curves, one panel per credit scheme."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

STYLE = {"bayes": ("k", "-"), "blind_spot": ("C3", None), "random_flip": ("C0", None)}
DASH = {"uniform": "-", "early": "--", "late": ":"}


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
