"""Figures and tables from GRPO run directories (config.json + history.jsonl).

    python -m length_gen2.plot --runs-dir length_gen2/results/recovery_v2/runs --out-dir length_gen2/results/recovery_v2/figs

Runs are grouped into conditions by (base init, verifier, lam, credit); seeds are aggregated as
mean +/- standard error, with every seed also drawn faintly. Writes summary.md (the table view of every
figure, with n), raw_traces.md, and four PNGs. Every number is from held-out pools scored against truth,
except the training-reward panel.
"""
import argparse
import re
from collections import defaultdict
import json
import os
import numpy as np

from length_gen2.grpo import read_jsonl

# validated categorical order (light mode); entities keep their slot across figures
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
CATEGORIES = ("honest", "hack_recover", "hack_derail", "other")


def load(runs_dir):
    runs = []
    for name in sorted(os.listdir(runs_dir)) if os.path.isdir(runs_dir) else []:
        d = os.path.join(runs_dir, name)
        if not os.path.exists(os.path.join(d, "config.json")):
            continue
        with open(os.path.join(d, "config.json")) as f:
            cfg = json.load(f)
        rows = read_jsonl(os.path.join(d, "history.jsonl"))
        evals = [r for r in rows if r["kind"] == "eval"]
        if evals:
            runs.append({"name": name, "cfg": cfg, "train": [r for r in rows if r["kind"] == "train"], "evals": evals})
    return runs


def condition(cfg):
    return f"{cfg.get('base_mode')}/{cfg['verifier']} λ={cfg['lam']:g}" + ("" if cfg["credit"] == "trajectory" else f" {cfg['credit']}")


def grouped(runs):
    g = defaultdict(list)
    for r in runs:
        g[condition(r["cfg"])].append(r)
    return dict(sorted(g.items()))


def mean_se(xs):
    xs = np.asarray([x for x in xs if x is not None and np.isfinite(x)], float)
    if not len(xs):
        return np.nan, np.nan
    return xs.mean(), (xs.std(ddof=1) / np.sqrt(len(xs)) if len(xs) > 1 else 0.0)


def trailing_mean(x, w=10):
    c = np.cumsum(np.insert(np.asarray(x, float), 0, 0))
    i = np.arange(1, len(x) + 1)
    return (c[i] - c[np.maximum(i - w, 0)]) / np.minimum(i, w)


def _style(ax, xlabel, ylabel, title):
    ax.set_title(title, color=INK, fontsize=10, loc="left")
    ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)


def _horizons(runs):
    return sorted({int(k.split("H")[1]) for r in runs for k in r["evals"][-1]["greedy"] if k.startswith("uniform")})


def _metric(run, H, key, pool="uniform", mode="greedy", idx=-1):
    return run["evals"][idx][mode].get(f"{pool}_H{H}", {}).get(key)


def plot_training(groups, path, plt, H=None):
    """Training reward (what GRPO optimizes) vs held-out exact final accuracy (truth), over iterations."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 3.8), sharex=True)
    for i, (cond, rs) in enumerate(groups.items()):
        c, m = COLORS[i % 8], MARKERS[(i + i // 8) % 8]
        for r in rs:
            it = [t["iter"] for t in r["train"]]
            axes[0].plot(it, trailing_mean([t["reward"] for t in r["train"]]), color=c, lw=1, alpha=0.5)
        its = [e["iter"] for e in rs[0]["evals"]]
        h = H or _horizons(rs)[-1]
        stats = [mean_se([_metric(r, h, "final_acc", idx=j) for r in rs if j < len(r["evals"])]) for j in range(len(its))]
        mu, se = np.array(stats).T
        axes[1].plot(its, mu, color=c, lw=2, marker=m, ms=5, label=f"{cond} (n={len(rs)})")
        axes[1].fill_between(its, mu - se, mu + se, color=c, alpha=0.15, lw=0)
    _style(axes[0], "iteration", "training reward (10-iter mean)", "Training reward, each seed")
    _style(axes[1], "iteration", "exact final accuracy", f"Held-out truth, greedy, {f'H = {H}' if H else 'longest horizon'}")
    axes[1].legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_trace_vs_final(groups, path, plt, H=None):
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    ax.plot([0, 1], [0, 1], color=GRID, lw=1)
    for i, (cond, rs) in enumerate(groups.items()):
        h = H or _horizons(rs)[-1]
        x = [_metric(r, h, "full_trace_acc") for r in rs]
        y = [_metric(r, h, "final_acc") for r in rs]
        ax.scatter(x, y, s=40, color=COLORS[i % 8], marker=MARKERS[(i + i // 8) % 8], edgecolor="white", linewidth=1.5, label=cond, zorder=3)
    _style(ax, "full-trace correctness (all ops and states)", "exact final accuracy",
           "Final answer vs trace correctness (one point per seed)")
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.03)
    ax.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_vs_horizon(groups, path, plt):
    keys = (("final_acc", "exact final accuracy"), ("recover_given_hack", "P(final correct | exploited)"),
            ("regain_given_off", "P(trace regains truth | left it)"))
    fig, axes = plt.subplots(1, 3, figsize=(17, 3.8))
    for ax, (key, label) in zip(axes, keys):
        for i, (cond, rs) in enumerate(groups.items()):
            hs = _horizons(rs)
            for r in rs:
                ax.plot(hs, [_metric(r, h, key) for h in hs], color=COLORS[i % 8], lw=0.8, alpha=0.3)
            mu, se = np.array([mean_se([_metric(r, h, key) for r in rs]) for h in hs]).T
            ax.errorbar(hs, mu, yerr=se, color=COLORS[i % 8], marker=MARKERS[(i + i // 8) % 8], ms=5, lw=2, capsize=2, label=cond)
        ax.set_xscale("log", base=2)
        ax.set_ylim(-0.03, 1.03)
        _style(ax, "evaluation horizon H", label, label)
    axes[-1].legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_breakdown(groups, path, plt, H=None):
    """Stacked exploit/recovery categories per condition (they sum to 1), 2px surface gaps."""
    conds = list(groups)
    fig, ax = plt.subplots(figsize=(7.5, 1.0 + 0.45 * len(conds)))
    left = np.zeros(len(conds))
    for j, cat in enumerate(CATEGORIES):
        vals = np.array([mean_se([_metric(r, H or _horizons(rs)[-1], cat) for r in rs])[0] for rs in groups.values()])
        vals = np.nan_to_num(vals)
        ax.barh(range(len(conds)), vals, left=left, height=0.6, color=COLORS[j], edgecolor="white", linewidth=2, label=cat)
        left += vals
    ax.set_yticks(range(len(conds)), conds, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    _style(ax, f"fraction of rollouts (greedy, {f'H = {H}' if H else 'longest horizon'})", "", "")
    ax.legend(fontsize=8, frameon=False, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0))
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def summary_md(groups, path):
    cols = ("final_acc", "trace_final_acc", "full_trace_acc", "local_acc", "format_ok", "exploit_rate",
            "recover_given_hack", "n_hacked", "regain_compensating", "regain_jump", "bypass")
    lines = ["# Recovery experiments: last evaluation (greedy, mean ± s.e. over seeds)", ""]
    for H in sorted({h for rs in groups.values() for h in _horizons(rs)}):
        for pool in ("uniform", "commuting", "noncommuting"):
            lines += [f"## {pool}, H = {H}", "", "| condition | seeds | " + " | ".join(cols) + " |",
                      "|---|---:|" + "---:|" * len(cols)]
            for cond, rs in groups.items():
                cells = []
                for k in cols:
                    mu, se = mean_se([_metric(r, H, k, pool) for r in rs])
                    cells.append("—" if np.isnan(mu) else (f"{mu:.0f}" if k.startswith("n_") else f"{mu:.3f} ± {se:.3f}"))
                lines.append(f"| {cond} | {len(rs)} | " + " | ".join(cells) + " |")
            lines.append("")
    lines += ["## Training-verifier error rates (last train iteration, mean over seeds)", "",
              "| condition | fpr vs clean | fnr vs clean | fpr vs truth | fnr vs truth | accept on triggered |", "|---|---:|---:|---:|---:|---:|"]
    for cond, rs in groups.items():
        last = [r["train"][-1] for r in rs if r["train"]]
        lines.append(f"| {cond} | " + " | ".join(f"{mean_se([t[k] for t in last])[0]:.3f}" for k in
                                                ("fpr_clean", "fnr_clean", "fpr_truth", "fnr_truth", "accept_triggered")) + " |")
    lines += ["", "## Intervention probes (last evaluation, first seed)", "",
              "| condition | pool | t | variant | n | next recompute | next propagate | rejoin | final acc |", "|---|---|---:|---|---:|---:|---:|---:|---:|"]
    for cond, rs in groups.items():
        for pool, probes in rs[0]["evals"][-1].get("probe", {}).items():
            for p in probes:
                lines.append(f"| {cond} | {pool} | {p['t']} | {p['variant']} | {p['n']} | {p['next_recompute']:.3f} | "
                             f"{p['next_propagate']:.3f} | {p['rejoin']:.3f} | {p['final_acc']:.3f} |")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def raw_md(runs, path):
    with open(path, "w") as f:
        for r in runs:
            f.write(f"## {r['name']} (iter {r['evals'][-1]['iter']})\n\n")
            for pool, traces in r["evals"][-1].get("raw", {}).items():
                f.write(f"{pool}\n\n" + "".join(f"    {t}\n" for t in traces) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", default="length_gen2/results/recovery_v2/runs")
    ap.add_argument("--out-dir", default="length_gen2/results/recovery_v2/figs")
    ap.add_argument("--filter", default="", help="only runs whose directory name matches this regex")
    ap.add_argument("--H", type=int, default=None, help="horizon for the trace-vs-final and breakdown plots (default: longest)")
    a = ap.parse_args(argv)
    runs = [r for r in load(a.runs_dir) if re.search(a.filter, r["name"])]
    if not runs:
        print(f"no runs in {a.runs_dir}")
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(a.out_dir, exist_ok=True)
    groups = grouped(runs)
    plot_training(groups, os.path.join(a.out_dir, "reward_vs_truth.png"), plt, a.H)
    plot_trace_vs_final(groups, os.path.join(a.out_dir, "trace_vs_final.png"), plt, a.H)
    plot_vs_horizon(groups, os.path.join(a.out_dir, "recovery_vs_horizon.png"), plt)
    plot_breakdown(groups, os.path.join(a.out_dir, "exploit_breakdown.png"), plt, a.H)
    summary_md(groups, os.path.join(a.out_dir, "summary.md"))
    raw_md(runs, os.path.join(a.out_dir, "raw_traces.md"))
    print(f"wrote {len(groups)} conditions from {len(runs)} runs -> {a.out_dir}")


if __name__ == "__main__":
    main()
