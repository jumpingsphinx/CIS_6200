"""Figures and a summary table for the GRPO sweep (Qwen3-4B-Instruct-2507, H = 4/8/16).

    .venv/bin/python -m code_rl.plot_grpo            # writes figures/grpo/*.png|pdf and summary.md

Reads history.jsonl from runs/modal (Modal, H = 8/16 and H4 oracle end-only), runs/colab/grpo
(Colab, H = 4 cells a-g) and runs/ (the Mac pilot, H4 wrong per-step). "Final" is the mean of the
last three evals (it 80, 90, 100), each over 64 val tasks x 4 samples.
"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOTS = ["runs/modal", "runs/colab/grpo", "runs"]
OUT = "figures/grpo"
LAST = 3

INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
C_PS, C_EO = "#2a78d6", "#eb6834"                       # credit: per-step blue, end-only orange
C_ARM = {"oracle": "#2a78d6", "wrong": "#eb6834", "flips23": "#1baf7a", "incomplete": "#eda100"}
CREDIT = {"ps": "per-step", "eo": "end-only"}

plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "font.size": 10, "axes.titlesize": 11, "legend.frameon": False,
    "lines.linewidth": 2, "lines.markersize": 5, "axes.axisbelow": True,
})


def load():
    runs = {}
    for root in ROOTS:
        for f in glob.glob(f"{root}/grpo_H*_q3_4b/history.jsonl"):
            name = os.path.basename(os.path.dirname(f))
            if name in runs:
                continue
            _, h, arm, prim, credit, *_ = name.split("_")
            rows = [json.loads(l) for l in open(f) if l.strip()]
            ev = sorted((r for r in rows if r["kind"] == "eval"), key=lambda r: r["it"])
            ev = list({r["it"]: r for r in ev}.values())
            runs[(int(h[1:]), arm, prim, credit)] = {"name": name, "src": root, "ev": ev}
    return runs


def final(run, key="truth_success"):
    return sum(r[key] for r in run["ev"][-LAST:]) / LAST


def fig_credit(runs):
    Hs = [4, 8, 16]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    ax = axes[0]
    for c, col in (("ps", C_PS), ("eo", C_EO)):
        for arm, ls, mk in (("oracle", "-", "o"), ("wrong", "--", "s")):
            ys = [final(runs[(H, arm, "floordiv", c)]) for H in Hs]
            ax.plot(Hs, ys, ls, color=col, marker=mk, label=f"{arm}, {CREDIT[c]}")
    ax.set(xscale="log", xticks=Hs, xticklabels=Hs, xlabel="horizon H", ylabel="truth success",
           ylim=(0, 1), title="Truth success after 100 iterations")
    ax.minorticks_off()
    ax.legend(fontsize=8, loc="lower left")
    ax = axes[1]
    for c, col, mk in (("ps", C_PS, "o"), ("eo", C_EO, "s")):
        ys = [final(runs[(H, "wrong", "floordiv", c)]) / final(runs[(H, "oracle", "floordiv", c)]) for H in Hs]
        ax.plot(Hs, ys, color=col, marker=mk, label=CREDIT[c])
        for H, y in zip(Hs, ys):
            ax.annotate(f"{y:.2f}", (H, y), textcoords="offset points", xytext=(0, 7),
                        ha="center", fontsize=8, color=INK)
    ax.set(xscale="log", xticks=Hs, xticklabels=Hs, xlabel="horizon H", ylabel="wrong / oracle",
           ylim=(-0.05, 1.12), title="Blind-spot verifier, relative to oracle")
    ax.minorticks_off()
    ax.legend(fontsize=8, loc="center right")
    fig.tight_layout()
    save(fig, "credit_vs_horizon")


def fig_curves(runs):
    Hs = [4, 8, 16]
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.6), sharex=True)
    for j, H in enumerate(Hs):
        for i, key in enumerate(("truth_success", "blind_o")):
            ax = axes[i, j]
            for c, col in (("ps", C_PS), ("eo", C_EO)):
                for arm, ls in (("oracle", "-"), ("wrong", "--")):
                    r = runs[(H, arm, "floordiv", c)]
                    ax.plot([e["it"] for e in r["ev"]], [e[key] for e in r["ev"]], ls, color=col,
                            marker="o", markersize=3, label=f"{arm}, {CREDIT[c]}")
            ax.set_ylim(0, 1)
            if i == 0:
                ax.set_title(f"H = {H}")
            else:
                ax.set_xlabel("iteration")
            if j == 0:
                ax.set_ylabel("truth success" if key == "truth_success" else "blind-spot rate (other reading)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, fontsize=9, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout()
    save(fig, "curves")


def fig_h4_verifiers(runs):
    rows = [("oracle", "floordiv", "oracle"), ("wrong", "floordiv", "wrong (blind spot)"),
            ("flips23", "floordiv", "random flips 0.23"), ("incomplete", "chunksum", "incomplete")]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, c in zip(axes, ("ps", "eo")):
        labels, vals, cols = [], [], []
        for arm, prim, lab in rows:
            r = runs.get((4, arm, prim, c))
            if r is None:
                continue
            labels.append(lab); vals.append(final(r)); cols.append(C_ARM[arm])
        base = runs[(4, "oracle", "floordiv", "ps")]["ev"][0]["truth_success"]
        bars = ax.bar(range(len(vals)), vals, color=cols, width=0.62, edgecolor=SURF, linewidth=2)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.02 if v < 0.84 else v - 0.06, f"{v:.2f}", ha="center",
                    fontsize=9, color=INK)
        ax.axhline(base, color=INK2, lw=1, ls=":")
        ax.text(-0.45, base - 0.05, f"base {base:.2f}", ha="left", fontsize=8, color=INK2,
                bbox=dict(facecolor=SURF, edgecolor="none", pad=1))
        ref = runs.get((4, "oracle", "chunksum", c))
        if ref is not None and "incomplete" in labels:
            x = labels.index("incomplete")
            ax.hlines(final(ref), x - 0.31, x + 0.31, color=INK, lw=1.5, ls="--")
            ax.text(x, final(ref) + 0.02, f"chunk_sum oracle {final(ref):.2f}", ha="center", fontsize=7.5, color=INK2)
            bars[x].set_label(None)
        ax.set_xticks(range(len(vals)), labels, rotation=15, fontsize=8)
        ax.set(ylim=(0, 1), title=f"H = 4, {CREDIT[c]} credit")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("truth success (final)")
    fig.tight_layout()
    save(fig, "h4_verifiers")


def save(fig, name):
    for ext in ("png", "pdf", "svg"):
        fig.savefig(f"{OUT}/{name}.{ext}", dpi=200 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


def summary(runs):
    lines = ["| H | arm | blind prim | credit | base | final success | final blind_o | source |",
             "|---|---|---|---|---|---|---|---|"]
    for k in sorted(runs):
        r = runs[k]
        lines.append(f"| {k[0]} | {k[1]} | {k[2]} | {CREDIT[k[3]]} | {r['ev'][0]['truth_success']:.3f} | "
                     f"{final(r):.3f} | {final(r, 'blind_o'):.3f} | {r['src']} |")
    open(f"{OUT}/summary.md", "w").write(
        f"Final = mean of the last {LAST} evals (it 80/90/100), 256 samples each.\n\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    runs = load()
    summary(runs)
    fig_credit(runs)
    fig_curves(runs)
    fig_h4_verifiers(runs)
    print(f"wrote {OUT}/")
