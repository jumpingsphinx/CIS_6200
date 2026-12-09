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

from style import (CREDIT_LABEL, CREDIT_LS, CREDIT_MARKER, GRID, INK, MUTED as INK2, PAPER as SURF, RC,
                   VERIFIER_COLOR, VERIFIER_LABEL)

ARM = {"oracle": "oracle", "wrong": "blind_spot", "flips23": "random_flip", "incomplete": "incomplete"}
CR = {"ps": "per_step", "eo": "end_only"}
CREDIT = {c: CREDIT_LABEL[CR[c]] for c in CR}
C_ARM = {a: VERIFIER_COLOR[ARM[a]] for a in ARM}
LS = {c: CREDIT_LS[CR[c]] for c in CR}
MK = {c: CREDIT_MARKER[CR[c]] for c in CR}

plt.rcParams.update(RC)
plt.rcParams.update({
    "axes.grid": True, "grid.linewidth": 0.8, "font.size": 10, "axes.titlesize": 11,
    "lines.linewidth": 2, "lines.markersize": 5, "legend.handlelength": 4,
})


def key_handles(arms=("oracle", "wrong")):
    """Two keys instead of one combined legend: colour = verifier, line style = credit."""
    from matplotlib.lines import Line2D
    verifier = [Line2D([], [], color=C_ARM[a], lw=6, label=VERIFIER_LABEL[ARM[a]]) for a in arms]
    credit = [Line2D([], [], color=INK2, ls=LS[c], lw=2.5, label=CREDIT[c]) for c in ("ps", "eo")]
    return verifier, credit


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
    for arm in ("oracle", "wrong"):
        for c in ("ps", "eo"):
            ys = [final(runs[(H, arm, "floordiv", c)]) for H in Hs]
            ax.plot(Hs, ys, ls=LS[c], color=C_ARM[arm], marker=MK[c], lw=2.5, ms=7,
                    label=f"{VERIFIER_LABEL[ARM[arm]]}, {CREDIT[c]}")
    ax.set(xscale="log", xticks=Hs, xticklabels=Hs, xlabel="horizon H", ylabel="truth success",
           ylim=(0, 1), title="Truth success after 100 iterations")
    ax.minorticks_off()
    verifier, credit = key_handles()
    leg = ax.legend(handles=verifier, title="verifier (colour)", fontsize=8, title_fontsize=8,
                    loc="lower left", bbox_to_anchor=(0, 0.14), alignment="left")
    ax.add_artist(leg)
    ax.legend(handles=credit, title="credit (line style)", fontsize=8, title_fontsize=8,
              loc="lower left", bbox_to_anchor=(0.36, 0.14), alignment="left")
    ax = axes[1]
    for c in ("ps", "eo"):
        ys = [final(runs[(H, "wrong", "floordiv", c)]) / final(runs[(H, "oracle", "floordiv", c)]) for H in Hs]
        ax.plot(Hs, ys, ls=LS[c], color=C_ARM["wrong"], marker=MK[c], lw=2.5, ms=7, label=CREDIT[c])
        for H, y in zip(Hs, ys):
            ax.annotate(f"{y:.2f}", (H, y), textcoords="offset points", xytext=(0, 7),
                        ha="center", fontsize=8, color=INK)
    ax.set(xscale="log", xticks=Hs, xticklabels=Hs, xlabel="horizon H", ylabel="blind spot / oracle",
           ylim=(-0.05, 1.12), title="Blind-spot verifier, relative to oracle")
    ax.minorticks_off()
    ax.legend(handles=key_handles()[1], title="credit (line style)", fontsize=8, title_fontsize=8,
              loc="center right", alignment="left")
    fig.tight_layout()
    save(fig, "credit_vs_horizon")


def fig_curves(runs):
    Hs = [4, 8, 16]
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.6), sharex=True)
    for j, H in enumerate(Hs):
        for i, key in enumerate(("truth_success", "blind_o")):
            ax = axes[i, j]
            for arm in ("oracle", "wrong"):
                for c in ("ps", "eo"):
                    r = runs[(H, arm, "floordiv", c)]
                    ax.plot([e["it"] for e in r["ev"]], [e[key] for e in r["ev"]], ls=LS[c], color=C_ARM[arm], lw=2.5,
                            label=f"{VERIFIER_LABEL[ARM[arm]]}, {CREDIT[c]}")
            ax.set_ylim(0, 1)
            if i == 0:
                ax.set_title(f"H = {H}")
            else:
                ax.set_xlabel("iteration")
            if j == 0:
                ax.set_ylabel("truth success" if key == "truth_success" else "blind-spot rate (other reading)")
    verifier, credit = key_handles()
    fig.legend(handles=verifier, title="verifier (colour)", loc="upper right", ncol=2, fontsize=9,
               title_fontsize=9, bbox_to_anchor=(0.5, 1.08))
    fig.legend(handles=credit, title="credit (line style)", loc="upper left", ncol=2, fontsize=9,
               title_fontsize=9, bbox_to_anchor=(0.52, 1.08))
    fig.tight_layout()
    save(fig, "curves")


def fig_h4_verifiers(runs):
    rows = [("oracle", "floordiv", "oracle"), ("wrong", "floordiv", "blind spot"),
            ("flips23", "floordiv", "random flips 0.23")]   # incomplete (chunk_sum tasks): report table only
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.4), sharey=True)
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
        # label in a strip right of the last bar, so it never overlaps a bar
        ax.set_xlim(-0.5, len(vals) - 0.5 + 0.5)
        ax.text(len(vals) - 0.5 + 0.25, base + 0.015, f"base\n{base:.2f}", ha="center", va="bottom",
                fontsize=8, color=INK2, linespacing=1.1)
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
        lines.append(f"| {k[0]} | {VERIFIER_LABEL[ARM[k[1]]]} | {k[2]} | {CREDIT[k[3]]} | {r['ev'][0]['truth_success']:.3f} | "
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
