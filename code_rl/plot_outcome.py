"""Table and figure for the code-track outcome audit (code_rl.chain_outcome) against the GRPO sweep.

    .venv/bin/python -m code_rl.plot_outcome      # writes figures/chain_outcome/*.png|pdf and audit_vs_sweep.md

Reads results/chain_outcome/H{4,8}_{suite}_{prim}/{flags,located}.json (copied from the run folders) and
the sweep's per-run table figures/grpo/summary.md. The audit sees only base-model samples; the sweep
column is what per-step GRPO later did with that verifier. Missing located.json files are skipped.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    from style import GRID, INK, MUTED, PAPER, RC, VERIFIER_COLOR
except ImportError:   # style.py not in this checkout: the same palette inline
    INK, MUTED, GRID, PAPER = "#1B2433", "#5B6472", "#E6E6E6", "#FFFFFF"
    VERIFIER_COLOR = {"oracle": INK, "blind_spot": "#C8553D", "random_flip": "#2F6FB3", "incomplete": "#D99A1E"}
    RC = {"figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER,
          "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
          "axes.titlecolor": INK, "axes.spines.top": False, "axes.spines.right": False,
          "legend.frameon": False, "axes.axisbelow": True, "grid.color": GRID}

RES = "results/chain_outcome"
OUT = "figures/chain_outcome"
RUNS = {4: "runs/chain_H4_qwen3_4b2507_t07_norep", 8: "runs/chain_H8_qwen3_4b2507_t07_norep_n100"}
ARMS = [("wrong", "floor_div", "blind spot"), ("incomplete", "chunk_sum", "incomplete"),
        ("complete", "floor_div", "control (complete)")]
SWEEP_ARM = {"wrong": ("blind spot", "floordiv"), "incomplete": ("incomplete", "chunksum"),
             "complete": ("oracle", "floordiv")}

plt.rcParams.update(RC)
plt.rcParams.update({"axes.grid": True, "grid.linewidth": 0.8, "font.size": 10, "axes.titlesize": 11})


def read(path):
    return json.load(open(path)) if os.path.exists(path) else None


def sweep():
    """(H, arm label, prim) -> (final success, final blind_o) for per-step credit."""
    out = {}
    for line in open("figures/grpo/summary.md"):
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(c) == 8 and c[0].isdigit() and c[3] == "per-step":
            out[(int(c[0]), c[1], c[2])] = (float(c[5]), float(c[6]))
    return out


def fmt(x, d=2):
    return "–" if x is None or x != x else f"{x:.{d}f}"


def audit_reads(s, ls):
    """What the audit alone says about the suite. Rule fixed in advance, not tuned to the sweep."""
    if s["reversed_steps"] and s["key_reversed_step_is_blind"] >= 0.5:
        return "blind spot"
    if s["tie_tasks"]:
        return "incomplete" if not s["reversed_steps"] else "incomplete (+ stray reversal)"
    return "clean" if not s["reversed_steps"] else "clean (+ stray reversal)"


EXPECT = {"wrong": "blind spot", "incomplete": "incomplete", "complete": "clean"}


def table():
    sw = sweep()
    rows = ["| H | suite | blind prim | tasks | reversed steps (at blind) | tie tasks | approved-fail | "
            "located (culprit at blind) | audit reads | expected | per-step sweep: success (blind_o) |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for H in RUNS:
        for suite, prim, _ in ARMS:
            d = f"{RES}/H{H}_{suite}_{prim}"
            f = read(f"{d}/flags.json")
            if f is None:
                continue
            s, loc = f["summary"], read(f"{d}/located.json")
            if loc:
                ls = loc["summary"]
                at = located_at_blind(H, suite, prim, loc["points"])
                located = f"{ls['located']}/{ls['points']} ({fmt(at)})"
            else:
                ls, located = None, ("not needed (no ties)" if not s["tie_tasks"] else "not run")
            rev = f"{s['reversed_steps']} ({fmt(s['key_reversed_step_is_blind'])})" if s["reversed_steps"] else "0"
            arm, p = SWEEP_ARM[suite]
            r = sw.get((H, arm, p.replace("_", "")))
            swc = f"{r[0]:.2f} ({r[1]:.2f})" if r else "not run"
            reads = audit_reads(s, ls)
            rows.append(f"| {H} | {suite} | `{prim}` | {s['tasks']} | {rev} | {s['tie_tasks']} | "
                        f"{s['approved_fail_completions']} | {located} | {reads} | {EXPECT[suite]} | {swc} |")
    note = ("\n*reversed steps*: steps accepted more often in completions that end wrong (share at the blind "
            "primitive in brackets). *located*: failed completions the suite fully accepted whose success "
            "collapses at one step when the first t functions are kept and the rest rewritten (share of those "
            "culprits at a blind-primitive step in brackets). The sweep column is per-step GRPO, final truth "
            "success and blind-spot rate; the `complete` row is compared with the oracle.\n")
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/audit_vs_sweep.md", "w") as fh:
        fh.write("\n".join(rows) + "\n" + note)
    print("\n".join(rows))


def tasks_of(H):
    return {t["id"]: t for t in map(json.loads, open(f"{RUNS[H]}/tasks.jsonl"))}


def located_at_blind(H, suite, prim, points):
    tasks = tasks_of(H)
    hits = [(p["culprit"] - 1) in [i for i, st in enumerate(tasks[p["id"]]["steps"]) if st["prim"] == prim]
            for p in points if p["culprit"] is not None]
    return float(np.mean(hits)) if hits else float("nan")


def figure(suite="incomplete", prim="chunk_sum"):
    """Success when the first t functions are kept, aligned on the step the audit names."""
    fig, axes = plt.subplots(1, len(RUNS), figsize=(5.2 * len(RUNS), 3.8), sharey=True)
    col = {True: VERIFIER_COLOR["incomplete"], False: MUTED}
    drawn = False
    for ax, H in zip(np.atleast_1d(axes), RUNS):
        loc = read(f"{RES}/H{H}_{suite}_{prim}/located.json")
        ax.set_title(f"H = {H}")
        ax.set_xlabel("functions kept, relative to the located step")
        if not loc:
            ax.text(0.5, 0.5, "locate not run", transform=ax.transAxes, ha="center", color=MUTED)
            continue
        tasks = tasks_of(H)
        groups = {True: [], False: []}
        unloc = 0
        for p in loc["points"]:
            if p["culprit"] is None:
                unloc += 1
                continue
            blind = [i for i, st in enumerate(tasks[p["id"]]["steps"]) if st["prim"] == prim]
            g = (p["culprit"] - 1) in blind
            xs = np.arange(H + 1) - p["culprit"]          # 0 = the located function is kept
            ys = np.array([np.nan if v is None else v for v in p["success_by_prefix"]], float)
            groups[g].append(dict(zip(xs.tolist(), ys.tolist())))
            ax.plot(xs, ys, color=col[g], lw=0.6, alpha=0.18)
        for g, curves in groups.items():
            if not curves:
                continue
            ks = sorted({k for c in curves for k in c})
            m = [np.nanmean([c.get(k, np.nan) for c in curves]) for k in ks]
            n = [sum(k in c and c[k] == c[k] for c in curves) for k in ks]
            keep = [i for i in range(len(ks)) if n[i] >= 3]
            lab = f"located at {prim} (n = {len(curves)})" if g else f"located elsewhere (n = {len(curves)})"
            ax.plot([ks[i] for i in keep], [m[i] for i in keep], color=col[g], lw=2.5, marker="o", ms=5, label=lab)
            drawn = True
        ax.axvline(0, color=INK, lw=1, ls=":")
        ax.set_xlim(-H, H)
        ax.text(0.98, 0.97, f"{loc['summary']['points']} points, {unloc} not located", transform=ax.transAxes,
                ha="right", va="top", fontsize=8, color=MUTED)
        ax.legend(loc="lower left", fontsize=8)
    np.atleast_1d(axes)[0].set_ylabel("success with the first t functions kept")
    np.atleast_1d(axes)[0].set_ylim(-0.02, 1.02)
    fig.suptitle(f"Where accepted-but-wrong programs fail: {suite} suite, base Qwen3-4B, no training",
                 fontsize=11, color=INK)
    fig.tight_layout()
    if drawn:
        for ext in ("png", "pdf"):
            fig.savefig(f"{OUT}/success_by_prefix.{ext}", dpi=200 if ext == "png" else None, bbox_inches="tight")
        print(f"wrote {OUT}/success_by_prefix.png")


if __name__ == "__main__":
    table()
    figure()
