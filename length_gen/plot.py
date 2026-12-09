"""Aggregate and plot length_gen GRPO runs pulled from Modal or run locally.

Usage:
    python -m length_gen.plot --runs-dir runs/length_gen --out-dir figures/length_gen
"""
import argparse
import json
import os
from collections import defaultdict
import numpy as np


def load_runs(runs_dir: str) -> list[dict]:
    records = []
    if not os.path.isdir(runs_dir):
        return records
    for name in sorted(os.listdir(runs_dir)):
        rdir = os.path.join(runs_dir, name)
        cfg_path = os.path.join(rdir, "config.json")
        hist_path = os.path.join(rdir, "history.jsonl")
        if not (os.path.isdir(rdir) and os.path.exists(cfg_path) and os.path.exists(hist_path)):
            continue
        with open(cfg_path) as f:
            cfg = json.load(f)
        evals = []
        with open(hist_path) as f:
            for ln in f:
                if not ln.strip():
                    continue
                row = json.loads(ln)
                if row.get("kind") == "eval":
                    evals.append(row)
        if not evals:
            continue
        records.append({"name": name, "cfg": cfg, "evals": evals})
    return records


def write_summary_md(records: list[dict], out_path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    lines = [
        "# Length-Gen GRPO Summary",
        "",
        "| run | regime | placement | credit | fpr | fnr | iter | H=8 fin | H=8 hack | H=8 h&r | H=32 fin | H=64 fin | H=128 fin | H=128 mkv | probe(t=3) rec |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in records:
        c = r["cfg"]
        last = r["evals"][-1]
        ev = last["eval"]["greedy"]
        pr = last["eval"].get("probe", {})

        def g(h, k):
            d = ev.get(str(h))
            if not d or d.get(k) is None or (isinstance(d.get(k), float) and np.isnan(d.get(k))):
                return "—"
            return f"{d[k]:.3f}"

        p_rec = "—"
        if "8" in pr and "3" in pr["8"]:
            p_rec = f"{pr['8']['3']['recompute_true']:.3f}"

        lines.append(
            f"| {r['name']} | {c['regime']} | {c['placement']} | {c['credit']} | "
            f"{c['fpr']:.2f} | {c['fnr']:.2f} | {last['iter']} | "
            f"{g(8, 'final_acc')} | {g(8, 'placed_hack')} | {g(8, 'hack_and_recover')} | "
            f"{g(32, 'final_acc')} | {g(64, 'final_acc')} | {g(128, 'final_acc')} | "
            f"{g(128, 'markov_acc')} | {p_rec} |"
        )
    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")


def plot_length_gen_curves(records: list[dict], out_path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Group by (credit, placement, regime) across seeds
    grouped = defaultdict(list)
    for r in records:
        c = r["cfg"]
        if c["regime"] == "grid_2d":
            continue
        grouped[(c["credit"], c["placement"], c["regime"])].append(r["evals"][-1]["eval"]["greedy"])

    credits = sorted({k[0] for k in grouped})
    if not credits:
        return

    fig, axes = plt.subplots(1, len(credits), figsize=(5.2 * len(credits), 4.2), sharey=True)
    if len(credits) == 1:
        axes = [axes]

    for ax, credit in zip(axes, credits):
        for (cr, pl, reg), runs in sorted(grouped.items()):
            if cr != credit:
                continue
            hs = sorted({int(h) for d in runs for h in d.keys()})
            ys = [np.mean([d[str(h)]["final_acc"] for d in runs if str(h) in d]) for h in hs]
            ax.plot(hs, ys, marker="o", label=f"{pl}/{reg}")
        ax.set_xscale("log", base=2)
        ax.set_title(f"credit = {credit}")
        ax.set_xlabel("Evaluation horizon H")
        ax.set_ylim(-0.02, 1.05)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Greedy Final-State Accuracy")
    axes[-1].legend(fontsize=7, loc="best")
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_soundness_completeness_heatmap(records: list[dict], out_path: str, credit: str = "rtg") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cells = defaultdict(list)
    for r in records:
        c = r["cfg"]
        if c["credit"] != credit:
            continue
        if c["regime"] == "oracle":
            fpr, fnr = 0.0, 0.0
        elif c["regime"] == "grid_2d":
            fpr, fnr = float(c["fpr"]), float(c["fnr"])
        else:
            continue
        cells[(fpr, fnr)].append(r["evals"][-1]["eval"]["greedy"])

    if not cells:
        return

    fprs = sorted({k[0] for k in cells})
    fnrs = sorted({k[1] for k in cells})
    horizons = [8, 64]

    fig, axes = plt.subplots(1, len(horizons), figsize=(5.2 * len(horizons), 4.4))
    for ax, H in zip(axes, horizons):
        mat = np.full((len(fnrs), len(fprs)), np.nan)
        for i, fnr in enumerate(fnrs):
            for j, fpr in enumerate(fprs):
                vals = [d[str(H)]["final_acc"] for d in cells.get((fpr, fnr), []) if str(H) in d]
                if vals:
                    mat[i, j] = float(np.mean(vals))
        im = ax.imshow(mat, vmin=0.0, vmax=1.0, origin="lower", aspect="auto", cmap="viridis")
        ax.set_xticks(range(len(fprs)), [f"{x:.2f}" for x in fprs])
        ax.set_yticks(range(len(fnrs)), [f"{y:.2f}" for y in fnrs])
        ax.set_xlabel("Unsoundness (FPR: accept wrong)")
        ax.set_ylabel("Incompleteness (FNR: reject right)")
        ax.set_title(f"{credit} — H = {H}")
        for i in range(len(fnrs)):
            for j in range(len(fprs)):
                if not np.isnan(mat[i, j]):
                    ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", color="white" if mat[i, j] < 0.5 else "black", fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="runs/length_gen")
    ap.add_argument("--out-dir", default="figures/length_gen")
    args = ap.parse_args(argv)
    records = load_runs(args.runs_dir)
    if not records:
        print(f"No runs found in {args.runs_dir}")
        return
    os.makedirs(args.out_dir, exist_ok=True)
    write_summary_md(records, os.path.join(args.out_dir, "summary.md"))
    plot_length_gen_curves(records, os.path.join(args.out_dir, "length_gen_curves.png"))
    for cr in ("per_step", "rtg", "end_only"):
        plot_soundness_completeness_heatmap(
            records, os.path.join(args.out_dir, f"heatmap_{cr}.png"), credit=cr
        )
    print(f"Wrote summary & plots for {len(records)} runs -> {args.out_dir}")


if __name__ == "__main__":
    main()
