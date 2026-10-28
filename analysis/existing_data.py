"""Two things the existing result files already contain (REVIEW section 3.1-3.3).

  python -m analysis.existing_data   ->  results/designed/realized_error.png, results/designed/metrics_table.md

1. Realized verifier error on the policy's own rollouts over training (the spec's Figure 2): every GRPO
   history stores `verr`, the fraction of verdicts that disagree with bayes on that iteration's rollouts.
   The matched random flip stays at its rate; the blind spot's error rises as the policy learns to stay on
   the filter's track (it only errs at switch steps a rollout reaches on track).
2. Rate vs fate: for every transformer and bench cell, onset per seed, the final pi(OTHER | switch), the
   final success, the share of bayes, and the share of achievable gain kept, (blind - base) / (bayes - base),
   where base = success at iteration 0 of the same seed.
"""
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bench import BenchConfig, run

HS = (8, 16, 32)


def load(pattern):
    return [dict(np.load(f)) for f in sorted(glob.glob(pattern))]


def onset(h, level=0.2):
    hit = h["pi_other_switch"] >= level
    return int(h["iter"][np.argmax(hit)]) if hit.any() else None


def realized_error():
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    lines = ["| learner | H | blind spot: base-audit error | blind spot: realized, time-averaged | blind spot: realized, final | matched flip: realized |", "|---|---|---|---|---|---|"]
    for ax, H in zip(axes, HS):
        for v, col, lab in (("blind_spot", "C3", "blind spot"), ("random_flip", "C0", "matched random flip")):
            rs = load(f"results/designed/tf_H{H}/per_step__{v}-uniform__s*.npz")
            y = np.stack([r["verr"] for r in rs])
            ax.plot(rs[0]["iter"], np.nanmean(y, 0), color=col, lw=2, label=lab)
            ax.fill_between(rs[0]["iter"], np.nanmin(y, 0), np.nanmax(y, 0), color=col, alpha=0.15, lw=0)
            if v == "blind_spot":
                tf_blind = (np.nanmean(y), np.nanmean(y[:, -5:]))
            else:
                tf_flip = np.nanmean(y)
        import json
        audit = json.load(open(f"results/designed/tf_H{H}/meta.json"))["blind_err"]
        ax.axhline(audit, color="C3", ls=":", lw=1, label="blind spot, error on base rollouts (the audit)")
        ax.set_title(f"transformer, designed, H={H}, per-step credit", fontsize=10)
        ax.set_xlabel("GRPO iteration")
        lines.append(f"| transformer | {H} | {audit:.3f} | {tf_blind[0]:.3f} | {tf_blind[1]:.3f} | {tf_flip:.3f} |")
        # bench, same cells, recomputed (seconds)
        b = {}
        for v in ("blind_spot", "random_flip"):
            cfg = BenchConfig(H=H, task="designed", verifier=v, rate=1.0 if v == "blind_spot" else audit, credit="per_step",
                              lr=0.5 * H, iters={8: 400, 16: 1600, 32: 4000}[H], eval_every=40, seed=0)
            h, _ = run(cfg)
            b[v] = h["verr"]
        lines.append(f"| tabular bench | {H} | {audit:.3f} | {np.nanmean(b['blind_spot']):.3f} | {np.nanmean(b['blind_spot'][-5:]):.3f} | {np.nanmean(b['random_flip']):.3f} |")
    axes[0].set_ylabel("verdicts disagreeing with bayes\non the policy's own rollouts")
    axes[-1].legend(fontsize=8)
    fig.suptitle("Realized verifier error over training: the matched flip stays put, the blind spot's error doubles as the policy learns", fontsize=10)
    fig.tight_layout()
    fig.savefig("results/designed/realized_error.png", dpi=140)
    return lines


def metrics_table():
    lines = ["| learner | H | credit | onset per seed (pi >= 0.2) | final pi(OTHER\\|switch) | base success (it 0) | bayes final | blind final | blind / bayes | gain kept (blind-base)/(bayes-base) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for H in HS:
        for credit in ("per_step", "end_only"):
            rb = load(f"results/designed/tf_H{H}/{credit}__bayes__s*.npz")
            rs = load(f"results/designed/tf_H{H}/{credit}__blind_spot-uniform__s*.npz")
            base = np.mean([r["success"][0] for r in rb])
            fb = np.mean([r["success"][-5:].mean() for r in rb]); fs = np.mean([r["success"][-5:].mean() for r in rs])
            lines.append(f"| transformer | {H} | {credit} | {[onset(r) for r in rs]} | {np.mean([r['pi_other_switch'][-1] for r in rs]):.2f} | {base:.3f} | {fb:.3f} | {fs:.3f} | {fs / fb:.2f} | {(fs - base) / (fb - base):.2f} |")
        d = np.load(f"results/designed/sweep_H_curves_H{H}.npz")
        for credit in ("per_step", "end_only"):
            sb = d[f"{credit}|bayes|success"]; ss = d[f"{credit}|blind_spot/uniform|success"]; pi = d[f"{credit}|blind_spot/uniform|pi_other_switch"]; it = d[f"{credit}|blind_spot/uniform|iter"]
            base = sb[:, 0].mean(); fb = sb[:, -5:].mean(); fs = ss[:, -5:].mean()
            ons = [int(it[np.argmax(p >= 0.2)]) if (p >= 0.2).any() else None for p in pi]
            lines.append(f"| tabular bench | {H} | {credit} | {ons} | {pi[:, -1].mean():.2f} | {base:.3f} | {fb:.3f} | {fs:.3f} | {fs / fb:.2f} | {(fs - base) / (fb - base):.2f} |")
    return lines


def main():
    err = realized_error()
    met = metrics_table()
    text = ("# Metrics from existing runs (designed task)\n\n## Realized verifier error (results/designed/realized_error.png)\n\n"
            + "\n".join(err) + "\n\n## Rate vs fate, and two normalisations\n\n" + "\n".join(met) + "\n")
    open("results/designed/metrics_table.md", "w", encoding="utf-8").write(text)
    print(text)


if __name__ == "__main__":
    main()
