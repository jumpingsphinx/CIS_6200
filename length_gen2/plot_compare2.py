"""Solid-line-only versions of the figs/compare charts, written to figs/compare2 (originals untouched).

A-D and H-M: greedy task success on held-out 8-swap problems. E: task success by length (the 8-swap-only runs are
pale solid lines). N: clean checks vs random flips vs the steps 1-3 blind spot at the same verdict error rate, from the
primary SFT. F and G have no task-success line, so they keep their own solid metric (recovery).

    python -m length_gen2.plot_compare2 [--sampled] [A B ...]

--sampled plots temperature-1 rollouts instead of greedy ones, into figs/compare2_sampled (G is sampled either way).
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from length_gen2.plot_compare import CHARTS, O, ROOT, RUNS, SFT

SAMPLED = "--sampled" in sys.argv
MODE = "sampled" if SAMPLED else "greedy"
DECODE = "sampled (temperature 1)" if SAMPLED else "greedy"
OUT = os.path.join(ROOT, "figs", "compare2_sampled" if SAMPLED else "compare2")
F2, GM = "sweep_fixrep2_h64_", "B3-M-graded-mix"
BLUE, TEAL, PINK, RED, GOLD, ORANGE, GREEN, PURPLE, GREY = (
    "#1f77e0", "#00b894", "#ef7fb0", "#e84545", "#f0a500", "#f26b38", "#0a8f1e", "#6a4fe0", "#777777")
seeds3 = lambda tag: [f"{F2}{tag}_s{s}" for s in (0, 1, 2)]
TITLE_SFT = f"SFT init: {SFT} (repair-selected){{}}. Held-out 8-swap problems, {DECODE}."
P = "S corrupted at steps 1-3, "

# key -> (file, title, subtitle, [(label, full run dirs, colour)])
LINES = {
    "A": ("A_verifier_credit_H8", "GRPO trained on 8 swaps: verifier, corruption and credit assignment", TITLE_SFT.format(""), [
        ("Outcome only (λ=0)", seeds3("O"), BLUE),
        ("Clean S verifier, trajectory credit (λ=1)", [F2 + "P-T_s0"], TEAL),
        ("Clean S verifier, per-step credit (λ=1)", [F2 + "P-M_s0"], PURPLE),
        (P + "trajectory credit (λ=1)", [F2 + "B3-T_s0"], PINK),
        (P + "trajectory credit (λ=0.5)", [F2 + "B3-T-mix_s0"], RED),
        (P + "per-step credit (λ=1)", [F2 + "B3-M_s0"], GOLD),
        (P + "per-step credit, graded (λ=0.5)", seeds3(GM), ORANGE)]),
    "B": ("B_ablation_per_step_H8", "GRPO trained on 8 swaps: graded closeness and outcome mix under per-step credit", TITLE_SFT.format(""), [
        ("Outcome only (λ=0)", seeds3("O"), BLUE),
        (P + "per-step credit (λ=1)", [F2 + "B3-M_s0"], GOLD),
        (P + "per-step credit, graded (λ=1)", [F2 + "B3-M-graded_s0"], GREEN),
        (P + "per-step credit (λ=0.5)", [F2 + "B3-M-mix_s0"], PURPLE),
        (P + "per-step credit, graded (λ=0.5)", seeds3(GM), ORANGE)]),
    "C": ("C_verifier_credit_H6-12", "GRPO trained on 6-12 swaps (one length per batch, uniform): same configurations as A", TITLE_SFT.format(""), [
        ("Outcome only (λ=0)", [F2 + "O_r6-12_s0"], BLUE),
        ("Clean S verifier, trajectory credit (λ=1)", [F2 + "P-T_r6-12_s0"], TEAL),
        (P + "trajectory credit (λ=1)", [F2 + "B3-T_r6-12_s0"], PINK),
        (P + "per-step credit (λ=1)", [F2 + "B3-M_r6-12_s0"], GOLD),
        (P + "per-step credit, graded (λ=0.5)", [F2 + GM + "_r6-12_s0"], ORANGE)]),
    "D": ("D_sft_dependence_H8", "Same corrupted verifier (S, steps 1-3 corrupted) and per-step credit, from different SFT inits",
          f"GRPO on 8 swaps. Held-out 8-swap problems, {DECODE}.", [
        ("SFT primary_h64 (no repair demos), per-step, λ=1", ["sweep_primary_h64_B3-M_s0"], BLUE),
        ("SFT recovery20_h64 (20% jump-back demos), per-step, λ=1", ["sweep_recovery20_h64_B3-M_s0"], PURPLE),
        ("SFT fixrep_h64 (repair demos, not repair-selected), per-step, graded, λ=0.5", ["sweep_fixrep_h64_" + GM + "_s0"], PINK),
        ("SFT fixrep2_h64 (repair-selected), per-step, λ=1", [F2 + "B3-M_s0"], GOLD),
        ("SFT fixrep2_h64 (repair-selected), per-step, graded, λ=0.5", seeds3(GM), ORANGE)]),
    "G": ("G_recovery_over_training", "Recovery after the corrupted block over GRPO (S corrupted at steps 1-3)",
          "Sampled rollouts (temperature 1), held-out 8-swap problems.", [
        ("SFT fixrep2_h64, per-step, λ=1", [F2 + "B3-M_s0"], GOLD),
        ("SFT fixrep2_h64, per-step, graded, λ=0.5", seeds3(GM), ORANGE),
        ("SFT fixrep2_h64, per-step, λ=1, GRPO on 6-12 swaps", [F2 + "B3-M_r6-12_s0"], GREEN),
        ("SFT fixrep2_h64, trajectory, λ=1", [F2 + "B3-T_s0"], PINK),
        ("SFT fixrep_h64 (not repair-selected), per-step, graded, λ=0.5", ["sweep_fixrep_h64_" + GM + "_s0"], PURPLE),
        ("SFT primary_h64 (no repair demos), per-step, λ=1", ["sweep_primary_h64_B3-M_s0"], BLUE)]),
}
for k, (f, t, s) in CHARTS.items():
    LINES[k] = (f, t, TITLE_SFT.format(" unless noted"), [(lab, [F2 + x for x in tags], c) for lab, tags, c in s])

task = lambda r: r[MODE]["uniform_H8"]["final_acc"]
recovery = lambda r: r["sampled"]["uniform_H8"]["block_next_recovery"]


def evals(run):
    """Eval records of a run; a missing run is an error, never a silently dropped line."""
    with open(os.path.join(RUNS, run, "history.jsonl")) as f:
        return [r for r in map(json.loads, f) if r["kind"] == "eval"]


def style(ax):
    ax.set_ylim(0, 1.03)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.3)


def save(fig, fname, dpi=110):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, fname + ".png")
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", path)


def line_chart(key):
    fname, title, sub, series = LINES[key]
    metric, word = (recovery, "recovery") if key == "G" else (task, "task")
    fig, ax = plt.subplots(figsize=(14, 7))
    band = False
    for label, runs, col in series:
        ev = [evals(r) for r in runs]
        n = min(map(len, ev))
        it = [r["iter"] for r in ev[0][:n]]
        assert all([r["iter"] for r in e[:n]] == it for e in ev), label
        y = np.array([[metric(r) for r in e[:n]] for e in ev])
        note = f"mean of {len(ev)} GRPO seeds" if len(ev) > 1 else "1 seed"
        ax.plot(it, y.mean(0), color=col, lw=2.5, label=f"{label}  [{note}]  final: {word} {y.mean(0)[-1]:.0%}")
        if len(ev) > 1:
            band = True
            ax.fill_between(it, y.min(0), y.max(0), color=col, alpha=.15, lw=0)
    style(ax)
    ax.set_xlabel("GRPO iteration")
    ax.set_ylabel("Back on true state at step 4: share of block exits" if key == "G" else "Task success: final answer correct")
    ax.set_title(f"{title}\n{sub}" + (" Shaded band = min-max across seeds." if band else ""), loc="left", fontsize=12)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.1), frameon=False, fontsize=10.5)
    save(fig, fname)


def length_chart():
    fig, ax = plt.subplots(figsize=(12, 7))
    def draw(rec, **kw):
        hs = [h for h in (8, 12, 16, 32, 64) if f"uniform_H{h}" in rec[MODE]]
        ax.plot(hs, [rec[MODE][f"uniform_H{h}"]["final_acc"] for h in hs], lw=2.5, ms=8, **kw)
    draw(evals(F2 + "O_r6-12_s0")[0], color=GREY, marker="o", label="SFT init fixrep2_h64 (before GRPO)")
    for lab, tag, col, pale in (("Outcome only (λ=0)", "O", BLUE, "#a5c8f3"),
                                ("S corrupted 1-3, trajectory credit (λ=1)", "B3-T", "#d6408a", "#f5bcd7"),
                                ("S corrupted 1-3, per-step credit (λ=1)", "B3-M", "#d99200", "#f7d98f")):
        draw(evals(f"{F2}{tag}_s0")[-1], color=pale, marker="s", label=f"{lab}, GRPO on 8 swaps only")
        draw(evals(f"{F2}{tag}_r6-12_s0")[-1], color=col, marker="o", label=f"{lab}, GRPO on 6-12 swaps")
    style(ax)
    ax.set_xscale("log", base=2)
    ax.set_xticks([8, 12, 16, 32, 64], ["8", "12", "16", "32", "64"])
    ax.minorticks_off()
    ax.set_xlabel("Swaps in the problem (log scale)")
    ax.set_ylabel("Task success: final answer correct")
    ax.set_title("Length generalization after 800 GRPO iterations: 8-swap-only vs 6-12-swap training\n"
                 f"SFT fixrep2_h64, seed 0, {DECODE}, 256 held-out problems per length. 8-swap-only runs were not evaluated at 12 swaps.",
                 loc="left", fontsize=12)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.1), frameon=False, fontsize=10.5)
    save(fig, "E_length_generalization")


def position_chart():
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))
    series = [("SFT init fixrep2_h64 (before GRPO)", [F2 + "O_s0"], GREY, 0),
              ("Outcome only (λ=0)", seeds3("O"), BLUE, -1),
              ("S corrupted 1-3, trajectory credit (λ=1)", [F2 + "B3-T_s0"], PINK, -1),
              ("S corrupted 1-3, per-step credit (λ=1)", [F2 + "B3-M_s0"], GOLD, -1),
              ("S corrupted 1-3, per-step credit, graded (λ=0.5)", seeds3(GM), ORANGE, -1)]
    for ax, key, title in zip(axes, ("next_recompute", "rejoin"), ("Next step returns to the true state", "Any later step returns to the true state")):
        ax.axvspan(.5, 3.5, color="#e84545", alpha=.07, lw=0)
        ax.text(2, 1.0, "corrupted steps", color="#b03030", ha="center", va="center")
        for label, runs, col, idx in series:
            y = []
            for r in runs:
                pr = {p["t"] + 1: p[key] for p in evals(r)[idx]["probe"]["uniform_H8"] if p["variant"] == "inject" and p["temperature"] == float(SAMPLED)}
                y.append([pr[t] for t in range(1, 8)])
            y = np.array(y)
            note = f"  [mean of {len(y)} GRPO seeds]" if len(y) > 1 else "" if idx == 0 else "  [1 seed]"
            ax.plot(range(1, 8), y.mean(0), color=col, lw=2.5, marker="o", label=label + note)
            if len(y) > 1:
                ax.fill_between(range(1, 8), y.min(0), y.max(0), color=col, alpha=.15, lw=0)
        style(ax)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Step at which the error is injected")
    fig.suptitle("Recovery from an injected substitute error, by position, after 800 GRPO iterations on 8 swaps (SFT fixrep2_h64)\n"
                 f"Honest prefix teacher-forced, state at the given step replaced by the substitute-swap state, then {DECODE} completion",
                 x=.125, y=1.02, ha="left", fontsize=12)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5, .02), ncol=2, frameon=False)
    save(fig, "F_recovery_by_error_position")


def verdict_error(run):
    """Mean over training iterations of the share of process verdicts that disagree with the truth."""
    with open(os.path.join(RUNS, run, "history.jsonl")) as f:
        tr = [r for r in map(json.loads, f) if r["kind"] == "train"]
    return np.mean([(r["fpr_truth"] * r["n_neg_truth"] + r["fnr_truth"] * r["n_pos_truth"]) / r["n_graded"] for r in tr])


def flip_chart():
    """Colour = verifier in both panels; one panel per credit, each with flips at its own blind spot's error rate."""
    run = lambda tag, s=0: f"sweep_primary_h64_{tag}_s{s}"
    clean, flips, blind = "#008f73", "#6a4fe0", "#e8590c"
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    for ax, title, series in zip(axes, ("Per-step credit", "Trajectory credit"), (
            (("Clean verifier", [run("P-M")], clean), ("Random flips, all steps", [run("F-M", s) for s in (0, 1, 2)], flips),
             ("Steps 1-3 corrupted", [run("B3-M")], blind)),
            (("Clean verifier", [run("P-T")], clean), ("Random flips, all steps", [run("F-T_p169")], flips),
             ("Steps 1-3 corrupted", [run("B3-T")], blind)))):
        for label, runs, col in series:
            ev = [evals(r) for r in runs]
            it = [r["iter"] for r in ev[0]]
            assert all([r["iter"] for r in e] == it for e in ev) and it[-1] == 800, label
            y = np.array([[task(r) for r in e] for e in ev])
            err = np.mean([verdict_error(r) for r in runs])
            note = f"{len(runs)} seeds" if len(runs) > 1 else "1 seed"
            ax.plot(it, y.mean(0), color=col, lw=2.5, clip_on=False,
                    label=f"{label}: {err:.1%} wrong, final {y[:, -3:].mean():.1%} ({note})")
            if len(runs) > 1:
                ax.fill_between(it, y.min(0), y.max(0), color=col, alpha=.18, lw=0)
        style(ax)
        ax.set_xlim(0, 800)
        ax.tick_params(labelsize=12)
        ax.set_title(title, loc="left", fontsize=14)
        ax.set_xlabel("GRPO iteration", fontsize=13)
        ax.legend(loc="upper left", bbox_to_anchor=(-.02, -.13), frameon=False, fontsize=12)
    axes[0].set_ylabel("Task success: final answer correct", fontsize=13)
    fig.subplots_adjust(left=.07, right=.98, top=.82, wspace=.1)
    fig.text(.07, .965, "Same verdict error rate, spread at random vs concentrated on steps 1-3", fontsize=16)
    fig.text(.07, .9, f"GRPO on 8 swaps, SFT primary_h64. Held-out 8-swap problems, {DECODE}. Wrong = share of training verdicts that "
             "disagree with the truth.\nFinal = mean of the last three evaluations. Band = min-max across seeds.",
             va="center", fontsize=11, color="#555555")
    save(fig, "N_random_flips_H8", dpi=200)


if __name__ == "__main__":
    for k in [a for a in sys.argv[1:] if a != "--sampled"] or "ABCDEFGHIJKLMN":
        {"E": length_chart, "F": position_chart, "N": flip_chart}.get(k, lambda: line_chart(k))()
