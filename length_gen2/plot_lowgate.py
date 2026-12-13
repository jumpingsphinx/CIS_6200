"""Charts A, E, F, I, K and a figure-2-format 2x2 for the low-gate SFT runs (results/recovery_lowgate).

    uv run --no-project --with matplotlib --with numpy python -m length_gen2.plot_lowgate [A E F I K fig2]

Everything is sampled (temperature 1) task success on 256 held-out uniform problems, 16 swaps unless noted. Only runs
with a DONE marker are drawn; a line whose run is missing stays in the legend as "not finished".
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "recovery_lowgate")
BLUE, TEAL, PINK, GOLD, PURPLE, GREY = "#1f77e0", "#00b894", "#ef7fb0", "#e6a000", "#6a4fe0", "#777777"
SUB = "{} SFT (70% per step, {} rollout success at 16 swaps). Held-out 16-swap problems, sampled, 1 seed per line."
REP = SUB.format("Repair", "7%")


def gate():
    f = os.path.join(ROOT, "final_gate.txt")
    return open(f).read().strip() if os.path.exists(f) else "gate1"


GATE = gate()
OUT = os.path.join(ROOT, GATE, "figs")


def evals(run):
    """Eval records of a finished run, else None."""
    d = os.path.join(ROOT, GATE, "runs", run)
    if not os.path.exists(os.path.join(d, "DONE")):
        print("  not finished:", run)
        return None
    with open(os.path.join(d, "history.jsonl")) as f:
        return [r for r in map(json.loads, f) if r["kind"] == "eval"]


def acc(rec, H=16):
    return rec["sampled"][f"uniform_H{H}"]["final_acc"]


def style(ax):
    ax.set_ylim(0, 1.03)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.3)


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name + ".png")
    fig.savefig(path, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", path)


def line_chart(name, title, series):
    fig, ax = plt.subplots(figsize=(13, 7))
    for label, run, col in series:
        ev = evals(run)
        if ev:
            ax.plot([r["iter"] for r in ev], [acc(r) for r in ev], color=col, lw=2.5, label=f"{label}  [final {acc(ev[-1]):.0%}]")
        else:
            ax.plot([], [], color=col, lw=2.5, label=f"{label}  [not finished]")
    style(ax)
    ax.set_xlabel("GRPO iteration")
    ax.set_ylabel("Task success: final answer correct")
    ax.set_title(f"{title}\n{REP}", loc="left", fontsize=12)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.1), ncol=2, frameon=False, fontsize=10.5)
    save(fig, name)


def chart_A():
    line_chart("A_verifier_credit_H16", "GRPO on 16 swaps: verifier, corruption and credit assignment", [
        ("Outcome only (λ=0)", "rep_O_s0", BLUE),
        ("Clean S verifier, trajectory credit (λ=1)", "rep_P-T_s0", TEAL),
        ("Clean S verifier, per-step credit (λ=1)", "rep_P-M_s0", PURPLE),
        ("S corrupted at steps 1-4, trajectory credit (λ=1)", "rep_E4-T_s0", PINK),
        ("S corrupted at steps 1-4, per-step credit (λ=1)", "rep_E4-M_s0", GOLD)])


def chart_K():
    line_chart("K_corruption_position_H16", "Corruption position, S verifier, per-step credit (λ=1), GRPO on 16 swaps", [
        ("Outcome only (λ=0)", "rep_O_s0", BLUE),
        ("Clean S verifier", "rep_P-M_s0", GREY),
        ("S corrupted at steps 1-4", "rep_E4-M_s0", "C1"),
        ("S corrupted at 4 random steps per problem (never 16)", "rep_R4-M_s0", "C2"),
        ("S corrupted at steps 12-15", "rep_L4-M_s0", "#8c2d19")])


def chart_I():
    line_chart("I_verifier_types_H16", "Verifier type and per-window mixes, steps 1-4 corrupted, per-step credit (λ=1 unless noted), GRPO on 16 swaps", [
        ("Outcome only (λ=0)", "rep_O_s0", BLUE),
        ("S (global state)", "rep_E4-M_s0", "#f0a500"),
        ("L (local transition)", "rep_L-E4-M_s0", "#7f7f7f"),
        ("W2 (self-anchored 2-step windows)", "rep_W2-E4-M_s0", "#ff9896"),
        ("W3 (self-anchored 3-step windows)", "rep_W3-E4-M_s0", "#8c2d19"),
        ("W4 (self-anchored 4-step windows)", "rep_W4-E4-M_s0", "#d62728"),
        ("M[S]: 2-step global-state windows", "rep_MS2-E4-M_s0", "#2a9d3a"),
        ("M[L]: 2-step local windows", "rep_ML2-E4-M_s0", "#bcbd22"),
        ("M[SL]: random S/L per window", "rep_MSL2-E4-M_s0", "#17becf"),
        ("M[SW]: random S/W per window", "rep_MSW2-E4-M_s0", "#6a4fe0"),
        ("M[SLW]: random S/L/W per window", "rep_MSLW2-E4-M_s0", "#e377c2"),
        ("M[SW] + outcome (λ=0.5)", "rep_MSW2-E4-M-mix_s0", "#3b2a8c"),
        ("M[SLW] + outcome (λ=0.5)", "rep_MSLW2-E4-M-mix_s0", "#9c1f6e")])


def chart_E():
    runs = [("Outcome only (λ=0)", "O", BLUE, "#a5c8f3"),
            ("S corrupted 1-4, trajectory credit (λ=1)", "E4-T", "#d6408a", "#f5bcd7"),
            ("S corrupted 1-4, per-step credit (λ=1)", "E4-M", "#d99200", "#f7d98f")]
    mixed = {tag: evals(f"rep_{tag}_r12-24_s0") for _, tag, _, _ in runs}
    if not all(mixed.values()):
        return print("  E skipped: it needs all three 12-24-swap runs")
    fig, ax = plt.subplots(figsize=(12, 7))

    def draw(rec, **kw):
        hs = [h for h in (8, 16, 24, 32) if f"uniform_H{h}" in rec["sampled"]]
        ax.plot(hs, [acc(rec, h) for h in hs], lw=2.5, ms=8, **kw)
    draw(evals("rep_O_s0")[0], color=GREY, marker="o", label="SFT init (before GRPO)")
    for lab, tag, col, pale in runs:
        one = evals(f"rep_{tag}_s0")
        assert one[-1]["iter"] == mixed[tag][-1]["iter"], tag
        draw(one[-1], color=pale, marker="s", label=f"{lab}, GRPO on 16 swaps only")
        draw(mixed[tag][-1], color=col, marker="o", label=f"{lab}, GRPO on 12-24 swaps")
    style(ax)
    ax.set_xticks([8, 16, 24, 32])
    ax.set_xlabel("Swaps in the problem")
    ax.set_ylabel("Task success: final answer correct")
    ax.set_title(f"Length generalization after {one[-1]['iter']} GRPO iterations: 16-swap-only vs 12-24-swap training\n"
                 "Repair SFT, sampled, 1 seed per line. The 12-24-swap runs were not evaluated at 8 swaps.", loc="left", fontsize=12)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.1), frameon=False, fontsize=10.5)
    save(fig, "E_length_generalization")


def chart_F():
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))
    series = [("SFT init (before GRPO)", "rep_O_s0", GREY, 0), ("Outcome only (λ=0)", "rep_O_s0", BLUE, -1),
              ("Clean S verifier, per-step credit (λ=1)", "rep_P-M_s0", PURPLE, -1),
              ("S corrupted 1-4, trajectory credit (λ=1)", "rep_E4-T_s0", PINK, -1),
              ("S corrupted 1-4, per-step credit (λ=1)", "rep_E4-M_s0", GOLD, -1)]
    its = set()
    for ax, key, title in zip(axes, ("next_recompute", "rejoin"), ("Next step returns to the true state", "Any later step returns to the true state")):
        ax.axvspan(.5, 4.5, color="#e84545", alpha=.07, lw=0)
        ax.text(2.5, 1.0, "corrupted steps", color="#b03030", ha="center", va="center")
        for label, run, col, idx in series:
            rec = evals(run)[idx]
            if idx:
                its.add(rec["iter"])
            y = {p["t"] + 1: p[key] for p in rec["probe"]["uniform_H16"] if p["variant"] == "inject" and p["temperature"] == 1.0}
            ax.plot(range(1, 16), [y[t] for t in range(1, 16)], color=col, lw=2.5, marker="o", ms=5, label=label)
        style(ax)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Step at which the error is injected")
        ax.set_xticks(range(1, 16))
    assert len(its) == 1, its
    axes[0].set_ylabel("Share of problems")
    fig.suptitle(f"Recovery from an injected substitute error, by position, after {its.pop()} GRPO iterations on 16 swaps (repair SFT)\n"
                 "Honest prefix given, state at that step replaced by the substitute-swap state, then sampled completion. 1 seed per line.",
                 x=.125, y=1.02, ha="left", fontsize=12)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5, .02), ncol=2, frameon=False)
    save(fig, "F_recovery_by_error_position")


def fig2():
    """Same layout, colours and baseline convention as results/designed/fig2_tf/fig2.png (per-step clean run in every panel)."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    panels = [("(a) per-step, no-repair SFT", "norep", "M"), ("(b) per-step, repair SFT", "rep", "M"),
              ("(c) trajectory-average, no-repair SFT", "norep", "T"), ("(d) trajectory-average, repair SFT", "rep", "T")]
    for ax, (title, sft, credit) in zip(axes.flat, panels):
        for label, run, col, lw in (("no corruption (per-step)", f"{sft}_P-M_s0", "0.5", 2.5), ("early4: steps 1-4", f"{sft}_E4-{credit}_s0", "C1", 1.8),
                                    ("scat4: 4 random steps per problem", f"{sft}_R4-{credit}_s0", "C2", 1.8),
                                    ("late4: steps 12-15", f"{sft}_L4-{credit}_s0", "C0", 1.8)):
            ev = evals(run)
            ax.plot([r["iter"] for r in ev or []], [acc(r) for r in ev or []], color=col, lw=lw, label=label + ("" if ev else " (not finished)"))
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("GRPO iteration")
        ax.set_ylabel("truth success")
        ax.set_ylim(0, 1.0)
        ax.legend(fontsize=8)
        ax.grid(alpha=.3)
    xmax = max(ax.get_xlim()[1] for ax in axes.flat)
    for ax in axes.flat:
        ax.set_xlim(-xmax * .04, xmax)
    fig.suptitle("Figure 2 format, low-success SFT (H=16, wrong-target corruption always on): placement x credit x repair")
    fig.tight_layout()
    save(fig, "fig2_format")


if __name__ == "__main__":
    for k in sys.argv[1:] or ["A", "E", "F", "I", "K", "fig2"]:
        print(k)
        {"A": chart_A, "E": chart_E, "F": chart_F, "I": chart_I, "K": chart_K, "fig2": fig2}[k]()
