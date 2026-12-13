"""Chart E with a gap in the GRPO lengths (2-6 and 10-16 swaps; runs from modal_lengthgap.py).

    .venv/bin/python -m length_gen2.lengthgap eval       # score the SFT and the 16-swap-only runs on the same problems
    uv run --no-project --with matplotlib --with numpy python -m length_gen2.lengthgap plot

The 16-swap-only models are recovery_lowgate runs at 800 iterations; their corrupted steps are 1-4, the same as the
first-quarter rule at 16 swaps.
"""
import json
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "recovery_lowgate")
GAP, G1 = os.path.join(ROOT, "lengthgap"), os.path.join(ROOT, "gate1")
BASE = os.path.join(GAP, "eval_16only.json")
H_EVAL, H_PLOT = (4, 8, 12, 16, 17, 18, 24), (4, 8, 12, 17, 18, 24)
MODELS = {"sft": "ckpts/rep.pt", "O": "runs/rep_O_s0/final.pt", "P-T": "runs/rep_P-T_s0/final.pt",
          "Q-T": "runs/rep_E4-T_s0/final.pt", "Q-M": "runs/rep_E4-M_s0/final.pt"}
LINES = [("O", "Outcome only", "#1f77e0", "#a5c8f3"), ("P-T", "Clean verifier, trajectory credit", "#00a383", "#a3dfd2"),
         ("Q-T", "Corrupted verifier, trajectory credit", "#d6408a", "#f5bcd7"),
         ("Q-M", "Corrupted verifier, per-step credit", "#d99200", "#f7d98f")]


def run_eval():
    from length_gen2.evaluate import evaluate, heldout_pools
    from length_gen2.model import default_device, load_checkpoint
    out = {}
    for tag, path in MODELS.items():
        path = os.path.join(G1, path)
        if tag != "sft":
            with open(os.path.join(os.path.dirname(path), "config.json")) as f:
                assert json.load(f)["iters"] == 800, path
        policy, vocab, _ = load_checkpoint(path, default_device())
        ev = evaluate(policy.eval(), heldout_pools(H_EVAL, 256, vocab.n_items, vocab.n_ptrs), vocab, seed=0, defect="none", sweep=True)
        out[tag] = {m: {str(H): ev[m][f"uniform_H{H}"]["final_acc"] for H in H_EVAL} for m in ("greedy", "sampled")}
        print(tag, out[tag], flush=True)
    with open(BASE, "w") as f:
        json.dump(out, f, indent=1)


def gap_run(tag):
    with open(os.path.join(GAP, "runs", f"rep_{tag}_r2-6_10-16_s0", "history.jsonl")) as f:
        ev = [r for r in map(json.loads, f) if r["kind"] == "eval"]
    assert ev[-1]["iter"] == 800, (tag, ev[-1]["iter"])
    return [{m: {str(H): e[m][f"uniform_H{H}"]["final_acc"] for H in H_EVAL} for m in ("greedy", "sampled")} for e in (ev[0], ev[-1])]


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with open(BASE) as f:
        base = json.load(f)
    fig, ax = plt.subplots(figsize=(13, 7.5))
    ax.axvspan(2, 6.5, color="#888", alpha=.10, lw=0)
    ax.axvspan(9.5, 16.5, color="#888", alpha=.10, lw=0)
    for x, t in ((4.25, "GRPO lengths 2–6"), (13, "GRPO lengths 10–16")):
        ax.text(x, 1.045, t, ha="center", va="center", color="#555", fontsize=12)

    def draw(d, **kw):
        ax.plot(H_PLOT, [d["sampled"][str(H)] for H in H_PLOT], lw=2.8, ms=8, **kw)
    draw(base["sft"], color="#777", marker="o", label="Before GRPO (SFT on 2–16 swaps)")
    for tag, lab, col, pale in LINES:
        end = gap_run(tag)[1]
        draw(base[tag], color=pale, marker="s", label=f"{lab}, GRPO on 16 only")
        draw(end, color=col, marker="o", label=f"{lab}, GRPO on 2–6 and 10–16")
        print(tag, "gap", end["sampled"], "greedy", end["greedy"], "\n   16 only", base[tag]["sampled"], "greedy", base[tag]["greedy"])
    ax.set_xlim(2, 25)
    ax.set_ylim(0, 1.09)
    ax.set_yticks([0, .2, .4, .6, .8, 1])
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xticks(H_PLOT)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.3)
    ax.tick_params(labelsize=13)
    ax.set_xlabel("Swaps in the problem", fontsize=15)
    ax.set_ylabel("Final answer correct", fontsize=15)
    ax.set_title("Length generalization (first quarter of steps corrupted)", fontsize=18, pad=14)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.12), ncol=2, frameon=False, fontsize=11.5)
    path = os.path.join(ROOT, "..", "pres_figs", "E_length_generalization.png")
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    print("wrote", os.path.abspath(path))


if __name__ == "__main__":
    {"eval": run_eval, "plot": plot}[sys.argv[1]]()
