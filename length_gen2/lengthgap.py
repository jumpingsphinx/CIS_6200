"""Chart E with a gap in the GRPO lengths (2-6 and 10-16 swaps; runs from modal_lengthgap.py).

    .venv/bin/python -m length_gen2.lengthgap eval       # score the SFT and the 16-swap-only runs on the same problems
    .venv/bin/python -m length_gen2.lengthgap extend     # score every chart E model at 19-23 swaps too
    uv run --no-project --with matplotlib --with numpy python -m length_gen2.lengthgap plot        # or plotlarge, plotwide

The 16-swap-only models are recovery_lowgate runs at 800 iterations; their corrupted steps are 1-4, the same as the
first-quarter rule at 16 swaps.
"""
import json
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "recovery_lowgate")
GAP, G1 = os.path.join(ROOT, "lengthgap"), os.path.join(ROOT, "gate1")
BASE = os.path.join(GAP, "eval_16only.json")
EXTRA, DIRECT = os.path.join(GAP, "eval_extra.json"), os.path.join(GAP, "direct", "eval.json")
DIRECT_GRPO = os.path.join(GAP, "direct", "grpo_O_i1600_s0")      # direct_grpo.py
H_EVAL, H_NEW = (4, 8, 12, 16, 17, 18, 24), (19, 20, 21, 22, 23)
H_ALL = H_EVAL + H_NEW      # new lengths last: held-out pools are drawn in order, so the first seven stay the same problems
H_PLOT = tuple(sorted(H_ALL))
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


def run_extend():
    """Final-answer accuracy of every chart E model at H_ALL. Only H_NEW is plotted from here; the other lengths keep
    their original measurements, and their greedy scores are compared with these as a check."""
    import torch
    from length_gen2.evaluate import heldout_pools, rollouts
    from length_gen2.model import default_device, load_checkpoint
    dev = default_device()
    print("device", dev, flush=True)
    paths = {f"16only/{t}": os.path.join(G1, p) for t, p in MODELS.items()}
    paths.update({f"gap/{t}": os.path.join(GAP, "runs", f"rep_{t}_r2-6_10-16_s0", "final.pt") for t, *_ in LINES})
    with open(BASE) as f:
        base = json.load(f)
    pools = None
    out = {}
    for name, path in paths.items():
        policy, vocab, _ = load_checkpoint(path, dev)
        policy.eval()
        pools = pools or heldout_pools(H_ALL, 256, vocab.n_items, vocab.n_ptrs)
        gen = torch.Generator(device=dev).manual_seed(0)
        out[name] = {"greedy": {}, "sampled": {}}
        for H in H_ALL:
            ep = pools[f"uniform_H{H}"]
            for mode, temp in (("greedy", 0.), ("sampled", 1.)):
                _, p = rollouts(policy, ep, vocab, temperature=temp, gen=gen)
                out[name][mode][str(H)] = float((p.final == ep.states[:, -1:]).mean())
        kind, tag = name.split("/")
        old = base[tag] if kind == "16only" else gap_run(tag)[1]
        gap = {m: max(abs(old[m][str(H)] - out[name][m][str(H)]) for H in H_EVAL) for m in ("greedy", "sampled")}
        print(name, {k: round(v, 3) for k, v in out[name]["sampled"].items()}, "| largest change at old lengths", gap, flush=True)
    with open(EXTRA, "w") as f:
        json.dump(out, f, indent=1)


def gap_run(tag):
    with open(os.path.join(GAP, "runs", f"rep_{tag}_r2-6_10-16_s0", "history.jsonl")) as f:
        ev = [r for r in map(json.loads, f) if r["kind"] == "eval"]
    assert ev[-1]["iter"] == 800, (tag, ev[-1]["iter"])
    return [{m: {str(H): e[m][f"uniform_H{H}"]["final_acc"] for H in H_EVAL} for m in ("greedy", "sampled")} for e in (ev[0], ev[-1])]


def plot(compare=False):
    """compare=True adds the 16-swap-only models as pale lines."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with open(BASE) as f:
        base = json.load(f)
    with open(EXTRA) as f:
        extra = json.load(f)

    def full(d, name):
        return {m: {**d[m], **{str(H): extra[name][m][str(H)] for H in H_NEW}} for m in ("greedy", "sampled")}
    base = {t: full(d, f"16only/{t}") for t, d in base.items()}
    fig, ax = plt.subplots(figsize=(13, 7.5))
    ax.axvspan(2, 6.5, color="#888", alpha=.10, lw=0)
    ax.axvspan(9.5, 16.5, color="#888", alpha=.10, lw=0)
    for x, t in ((4.25, "GRPO lengths 2–6"), (13, "GRPO lengths 10–16")):
        ax.text(x, 1.045, t, ha="center", va="center", color="#555", fontsize=12)

    def draw(d, **kw):
        ax.plot(H_PLOT, [d["sampled"][str(H)] for H in H_PLOT], lw=2.8, ms=8, **kw)
    draw(base["sft"], color="#777", marker="o", label="Before GRPO (SFT on 2–16 swaps)")
    for tag, lab, col, pale in LINES:
        end = full(gap_run(tag)[1], f"gap/{tag}")
        if compare:
            draw(base[tag], color=pale, marker="s", label=f"{lab}, GRPO on 16 only")
        draw(end, color=col, marker="o", label=f"{lab}, GRPO on 2–6 and 10–16" if compare else lab)
        if compare:
            print(tag, "gap", end["sampled"], "greedy", end["greedy"], "\n   16 only", base[tag]["sampled"], "greedy", base[tag]["greedy"])
    if os.path.exists(DIRECT):
        with open(DIRECT) as f:
            direct = json.load(f)
        assert direct["done"], "direct-answer training has not finished"
        draw(direct["final"], color="#b79be6", marker="D", ls="--", label="Direct answer, no CoT (SFT on 2–16 swaps)")
    if os.path.exists(os.path.join(DIRECT_GRPO, "DONE")):
        with open(os.path.join(DIRECT_GRPO, "history.jsonl")) as f:
            end = [r for r in map(json.loads, f) if r["kind"] == "eval"][-1]
        assert end["iter"] == 1600, end["iter"]
        draw(end, color="#5b2a9d", marker="D", ls="--", label="Direct answer, no CoT + outcome GRPO (1,600 iterations)")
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
    ax.set_title("Length generalization (first quarter of steps corrupted, 800 GRPO iterations)", fontsize=18, pad=14)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.12), ncol=2, frameon=False, fontsize=11.5 if compare else 13)
    path = os.path.join(ROOT, "..", "pres_figs", "E_length_generalization_vs_16only.png" if compare else "E_length_generalization.png")
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", os.path.abspath(path))


def plot_large(wide=False):
    """The chart of plot() in the large type of plot_pres.chart_K, as a separate file with shorter legend labels.
    wide=True: short full-width version, legend at the right. It is twice as wide as the half-width charts, so the same
    point sizes come out equal in print."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with open(BASE) as f:
        base = json.load(f)
    with open(EXTRA) as f:
        extra = json.load(f)
    with open(DIRECT) as f:
        direct = json.load(f)
    assert direct["done"] and os.path.exists(os.path.join(DIRECT_GRPO, "DONE"))
    with open(os.path.join(DIRECT_GRPO, "history.jsonl")) as f:
        direct_grpo = [r for r in map(json.loads, f) if r["kind"] == "eval"][-1]
    assert direct_grpo["iter"] == 1600

    def full(d, name):
        return {**d["sampled"], **{str(H): extra[name]["sampled"][str(H)] for H in H_NEW}}
    short = {"O": "Outcome only", "P-T": "Clean, trajectory", "Q-T": "Corrupted, trajectory", "Q-M": "Corrupted, per-step"}
    if wide:
        short = {"O": "Outcome only", "P-T": "Clean verifier, trajectory", "Q-T": "Corrupted verifier, trajectory",
                 "Q-M": "Corrupted verifier, per-step"}
    series = [("Before GRPO (SFT)" if wide else "Before GRPO", full(base["sft"], "16only/sft"), "#777", "o", "-")]
    series += [(short[t], full(gap_run(t)[1], f"gap/{t}"), col, "o", "-") for t, _, col, _ in LINES]
    series += [("No CoT, SFT", direct["final"]["sampled"], "#b79be6", "D", "--"),
               ("No CoT, outcome GRPO", direct_grpo["sampled"], "#5b2a9d", "D", "--")]
    fig, ax = plt.subplots(figsize=(22, 8) if wide else (13, 9))
    pre = "GRPO lengths" if wide else "GRPO"
    for lo, hi, x, t in ((2, 6.5, 4.25, f"{pre} 2–6"), (9.5, 16.5, 13, f"{pre} 10–16")):
        ax.axvspan(lo, hi, color="#888", alpha=.10, lw=0)
        ax.text(x, 1.085, t, ha="center", va="center", color="#555", fontsize=25)
    for label, d, col, marker, ls in series:
        y = [d[str(H)]["final_acc"] if isinstance(d.get(str(H)), dict) else d[str(H)] for H in H_PLOT]
        print(label, [f"{H}:{v:.0%}" for H, v in zip(H_PLOT, y)])
        ax.plot(H_PLOT, y, color=col, marker=marker, ls=ls, lw=4.5, ms=12, label=label)
    ax.set_xlim(2, 25)
    ax.set_ylim(0, 1.15)
    ax.set_yticks([0, .2, .4, .6, .8, 1])
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xticks(H_PLOT if wide else [4, 8, 12, 16, 20, 24])
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.3)
    ax.tick_params(labelsize=30)
    ax.set_xlabel("Swaps in the problem", fontsize=34)
    ax.set_ylabel(r"Final answer correct ($\alpha_\theta$)", fontsize=34)
    ax.set_title("Length generalization (first quarter of steps corrupted, 800 GRPO iterations)" if wide else "Length generalization",
                 fontsize=34, pad=14, **({"loc": "left"} if wide else {}))
    if wide:
        ax.legend(loc="center left", bbox_to_anchor=(1.0, .5), frameon=False, fontsize=28, handlelength=1.6, labelspacing=.7)
    else:
        ax.legend(loc="upper center", bbox_to_anchor=(.45, -.16), ncol=2, frameon=False, fontsize=28, columnspacing=1.0, handlelength=1.6)
    path = os.path.join(ROOT, "..", "pres_figs", f"E_length_generalization_{'wide' if wide else 'large'}.png")
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", os.path.abspath(path))


if __name__ == "__main__":
    if sys.argv[1] == "eval":
        run_eval()
    elif sys.argv[1] == "extend":
        run_extend()
    elif sys.argv[1] == "plotlarge":
        plot_large()
    elif sys.argv[1] == "plotwide":
        plot_large(wide=True)
    else:
        plot()
        plot(compare=True)
