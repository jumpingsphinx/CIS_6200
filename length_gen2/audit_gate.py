"""Gate list from audit.py: the steps a per-step run stops trusting, read from the audit that draws the chart tiles.

    python -m length_gen2.audit_gate            # the lists and the six gated runs, and write results/audit_gate/lists.json

audit.py gives one pooled verdict per verifier and a histogram of the steps its tested points fall on. The list:

  per set   if the per-step reading is flagged: the steps holding at least 15% of the tested points, provided they
            hold 80% of them together (the cut plot_audit.py uses for the tile label); otherwise no steps
  list      the steps that pass in every one of the three problem sets

A verifier that is not flagged in all three sets, or whose points are spread over the steps (the swap blind spots),
gets an empty list and no run. The list never reads which steps are corrupted (key_corrupt is the answer key).

The gated run is the per-step run of lowgate.py with --gate-steps set to the list: <sft>_<E4|L4|F4>-M-agate_s0, 800
iterations, every other flag as in <sft>_<tag>-M_s0. modal_gate.py runs them. This rule was written after the
outcome_audit.py gate (gate_runs.py) had been run and its results seen; see AUDIT_DECISION.md.
"""
import json
import os

from length_gen2.lowgate import EARLY, LATE, S, run

HERE = os.path.dirname(os.path.abspath(__file__))
AUD, OUT = os.path.join(HERE, "results", "audit"), os.path.join(HERE, "results", "audit_gate")
SHARE, COVER, SETS = .15, .8, 3
LAST = (13, 14, 15, 16)
BLOCKS = {"E4": (EARLY, "fixed"), "L4": (LATE, "fixed"), "F4": (LAST, "fixed_last")}


def set_steps(reading):
    """1-indexed steps of one problem set's per-step reading, [] if it is not flagged or its points are spread out."""
    if reading["verdict"] != "flagged":
        return []
    h = reading["looks"][-1]["steps"]
    top = [i for i, c in enumerate(h) if c >= SHARE * sum(h)]
    return [i + 1 for i in top] if sum(h[i] for i in top) >= COVER * sum(h) else []


def gate_list(sft, tag):
    per_set = []
    for k in range(SETS):
        with open(os.path.join(AUD, f"{sft}_s{k}.json")) as f:
            per_set.append(set_steps(json.load(f)["verifiers"][tag]["per_step"]))
    return sorted(set(per_set[0]).intersection(*per_set[1:])), per_set


def jobs():
    """[(run name, sft, grpo flags without --ckpt and --out, gate list, corrupted steps)]; empty lists are left out."""
    out = []
    for sft in ("rep", "norep"):
        for tag, (steps, at) in BLOCKS.items():
            gated, _ = gate_list(sft, tag)
            if not gated:
                continue
            flags = S(steps, extra="--gate-steps " + " ".join(map(str, gated))).replace("--at fixed ", f"--at {at} ")
            name, _, flags = run(f"{tag}-M-agate", flags, sft)
            out.append((name, sft, flags, gated, list(steps)))
    return out


if __name__ == "__main__":
    lists = {}
    for sft in ("rep", "norep"):
        for tag, (steps, _) in BLOCKS.items():
            gated, per_set = gate_list(sft, tag)
            lists[f"{sft}_{tag}"] = dict(gate_steps=gated, per_set=per_set, key_corrupt=list(steps), share=SHARE, cover=COVER)
            print(f"{sft:5s} {tag}: gate {gated}  per set {per_set}  corrupted (key) {list(steps)}")
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "lists.json"), "w") as f:
        json.dump(lists, f, indent=1)
    for name, _, flags, _, _ in jobs():
        print(name, "| grpo", flags)
