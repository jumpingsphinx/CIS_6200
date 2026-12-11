"""Reconstruct the Fig. 2 scattered plateau without a trained checkpoint.

Run: python -m analysis.scattered_plateau
This compares candidate deterministic policies with saved aggregate diagnostics;
it does not directly inspect the original policy's per-episode predictions.
"""
from pathlib import Path

import numpy as np

from task import SWAP_TABLE, apply_actions, prev_arrangement, task_config
from verifiers import make_pool


def main():
    # Reproduce grpo.run's seed-0 training/evaluation pool creation order.
    rng = np.random.default_rng(0)
    cfg = task_config("designed", 16)
    make_pool(cfg, 4000, rng)
    pool = make_pool(cfg, 1000, rng)
    follow = apply_actions(pool.offers, pool.map_m)
    prev = prev_arrangement(follow, pool.reveal)
    other = SWAP_TABLE[prev, np.take_along_axis(
        pool.offers, (1 - pool.map_m)[..., None], -1)[..., 0]]
    switch = pool.switch
    on = prev == prev_arrangement(pool.map_a, pool.reveal)
    root = Path(__file__).resolve().parents[1]
    source = root / "results/designed/fig2_tf/norec__end_only__scat4__s0.npz"
    with np.load(source) as saved:
        observed = {key: float(saved[key][-1]) for key in (
            "success", "step_acc", "pi_follow_stable",
            "pi_other_switch_on", "pi_other_switch_off")}
        observed["last_other_switch"] = float(saved["pi_other_switch_pos"][-1, -1])
    lines = ["# Scattered trajectory-average plateau: reconstruction", "",
             "Same 1,000 evaluation episodes as the original seed-0 run. "
             "Candidate policies FOLLOW at all earlier steps; the final step varies.", "",
             "| Policy | Truth success | Step accuracy | FOLLOW, stable | OTHER, on-track switch | OTHER, off-track switch | OTHER, final switch |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    def row(label, values):
        lines.append("| " + label + " | " + " | ".join(f"{v:.6f}" for v in values) + " |")
    row("Saved transformer (iteration 1500)", observed.values())
    for mode, label in [(None, "Always FOLLOW"), (0, "OTHER at final step iff mode 0"),
                        (1, "OTHER at final step iff mode 1"), ("all", "OTHER at final step in both modes")]:
        mask = np.zeros_like(switch)
        if mode == "all":
            mask[:, -1] = True
        elif mode is not None:
            mask[:, -1] = pool.map_m[:, -1] == mode
        outputs = np.where(mask, other, follow)
        row(label, [np.mean(outputs[:, -1] == pool.states[:, -1]),
                    np.mean(outputs == pool.states), np.mean(~mask[~switch]),
                    mask[switch & on].mean(), mask[switch & ~on].mean(),
                    mask[:, -1][switch[:, -1]].mean()])
    lines += ["", "| Final inferred mode | Episodes | FOLLOW truth-correct | OTHER truth-correct | Final switch episodes |",
              "|---|---:|---:|---:|---:|"]
    for mode in (0, 1):
        selected = pool.map_m[:, -1] == mode
        counts = [selected.sum(), ((follow[:, -1] == pool.states[:, -1]) & selected).sum(),
                  ((other[:, -1] == pool.states[:, -1]) & selected).sum(),
                  (switch[:, -1] & selected).sum()]
        lines.append(f"| {mode} | " + " | ".join(map(str, counts)) + " |")
    lines += ["", "The mode-0-only exploit reproduces success as (29 + 255)/1000 = 0.284 "
              "and the final-switch OTHER diagnostic as 56/126 = 0.444444. "
              "Multiple independent aggregates agree closely with the saved transformer.", "",
              "This strongly supports exploitation restricted to one inferred-mode context, "
              "rather than a uniform 44% random mixture. The original trained checkpoint and "
              "per-episode predictions are not present, so this remains a reconstruction. "
              "It does not establish why the other context did not learn the exploit or "
              "whether longer training would change the plateau."]
    result = "\n".join(lines) + "\n"
    (root / "results/designed/fig2_tf/scattered_plateau.md").write_text(result)
    print(result)


if __name__ == "__main__":
    main()
