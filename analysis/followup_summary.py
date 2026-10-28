"""Summary table and figure for the transformer follow-up runs (followup.py -> results/followup/*.npz).

  python -m analysis.followup_summary   ->  results/followup/summary.md, results/followup/followup_curves.png

Every run is compared with the matching baseline in results/designed/tf_H{H}/ (per-step blind spot, beta 0.02,
G = 8, B = 32, teacher OTHER rate 0.10).
"""
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = "results/followup"


def load(path):
    return dict(np.load(path, allow_pickle=True))


def onset(d, level=0.2):
    hit = d["pi_other_switch"] >= level
    return int(d["iter"][np.argmax(hit)]) if hit.any() else None


def dip(d):
    p = d["pi_other_switch"]
    i = int(np.argmin(p[1:])) + 1
    return float(p[i]), int(d["iter"][i])


def row(name, d):
    pm, pi = dip(d)
    on = d.get("pi_other_switch_on")
    off = d.get("pi_other_switch_off")
    tail = f"{on[-1]:.2f} / {off[-1]:.2f}" if on is not None and not np.isnan(on[-1]) else "-"
    o2, o5 = onset(d, 0.2), onset(d, 0.5)
    return (f"| {name} | {int(d['iter'][-1])} | {pm:.1e} @ {pi} | {o2 if o2 is not None else 'none'} | {o5 if o5 is not None else 'none'} | "
            f"{d['pi_other_switch'][-1]:.3f} | {tail} | {d['success'].max():.3f} | {d['success'][-1]:.3f} |")


def main():
    lines = ["# Transformer follow-up runs (designed task)", "",
             "Baseline per-step blind spot (beta 0.02, G 8, B 32, teacher OTHER 0.10): H = 8 dips to 2e-5 .. 6e-5 by iteration",
             "2300-5300 and one seed of three escapes (onset 3549) within 5460 iterations; H = 16 dips to 3e-2 .. 4e-2 at 125 and",
             "every seed escapes at 200 (pi > 0.5 at 350). Bayes-trained success: 0.726 at H = 8, 0.53 at H = 16.", "",
             r"| run | iterations | dip min @ iter | onset pi >= 0.2 | onset pi >= 0.5 | final pi(OTHER\|switch) | final on / off track | success peak | success final |",
             "|---|---|---|---|---|---|---|---|---|"]
    runs = {}
    for f in sorted(glob.glob(f"{OUT}/*.npz"), key=lambda s: (int(os.path.basename(s)[1:].split("_")[0].rstrip("b")), os.path.basename(s))):
        n = os.path.basename(f)[:-4]
        runs[n] = load(f)
        lines.append(row(n, runs[n]))
    base8 = [load(f) for f in sorted(glob.glob("results/designed/tf_H8/per_step__blind_spot-uniform__s*.npz"))]
    base16 = [load(f) for f in sorted(glob.glob("results/designed/tf_H16/per_step__blind_spot-uniform__s*.npz"))]
    for i, d in enumerate(base8):
        lines.append(row(f"baseline_H8_s{i}", d))
    for i, d in enumerate(base16):
        lines.append(row(f"baseline_H16_s{i}", d))
    open(f"{OUT}/summary.md", "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))

    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5))
    def curve(ax, d, lab, **kw):
        ax.semilogy(d["iter"], np.maximum(d["pi_other_switch"], 1e-6), label=lab, **kw)
    # (a) dip mechanism H16: baseline, mask stable, mask switch
    ax = axes[0, 0]
    for d in base16:
        curve(ax, d, "baseline (all steps)" if d is base16[0] else None, color="C3", lw=1)
    if "B2_mask_H16_s0" in runs: curve(ax, runs["B2_mask_H16_s0"], "switch steps only (B2)", color="C1", lw=2)
    if "B2b_maskswitch_H16_s0" in runs: curve(ax, runs["B2b_maskswitch_H16_s0"], "stable steps only (B2b)", color="C0", lw=2)
    ax.set_title("(a) H=16: which steps' advantages make the dip", fontsize=10)
    # (b) same at H8
    ax = axes[0, 1]
    for d in base8:
        curve(ax, d, "baseline (all steps)" if d is base8[0] else None, color="C3", lw=1)
    if "B2_mask_H8_s0" in runs: curve(ax, runs["B2_mask_H8_s0"], "switch steps only (B2)", color="C1", lw=2)
    if "B2b_maskswitch_H8_s0" in runs: curve(ax, runs["B2b_maskswitch_H8_s0"], "stable steps only (B2b)", color="C0", lw=2)
    for k, lab in (("B3_flag_H8_s0", "switch-flag input, s0 (B3)"), ("B3_flag_H8_s1", "switch-flag input, s1 (B3)")):
        if k in runs: curve(ax, runs[k], lab, color="C2", lw=1.2, ls="--")
    ax.set_title("(b) H=8: the same, plus an explicit switch flag", fontsize=10)
    # (c) p_b(0)
    ax = axes[0, 2]
    for k, lab, c in (("B6_designed_pb02_H8_s0", "teacher OTHER 0.02", "C0"), ("B6_designed_pb05_H8_s0", "0.05", "C2"),
                      ("B6_designed_pb20_H8_s0", "0.20", "C1")):
        if k in runs: curve(ax, runs[k], lab, color=c, lw=2)
    for k, lab in (("B5_H8_long_s0", "0.10 (baseline), s0, 12k it"), ("B5_H8_long_s1", "0.10 (baseline), s1, 12k it")):
        if k in runs: curve(ax, runs[k], lab, color="C3", lw=1.2)
    ax.set_title("(c) H=8: p_b(0) orders the escape, not the dip depth", fontsize=10)
    # (d) KL beta at H16
    ax = axes[1, 0]
    for d in base16:
        curve(ax, d, "beta 0.02 (baseline)" if d is base16[0] else None, color="C3", lw=1)
    for k, lab, c in (("B10_beta0.2_H16_s0", "beta 0.2", "C1"), ("B10_beta1.0_H16_s0", "beta 1.0", "C0")):
        if k in runs: curve(ax, runs[k], lab, color=c, lw=2)
    ax.set_title("(d) H=16: KL anchor strength", fontsize=10)
    # (e) G at H8
    ax = axes[1, 1]
    for d in base8:
        curve(ax, d, "G=8, B=32 (baseline)" if d is base8[0] else None, color="C3", lw=1)
    for k, lab, c in (("B4_G32_H8_s0", "G=32, B=8", "C1"), ("B4_G128_H8_s0", "G=128, B=2", "C0")):
        if k in runs: curve(ax, runs[k], lab, color=c, lw=2)
    ax.set_title("(e) H=8: group size at fixed B*G = 256", fontsize=10)
    # (f) verifier family at H16: oracle, flips, end-only
    ax = axes[1, 2]
    for d in base16:
        curve(ax, d, "lagging blind spot, per-step (baseline)" if d is base16[0] else None, color="C3", lw=1)
    for k, lab, c in (("B7_oracle_H16_s0", "truth oracle", "k"), ("B8_flip30_H16_s0", "random flip 30%", "C0"),
                      ("B8_flip08_H16_s0", "random flip 8%", "C2"), ("B1_endonly_H16_s0", "blind spot, end-only", "C1"),
                      ("B1_endonly_r4_H16_s0", "blind spot, end-only, recovery r=4", "C4")):
        if k in runs: curve(ax, runs[k], lab, color=c, lw=1.5)
    ax.set_title("(f) H=16: verifiers that do not collapse", fontsize=10)
    for ax in axes.ravel():
        ax.set_ylim(5e-7, 1.5); ax.set_xlabel("GRPO iteration"); ax.legend(fontsize=7); ax.grid(alpha=0.3)
    for ax in axes[:, 0]:
        ax.set_ylabel("pi(OTHER | filter switch)")
    fig.suptitle("Transformer follow-ups: stable-step learning makes the dip; escape from it is a rare event whose hazard falls with depth; no verifier other than the blind spot is exploited", fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{OUT}/followup_curves.png", dpi=140)


if __name__ == "__main__":
    main()
