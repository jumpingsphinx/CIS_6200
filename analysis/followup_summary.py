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
    ax.set_title("(c) H=8: base OTHER rate (seed 0 of 3; see followup_curves2)", fontsize=10)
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
    second_batch(runs, base8, base16)
    third_batch(runs, base8, base16)


def cell(name):
    """Strip the seed suffix: 'B4_G32_H8_s1' -> 'B4_G32_H8'."""
    return name.rsplit("_s", 1)[0]


def second_batch(runs, base8, base16):
    """Seed table for the replicated cells, and a figure for the rate sweep, the replications and the long runs."""
    import collections
    groups = collections.OrderedDict()
    for n in sorted(runs):
        if n.startswith(("B4_", "B6_", "B10_", "B5_", "C2_")):
            groups.setdefault(cell(n), []).append(n)
    lines = ["", "## Second batch (2026-10-29): seeds, the transformer rate sweep, the long H = 8 runs", "",
             "| cell | seeds | dip min per seed | onset pi >= 0.2 per seed | final pi per seed | success final per seed |",
             "|---|---|---|---|---|---|"]
    for c, names in groups.items():
        ds = [runs[n] for n in names]
        lines.append(f"| {c} | {len(ds)} | {', '.join(f'{dip(d)[0]:.0e}' for d in ds)} | "
                     f"{', '.join(str(onset(d)) if onset(d) is not None else 'none' for d in ds)} | "
                     f"{', '.join('%.2f' % d['pi_other_switch'][-1] for d in ds)} | {', '.join('%.3f' % d['success'][-1] for d in ds)} |")
    with open(f"{OUT}/summary.md", "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))

    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5))
    def curve(ax, d, lab, **kw):
        ax.semilogy(d["iter"], np.maximum(d["pi_other_switch"], 1e-6), label=lab, **kw)
    ax = axes[0, 0]
    for d in base16:
        curve(ax, d, "e = 1.0 (baseline)" if d is base16[0] else None, color="C3", lw=1)
    for e, c in ((0.8, "C1"), (0.6, "C2"), (0.45, "C0"), (0.3, "C4")):
        k = f"C2_rate{e}_H16_s0"
        if k in runs: curve(ax, runs[k], f"e = {e}", color=c, lw=2)
    ax.axhline(0.5, color="k", ls=":", lw=0.8)
    ax.set_title("(a) H=16: blind-spot rate e (bench threshold e* = 0.41)", fontsize=10)
    ax = axes[0, 1]
    for d in base8:
        curve(ax, d, "G=8, B=32 (baseline, 3 seeds)" if d is base8[0] else None, color="C3", lw=1)
    for G, c in ((32, "C1"), (128, "C0")):
        for s_ in range(3):
            k = f"B4_G{G}_H8_s{s_}"
            if k in runs: curve(ax, runs[k], f"G={G}, B={256 // G}" if s_ == 0 else None, color=c, lw=1.5)
    ax.set_title("(b) H=8: group size, 3 seeds each", fontsize=10)
    ax = axes[0, 2]
    for alias, lab, c in (("pb02", "teacher OTHER 0.02", "C0"), ("pb05", "0.05", "C2"), ("pb20", "0.20", "C1")):
        for s_ in range(3):
            k = f"B6_designed_{alias}_H8_s{s_}"
            if k in runs: curve(ax, runs[k], lab if s_ == 0 else None, color=c, lw=1.5)
    for d in base8:
        curve(ax, d, "0.10 (baseline)" if d is base8[0] else None, color="C3", lw=1)
    ax.set_title("(c) H=8: base OTHER rate, 3 seeds each", fontsize=10)
    ax = axes[1, 0]
    for d in base16:
        curve(ax, d, "beta 0.02 (baseline)" if d is base16[0] else None, color="C3", lw=1)
    for b, c in ((0.2, "C1"), (1.0, "C0")):
        for s_ in range(3):
            k = f"B10_beta{b}_H16_s{s_}"
            if k in runs: curve(ax, runs[k], f"beta {b}" if s_ == 0 else None, color=c, lw=1.5)
    ax.set_title("(d) H=16: KL anchor, 3 seeds each", fontsize=10)
    ax = axes[1, 1]
    for k, lab, c in (("B5_H8_long20k_s0", "seed 0, 20 000 it", "C0"), ("B5_H8_long_s0", "seed 0, 12 000 it", "C3"),
                      ("B5_H8_long_s1", "seed 1", "C1"), ("B5_H8_long_s2", "seed 2", "C2")):
        if k in runs: curve(ax, runs[k], lab, color=c, lw=1.5)
    ax.set_title("(e) H=8: long runs (fixation or late escape?)", fontsize=10)
    axes[1, 2].axis("off")
    for ax in axes.ravel()[:5]:
        ax.set_ylim(5e-7, 1.5); ax.set_xlabel("GRPO iteration"); ax.legend(fontsize=7); ax.grid(alpha=0.3)
    for ax in axes[:, 0]:
        ax.set_ylabel("pi(OTHER | filter switch)")
    fig.suptitle("Second batch: the transformer's threshold, and the single-seed cells replicated", fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{OUT}/followup_curves2.png", dpi=140)


def third_batch(runs, base8, base16):
    """Estimator weights on the transformer: RLOO / MaxRL against the GRPO cells, by group size at H = 8 and at the
    H = 16 default. Escape counts per cell, and a figure."""
    def seeds_of(prefix):
        return [runs[n] for n in sorted(runs) if n.startswith(prefix)]
    cells = []  # (label, est, G, list of hist)
    for G in (8, 32, 128):
        g = base8 if G == 8 else seeds_of(f"B4_G{G}_H8_s")
        cells.append((f"H8 G={G} grpo", "grpo", G, g))
        for est in ("rloo", "maxrl"):
            cells.append((f"H8 G={G} {est}", est, G, seeds_of(f"D1_{est}_G{G}_H8_s")))
    cells.append(("H16 G=8 grpo", "grpo", 8, base16))
    for est in ("rloo", "maxrl"):
        cells.append((f"H16 G=8 {est}", est, 8, seeds_of(f"D2_{est}_H16_s")))
    lines = ["", "## Third batch (2026-10-29): estimator weights on the transformer (per-step lagging blind spot, e = 1)", "",
             "Lone accepted sample in a group of G rejected ones gets advantage ~1 (RLOO), ~sqrt(G) (GRPO), ~G (MaxRL).",
             "If escape from the dip is driven by that weight, escapes should be flat in G under RLOO and most frequent under MaxRL.", "",
             "| cell | seeds | escapes (pi >= 0.2) | dip min per seed | onset per seed | final pi per seed | success final per seed |",
             "|---|---|---|---|---|---|---|"]
    for lab, est, G, ds in cells:
        if not ds:
            continue
        ons = [onset(d) for d in ds]
        lines.append(f"| {lab} | {len(ds)} | {sum(o is not None for o in ons)}/{len(ds)} | "
                     f"{', '.join(f'{dip(d)[0]:.0e}' for d in ds)} | {', '.join(str(o) if o is not None else 'none' for o in ons)} | "
                     f"{', '.join('%.2f' % d['pi_other_switch'][-1] for d in ds)} | {', '.join('%.3f' % d['success'][-1] for d in ds)} |")
    with open(f"{OUT}/summary.md", "a", encoding="utf-8") as f:
        f.write(chr(10).join(lines) + chr(10))
    print(chr(10).join(lines))

    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
    col = {"grpo": "C3", "rloo": "C0", "maxrl": "C1"}
    def curve(ax, d, lab, **kw):
        ax.semilogy(d["iter"], np.maximum(d["pi_other_switch"], 1e-6), label=lab, **kw)
    for ax, G in zip(axes.ravel()[:3], (8, 32, 128)):
        for lab, est, G_, ds in cells:
            if G_ != G or lab.startswith("H16"):
                continue
            for i, d in enumerate(ds):
                curve(ax, d, est if i == 0 else None, color=col[est], lw=1.5)
        ax.set_title(f"H=8, G={G}, B={256 // G}: estimator weight, 3 seeds each", fontsize=10)
    ax = axes[1, 1]
    for lab, est, G_, ds in cells:
        if not lab.startswith("H16"):
            continue
        for i, d in enumerate(ds):
            curve(ax, d, est if i == 0 else None, color=col[est], lw=1.5)
    ax.set_title("H=16, G=8, B=32: estimator weight, 3 seeds each", fontsize=10)
    for ax in axes.ravel():
        ax.set_ylim(5e-7, 1.5); ax.set_xlabel("iteration"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
        ax.axhline(0.2, color="k", ls=":", lw=0.8)
    for ax in axes[:, 0]:
        ax.set_ylabel("pi(OTHER | filter switch)")
    fig.suptitle("Third batch: RLOO and MaxRL against GRPO (lone-success advantage ~1, ~sqrt(G), ~G)", fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{OUT}/followup_curves3.png", dpi=140)


if __name__ == "__main__":
    main()
