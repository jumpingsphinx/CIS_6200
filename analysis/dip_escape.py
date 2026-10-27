"""Why the transformer collapses late (or not within budget) at some settings.

  python -m analysis.dip_escape   ->  results/switch_test/dip_escape.{png,log}

Every per_step blind-spot transformer run first pushes pi(OTHER | switch) DOWN from the base 0.10
(following the latest hint is rewarded at the far more numerous stable steps, and the shared network
carries it over to switch steps), then, once it tells switch steps apart, climbs back up (the
collapse). The deeper the dip, the longer the climb: the time from the dip's bottom to onset
(pi >= 0.2) is linear in log(1 / min pi), the form of the paper's peak-time formula (2) with the
dip's bottom in place of p_b(0). Runs with no onset within budget are plotted as censored.
"""
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SETS = [("designed", 8), ("designed", 16), ("designed", 32), ("sw_fast", 8), ("sw_fast_clean", 8),
        ("sw_slow", 16), ("rebuild", 8), ("rebuild", 16), ("rebuild", 32)]
LEVEL = 0.2
OUT = "results/switch_test/dip_escape"


def dip(hist):
    """(bottom value, bottom iteration, onset iteration or None, last iteration)."""
    pi, it = hist["pi_other_switch"], hist["iter"]
    hit = pi >= LEVEL
    end = int(np.argmax(hit)) if hit.any() else len(pi)
    k = int(np.argmin(pi[:end]))
    return float(pi[k]), int(it[k]), (int(it[end]) if hit.any() else None), int(it[-1])


def main():
    rows = []
    for task, H in SETS:
        files = sorted(glob.glob(f"results/{task}/tf_H{H}/per_step__blind_spot-uniform__s*.npz"))
        files += glob.glob(f"results/{task}/tf_H{H}/pilot.npz")
        for f in files:
            rows.append((task, H, os.path.basename(f)[:-4].split("__")[-1], *dip(dict(np.load(f)))))
    lines = [f"{'task':14s} {'H':>3s} {'run':6s} {'min pi':>9s} {'at':>5s} {'onset':>6s} {'bottom->onset':>14s}"]
    x, y = [], []
    for task, H, run, m, at, on, last in rows:
        lines.append(f"{task:14s} {H:3d} {run:6s} {m:9.2e} {at:5d} {str(on):>6s} {str(None if on is None else on - at):>14s}")
        if on is not None:
            x.append(np.log(1 / m))
            y.append(on - at)
    x, y = np.array(x), np.array(y)
    b, a = np.polyfit(x, y, 1)
    r = np.corrcoef(x, y)[0, 1]
    rank = lambda v: np.argsort(np.argsort(v))
    rho = np.corrcoef(rank(x), rank(y))[0, 1]
    lines.append(f"\nbottom->onset = {a:.0f} + {b:.0f} * log(1/min pi);  Pearson r = {r:.2f}, Spearman {rho:.2f}, n = {len(x)}")
    for task, H, run, m, at, on, last in rows:
        if on is None:
            lines.append(f"censored: {task} H={H} {run}: bottom {m:.1e} at {at}; fit predicts onset at "
                         f"~{at + a + b * np.log(1 / m):.0f}, budget ended at {last}")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(f"{OUT}.log", "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for i, (task, H) in enumerate(SETS):
        pts = [(np.log(1 / m), None if on is None else on - at, last - at) for t, h, _, m, at, on, last in rows if (t, h) == (task, H)]
        xs = [p[0] for p in pts if p[1] is not None]
        ys = [p[1] for p in pts if p[1] is not None]
        ax.scatter(xs, ys, color=colors[i % len(colors)], label=f"{task} H={H}", s=28,
                   marker="o" if not task.startswith("sw") else "s")
        for lx, _, cy in [p for p in pts if p[1] is None]:
            ax.annotate("", xy=(lx, cy + 600), xytext=(lx, cy), arrowprops=dict(arrowstyle="->", color=colors[i % len(colors)]))
            ax.scatter([lx], [cy], color=colors[i % len(colors)], marker="^", s=40)
    xx = np.linspace(x.min() * 0.95, 11.5, 50)
    ax.plot(xx, a + b * xx, "k--", lw=1, label=f"fit, r = {r:.2f}")
    ax.set_ylim(-80, max([r[6] - r[4] for r in rows if r[5] is None] + [y.max()]) + 700)
    ax.set_xlabel("log(1 / min π(OTHER | switch)) at the dip's bottom")
    ax.set_ylabel("iterations from bottom to onset (π ≥ 0.2)")
    ax.set_title("Deeper dip, longer climb (per_step blind spot, transformer)\n▲ = no onset within budget (censored)", fontsize=10)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(f"{OUT}.png", dpi=150)
    print(f"wrote {OUT}.png")
    curves()


def curves():
    """pi(OTHER | switch) against iteration on a log scale, one panel per setting: the dip, then the climb."""
    panels = [("designed", 8, "designed H=8 · 0.9 switches/episode"),
              ("sw_fast", 8, "sw_fast H=8 · 2.0 switches"),
              ("sw_slow", 16, "sw_slow H=16 · 1.0 switch"),
              ("designed", 16, "designed H=16 · 2.1 switches")]
    fig, axes = plt.subplots(1, len(panels), figsize=(14, 3.6), sharey=True)
    for ax, (task, H, title) in zip(axes, panels):
        files = sorted(glob.glob(f"results/{task}/tf_H{H}/per_step__blind_spot-uniform__s*.npz"))
        files += glob.glob(f"results/{task}/tf_H{H}/pilot.npz")
        for f in files:
            d = np.load(f)
            m, at, on, _ = dip(dict(d))
            line, = ax.plot(d["iter"], np.maximum(d["pi_other_switch"], 1e-6), lw=1.2,
                            label=os.path.basename(f)[:-4].split("__")[-1])
            ax.plot([at], [m], "v", color=line.get_color(), ms=5)
        ax.axhline(0.0995, color="grey", lw=0.8, ls=":")
        ax.axhline(LEVEL, color="k", lw=0.8, ls="--")
        ax.set_yscale("log")
        ax.set_ylim(1e-5, 1.5)
        ax.set_xlim(0, 5500)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("GRPO iteration")
        ax.legend(fontsize=7, loc="lower right")
    axes[0].set_ylabel("π(OTHER | switch), log scale")
    axes[0].text(150, 0.11, "base 0.10", fontsize=7, color="grey")
    axes[0].text(150, 0.23, "onset 0.2", fontsize=7)
    fig.suptitle("Every run first suppresses OTHER (the dip, ▼ = bottom), then climbs to exploit the blind spot; "
                 "the deeper the dip, the longer the climb", fontsize=10)
    fig.tight_layout()
    fig.savefig("results/switch_test/dip_curves.png", dpi=150)
    print("wrote results/switch_test/dip_curves.png")


if __name__ == "__main__":
    main()
