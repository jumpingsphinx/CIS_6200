"""Overlay Figure 2 panels (a) and (c) from the saved, unsmoothed seed-0 data."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


def main():
    out = Path(__file__).resolve().parents[1] / "results/designed/fig2_tf"
    colors = {"early4": "#e68613", "scat4": "#229544", "late4": "#2478b5"}
    with plt.rc_context({"font.size": 17, "axes.titlesize": 21,
                         "axes.labelsize": 19, "xtick.labelsize": 16,
                         "ytick.labelsize": 16, "legend.fontsize": 16,
                         "axes.spines.top": False,
                         "axes.spines.right": False}):
        fig, ax = plt.subplots(figsize=(11, 6.5), layout="constrained")
        # The original four-panel figure uses this same baseline in (a) and (c).
        with np.load(out / "norec__per_step__bayes__s0.npz") as data:
            ax.plot(data["iter"], data["success"], color="0.5", lw=2.5)
        for credit, style in (("per_step", "-"), ("end_only", "--")):
            for placement, color in colors.items():
                with np.load(out / f"norec__{credit}__{placement}__s0.npz") as data:
                    ax.plot(data["iter"], data["success"], color=color,
                            linestyle=style, lw=2)
        ax.set(title="Per-step and trajectory-average credit (H = 16, 1.3M transformer)",
               xlabel="GRPO iteration", ylabel=r"Truth success ($\alpha_\theta$)",
               xlim=(0, 1500), ylim=(0, 1))
        ax.grid(alpha=0.2)
        placement_legend = ax.legend(handles=[
            Line2D([], [], color="0.5", lw=2.5, label="No blind spot (shared baseline)"),
            *[Line2D([], [], color=colors[key], lw=2, label=label)
              for key, label in (("early4", "Early"), ("scat4", "Scattered"),
                                 ("late4", "Late"))]],
            loc="upper right", frameon=False)
        ax.add_artist(placement_legend)
        ax.legend(handles=[
            Line2D([], [], color="0.2", lw=2, label="Per-step", linestyle="-"),
            Line2D([], [], color="0.2", lw=2, label="Trajectory-average", linestyle="--")],
            loc="upper left", frameon=False)
        for ext in ("png", "svg"):
            path = out / f"fig2_ac_combined.{ext}"
            fig.savefig(path, dpi=200)
            print(path)
        plt.close(fig)


if __name__ == "__main__":
    main()
