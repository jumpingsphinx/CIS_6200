"""One palette and one set of labels for every figure (poster, slides, reports).

Colour = verifier (red is always the blind spot). Line style / marker = credit scheme.
"""
INK, MUTED, GRID, PAPER = "#1B2433", "#5B6472", "#E6E6E6", "#FFFFFF"

VERIFIER_COLOR = {
    "oracle": INK,          # correct verifier (code: complete tests; toy: exact Bayes)
    "blind_spot": "#C8553D",
    "random_flip": "#2F6FB3",
    "incomplete": "#D99A1E",
}
VERIFIER_LABEL = {
    "oracle": "oracle",
    "blind_spot": "blind spot",
    "random_flip": "random flips, same error",
    "incomplete": "incomplete",
}

CREDIT_LABEL = {"per_step": "per-step", "end_only": "trajectory-average"}
CREDIT_LS = {"per_step": "-", "end_only": (0, (5, 3))}   # long dashes, scaled by line width
CREDIT_MARKER = {"per_step": "o", "end_only": "s"}

RC = {
    "figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.titlecolor": INK, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "axes.axisbelow": True, "grid.color": GRID,
}
