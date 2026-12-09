"""Process verifiers (O, A, S, L, J, P, W_k) with structured defects, explicit masks and spans.

Notation: a_t requested swap, â_t emitted swap, ŝ_t emitted state (ŝ_0 = s0), s*_t oracle state,
T(s, a) exact transition. Each check c covers the step range spans[c] = (lo, hi), inclusive.

    A  1[â_t = a_t]                      S  1[ŝ_t = s*_t]  (optionally only some positions)
    L  1[ŝ_t = T(ŝ_t-1, â_t)]            J  A_t * L_t        P  A_t * S_t * L_t
    W  1[ŝ_e = T_{a_lo..a_e}(ŝ_lo-1)] at non-overlapping endpoints e = k-1, 2k-1, ..., H-1 (trailing window shorter)
    O  no process checks (C = 0)

Defects fire on a fixed blind swap set at every non-terminal step t < H-1 (a position-independent trigger):
    wrong_target  A, S, J, P and W compare against the substitute swap wrong_op[a_t] at triggered steps
                  (S: T(s*_t-1, wrong_op[a_t]); J/P: only their A/S factors; W: the windowed composition
                  uses the substituted ops). L instead uses a corrupted transition table for emitted blind swaps.
    permissive    accepts the honest target or the wrong target
    missing       triggered checks are masked (ungraded), not scored 0
The exact final answer is scored by `exact_final` and is never corrupted.
"""
from dataclasses import dataclass
import numpy as np

from length_gen.task import Episodes, Parsed, group

KINDS = ("O", "A", "S", "L", "J", "P", "W")
DEFECTS = ("none", "wrong_target", "permissive", "missing")


@dataclass(frozen=True)
class VerifierConfig:
    kind: str = "S"
    k: int = 2                           # window length for W
    defect: str = "none"
    blind_ops: tuple = (0,)              # swap ids that trigger the defect
    positions: tuple | None = None       # S only: check just these arrangement positions

    def __post_init__(self):
        assert self.kind in KINDS and self.defect in DEFECTS and self.k >= 1, self
        assert self.positions is None or self.kind == "S", "partial-state checks apply to S only"

    @property
    def name(self) -> str:
        n = f"W{self.k}" if self.kind == "W" else self.kind
        n += f"part{''.join(map(str, self.positions))}" if self.positions else ""
        return n if self.defect == "none" else f"{n}_{self.defect}"


@dataclass
class VerifierOut:
    scores: np.ndarray     # [N, G, C] float32 in {0, 1}, zero wherever masked
    mask: np.ndarray       # [N, G, C] bool, False = ungraded
    spans: np.ndarray      # [C, 2] inclusive step range of each check
    triggered: np.ndarray  # [N, G, C] bool, a defect-trigger lies in the check
    clean: np.ndarray      # [N, G, C] bool, the same verifier without its defect
    truth: np.ndarray      # [N, G, C] bool, every step in the span honest (â = a and ŝ = s*)


def windows(H: int, kind: str, k: int) -> np.ndarray:
    if kind == "O":
        return np.zeros((0, 2), dtype=np.int64)
    if kind != "W":
        return np.stack([np.arange(H)] * 2, 1)
    ends = list(range(k - 1, H, k)) + ([H - 1] if H % k else [])
    return np.array([(e - k + 1 if e % k == k - 1 else (H // k) * k, e) for e in ends])


def triggers(ep: Episodes, blind_ops) -> np.ndarray:
    """[N, H] steps whose requested swap is blind, excluding the terminal step."""
    trig = np.isin(ep.ops, blind_ops)
    trig[:, -1] = False
    return trig


def exact_final(ep: Episodes, p: Parsed) -> np.ndarray:
    """[N, G] 1[ŷ = s*_H]: the uncorrupted outcome check."""
    return (p.final == ep.states[:, -1:]).astype(np.float32)


def _checks(kind, ep, p, spans, op_target, st_target, ltable, positions):
    """Boolean [N, G, C] verdicts for one target specification."""
    g = group(ep.n_items)
    s_hat, a_hat = p.states, p.ops                                  # [N, G, H], -1 = invalid
    N, G, H = s_hat.shape
    prev = np.concatenate([np.broadcast_to(ep.s0[:, None, None], (N, G, 1)), s_hat[..., :-1]], -1)
    ok_prev, ok_a, ok_s = prev >= 0, a_hat >= 0, s_hat >= 0
    A = a_hat == op_target[:, None]
    if positions is None:
        S = s_hat == st_target[:, None]
    else:
        pos = list(positions)
        S = ok_s & (g.perms[np.maximum(s_hat, 0)][..., pos] == g.perms[st_target][:, None][..., pos]).all(-1)
    L = ok_prev & ok_a & ok_s & (s_hat == ltable[np.maximum(prev, 0), np.maximum(a_hat, 0)])
    if kind in "ASLJP":
        return {"A": A, "S": S, "L": L, "J": A & L, "P": A & S & L}[kind]
    out = np.zeros((N, G, len(spans)), dtype=bool)
    for c, (lo, hi) in enumerate(spans):
        anchor = ep.s0[:, None] if lo == 0 else s_hat[..., lo - 1]
        anchor = np.broadcast_to(anchor, (N, G))
        want = g.run(np.maximum(anchor, 0), np.broadcast_to(op_target[:, None, lo:hi + 1], (N, G, hi - lo + 1)))[..., -1]
        out[..., c] = (anchor >= 0) & (s_hat[..., hi] == want)
    return out


def verify(cfg: VerifierConfig, ep: Episodes, p: Parsed) -> VerifierOut:
    g = group(ep.n_items)
    N, G, H = p.states.shape
    spans = windows(H, cfg.kind, cfg.k)
    C = len(spans)
    in_span = np.zeros((C, H), dtype=bool)
    for c, (lo, hi) in enumerate(spans):
        in_span[c, lo:hi + 1] = True
    honest = (p.ops == ep.ops[:, None]) & (p.states == ep.states[:, None])
    truth = ~(in_span & ~honest[..., None, :]).any(-1)                 # [N, G, C]

    clean = _checks(cfg.kind, ep, p, spans, ep.ops, ep.states, g.table, cfg.positions)
    trig = triggers(ep, cfg.blind_ops)
    if cfg.kind == "L":           # the L defect lives in the transition table, keyed on the emitted swap
        trig_step = np.isin(p.ops, cfg.blind_ops) & (np.arange(H) < H - 1)
    else:
        trig_step = np.broadcast_to(trig[:, None], (N, G, H))
    triggered = (in_span & trig_step[..., None, :]).any(-1)

    scores, mask = clean.copy(), np.ones((N, G, C), dtype=bool)
    if cfg.defect in ("wrong_target", "permissive") and C:
        bad_op = np.where(trig, g.wrong_op[ep.ops], ep.ops)
        bad_st = np.where(trig, g.table[ep.prev_states, g.wrong_op[ep.ops]], ep.states)
        bad_table = g.table.copy()
        bad_table[:, list(cfg.blind_ops)] = g.table[:, g.wrong_op[list(cfg.blind_ops)]]
        if cfg.kind == "L":
            # corrupted table only at non-terminal steps; the terminal step keeps the true rule
            bad = _checks("L", ep, p, spans, ep.ops, ep.states, bad_table, None)
            bad = np.where(trig_step, bad, clean)
        elif cfg.kind in "JP":    # replace only the A (and S) factors; L stays exact
            A = _checks("A", ep, p, spans, bad_op, bad_st, g.table, None)
            L = _checks("L", ep, p, spans, ep.ops, ep.states, g.table, None)
            bad = A & L if cfg.kind == "J" else A & L & _checks("S", ep, p, spans, bad_op, bad_st, g.table, None)
        else:
            bad = _checks(cfg.kind, ep, p, spans, bad_op, bad_st, g.table, cfg.positions)
        scores = bad if cfg.defect == "wrong_target" else bad | clean
    elif cfg.defect == "missing":
        mask = ~triggered
        scores = scores & mask
    return VerifierOut(scores.astype(np.float32), mask, spans, triggered, clean, truth)


def error_rates(out: VerifierOut) -> dict:
    """Empirical FPR/FNR on graded checks, against the verifier's clean semantics and against
    global truth, with their denominators (the two references are not interchangeable)."""
    acc, m = out.scores > 0.5, out.mask
    res = {"n_graded": int(m.sum()), "n_masked": int((~m).sum())}
    for ref_name, ref in (("clean", out.clean), ("truth", out.truth)):
        neg, pos = m & ~ref, m & ref
        res[f"fpr_{ref_name}"] = float((acc & neg).sum() / max(neg.sum(), 1))
        res[f"fnr_{ref_name}"] = float((~acc & pos).sum() / max(pos.sum(), 1))
        res[f"n_neg_{ref_name}"], res[f"n_pos_{ref_name}"] = int(neg.sum()), int(pos.sum())
    t = m & out.triggered
    res["n_triggered"] = int(t.sum())
    res["accept_triggered"] = float(acc[t].mean()) if t.any() else float("nan")
    return res
