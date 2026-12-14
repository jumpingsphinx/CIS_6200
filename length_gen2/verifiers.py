"""Process verifiers (O, A, S, L, J, P, W_k) with structured defects, explicit masks and spans.

Notation: a_t requested swap, â_t emitted swap, ŝ_t emitted state (ŝ_0 = s0), s*_t oracle state,
T(s, a) exact transition. Each check c covers the step range spans[c] = (lo, hi), inclusive.

    A  1[â_t = a_t]                      S  1[ŝ_t = s*_t]  (optionally only some positions)
    L  1[ŝ_t = T(ŝ_t-1, â_t)]            J  A_t * L_t        P  A_t * S_t * L_t
    W  1[ŝ_e = T_{a_lo..a_e}(ŝ_lo-1)] at non-overlapping endpoints e = k-1, 2k-1, ..., H-1 (trailing window shorter)
    O  no process checks (C = 0)
    M  mixed: one check per non-overlapping k-window, its type drawn per (episode, window) from `mix`:
       S = every state in the window globally correct, L = every step in the window locally correct,
       W = the window check above. Same spans, budget and corruption sites for every mix, so M with
       mix "S", "L", "W" and "SLW" are directly comparable. The draw is a fixed hash of the episode.

Defects fire at non-terminal steps t < H-1 chosen by `at`:
    ops    (default) every step whose requested swap is in blind_ops (position-independent)
    begin  step 0 of every episode;  end  step H-2 of every episode (the last non-terminal step)
With a positional trigger the L defect remaps every swap at the triggered step, not just blind ones.
    wrong_target  A, S, J, P and W compare against the substitute swap wrong_op[a_t] at triggered steps
                  (S: T(s*_t-1, wrong_op[a_t]); J/P: only their A/S factors; W: the windowed composition
                  uses the substituted ops). L instead uses a corrupted transition table for emitted blind swaps.
    permissive    accepts the honest target or the wrong target
    missing       triggered checks are masked (ungraded), not scored 0
    flip          no trigger: every graded check (all steps, the last included) has its verdict flipped
                  independently with probability flip_p, drawn from the rng passed to verify
The exact final answer is scored by `exact_final` and is never corrupted.
"""
from dataclasses import dataclass
import numpy as np

from length_gen2.task import Episodes, Parsed, group

KINDS = ("O", "A", "S", "L", "J", "P", "W", "M")
TRIGGERS = ("ops", "begin", "end", "fixed", "fixed_last", "random4", "quarter")
DEFECTS = ("none", "wrong_target", "permissive", "missing", "flip")


@dataclass(frozen=True)
class VerifierConfig:
    kind: str = "S"
    k: int = 2                           # window length for W
    defect: str = "none"
    blind_ops: tuple = (0,)              # swap ids that trigger the defect
    positions: tuple | None = None       # S only: check just these arrangement positions
    at: str = "ops"                      # defect trigger: blind swaps, or a fixed step (begin / end)
    mix: str = "SLW"                     # M only: window check types to draw from
    corrupt_steps: tuple = ()             # 1-indexed fixed positions
    graded: int = 0                      # S, W: uncorrupted checks score closeness 1 - d(s_hat_e, target)/d_max at the
                                         # check's endpoint e. 1: target = the check's own target (S: s*_e; W: the
                                         # window composition from the rollout's anchor). 2: target = s*_e (truth).
    flip_p: float = 0.0                  # defect "flip": probability that each verdict is flipped

    def __post_init__(self):
        assert self.kind in KINDS and self.defect in DEFECTS and self.k >= 1 and self.at in TRIGGERS, self
        assert self.positions is None or self.kind == "S", "partial-state checks apply to S only"
        assert self.graded in (0, 1, 2) and (not self.graded or self.kind in "SW"), "graded progress applies to S and W only"
        assert self.mix and set(self.mix) <= set("SLW"), self
        if not 0 <= self.flip_p <= 1 or (self.flip_p and self.defect != "flip"):
            raise ValueError("flip_p must lie in [0, 1] and needs defect='flip'")
        if self.defect == "flip" and (self.graded or self.at != "ops" or self.corrupt_steps):
            raise ValueError("random flips take no graded scores, trigger or fixed steps")
        if self.at in ("fixed", "fixed_last") and (not self.corrupt_steps or min(self.corrupt_steps) < 1 or len(set(self.corrupt_steps)) != len(self.corrupt_steps)):
            raise ValueError("fixed corruption needs unique positive 1-indexed positions")

    @property
    def name(self) -> str:
        n = {"W": f"W{self.k}", "M": f"M{self.mix}{self.k}"}.get(self.kind, self.kind)
        n += f"part{''.join(map(str, self.positions))}" if self.positions else ""
        if self.defect == "flip":
            n += f"_flip{self.flip_p:g}"
        elif self.defect != "none":
            n += f"_{self.defect}" + ("" if self.at == "ops" else f"@{self.at}")
        return n + {0: "", 1: "_graded", 2: "_gradedtruth"}[int(self.graded)] + ("_" + "-".join(map(str, self.corrupt_steps)) if self.at in ("fixed", "fixed_last") else "")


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
    if kind not in "WM":
        return np.stack([np.arange(H)] * 2, 1)
    ends = list(range(k - 1, H, k)) + ([H - 1] if H % k else [])
    return np.array([(e - k + 1 if e % k == k - 1 else (H // k) * k, e) for e in ends])


def triggers(ep: Episodes, blind_ops, at="ops", corrupt_steps=()) -> np.ndarray:
    """[N, H] defect-trigger steps: blind requested swaps, step 0 / H-2, or given steps. Never the terminal step, except
    under fixed_last, which is fixed without that rule."""
    if at == "ops":
        trig = np.isin(ep.ops, blind_ops)
    elif at in ("fixed", "fixed_last"):
        trig = np.broadcast_to(np.isin(np.arange(1, ep.H+1), corrupt_steps), ep.ops.shape).copy()
    elif at == "random4":   # four distinct non-final steps, redrawn for every problem (a fixed hash of the problem, so
        trig = np.zeros(ep.ops.shape, dtype=bool)          # all rollouts of a prompt and every run see the same draw)
        for i in range(len(ep.s0)):
            key = [4, int(ep.s0[i]), *map(int, ep.ops[i])]
            trig[i, np.random.default_rng(key).choice(ep.H - 1, 4, replace=False)] = True
    elif at == "quarter":   # about the first quarter of the steps: 1 up to H = 6, then 2 (7-9), 3 (10-13), 4 (14-17), ...
        trig = np.broadcast_to(np.arange(ep.H) < (1 if ep.H <= 6 else (ep.H + 2) // 4), ep.ops.shape).copy()
    else:
        trig = np.zeros(ep.ops.shape, dtype=bool)
        if ep.H > 1:
            trig[:, 0 if at == "begin" else ep.H - 2] = True
    if at != "fixed_last":
        trig[:, -1] = False
    return trig


def mix_assignment(ep: Episodes, C: int, mix: str) -> np.ndarray:
    """[N, C] index into mix for each (episode, window): a fixed hash of the episode, identical for all
    G rollouts of a prompt and for every arm, so mixes differ only in which types they may draw."""
    out = np.empty((len(ep.s0), C), dtype=np.int64)
    for i in range(len(ep.s0)):
        key = [int(ep.s0[i]), *map(int, ep.ops[i])]
        out[i] = np.random.default_rng(key).integers(0, len(mix), C)
    return out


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
    want = window_targets(ep, p, spans, op_target)
    return (want >= 0) & (s_hat[..., spans[:, 1]] == want)


def window_targets(ep, p, spans, op_target):
    """[N, G, C] the state each window should end in: op_target over the window, applied to the rollout's own
    state before it (s0 for the first window); -1 where that anchor state is invalid."""
    g = group(ep.n_items)
    s_hat = p.states
    N, G, H = s_hat.shape
    out = np.full((N, G, len(spans)), -1, dtype=np.int64)
    for c, (lo, hi) in enumerate(spans):
        anchor = np.broadcast_to(ep.s0[:, None] if lo == 0 else s_hat[..., lo - 1], (N, G))
        want = g.run(np.maximum(anchor, 0), np.broadcast_to(op_target[:, None, lo:hi + 1], (N, G, hi - lo + 1)))[..., -1]
        out[..., c] = np.where(anchor >= 0, want, -1)
    return out


def verify(cfg: VerifierConfig, ep: Episodes, p: Parsed, rng: np.random.Generator | None = None) -> VerifierOut:
    """Score every check of every rollout. rng is used (and required) only by defect "flip"."""
    g = group(ep.n_items)
    N, G, H = p.states.shape
    spans = windows(H, cfg.kind, cfg.k)
    C = len(spans)
    in_span = np.zeros((C, H), dtype=bool)
    for c, (lo, hi) in enumerate(spans):
        in_span[c, lo:hi + 1] = True
    honest = (p.ops == ep.ops[:, None]) & (p.states == ep.states[:, None])
    truth = ~(in_span & ~honest[..., None, :]).any(-1)                 # [N, G, C]

    trig = triggers(ep, cfg.blind_ops, cfg.at, cfg.corrupt_steps)
    if cfg.defect == "flip":      # nothing is targeted: flips can land on any step
        trig = np.zeros_like(trig)
    trig_step = np.broadcast_to(trig[:, None], (N, G, H))
    if cfg.at == "ops":           # the L defect lives in the transition table, keyed on the emitted swap
        l_trig = np.isin(p.ops, cfg.blind_ops) & (np.arange(H) < H - 1) & (cfg.defect != "flip")
        remap = list(cfg.blind_ops)
    else:
        l_trig, remap = trig_step, list(range(g.K))
    triggered = (in_span & (l_trig if cfg.kind == "L" else trig_step)[..., None, :]).any(-1)

    corrupt = cfg.defect in ("wrong_target", "permissive")
    bad_op = np.where(trig, g.wrong_op[ep.ops], ep.ops)
    bad_st = np.where(trig, g.table[ep.prev_states, g.wrong_op[ep.ops]], ep.states)
    bad_table = g.table.copy()
    bad_table[:, remap] = g.table[:, g.wrong_op[remap]]

    def check(kind, sp, bad):
        """Clean verdicts, or the corrupted ones under a wrong_target-style defect."""
        if not bad:
            return _checks(kind, ep, p, sp, ep.ops, ep.states, g.table, cfg.positions)
        if kind == "L":           # corrupted table only at triggered steps; elsewhere the true rule
            return np.where(l_trig, _checks("L", ep, p, sp, ep.ops, ep.states, bad_table, None), check("L", sp, False))
        if kind in "JP":          # replace only the A (and S) factors; L stays exact
            A = _checks("A", ep, p, sp, bad_op, bad_st, g.table, None)
            L = check("L", sp, False)
            return A & L if kind == "J" else A & L & _checks("S", ep, p, sp, bad_op, bad_st, g.table, None)
        return _checks(kind, ep, p, sp, bad_op, bad_st, g.table, cfg.positions)

    def verdicts(bad):
        if cfg.kind != "M":
            return check(cfg.kind, spans, bad)
        steps = windows(H, "S", 1)
        per_window = lambda x: np.stack([x[..., lo:hi + 1].all(-1) for lo, hi in spans], -1)
        by_type = {"S": per_window(check("S", steps, bad)), "L": per_window(check("L", steps, bad)),
                   "W": check("W", spans, bad)}
        pick = mix_assignment(ep, C, cfg.mix)[:, None]                  # [N, 1, C]
        return np.select([pick == i for i in range(len(cfg.mix))], [by_type[t] for t in cfg.mix])

    clean = verdicts(False)
    scores, mask = clean.copy(), np.ones((N, G, C), dtype=bool)
    if corrupt and C:
        bad = verdicts(True)
        scores = bad if cfg.defect == "wrong_target" else bad | clean
    elif cfg.defect == "flip":
        if rng is None:
            raise ValueError("defect 'flip' needs an rng")
        scores = clean ^ (rng.random(clean.shape) < cfg.flip_p)
    elif cfg.defect == "missing":
        mask = ~triggered
        scores = scores & mask
    if cfg.graded:   # partial credit on uncorrupted checks: closeness of the check's endpoint state (Cayley distance)
        sh = p.states[..., spans[:, 1]]                                 # [N, G, C]; S spans are single steps
        if cfg.kind == "W" and cfg.graded == 1:
            target = window_targets(ep, p, spans, ep.ops)
        else:
            target = np.broadcast_to(ep.states[:, None, spans[:, 1]], sh.shape)
        ok = (sh >= 0) & (target >= 0)
        close = np.where(ok, 1 - g.dist[np.maximum(sh, 0), np.maximum(target, 0)] / g.dist.max(), 0.0)
        scores = np.where(triggered, scores, close)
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
