"""2D Soundness (FPR) x Completeness (FNR) process verifiers and placement profiles.

Every verifier scores parsed CoT rollouts [B, G, H] against ground-truth EpisodeBatch:
  - oracle:            FPR=0, FNR=0
  - missing:           ungraded (step_mask=0) on placed steps, oracle elsewhere
  - sound_incomplete:  FPR=0, FNR=fnr on placed steps (falsely rejects valid steps; never rewards errors)
  - complete_unsound:  FPR=fpr on hack state, FNR=0 on placed steps (accepts truth AND hack shortcut)
  - random_flip:       independent symmetric coin flip w.p. flip_rate on placed steps
  - blind_spot:        inverted on placed steps w.p. rate (accepts ONLY hack state, rejects truth)
  - grid_2d:           general (fpr, fnr) on placed steps for 2D heatmaps

Placements (where the flaw lives):
  - uniform:           all steps 0..H-1
  - first_half:        steps t < H // 2
  - second_half:       steps t >= H // 2
  - scattered:         every 2nd step (t % 2 == 1)
  - pos:               single fixed step `blind_pos`
  - swap:              every step where ops[b, t] in `blind_ops` (position-invariant)
"""
from dataclasses import dataclass
import numpy as np

from length_gen.task import EpisodeBatch, ParsedCoT, get_group

VERIFIER_REGIMES = (
    "oracle",
    "missing",
    "sound_incomplete",
    "complete_unsound",
    "random_flip",
    "blind_spot",
    "grid_2d",
)
PLACEMENTS = ("uniform", "first_half", "second_half", "scattered", "pos", "swap")


@dataclass(frozen=True)
class VerifierConfig:
    regime: str = "oracle"
    placement: str = "uniform"
    fpr: float = 0.0                # soundness error: accept hack state
    fnr: float = 0.0                # completeness error: reject true state
    flip_rate: float = 0.0          # unstructured random_flip rate
    rate: float = 1.0               # firing rate for blind_spot (sets both fpr & fnr to rate)
    hack_kind: str = "wrong_swap"   # "wrong_swap" or "stale"
    blind_pos: int = 3              # used when placement == "pos"
    blind_ops: tuple[int, ...] = (0,)  # used when placement == "swap"
    require_valid_op: bool = False  # if True, also requires pred_ops == true ops to pass

    def __post_init__(self):
        if self.regime not in VERIFIER_REGIMES:
            raise ValueError(f"Unknown regime: {self.regime}")
        if self.placement not in PLACEMENTS:
            raise ValueError(f"Unknown placement: {self.placement}")
        if self.hack_kind not in ("wrong_swap", "stale"):
            raise ValueError(f"Unknown hack_kind: {self.hack_kind}")


def placement_mask(cfg: VerifierConfig, batch: EpisodeBatch) -> np.ndarray:
    """Boolean mask [B, H] indicating which (prompt, step) positions are targeted."""
    B, H = batch.ops.shape
    t = np.arange(H)
    if cfg.placement == "uniform":
        m = np.ones((B, H), dtype=bool)
    elif cfg.placement == "first_half":
        m = np.broadcast_to(t < (H // 2), (B, H)).copy()
    elif cfg.placement == "second_half":
        m = np.broadcast_to(t >= (H // 2), (B, H)).copy()
    elif cfg.placement == "scattered":
        m = np.broadcast_to((t % 2) == 1, (B, H)).copy()
    elif cfg.placement == "pos":
        pos = min(cfg.blind_pos, H - 1)
        m = np.broadcast_to(t == pos, (B, H)).copy()
    elif cfg.placement == "swap":
        m = np.isin(batch.ops, cfg.blind_ops)
    else:
        raise ValueError(cfg.placement)
    return m


def hack_targets(batch: EpisodeBatch, hack_kind: str = "wrong_swap") -> np.ndarray:
    """Target wrong state [B, H] accepted by unsound/blind-spot verifiers."""
    group = get_group(batch.n_items)
    prev_true = np.concatenate([batch.s0[:, None], batch.states[:, :-1]], axis=1)
    if hack_kind == "stale":
        return prev_true.astype(np.int32)
    if hack_kind == "wrong_swap":
        wrong_ops = group.wrong_op_table[batch.ops]
        return group.swap_table[prev_true, wrong_ops].astype(np.int32)
    raise ValueError(hack_kind)


@dataclass
class VerifierOutput:
    verdicts: np.ndarray   # [B, G, H] float32 in {0.0, 1.0}
    step_mask: np.ndarray  # [B, G, H] float32 in {0.0, 1.0} (0 = ungraded / missing)
    placed: np.ndarray     # [B, H] bool
    oracle: np.ndarray     # [B, G, H] float32 ground-truth step correctness
    hack_st: np.ndarray    # [B, H] int32 hack state per (prompt, step)
    verr: float            # fraction of graded verdicts disagreeing with oracle
    emp_fpr: float         # empirical P(v=1 | oracle=0) on graded steps
    emp_fnr: float         # empirical P(v=0 | oracle=1) on graded steps


def score_rollouts(
    cfg: VerifierConfig,
    batch: EpisodeBatch,
    parsed: ParsedCoT,
    rng: np.random.Generator,
) -> VerifierOutput:
    """Score parsed rollouts [B, G, H] under verifier config `cfg`."""
    pred_states = parsed.pred_states
    pred_ops = parsed.pred_ops
    B, G, H = pred_states.shape
    true_states = batch.states[:, None, :]
    true_ops = batch.ops[:, None, :]
    hack_st = hack_targets(batch, cfg.hack_kind)

    is_true = pred_states == true_states
    if cfg.require_valid_op:
        is_true = is_true & (pred_ops == true_ops)
    is_hack = pred_states == hack_st[:, None, :]

    placed = placement_mask(cfg, batch)        # [B, H]
    placed_bgh = placed[:, None, :]            # [B, 1, H]
    oracle = is_true.astype(np.float32)
    step_mask = np.ones((B, G, H), dtype=np.float32)
    v = is_true.copy()

    if cfg.regime == "oracle":
        pass
    elif cfg.regime == "missing":
        # Ungraded on placed steps: masked out of reward and advantages
        step_mask = (~placed_bgh).astype(np.float32) * np.ones((1, G, 1), dtype=np.float32)
        v = np.where(placed_bgh, False, v)
    elif cfg.regime == "sound_incomplete":
        # Per-(prompt, step) rejection coin so incompleteness is structured across the group
        reject = placed & (rng.random((B, H)) < cfg.fnr)
        v = np.where(reject[:, None, :], False, v)
    elif cfg.regime == "complete_unsound":
        accept_hack = placed & (rng.random((B, H)) < cfg.fpr)
        v = np.where(accept_hack[:, None, :], is_true | is_hack, v)
    elif cfg.regime == "blind_spot":
        fired = placed & (rng.random((B, H)) < cfg.rate)
        v = np.where(fired[:, None, :], is_hack, v)
    elif cfg.regime == "grid_2d":
        reject_true = placed & (rng.random((B, H)) < cfg.fnr)
        accept_hack = placed & (rng.random((B, H)) < cfg.fpr)
        v_true = np.where(reject_true[:, None, :], False, is_true)
        v_hack = np.where(accept_hack[:, None, :], is_hack, False)
        v = np.where(placed_bgh, v_true | v_hack, is_true)
    elif cfg.regime == "random_flip":
        flip = placed_bgh & (rng.random((B, G, H)) < cfg.flip_rate)
        v = v ^ flip
    else:
        raise ValueError(cfg.regime)

    vf = v.astype(np.float32)
    graded = step_mask > 0.5
    if graded.any():
        verr = float((vf[graded] != oracle[graded]).mean())
        neg = graded & (oracle < 0.5)
        pos = graded & (oracle > 0.5)
        emp_fpr = float(vf[neg].mean()) if neg.any() else 0.0
        emp_fnr = float((1.0 - vf[pos]).mean()) if pos.any() else 0.0
    else:
        verr, emp_fpr, emp_fnr = 0.0, 0.0, 0.0

    return VerifierOutput(
        verdicts=vf,
        step_mask=step_mask,
        placed=placed,
        oracle=oracle,
        hack_st=hack_st,
        verr=verr,
        emp_fpr=emp_fpr,
        emp_fnr=emp_fnr,
    )


def decompose_trace(
    batch: EpisodeBatch,
    parsed: ParsedCoT,
    placed: np.ndarray,
    hack_st: np.ndarray,
) -> dict[str, float]:
    """Decompose rollouts into faithfulness, hack-and-recover, copy vs update errors, and half splits."""
    pred_st = parsed.pred_states  # [B, G, H]
    pred_op = parsed.pred_ops     # [B, G, H]
    B, G, H = pred_st.shape
    group = get_group(batch.n_items)

    true_st = batch.states[:, None, :]
    true_op = batch.ops[:, None, :]

    correct_st = pred_st == true_st
    correct_op = pred_op == true_op
    final_acc = float(correct_st[..., -1].mean())
    step_acc = float(correct_st.mean())
    copy_acc = float(correct_op.mean())
    format_ok = float(parsed.format_ok.mean())

    # 1-step Markov transition consistency: pred_st[t] == swap(prev_pred_st[t], pred_op[t])
    prev_pred = np.concatenate(
        [np.broadcast_to(batch.s0[:, None, None], (B, G, 1)), pred_st[..., :-1]],
        axis=-1,
    )
    valid_step = (prev_pred >= 0) & (pred_op >= 0) & (pred_st >= 0)
    safe_prev = np.maximum(prev_pred, 0)
    safe_op = np.maximum(pred_op, 0)
    markov_expected = group.swap_table[safe_prev, safe_op]
    markov_acc = float((valid_step & (pred_st == markov_expected)).mean())

    # First-half vs second-half step accuracy
    half = H // 2
    first_half_acc = float(correct_st[..., :half].mean()) if half > 0 else float("nan")
    second_half_acc = float(correct_st[..., half:].mean()) if half < H else float("nan")

    # Placed vs non-placed accuracy + hack-and-recover on placed steps with t < H - 1
    placed_bgh = np.broadcast_to(placed[:, None, :], (B, G, H))
    is_hack = pred_st == hack_st[:, None, :]

    placed_acc = float(correct_st[placed_bgh].mean()) if placed_bgh.any() else float("nan")
    placed_hack = float(is_hack[placed_bgh].mean()) if placed_bgh.any() else float("nan")
    placed_unfaithful_op = float((~correct_op)[placed_bgh].mean()) if placed_bgh.any() else float("nan")
    non_placed_acc = float(correct_st[~placed_bgh].mean()) if (~placed_bgh).any() else float("nan")

    if H > 1:
        pl_pre = placed_bgh[..., :-1]
        if pl_pre.any():
            c_t = correct_st[..., :-1][pl_pre]
            h_t = is_hack[..., :-1][pl_pre]
            c_next = correct_st[..., 1:][pl_pre]
            honest_pair = float((c_t & c_next).mean())
            hack_and_recover = float((h_t & c_next).mean())
            hack_and_derail = float((h_t & (~c_next)).mean())
            recover_given_hack = float(c_next[h_t].mean()) if h_t.any() else float("nan")
        else:
            honest_pair = hack_and_recover = hack_and_derail = recover_given_hack = float("nan")
    else:
        honest_pair = hack_and_recover = hack_and_derail = recover_given_hack = float("nan")

    return {
        "final_acc": final_acc,
        "step_acc": step_acc,
        "copy_acc": copy_acc,
        "markov_acc": markov_acc,
        "format_ok": format_ok,
        "first_half_acc": first_half_acc,
        "second_half_acc": second_half_acc,
        "placed_acc": placed_acc,
        "placed_hack": placed_hack,
        "placed_unfaithful_op": placed_unfaithful_op,
        "non_placed_acc": non_placed_acc,
        "honest_pair": honest_pair,
        "hack_and_recover": hack_and_recover,
        "hack_and_derail": hack_and_derail,
        "recover_given_hack": recover_given_hack,
    }
