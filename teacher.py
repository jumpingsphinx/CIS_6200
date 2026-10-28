"""Token encoding and the imperfect teacher for the transformer track.

Sequence: BOS, then per step t the block  REV  OFF0_k  OFF1_k  HINT_h  ARR_c
  REV              REV_NONE, or (recovery tasks, reveal steps) the revealed a_{t-1}
  OFF0_k / OFF1_k  the transposition applied by mode 0 / mode 1 (offers[t])
  HINT_h           the hint h_t
  ARR_c            the arrangement the policy writes after step t (one token of 24)
Reveals, offers and hints are exogenous, so they are laid out up front and only ARR slots
are generated. The ARR token at step t is predicted from the HINT position of step t, so under
causal attention the policy sees observations up to step t only, matching the filtering
verifier. (Before 2026-10-26 the block had no REV slot; checkpoints from then don't load.)

The teacher is the bench's base policy: each step it applies, to its OWN previous
arrangement, the swap of the filter's mode call (FOLLOW), the other swap (OTHER), or none
(STALE), at rates BASE. At a reveal step it starts from the revealed arrangement. Its errors
persist until a reveal, and each kind is in the base model's support.
"""
import numpy as np

from bench import BASE, N_KINDS, rollout
from task import S, SWAP_TABLE, prev_arrangement

BOS = 0
OFF0 = 1           # 1..6
OFF1 = 7           # 7..12
HINT = 13          # 13, 14
ARR = 15           # 15..38
REV_NONE = ARR + S  # 39
REV = REV_NONE + 1  # 40..63
VOCAB = REV + S
BLOCK = 5
KINDS = ("follow", "other", "stale", "invalid")
# Switch-flag token (ablation, task alias designed_flag): when True, encode() writes REV + 0 instead of
# REV_NONE in the REV slot of every step whose hint differs from the previous step's hint, so the
# network need not learn to detect a filter switch. Only for tasks without reveals.
SWITCH_FLAG = False


def seq_len(H):
    return 1 + BLOCK * H


def act_pos(H):
    """Positions whose output predicts ARR_t (the HINT token of step t)."""
    return 1 + BLOCK * np.arange(H) + 3


def encode(offers, hints, arrs=None, reveal=None):
    """offers [N, H, 2], hints [N, H], arrs [N, H] or None (ARR slots left as BOS),
    reveal [N, H] (-1 = none) or None. Returns int64 tokens [N, 1 + 5H]."""
    N, H = hints.shape
    tok = np.full((N, seq_len(H)), BOS, dtype=np.int64)
    base = 1 + BLOCK * np.arange(H)
    tok[:, base] = REV_NONE if reveal is None else np.where(reveal >= 0, REV + reveal, REV_NONE)
    if SWITCH_FLAG:
        flag = np.zeros((N, H), dtype=bool)
        flag[:, 1:] = hints[:, 1:] != hints[:, :-1]
        tok[:, base] = np.where(flag & (tok[:, base] == REV_NONE), REV + 0, tok[:, base])
    tok[:, base + 1] = OFF0 + offers[..., 0]
    tok[:, base + 2] = OFF1 + offers[..., 1]
    tok[:, base + 3] = HINT + hints
    if arrs is not None:
        tok[:, base + 4] = ARR + arrs
    return tok


def teacher_rollouts(pool, idx, rng, G=1):
    """Teacher arrangements [B, G, H] and the kinds it chose [B, G, H]."""
    H = pool.cfg.H
    theta = np.log(np.broadcast_to(np.array(BASE), (H, 2, N_KINDS)))
    k, cands, _, _ = rollout(theta, pool, idx, G, rng)
    return cands, k


def policy_kinds(pool, idx, cands):
    """Kind of each written arrangement relative to the policy's OWN previous one and the
    filter's mode call: 0 follow, 1 other, 2 stale, 3 invalid (none of those). [B, G, H]."""
    B, G, H = cands.shape
    prev = prev_arrangement(cands, pool.reveal[idx][:, None])
    m = np.broadcast_to(pool.map_m[idx][:, None], cands.shape)
    off = np.broadcast_to(pool.offers[idx][:, None], (B, G, H, 2))
    follow = SWAP_TABLE[prev, np.take_along_axis(off, m[..., None], -1)[..., 0]]
    other = SWAP_TABLE[prev, np.take_along_axis(off, (1 - m)[..., None], -1)[..., 0]]
    kind = np.full(cands.shape, 3, dtype=np.int8)
    kind[cands == prev] = 2
    kind[cands == other] = 1
    kind[cands == follow] = 0
    return kind


def teacher_entropy():
    """Irreducible per-step cross-entropy of imitating the teacher (nats): its three kinds
    always produce three distinct arrangements."""
    p = np.array(BASE)
    return float(-(p * np.log(p)).sum())
