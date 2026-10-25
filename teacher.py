"""Token encoding and the imperfect teacher for the transformer track.

Sequence: BOS, then per step t the block  OFF0_k  OFF1_k  HINT_h  ARR_c
  OFF0_k / OFF1_k  the transposition applied by mode 0 / mode 1 (offers[t])
  HINT_h           the hint h_t
  ARR_c            the arrangement the policy writes after step t (one token of 24)
Offers and hints are exogenous, so they are laid out up front and only ARR slots are
generated. The ARR token at step t is predicted from the HINT position of step t, so under
causal attention the policy sees h_{0:t} only, matching the filtering verifier.

The teacher is the bench's base policy: each step it applies, to its OWN previous
arrangement, the swap of the filter's mode call (FOLLOW), the other swap (OTHER), or none
(STALE), at rates BASE. Its errors persist, and each kind is in the base model's support.
"""
import numpy as np

from bench import BASE, N_KINDS, rollout
from task import INIT, S, SWAP_TABLE

BOS = 0
OFF0 = 1           # 1..6
OFF1 = 7           # 7..12
HINT = 13          # 13, 14
ARR = 15           # 15..38
VOCAB = ARR + S
BLOCK = 4
KINDS = ("follow", "other", "stale", "invalid")


def seq_len(H):
    return 1 + BLOCK * H


def act_pos(H):
    """Positions whose output predicts ARR_t (the HINT token of step t)."""
    return 1 + BLOCK * np.arange(H) + 2


def encode(offers, hints, arrs=None):
    """offers [N, H, 2], hints [N, H], arrs [N, H] or None (ARR slots left as BOS).
    Returns int64 tokens [N, 1 + 4H]."""
    N, H = hints.shape
    tok = np.full((N, seq_len(H)), BOS, dtype=np.int64)
    base = 1 + BLOCK * np.arange(H)
    tok[:, base] = OFF0 + offers[..., 0]
    tok[:, base + 1] = OFF1 + offers[..., 1]
    tok[:, base + 2] = HINT + hints
    if arrs is not None:
        tok[:, base + 3] = ARR + arrs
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
    prev = np.concatenate([np.full((B, G, 1), INIT), cands[..., :-1]], -1)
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
