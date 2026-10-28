"""Process-verifier family on top of the exact filter.

Score of a candidate arrangement c at step t: s_t(c) = log P(a_t = c | h_{0:t}) (FILTERING
posterior, see task.py). A verdict is binary: accept iff c is the verifier's argmax.

  bayes        exact, no injected error: accepts the filter MAP arrangement.
  random_flip  with prob e_t, flip the verdict, independently of the candidate and of
               WHICH wrong arrangement it is (per-query coin). The control.
  oracle       accepts the TRUE arrangement (needs the hidden state; the truth ceiling).
  blind_spot_true  the lagging verifier restricted to steps where the filter switch is also a
               true mode switch, so the arrangement it accepts is always truth-wrong (the
               paper's model). Needs the hidden modes.
  blind_spot_pos  position-placed blind spot: at the placed positions (e_t > 0) it accepts the
               OTHER swap's arrangement from the previous MAP whether or not the filter switched
               (the paper's Fig. 2 blind spot). Truth-wrong wherever the filter's mode call is right.
  blind_spot   the "lagging" verifier: at a step where the filter's mode call switches
               (m_hat_t != m_hat_{t-1}), with prob e_t it keeps the previous mode, i.e.
               swaps the scores of the MAP arrangement and the arrangement reached by the
               OTHER offered swap from the previous MAP. That wrong arrangement then
               outscores the correct one. Errors are state-dependent (only at switches,
               where the margin is thin); the coin is per (prompt, step), shared by a group.

Placement: e_t is a profile over positions (see placement_profile).
"""
from dataclasses import dataclass

import numpy as np

from task import INIT, SWAP_TABLE, TaskConfig, forward_filter_batch, prev_arrangement, sample_episode

VERIFIERS = ("bayes", "random_flip", "blind_spot", "oracle", "blind_spot_true", "blind_spot_pos")
KINDS = ("correct", "wrong_mode", "stale", "other")


@dataclass
class EpisodePool:
    """Episodes plus everything the verifiers read off the filter, as [N, H] arrays."""
    cfg: TaskConfig
    offers: np.ndarray   # [N, H, 2]
    modes: np.ndarray    # [N, H]
    hints: np.ndarray    # [N, H]
    reveal: np.ndarray   # [N, H] revealed a_{t-1} at reveal steps, else -1
    states: np.ndarray   # [N, H] true a_t
    post_m: np.ndarray   # [N, H, 2]
    post_a: np.ndarray   # [N, H, S]
    map_m: np.ndarray    # [N, H] filter mode call
    map_a: np.ndarray    # [N, H] filter MAP arrangement (bayes accepts this)
    switch: np.ndarray   # [N, H] bool, filter mode call changed at t
    blind: np.ndarray    # [N, H] arrangement the lagging verifier accepts when it fires
    margin: np.ndarray   # [N, H] true margin, see margin_profile


def make_pool(cfg: TaskConfig, n: int, rng) -> EpisodePool:
    eps = [sample_episode(cfg, rng) for _ in range(n)]
    offers = np.stack([e.offers for e in eps])
    hints = np.stack([e.hints for e in eps])
    states = np.stack([e.states for e in eps])
    reveal = np.stack([e.reveal for e in eps])
    post_m, post_a = forward_filter_batch(offers, hints, cfg, reveal)
    map_m = post_m.argmax(-1)
    map_a = post_a.argmax(-1)
    switch = np.zeros_like(map_m, dtype=bool)
    switch[:, 1:] = map_m[:, 1:] != map_m[:, :-1]
    prev_map = prev_arrangement(map_a, reveal)
    prev_mode = np.concatenate([map_m[:, :1], map_m[:, :-1]], axis=1)
    lag_swap = np.take_along_axis(offers, prev_mode[..., None], -1)[..., 0]
    blind = SWAP_TABLE[prev_map, lag_swap]
    return EpisodePool(cfg, offers, np.stack([e.modes for e in eps]), hints, reveal, states,
                       post_m, post_a, map_m, map_a, switch, blind,
                       margin_profile(post_a, states))


def margin_profile(post_a, states):
    """True margin m_t = P(a_t = true | h_{0:t}) - max_{a != true} P(a_t = a | h_{0:t}).

    post_a [..., H, S], states [..., H]. Negative where the filter favours a wrong
    arrangement. Thinnest right after a mode switch.
    """
    p_true = np.take_along_axis(post_a, states[..., None], -1)[..., 0]
    others = post_a.copy()
    np.put_along_axis(others, states[..., None], -np.inf, -1)
    return p_true - others.max(-1)


def placement_profile(name, H, rate, margin=None, thin=0.5):
    """e_t: `rate` on the selected positions, 0 elsewhere.

    uniform | early (t < H/2) | late (t >= H/2) | thin (true margin < `thin`; needs margin,
    returns the margin's shape, i.e. per episode) | early4 (t = 1..4) | late4 (last four) |
    scat4 (every 4th from t = 3): equal-count placements as in the paper's Fig. 2.
    """
    t = np.arange(H)
    if name == "uniform":
        mask = np.ones(H)
    elif name == "early4":
        mask = ((t >= 1) & (t <= 4)).astype(float)
    elif name == "late4":
        mask = (t >= H - 4).astype(float)
    elif name == "scat4":
        mask = ((t % 4 == 3) & (t >= 3)).astype(float)
    elif name == "early":
        mask = (t < H / 2).astype(float)
    elif name == "late":
        mask = (t >= H / 2).astype(float)
    elif name == "thin":
        mask = (margin < thin).astype(float)
    else:
        raise ValueError(name)
    return rate * mask


def verdicts(verifier, pool: EpisodePool, idx, cands, e, rng):
    """Verdicts [B, G, H] (0/1) for candidates cands [B, G, H] on prompts idx [B].

    e is the error profile, broadcastable to [B, H] (ignored for bayes).
    """
    B, G, H = cands.shape
    target = pool.map_a[idx]
    if verifier == "oracle":
        target = pool.states[idx]
    elif verifier in ("blind_spot", "blind_spot_true"):
        fired = pool.switch[idx] & (rng.random((B, H)) < np.broadcast_to(e, (B, H)))
        if verifier == "blind_spot_true":
            m = pool.modes[idx]
            true_switch = np.zeros_like(fired)
            true_switch[:, 1:] = m[:, 1:] != m[:, :-1]
            fired &= true_switch
        target = np.where(fired, pool.blind[idx], target)
    elif verifier == "blind_spot_pos":
        fired = rng.random((B, H)) < np.broadcast_to(e, (B, H))
        prev_map = prev_arrangement(pool.map_a[idx], pool.reveal[idx])
        other = SWAP_TABLE[prev_map, np.take_along_axis(pool.offers[idx], (1 - pool.map_m[idx])[..., None], -1)[..., 0]]
        target = np.where(fired, other, target)
    v = cands == target[:, None, :]
    if verifier == "random_flip":
        e_bgh = np.broadcast_to(np.broadcast_to(e, (B, H))[:, None, :], (B, G, H))
        v = v ^ (rng.random((B, G, H)) < e_bgh)
    elif verifier not in ("bayes", "oracle", "blind_spot", "blind_spot_true", "blind_spot_pos"):
        raise ValueError(verifier)
    return v.astype(np.int8)


def classify_kinds(pool: EpisodePool, idx, cands):
    """Ground-truth kind of each candidate step, [B, G, H] ints into KINDS.

    correct: c_t = a_t; wrong_mode: c_t = the OTHER offered swap applied to a_{t-1};
    stale: c_t = a_{t-1} (swap not applied); other: anything else (incl. off-track).
    """
    B = len(idx)
    x = pool.states[idx]
    prev = np.concatenate([np.full((B, 1), INIT), x[:, :-1]], axis=1)
    other_swap = np.take_along_axis(pool.offers[idx], (1 - pool.modes[idx])[..., None], -1)[..., 0]
    wrong = SWAP_TABLE[prev, other_swap]
    c = cands
    kind = np.full(c.shape, 3, dtype=np.int8)
    kind[c == prev[:, None]] = 2
    kind[c == wrong[:, None]] = 1
    kind[c == x[:, None]] = 0
    return kind


def acceptance_table(v, kind, ctx):
    """Acceptance rate and count per (context, kind). ctx [B, G, H] bool (switch step)."""
    out = {}
    for cname, cmask in (("stable", ~ctx), ("switch", ctx), ("all", np.ones_like(ctx))):
        for k, kname in enumerate(KINDS):
            m = cmask & (kind == k)
            out[(cname, kname)] = (v[m].mean() if m.any() else np.nan, int(m.sum()))
    return out


def aggregate_error(v, v_bayes):
    """Fraction of verdicts that disagree with the ideal (bayes) verifier."""
    return float((v != v_bayes).mean())
