"""Toy state-tracking task + exact Bayes verifier (forward filter).

World: 4 items in a permutation. At each step t = 0..H-1 two position-swaps that share
exactly one position (so they do NOT commute) are on offer. A hidden 2-state Markov mode
m_t picks which one is applied to the true arrangement. A hint h_t reports m_t, flipped
w.p. eps_hint. Offers and hints are observed; modes and arrangements are hidden.

Task variants (TASKS):
  designed  the paper's task, chosen on purpose (2026-10-26): a fresh random overlapping
            pair each step (all 24 arrangements reachable, so going off track is
            near-permanent: an off-track rollout re-meets the truth by chance ~1/24 per step),
            stay 0.93, hint noise 0.04. Every hint decides the mode call; the true margin is
            thin but positive right after a switch (~0.15) and thick otherwise (~0.76); the
            filter's MAP success is ~0.86 / 0.77 / 0.66 / 0.45 at H = 8 / 16 / 32 / 64. Default.
  designed_r8 / _r4 / _r2
            the same with controlled recovery: before acting at step t (t = r, 2r, ...) the
            true arrangement after step t-1 is revealed; the agent's move starts from it, and
            the filter conditions on it. Off track lasts at most r steps.
  original  the task of task_original.py: the same two swaps (0,1) and (1,2) every step,
            stay 0.8, hint noise 0.2. One hint's evidence (0.8 : 0.2) exactly balances
            the prior odds of staying (0.8 : 0.2), so the filter's mode call depends on
            the hint history and its margins are thin after a switch. Only the 6
            arrangements of S_3 on positions 0-2 are reachable. Default.
  sw_slow / sw_fast / sw_fast_clean
            the switch-count test (2026-10-27): the designed task with only the rate of the
            filter's mode-call switches changed, at a fixed H. Filter switches per episode:
            designed ~0.9 at H=8 and ~2.1 at H=16. sw_slow (stay 0.967, noise 0.019) gives ~1.0
            at H=16; sw_fast (stay 0.84, noise 0.10) ~2.0 at H=8. Both keep designed's share of
            switches that are false alarms (~0.53) and the latest-hint mode call; sw_fast thins
            the margin at switches (0.05 vs 0.16), so sw_fast_clean (stay 0.75, noise 0.04) gets
            ~2.0 at H=8 with thicker margins (0.49) and fewer false alarms (0.20) instead.
  rebuild   reconstructed before the original was available: a fresh random overlapping
            pair each step (all 24 arrangements reachable), stay 0.85, hint noise 0.05.
            Every single hint decides the mode call. Results in results/rebuild/.
tests/test_task.py checks that `original` reproduces tests/task_original.py's filter exactly, and checks the
filter with reveals against brute force.

Arrangements are indices into PERMS; a_t is the arrangement AFTER step t's swap,
starting from INIT (identity) before step 0.
"""
import itertools
from dataclasses import dataclass

import numpy as np

N_ITEMS = 4
PERMS = list(itertools.permutations(range(N_ITEMS)))
PERM_INDEX = {p: i for i, p in enumerate(PERMS)}
S = len(PERMS)
INIT = PERM_INDEX[tuple(range(N_ITEMS))]

TRANSPOSITIONS = list(itertools.combinations(range(N_ITEMS), 2))  # 6 position swaps


def _swap(p, ij):
    i, j = ij
    q = list(p)
    q[i], q[j] = q[j], q[i]
    return tuple(q)


# SWAP_TABLE[s, k]: arrangement s after swapping the positions in TRANSPOSITIONS[k].
SWAP_TABLE = np.array([[PERM_INDEX[_swap(p, ij)] for ij in TRANSPOSITIONS] for p in PERMS])

# Unordered pairs of transpositions sharing exactly one position (12 of them).
OFFER_PAIRS = [(a, b) for a, b in itertools.combinations(range(len(TRANSPOSITIONS)), 2)
               if len(set(TRANSPOSITIONS[a]) & set(TRANSPOSITIONS[b])) == 1]


def _cycles(p):
    seen, c = set(), 0
    for i in range(len(p)):
        if i not in seen:
            c += 1
            while i not in seen:
                seen.add(i)
                i = p[i]
    return c


def _cayley(p, q):
    # Minimum number of transpositions turning p into q: n - #cycles(p^-1 q).
    pinv = np.argsort(p)
    return N_ITEMS - _cycles(tuple(pinv[list(q)]))


CAYLEY = np.array([[_cayley(p, q) for q in PERMS] for p in PERMS])


# The original task's two swaps, (0,1) for mode 0 and (1,2) for mode 1.
FIXED_OFFER = (TRANSPOSITIONS.index((0, 1)), TRANSPOSITIONS.index((1, 2)))


@dataclass
class TaskConfig:
    H: int = 8
    p_stay: float = 0.93
    eps_hint: float = 0.04
    offers: str = "random"  # "random" (fresh pair per step) or "fixed" (FIXED_OFFER every step)
    reveal_every: int = 0   # r > 0: true a_{t-1} revealed before acting at t = r, 2r, ...


_DESIGNED = dict(p_stay=0.93, eps_hint=0.04, offers="random")
TASKS = {"designed": dict(_DESIGNED, reveal_every=0),
         "designed_r8": dict(_DESIGNED, reveal_every=8),
         "designed_r4": dict(_DESIGNED, reveal_every=4),
         "designed_r2": dict(_DESIGNED, reveal_every=2),
         "original": dict(p_stay=0.8, eps_hint=0.2, offers="fixed", reveal_every=0),
         "sw_slow": dict(p_stay=0.967, eps_hint=0.019, offers="random", reveal_every=0),
         "sw_fast": dict(p_stay=0.84, eps_hint=0.10, offers="random", reveal_every=0),
         "sw_fast_clean": dict(p_stay=0.75, eps_hint=0.04, offers="random", reveal_every=0),
         "rebuild": dict(p_stay=0.85, eps_hint=0.05, offers="random", reveal_every=0)}


# Aliases: the same task under another name, so a variant of the LEARNER (teacher kind rates, the
# switch-flag token) gets its own checkpoints/<alias>/ and results/<alias>/ folders.
#   designed_r1     recovery every step (the paper's Fig. 2b/d)
#   designed_flag   designed, with the switch-flag token in the REV slot (teacher.SWITCH_FLAG)
#   designed_pb02 / _pb05 / _pb20   designed, teacher OTHER rate 0.02 / 0.05 / 0.20 (bench BASE unchanged)
ALIASES = {"designed_r1": dict(_DESIGNED, reveal_every=1),
           "designed_flag": TASKS["designed"], "designed_pb02": TASKS["designed"],
           "designed_pb05": TASKS["designed"], "designed_pb20": TASKS["designed"]}
TEACHER_BASE = {"designed_pb02": (0.88, 0.02, 0.10), "designed_pb05": (0.85, 0.05, 0.10),
                "designed_pb20": (0.70, 0.20, 0.10)}


def task_config(name, H):
    return TaskConfig(H=H, **(TASKS[name] if name in TASKS else ALIASES[name]))


@dataclass
class Episode:
    offers: np.ndarray  # [H, 2] transposition ids; offers[t, m] is the swap mode m applies
    modes: np.ndarray   # [H] hidden mode m_t
    hints: np.ndarray   # [H] observed hint h_t
    states: np.ndarray  # [H] true arrangement a_t after step t
    reveal: np.ndarray  # [H] true a_{t-1} shown before acting at t, or -1 (no reveal)


def sample_episode(cfg: TaskConfig, rng) -> Episode:
    H = cfg.H
    if getattr(cfg, "offers", "random") == "fixed":  # configs pickled before `offers` were random
        offers = np.tile(FIXED_OFFER, (H, 1))
    else:
        pairs = np.array(OFFER_PAIRS)[rng.integers(len(OFFER_PAIRS), size=H)]
        flip_order = rng.random(H) < 0.5
        offers = np.where(flip_order[:, None], pairs[:, ::-1], pairs)
    modes = np.empty(H, dtype=int)
    modes[0] = rng.integers(2)
    for t in range(1, H):
        modes[t] = modes[t - 1] if rng.random() < cfg.p_stay else 1 - modes[t - 1]
    hints = np.where(rng.random(H) < cfg.eps_hint, 1 - modes, modes)
    states = apply_actions(offers, modes)
    reveal = np.full(H, -1)
    r = getattr(cfg, "reveal_every", 0)
    if r:
        reveal[r::r] = states[r - 1:H - 1:r]
    return Episode(offers, modes, hints, states, reveal)


def apply_actions(offers, actions, init=INIT, resync=None):
    """Arrangements produced by a sequence of actions; works batched over leading dims.

    offers [..., H, 2], actions [..., H] with 0/1 = apply offered swap 0/1, 2 = no-op.
    resync [..., H] (broadcastable; -1 = none): at a reveal step the move starts from the
    revealed arrangement instead of the previous one. Returns [..., H] arrangement indices.
    """
    actions = np.asarray(actions)
    cur = np.full(actions.shape[:-1], init, dtype=int)
    out = np.empty(actions.shape, dtype=int)
    if resync is not None:
        resync = np.broadcast_to(resync, actions.shape)
    for t in range(actions.shape[-1]):
        if resync is not None:
            cur = np.where(resync[..., t] >= 0, resync[..., t], cur)
        a = actions[..., t]
        k = np.take_along_axis(offers[..., t, :], np.minimum(a, 1)[..., None], -1)[..., 0]
        cur = np.where(a == 2, cur, SWAP_TABLE[cur, k])
        out[..., t] = cur
    return out


def prev_arrangement(arrs, reveal=None):
    """The arrangement each step's move starts from: INIT at t=0, else the previous one,
    or the revealed one at reveal steps. arrs [..., H]; reveal broadcastable to it."""
    prev = np.concatenate([np.full(arrs.shape[:-1] + (1,), INIT), arrs[..., :-1]], -1)
    return prev if reveal is None else np.where(reveal >= 0, reveal, prev)


def _transition(cfg):
    p = cfg.p_stay
    return np.array([[p, 1 - p], [1 - p, p]])


def _hint_lik(cfg, h):
    # [..., 2]: P(h | m) for m = 0, 1.
    e = cfg.eps_hint
    return np.where(np.arange(2) == np.asarray(h)[..., None], 1 - e, e)


def forward_filter(offers, hints, cfg: TaskConfig, reveal=None):
    """Exact FILTERING posterior (observations up to t only), single episode.

    Returns post_m [H, 2] = P(m_t | obs_{0:t}) and post_a [H, S] = P(a_t | obs_{0:t}), where
    obs_t is the hint h_t and, at reveal steps, the revealed a_{t-1}. Recursion over the
    joint (m_t, a_t): 48 states.
    """
    pm, pa = forward_filter_batch(offers[None], hints[None], cfg,
                                  None if reveal is None else np.asarray(reveal)[None])
    return pm[0], pa[0]


def forward_filter_batch(offers, hints, cfg: TaskConfig, reveal=None):
    """forward_filter vectorized over episodes: offers [N, H, 2], hints [N, H],
    reveal [N, H] (-1 = none) or None."""
    N, H = hints.shape
    T = _transition(cfg)
    lik = _hint_lik(cfg, hints)  # [N, H, 2]
    post_m = np.empty((N, H, 2))
    post_a = np.empty((N, H, S))
    n = np.arange(N)[:, None]
    # prior over (m_{-1}, a_{-1}) collapsed: a_{-1} = INIT, P(m_0) uniform.
    joint = np.zeros((N, 2, S))
    for t in range(H):
        if t == 0:
            mix = np.zeros((N, 2, S))
            mix[:, :, INIT] = 0.5
        else:
            if reveal is not None:  # condition on the revealed a_{t-1}
                shown = reveal[:, t] >= 0
                keep = np.where(shown[:, None], np.arange(S) == reveal[:, t, None], True)
                joint = joint * keep[:, None, :]
                joint /= joint.sum(axis=(1, 2), keepdims=True)
            mix = np.einsum('ij,nis->njs', T, joint)  # predicted mode, pre-swap arrangement
        pred = np.empty_like(mix)
        for m in range(2):
            # swaps are involutions: P(a_t = s') = mix[SWAP(s', k)]
            pred[:, m, :] = mix[n, m, SWAP_TABLE[:, offers[:, t, m]].T]
        joint = pred * lik[:, t, :, None]
        joint /= joint.sum(axis=(1, 2), keepdims=True)
        post_m[:, t] = joint.sum(2)
        post_a[:, t] = joint.sum(1)
    return post_m, post_a
