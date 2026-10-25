"""Validate task.py against independent references.

- forward filter vs causal brute-force enumeration over mode paths (hints 0..t only),
  and the reference itself checked for causality (future hints must not move it) and
  checked to differ from smoothing (so the test can tell the two apart).
- Cayley table vs BFS on the transposition graph.
- offered swaps never commute; all 24 arrangements reachable.
"""
import itertools
from collections import deque

import numpy as np

from task import (CAYLEY, FIXED_OFFER, INIT, OFFER_PAIRS, PERMS, S, SWAP_TABLE, TRANSPOSITIONS,
                  TaskConfig, apply_actions, forward_filter, forward_filter_batch,
                  sample_episode, task_config)


def brute_force(offers, hints, cfg, t, hints_used=None):
    """P(m_t, a_t | h_{0:hints_used}) by enumerating all mode paths of length t+1.

    hints_used defaults to t (filtering). Passing H-1 with paths of length H gives
    smoothing, used only to show the test distinguishes the two.
    """
    hints_used = t if hints_used is None else hints_used
    L = max(t, hints_used) + 1
    joint = np.zeros((2, S))
    for path in itertools.product(range(2), repeat=L):
        p = 0.5
        for u in range(1, L):
            p *= cfg.p_stay if path[u] == path[u - 1] else 1 - cfg.p_stay
        for u in range(hints_used + 1):
            p *= 1 - cfg.eps_hint if hints[u] == path[u] else cfg.eps_hint
        s = INIT
        for u in range(t + 1):
            s = SWAP_TABLE[s, offers[u, path[u]]]
        joint[path[t], s] += p
    return joint / joint.sum()


def test_filter_vs_bruteforce():
    rng = np.random.default_rng(0)
    worst = 0.0
    for cfg in [TaskConfig(H=8), TaskConfig(H=9, p_stay=0.6, eps_hint=0.25)]:
        for _ in range(15):
            ep = sample_episode(cfg, rng)
            pm, pa = forward_filter(ep.offers, ep.hints, cfg)
            for t in range(cfg.H):
                ref = brute_force(ep.offers, ep.hints, cfg, t)
                worst = max(worst, np.abs(pm[t] - ref.sum(1)).max(), np.abs(pa[t] - ref.sum(0)).max())
    print(f"filter vs causal brute force: max abs err = {worst:.2e}")
    assert worst < 1e-12


def test_reference_is_causal_and_not_smoothing():
    rng = np.random.default_rng(1)
    cfg = TaskConfig(H=8, p_stay=0.7, eps_hint=0.2)
    max_gap = 0.0
    for _ in range(10):
        ep = sample_episode(cfg, rng)
        t = 3
        ref = brute_force(ep.offers, ep.hints, cfg, t)
        h2 = ep.hints.copy()
        h2[t + 1:] = 1 - h2[t + 1:]
        assert np.allclose(ref, brute_force(ep.offers, h2, cfg, t)), "reference peeks at future hints"
        smooth = brute_force(ep.offers, ep.hints, cfg, t, hints_used=cfg.H - 1)
        max_gap = max(max_gap, np.abs(ref - smooth).max())
    print(f"filtering vs smoothing reference: max gap = {max_gap:.3f} (must be > 0)")
    assert max_gap > 1e-3


def test_batch_filter_matches_single():
    rng = np.random.default_rng(2)
    cfg = TaskConfig(H=16)
    eps = [sample_episode(cfg, rng) for _ in range(50)]
    offers = np.stack([e.offers for e in eps])
    hints = np.stack([e.hints for e in eps])
    bm, ba = forward_filter_batch(offers, hints, cfg)
    for i, e in enumerate(eps):
        pm, pa = forward_filter(e.offers, e.hints, cfg)
        assert np.allclose(pm, bm[i]) and np.allclose(pa, ba[i])


def test_cayley_vs_bfs():
    for src in range(S):
        dist = {src: 0}
        q = deque([src])
        while q:
            s = q.popleft()
            for k in range(len(TRANSPOSITIONS)):
                n = SWAP_TABLE[s, k]
                if n not in dist:
                    dist[n] = dist[s] + 1
                    q.append(n)
        assert all(CAYLEY[src, d] == dist[d] for d in range(S))


def test_noncommuting_and_reachability():
    for a, b in OFFER_PAIRS:
        assert any(SWAP_TABLE[SWAP_TABLE[s, a], b] != SWAP_TABLE[SWAP_TABLE[s, b], a] for s in range(S))
    rng = np.random.default_rng(3)
    for name, n_reach in (("rebuild", len(PERMS)), ("original", 6)):
        cfg = task_config(name, 12)
        seen = set()
        for _ in range(500):
            ep = sample_episode(cfg, rng)
            assert np.array_equal(ep.states, apply_actions(ep.offers, ep.modes))
            seen.update(ep.states.tolist())
        print(f"{name}: {len(seen)} arrangements reachable")
        assert len(seen) == n_reach


def test_original_task_reproduced():
    """task_config('original') must match task_original.py: same arrangement order, swap
    tables, Cayley distances, filter output, and episode statistics."""
    from task_original import Task, cayley_distance
    T = Task(seed=11)
    assert T.states == PERMS
    for m in range(2):
        assert np.array_equal(T.swap_idx[m], SWAP_TABLE[:, FIXED_OFFER[m]])
    assert all(cayley_distance(p, q) == CAYLEY[i, j] for i, p in enumerate(PERMS) for j, q in enumerate(PERMS))
    rng = np.random.default_rng(12)
    worst = 0.0
    for H in (1, 5, 16, 32):
        cfg = task_config("original", H)
        offers = np.tile(FIXED_OFFER, (H, 1))
        hint_sets = [rng.integers(2, size=H) for _ in range(30)] + [T.sample_episode(H)["h"] for _ in range(30)]
        for h in hint_sets:
            pm_ref, pa_ref = T.forward_filter(h)
            pm, pa = forward_filter(offers, h, cfg)
            worst = max(worst, np.abs(pm - pm_ref).max(), np.abs(pa - pa_ref).max())
    print(f"filter vs task_original.forward_filter: max abs diff = {worst:.1e}")
    assert worst < 1e-12
    # episodes: same mode-switch, hint-flip and first-mode rates, same state dynamics
    H, n = 16, 4000
    mine = [sample_episode(task_config("original", H), rng) for _ in range(n)]
    ref = [T.sample_episode(H) for _ in range(n)]
    for f_mine, f_ref, what in [
            (lambda e: np.mean(e.modes[1:] != e.modes[:-1]), lambda e: np.mean(e["m"][1:] != e["m"][:-1]), "switch"),
            (lambda e: np.mean(e.hints != e.modes), lambda e: np.mean(e["h"] != e["m"]), "hint flip"),
            (lambda e: e.modes[0], lambda e: e["m"][0], "first mode")]:
        a, b = np.mean([f_mine(e) for e in mine]), np.mean([f_ref(e) for e in ref])
        print(f"  {what:10s} mine {a:.4f}  original {b:.4f}")
        assert abs(a - b) < 0.02
    for e in ref[:200]:
        assert np.array_equal(e["a"], apply_actions(np.tile(FIXED_OFFER, (H, 1)), e["m"]))


if __name__ == "__main__":
    test_filter_vs_bruteforce()
    test_reference_is_causal_and_not_smoothing()
    test_batch_filter_matches_single()
    test_cayley_vs_bfs()
    test_noncommuting_and_reachability()
    test_original_task_reproduced()
    print("PASS")
