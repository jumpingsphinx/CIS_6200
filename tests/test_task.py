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
                  prev_arrangement, sample_episode, task_config)


def brute_force(offers, hints, cfg, t, hints_used=None, reveal=None):
    """P(m_t, a_t | h_{0:hints_used}, reveals at steps <= t) by enumerating mode paths.

    A reveal at step u (reveal[u] >= 0) shows the arrangement after step u-1; a path that
    does not pass through it gets weight 0.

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
            if reveal is not None and reveal[u] >= 0 and s != reveal[u]:
                p = 0.0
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


def test_filter_with_reveals_vs_bruteforce():
    rng = np.random.default_rng(13)
    worst, n_checked = 0.0, 0
    for name in ("designed_r2", "designed_r4"):
        cfg = task_config(name, 9)
        for _ in range(15):
            ep = sample_episode(cfg, rng)
            pm, pa = forward_filter(ep.offers, ep.hints, cfg, ep.reveal)
            for t in range(cfg.H):
                ref = brute_force(ep.offers, ep.hints, cfg, t, reveal=ep.reveal)
                worst = max(worst, np.abs(pm[t] - ref.sum(1)).max(), np.abs(pa[t] - ref.sum(0)).max())
                n_checked += 1
            # causality: reveals after t cannot move the posterior at t
            t = 3
            later = ep.reveal.copy()
            later[t + 1:] = -1
            assert np.allclose(forward_filter(ep.offers, ep.hints, cfg, later)[1][t], pa[t])
            # and a reveal does move it (the test can see the observation being used)
            none = np.full(cfg.H, -1)
            assert not np.allclose(forward_filter(ep.offers, ep.hints, cfg, none)[1][-1], pa[-1])
    print(f"filter with reveals vs causal brute force: max abs err = {worst:.2e} ({n_checked} posteriors)")
    assert worst < 1e-12


def test_reveal_dynamics():
    rng = np.random.default_rng(14)
    for r in (2, 4, 8):
        cfg = task_config(f"designed_r{r}", 17)
        ep = sample_episode(cfg, rng)
        assert np.array_equal(np.flatnonzero(ep.reveal >= 0), np.arange(r, 17, r))
        assert np.array_equal(ep.reveal[r::r], ep.states[r - 1:16:r])
        assert np.array_equal(apply_actions(ep.offers, ep.modes, resync=ep.reveal), ep.states)
        # an agent that is wrong everywhere is back on track right after each reveal
        wrong = apply_actions(ep.offers, 1 - ep.modes, resync=ep.reveal)
        prev = prev_arrangement(wrong, ep.reveal)
        assert np.array_equal(prev[r::r], ep.states[r - 1:16:r])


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
    for name, n_reach in (("designed", len(PERMS)), ("rebuild", len(PERMS)), ("original", 6)):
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
    from tests.task_original import Task, cayley_distance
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


def test_switch_count_variants():
    """The switch-count test's tasks: filter switches per episode at the H they are run at,
    the false-alarm share, and the mode call staying the latest hint."""
    rng = np.random.default_rng(3)
    want = {("designed", 8): (0.92, 0.50), ("designed", 16): (2.06, 0.53),
            ("sw_slow", 16): (1.02, 0.53), ("sw_fast", 8): (1.99, 0.53), ("sw_fast_clean", 8): (2.02, 0.20)}
    for (name, H), (n_sw, fa) in want.items():
        cfg = task_config(name, H)
        eps = [sample_episode(cfg, rng) for _ in range(4000)]
        offers = np.stack([e.offers for e in eps])
        hints = np.stack([e.hints for e in eps])
        modes = np.stack([e.modes for e in eps])
        pm, _ = forward_filter_batch(offers, hints, cfg)
        call = pm.argmax(-1)
        sw = call[:, 1:] != call[:, :-1]
        false = sw & (modes[:, 1:] == modes[:, :-1])
        print(f"  {name:14s} H={H:2d}: switches/episode {sw.sum(1).mean():.2f}, false alarms {false.sum() / sw.sum():.2f}")
        assert np.array_equal(call, hints)
        assert abs(sw.sum(1).mean() - n_sw) < 0.08 and abs(false.sum() / sw.sum() - fa) < 0.04


if __name__ == "__main__":
    test_filter_vs_bruteforce()
    test_filter_with_reveals_vs_bruteforce()
    test_reveal_dynamics()
    test_reference_is_causal_and_not_smoothing()
    test_batch_filter_matches_single()
    test_cayley_vs_bfs()
    test_noncommuting_and_reachability()
    test_original_task_reproduced()
    test_switch_count_variants()
    print("PASS")
