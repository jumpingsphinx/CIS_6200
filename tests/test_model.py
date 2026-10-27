"""Tests for teacher.py / model.py.

- causality: the ARR logits at step t do not move when anything after the step-t hint
  changes (later hints, offers, its own ARR_t and later outputs);
- encoding round-trips and action positions sit on HINT tokens;
- policy_kinds on teacher rollouts recovers the kinds the teacher actually chose
  (the generator's own labels are the independent reference), at rates ~ BASE;
- model size is in the 1-5M range.
"""
import numpy as np
import torch

from bench import BASE
from model import Policy, generate, n_params
from task import TaskConfig, task_config
from teacher import (ARR, BLOCK, HINT, REV, REV_NONE, VOCAB, act_pos, encode, policy_kinds,
                     seq_len, teacher_rollouts)
from verifiers import make_pool


def test_causality():
    torch.manual_seed(0)
    m = Policy().eval()
    H = 8
    rng = np.random.default_rng(0)
    tok = torch.tensor(rng.integers(VOCAB, size=(4, seq_len(H))))
    pos = act_pos(H)
    with torch.no_grad():
        base = m.arr_logits(tok, pos)
        for t in range(H):
            t2 = tok.clone()
            t2[:, pos[t] + 1:] = torch.tensor(rng.integers(VOCAB, size=t2[:, pos[t] + 1:].shape))
            assert torch.allclose(m.arr_logits(t2, pos)[:, :t + 1], base[:, :t + 1], atol=1e-5), t
            # and something after does change (the test can see a leak if there were one)
            if t < H - 1:
                assert not torch.allclose(m.arr_logits(t2, pos)[:, t + 1:], base[:, t + 1:])


def test_encoding_and_teacher_kinds():
    rng = np.random.default_rng(1)
    pool = make_pool(TaskConfig(H=8), 3000, rng)
    idx = np.arange(3000)
    cands, k = teacher_rollouts(pool, idx, rng, G=4)
    tok = encode(pool.offers[idx[:5]], pool.hints[idx[:5]], cands[:5, 0], pool.reveal[idx[:5]])
    pos = act_pos(8)
    assert np.all((tok[:, pos] >= HINT) & (tok[:, pos] < HINT + 2))
    assert np.array_equal(tok[:, pos + 1] - ARR, cands[:5, 0])
    assert np.all(tok[:, pos - 3] == REV_NONE)  # no reveals on this task
    # with reveals: the REV slot of a reveal step carries the revealed arrangement
    rpool = make_pool(task_config("designed_r4", 12), 20, rng)
    rtok = encode(rpool.offers, rpool.hints, reveal=rpool.reveal)
    rev_slot = 1 + BLOCK * np.arange(12)
    shown = rpool.reveal >= 0
    assert shown.any() and np.array_equal(rtok[:, rev_slot][shown] - REV, rpool.reveal[shown])
    assert np.all(rtok[:, rev_slot][~shown] == REV_NONE)
    # teacher kinds with reveals: follow / other / stale are measured from the revealed arrangement
    rc, rk = teacher_rollouts(rpool, np.arange(20), rng, G=4)
    assert np.array_equal(policy_kinds(rpool, np.arange(20), rc), rk)
    kinds = policy_kinds(pool, idx, cands)
    assert np.array_equal(kinds, k), "kind classifier disagrees with the teacher's own labels"
    rates = np.bincount(kinds.ravel(), minlength=4) / kinds.size
    print("teacher kind rates (follow, other, stale, invalid):", np.round(rates, 3))
    assert np.allclose(rates[:3], BASE, atol=0.01) and rates[3] == 0


def test_kv_cache_matches_full_forward():
    torch.manual_seed(1)
    m = Policy().eval()
    rng = np.random.default_rng(2)
    tok = torch.tensor(rng.integers(VOCAB, size=(6, seq_len(16))))
    with torch.no_grad():
        full = m(tok)
        out, past, s = [], None, 0
        for n in [3, 1, 4, 7, 2, 4, 5, 10, tok.shape[1] - 36]:  # uneven chunks, incl. generate()'s
            lg, past = m.forward_cached(tok[:, s:s + n], past)
            out.append(lg)
            s += n
        cached = torch.cat(out, 1)
    assert s == tok.shape[1]
    err = (cached - full).abs().max().item()
    print(f"kv cache vs full forward: max |diff| = {err:.1e}")
    assert err < 1e-4


def test_cached_generate_matches_uncached():
    """Same seed -> same samples as the old prefix-recompute loop."""
    torch.manual_seed(3)
    m = Policy().eval()
    with torch.no_grad():
        m.head.weight.mul_(4)  # spread but non-uniform, so samples are informative
    pool = make_pool(TaskConfig(H=8), 64, np.random.default_rng(4))
    _, arrs = generate(m, pool.offers, pool.hints, 8, torch.Generator().manual_seed(5))
    gen = torch.Generator().manual_seed(5)
    tok = torch.tensor(encode(pool.offers, pool.hints)).repeat_interleave(8, 0)
    pos = act_pos(8)
    with torch.no_grad():
        for t in range(8):
            lg = m.arr_logits(tok[:, :pos[t] + 1], [pos[t]])[:, 0]
            tok[:, pos[t] + 1] = ARR + torch.multinomial(torch.softmax(lg, -1), 1, generator=gen)[:, 0]
    ref = (tok[:, pos + 1] - ARR).view(64, 8, 8).numpy()
    same = np.mean(arrs == ref)
    print(f"cached vs uncached generation, same seed: {same:.4f} of actions identical")
    assert same > 0.999


def test_chunked_generate_matches_unchunked():
    """With sampling replaced by argmax, generation is deterministic, so chunking (rows
    written back to the right place, caches kept per chunk) cannot change the output."""
    from unittest import mock
    torch.manual_seed(6)
    m = Policy().eval()
    pool = make_pool(TaskConfig(H=8), 40, np.random.default_rng(7))
    greedy = lambda p, n, generator=None: p.argmax(-1, keepdim=True)
    with mock.patch("model.torch.multinomial", greedy):
        ta, a = generate(m, pool.offers, pool.hints, 8, chunk=10_000)
        tb, b = generate(m, pool.offers, pool.hints, 8, chunk=7)
    assert np.array_equal(a, b) and torch.equal(ta, tb)
    assert len(np.unique(a)) > 1  # not a degenerate constant output


def test_size():
    n = n_params(Policy())
    print(f"params: {n / 1e6:.2f}M")
    assert 1e6 <= n <= 5e6


if __name__ == "__main__":
    test_causality()
    test_encoding_and_teacher_kinds()
    test_kv_cache_matches_full_forward()
    test_cached_generate_matches_uncached()
    test_chunked_generate_matches_unchunked()
    test_size()
    print("PASS")
