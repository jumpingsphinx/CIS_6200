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
from model import Policy, n_params
from task import TaskConfig
from teacher import ARR, HINT, VOCAB, act_pos, encode, policy_kinds, teacher_rollouts
from verifiers import make_pool


def test_causality():
    torch.manual_seed(0)
    m = Policy().eval()
    H = 8
    rng = np.random.default_rng(0)
    tok = torch.tensor(rng.integers(VOCAB, size=(4, 1 + 4 * H)))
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
    tok = encode(pool.offers[idx[:5]], pool.hints[idx[:5]], cands[:5, 0])
    pos = act_pos(8)
    assert np.all((tok[:, pos] >= HINT) & (tok[:, pos] < HINT + 2))
    assert np.array_equal(tok[:, pos + 1] - ARR, cands[:5, 0])
    kinds = policy_kinds(pool, idx, cands)
    assert np.array_equal(kinds, k), "kind classifier disagrees with the teacher's own labels"
    rates = np.bincount(kinds.ravel(), minlength=4) / kinds.size
    print("teacher kind rates (follow, other, stale, invalid):", np.round(rates, 3))
    assert np.allclose(rates[:3], BASE, atol=0.01) and rates[3] == 0


def test_size():
    n = n_params(Policy())
    print(f"params: {n / 1e6:.2f}M")
    assert 1e6 <= n <= 5e6


if __name__ == "__main__":
    test_causality()
    test_encoding_and_teacher_kinds()
    test_size()
    print("PASS")
