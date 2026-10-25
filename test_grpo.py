"""Tests for the GRPO machinery (small untrained model; no checkpoint needed).

- the update scores exactly the distribution generate() sampled from: full-sequence
  logits at action t == the prefix-only logits used while generating;
- sampling frequencies match the softmax (total variation);
- rollouts are laid out b-major (row b*G+g), matching advantages() [B, G, H];
- KL to a frozen copy is 0 and the first PPO ratio is 1;
- one step with A=+1 on a chosen arrangement raises its log-prob.
"""
import copy

import numpy as np
import torch

from grpo import action_logp
from model import ModelConfig, Policy, generate
from task import S, TaskConfig
from teacher import ARR, act_pos
from verifiers import make_pool

SMALL = ModelConfig(d_model=32, n_layer=2, n_head=2, d_mlp=64)


def setup(H=6, B=3, G=5, seed=0):
    torch.manual_seed(seed)
    pool = make_pool(TaskConfig(H=H), B, np.random.default_rng(seed))
    m = Policy(SMALL).eval()
    gen = torch.Generator().manual_seed(seed)
    tok, arrs = generate(m, pool.offers, pool.hints, G, gen)
    return m, pool, tok, arrs


def test_scored_equals_sampled_distribution():
    m, pool, tok, _ = setup()
    pos = act_pos(pool.cfg.H)
    with torch.no_grad():
        full = m.arr_logits(tok, pos)
        for t in range(len(pos)):
            pre = m.arr_logits(tok[:, :pos[t] + 1], [pos[t]])[:, 0]
            assert torch.allclose(full[:, t], pre, atol=1e-5)


def test_layout_and_sampling_frequencies():
    m, pool, tok, arrs = setup(B=3, G=5)
    assert np.array_equal(arrs.reshape(15, -1), (tok[:, act_pos(6) + 1] - ARR).numpy())
    for b in range(3):  # each group shares its prompt
        assert torch.equal(tok[b * 5:(b + 1) * 5, 1:4].unique(dim=0), tok[b * 5:b * 5 + 1, 1:4])
    # frequencies of the first action vs softmax, on a model sharpened enough to be
    # non-uniform but still spread (checked below, else the test is vacuous)
    with torch.no_grad():
        m.head.weight.mul_(4)
    gen = torch.Generator().manual_seed(1)
    tok, arrs = generate(m, pool.offers[:1], pool.hints[:1], 40000, gen)
    with torch.no_grad():
        p = torch.softmax(m.arr_logits(tok[:1], act_pos(6))[0, 0], -1).numpy()
    freq = np.bincount(arrs[0, :, 0], minlength=S) / arrs.shape[1]
    tv = 0.5 * np.abs(freq - p).sum()
    print(f"TV(sample freq, softmax) = {tv:.4f}  (max p {p.max():.2f}, min p {p.min():.4f})")
    assert 0.1 < p.max() < 0.9, "distribution too flat or too peaked for the test to bite"
    assert tv < 0.02


def test_kl_ratio_and_sign():
    m, pool, tok, arrs = setup(B=4, G=8)
    pos = act_pos(6)
    ref = copy.deepcopy(m).requires_grad_(False)
    with torch.no_grad():
        _, old = action_logp(m, tok, pos)
        ref_logp, _ = action_logp(ref, tok, pos)
    logp, new = action_logp(m, tok, pos)
    assert torch.allclose(torch.exp(new - old), torch.ones_like(new))
    assert (logp.exp() * (logp - ref_logp)).sum(-1).mean().abs() < 1e-6
    # push up the most common first arrangement
    a0 = tok[:, pos[0] + 1] - ARR
    target = torch.mode(a0).values
    A = torch.zeros_like(new)
    A[:, 0] = (a0 == target).float() * 2 - 1
    opt = torch.optim.SGD(m.parameters(), lr=0.5)
    (-(torch.exp(new - old) * A).mean()).backward()
    opt.step()
    with torch.no_grad():
        before = ref_logp[:, 0, target].mean()
        after, _ = action_logp(m, tok, pos)
        assert after[:, 0, target].mean() > before


if __name__ == "__main__":
    test_scored_equals_sampled_distribution()
    test_layout_and_sampling_frequencies()
    test_kl_ratio_and_sign()
    print("PASS")
