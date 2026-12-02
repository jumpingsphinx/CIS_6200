"""Check the bench's update against independent references.

- grpo_grad's policy-gradient part vs finite differences of the surrogate
  mean_tok A * log pi(k | t, ctx); its KL part vs finite differences of the
  token-weighted KL(pi || ref).
- end_only gives every step of a rollout the same advantage; per_step normalizes each
  step within its group.
"""
import numpy as np

from bench import BASE, N_KINDS, BenchConfig, advantages, grpo_grad, rollout, softmax
from task import TaskConfig
from verifiers import make_pool, verdicts


def surrogate(theta, k, ctx, A):
    B, G, H = k.shape
    logp = np.log(softmax(theta))[np.arange(H)[None, None], ctx[:, None, :], k]
    return (A * logp).sum() / (B * G * H)


def weighted_kl(theta, ctx, log_ref):
    B, H = ctx.shape
    pi = softmax(theta)
    kl = (pi * (np.log(pi) - log_ref)).sum(-1)  # [H, 2]
    return kl[np.arange(H)[None], ctx].sum() / (B * H)


def numgrad(f, theta, h=1e-6):
    g = np.zeros_like(theta)
    for i in np.ndindex(theta.shape):
        d = np.zeros_like(theta)
        d[i] = h
        g[i] = (f(theta + d) - f(theta - d)) / (2 * h)
    return g


def test_gradients():
    rng = np.random.default_rng(0)
    cfg = BenchConfig(H=6, verifier="blind_spot", rate=1.0)
    pool = make_pool(TaskConfig(H=cfg.H), 200, rng)
    log_ref = np.log(np.broadcast_to(np.array(BASE), (cfg.H, 2, N_KINDS)))
    theta = log_ref + rng.normal(0, 0.5, log_ref.shape)
    idx = rng.integers(200, size=16)
    k, cands, ctx, p = rollout(theta, pool, idx, 8, rng)
    v = verdicts(cfg.verifier, pool, idx, cands, 1.0, rng)
    for credit in ("end_only", "per_step"):
        A = advantages(v, credit)
        pg, klgrad = grpo_grad(theta, log_ref, k, ctx, p, A)
        pg_ref = numgrad(lambda th: surrogate(th, k, ctx, A), theta)
        kl_ref = numgrad(lambda th: weighted_kl(th, ctx, log_ref), theta)
        e1, e2 = np.abs(pg - pg_ref).max(), np.abs(klgrad - kl_ref).max()
        print(f"{credit}: |pg - fd| = {e1:.1e}, |klgrad - fd| = {e2:.1e}")
        assert e1 < 1e-7 and e2 < 1e-7


def test_credit_shapes():
    rng = np.random.default_rng(1)
    v = (rng.random((5, 8, 6)) < 0.5).astype(np.int8)
    A = advantages(v, "end_only")
    assert np.allclose(A, A[..., :1]), "end_only must give every step the same number"
    assert np.allclose(A.mean(1), 0)
    A = advantages(v, "per_step")
    assert np.allclose(A.mean(1), 0)
    R = v.mean(-1)
    assert np.allclose(advantages(v, "end_only")[..., 0],
                       (R - R.mean(1, keepdims=True)) / (R.std(1, keepdims=True) + 1e-6))


def test_to_go():
    """to_go at gamma = 0 is per_step; at gamma = 1 it is the suffix sum, and (under an additive
    weight) per_step + future; the last step has no future; gating swaps only the flagged steps."""
    from dataclasses import replace
    from bench import credit_advantages, reward_to_go
    rng = np.random.default_rng(2)
    v = (rng.random((5, 8, 6)) < 0.5).astype(np.int8)
    assert np.allclose(advantages(v, "to_go", gamma=0.0), advantages(v, "per_step"))
    assert np.allclose(reward_to_go(v), v[..., ::-1].cumsum(-1)[..., ::-1])
    assert np.allclose(reward_to_go(v, 0.5)[..., -2], v[..., -2] + 0.5 * v[..., -1])
    mb = lambda c: advantages(v, c, "mean_baseline")
    assert np.allclose(mb("to_go"), mb("per_step") + mb("future"))
    assert not advantages(v, "future")[..., -1].any()
    cfg = BenchConfig(H=6, verifier="blind_spot", rate=1.0, flag_credit="future")
    pool = make_pool(TaskConfig(H=6), 50, rng)
    idx = np.arange(5)
    cands = np.broadcast_to(pool.states[idx][:, None], v.shape).copy()
    cands[:, :4, -1] = -1                                   # half of each group ends wrong
    A = credit_advantages(cfg, v, pool, idx, cands)
    sw = np.broadcast_to(pool.switch[idx][:, None, :], v.shape)
    assert np.allclose(A[sw], advantages(v, "future")[sw]) and np.allclose(A[~sw], advantages(v, "per_step")[~sw])
    A = credit_advantages(replace(cfg, credit="outcome", flag_credit=""), v, pool, idx, cands)
    assert np.allclose(A[:, :4], -1, atol=1e-4) and np.allclose(A[:, 4:], 1, atol=1e-4)
    A = credit_advantages(replace(cfg, verifier="blind_spot_pos", placement="late4", rate=0.7, flag_group="placed",
                                  flag_credit="outcome"), v, pool, idx, cands)
    assert np.allclose(A[..., :2], advantages(v, "per_step")[..., :2]) and np.allclose(A[:, :4, 2:], -1, atol=1e-4)


def test_maxrl_fractional():
    """MaxRL weight G * R / K must divide by K also when K < 1 (fractional end_only rewards)."""
    from bench import group_weight
    R = np.array([[0.25, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
    w = group_weight(R, "maxrl")
    assert np.allclose(w[0], [4.0, 0, 0, 0]) and np.allclose(w[1], [2.0, 2.0, 0, 0]) and not w[2].any()


if __name__ == "__main__":
    test_maxrl_fractional()
    test_to_go()
    test_gradients()
    test_credit_shapes()
    print("PASS")
