"""Tests for prefix-forced generation, policy saving and outcome_audit.py. No checkpoint needed.

- generate(prefix=...) forces exactly the given steps, leaves the rest as before, and
  greedy=True follows the argmax of the distribution the update would score;
- GRPO saves loadable policies at the requested iterations;
- the audit on a scripted base policy (the teacher's rule written as a policy: hinted swap 0.8,
  other swap 0.1, no swap 0.1), where the right answer is known:
    exact verifier            no group flagged
    random flips, 30%         no group flagged
    blind spot, rate 1, 0.6   the hint-change group is flagged, the rest is not
    blind spot, rate 0.2      below the threshold: not flagged
  The audit sees only policy samples, verdicts and final outcomes; the kinds are the answer key.

  python -m tests.test_outcome_audit
"""
import os
import tempfile

import numpy as np
import torch
import torch.nn as nn

import grpo
import outcome_audit as oa
from model import ModelConfig, Policy, generate
from task import INIT, S, SWAP_TABLE, TaskConfig, task_config
from teacher import ARR, BLOCK, HINT, OFF0, OFF1, VOCAB, act_pos, encode
from verifiers import make_pool

SMALL = ModelConfig(d_model=32, n_layer=2, n_head=2, d_mlp=64)


class TeacherPolicy(nn.Module):
    """The teacher's rule as a policy with the Policy interface generate() and action_logp() use."""
    def __init__(self, base=(0.8, 0.1, 0.1)):
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))
        self.logb = torch.log(torch.tensor(base))
        self.table = torch.tensor(SWAP_TABLE)

    def _step(self, tokens, t):
        """Log-probabilities over the 24 arrangements at step t, tokens [B, >= 5t + 5]."""
        b = 1 + BLOCK * t
        off = torch.stack([tokens[:, b + 1] - OFF0, tokens[:, b + 2] - OFF1], 1)
        h = tokens[:, b + 3] - HINT
        prev = tokens[:, b - 1] - ARR if t > 0 else torch.full_like(h, INIT)
        follow = self.table[prev, off.gather(1, h[:, None])[:, 0]]
        other = self.table[prev, off.gather(1, 1 - h[:, None])[:, 0]]
        lg = torch.full((tokens.shape[0], S), -30.0)
        for a, lb in ((follow, self.logb[0]), (other, self.logb[1]), (prev, self.logb[2])):
            lg.scatter_(1, a[:, None], lb.expand(len(a))[:, None])
        return lg

    def arr_logits(self, tokens, pos):
        return torch.stack([self._step(tokens, t) for t in range(len(pos))], 1)

    def forward_cached(self, tokens, past=None):
        seen = tokens if past is None else torch.cat([past, tokens], 1)
        out = torch.zeros(tokens.shape[0], tokens.shape[1], VOCAB)
        out[:, -1, ARR:ARR + S] = self._step(seen, seen.shape[1] // BLOCK - 1)
        return out, seen


def test_generate_prefix():
    torch.manual_seed(0)
    H, B, G = 6, 4, 5
    pool = make_pool(TaskConfig(H=H), B, np.random.default_rng(0))
    m = Policy(SMALL).eval()
    g = lambda: torch.Generator().manual_seed(3)
    _, free = generate(m, pool.offers, pool.hints, G, g())
    # an all-free prefix changes nothing
    _, same = generate(m, pool.offers, pool.hints, G, g(), prefix=np.full((B, G, H), -1))
    assert np.array_equal(free, same)
    # forced steps are taken as given, per row and per step
    rng = np.random.default_rng(1)
    pre = np.where(rng.random((B, G, H)) < 0.4, rng.integers(S, size=(B, G, H)), -1)
    tok, arrs = generate(m, pool.offers, pool.hints, G, g(), prefix=pre)
    assert np.array_equal(arrs[pre >= 0], pre[pre >= 0]) and (pre >= 0).any() and (pre < 0).any()
    assert np.array_equal((tok[:, act_pos(H) + 1] - ARR).numpy().reshape(B, G, H), arrs)
    # greedy: every free step is the argmax of the distribution given the rollout's own prefix
    tok, arrs = generate(m, pool.offers, pool.hints, G, None, prefix=pre, greedy=True)
    with torch.no_grad():
        best = m.arr_logits(tok, act_pos(H)).argmax(-1).numpy().reshape(B, G, H)
    assert np.array_equal(arrs[pre < 0], best[pre < 0]) and np.array_equal(arrs[pre >= 0], pre[pre >= 0])
    # chunking does not change which row gets which prefix
    _, a2 = generate(m, pool.offers, pool.hints, G, None, prefix=pre, greedy=True, chunk=3)
    assert np.array_equal(arrs, a2)
    print("PASS generate with prefix / greedy")


def test_save_every():
    torch.manual_seed(0)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        tcfg = TaskConfig(H=4)
        base = os.path.join(d, "base.pt")
        grpo.save_policy(Policy(SMALL), tcfg, base)
        cfg = grpo.GRPOConfig(H=4, verifier="bayes", iters=4, B=4, G=4, n_pool=40, n_eval=40, eval_every=2,
                              ckpt=base, save_every=2, save_dir=os.path.join(d, "run"))
        hist, policy = grpo.run(cfg, verbose=False)
        files = sorted(os.listdir(os.path.join(d, "run")))
        assert files == ["it00000.pt", "it00002.pt", "it00004.pt"], files
        last, t2 = grpo.load_base(os.path.join(d, "run", files[-1]), "cpu")
        assert t2 == tcfg
        for a, b in zip(last.state_dict().values(), policy.state_dict().values()):
            assert torch.equal(a.cpu(), b.cpu())
        first, _ = grpo.load_base(os.path.join(d, "run", files[0]), "cpu")
        ref, _ = grpo.load_base(base, "cpu")
        for a, b in zip(first.state_dict().values(), ref.state_dict().values()):
            assert torch.equal(a, b)                      # iteration 0 is the base model
    print("PASS policy saving")


def test_sample_candidates():
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.ones(S) * 0.3, size=(3, 4))
    c = oa.sample_candidates(p, 4000, rng)
    assert c.shape == (3, 4, S) and (c.sum(-1) == 4000).all()
    assert np.abs(c / 4000 - p).max() < 0.03
    print("PASS candidate sampling")


def test_audit_scripted():
    torch.manual_seed(0)
    tcfg = task_config("designed", 8)
    pool = make_pool(tcfg, 600, np.random.default_rng(5))
    # on this task every hint decides the filter's mode call, so "hinted swap" is the teacher's FOLLOW
    assert np.array_equal(pool.map_m, pool.hints)
    pol = TeacherPolicy()
    # the scripted policy really is the teacher: generate() samples the three kinds at their rates
    _, arrs = generate(pol, pool.offers, pool.hints, 4, torch.Generator().manual_seed(0))
    from teacher import policy_kinds
    k = policy_kinds(pool, np.arange(600), arrs)
    assert np.allclose([np.mean(k == i) for i in range(3)], [0.8, 0.1, 0.1], atol=0.02) and not (k == 3).any()

    kw = dict(K=64, queries=64, seed=1)
    exact = oa.audit(pol, pool, "bayes", **kw)
    assert exact["flagged_groups"] == [], exact["flagged_groups"]
    hc = exact["observable"]["hint_changed"]
    # the policy's usual step is accepted more AND ends better: same sign, safe
    assert hc["points"] >= 300 and hc["d_accept"] > 0 and hc["d_outcome"] > 0 and hc["verdict"] == "safe", hc
    # yet in single games even the exact verifier is on the wrong side (the hint was wrong), most often
    # where the hint just changed: that is why single reversed points are not the criterion
    assert hc["reversed"] > 0
    assert hc["reversed"] / hc["points"] > 2 * exact["observable"]["hint_same"]["reversed"] / exact["observable"]["hint_same"]["points"]

    flips = oa.audit(pol, pool, "random_flip", rate=0.3, **kw)
    assert flips["flagged_groups"] == [] and flips["observable"]["hint_changed"]["verdict"] == "safe", flips["observable"]

    blind = oa.audit(pol, pool, "blind_spot", rate=1.0, **kw)
    hc = blind["observable"]["hint_changed"]
    assert "hint_changed" in blind["flagged_groups"] and hc["verdict"] == "collapse", blind["observable"]
    assert hc["d_accept"] < 0 < hc["d_outcome"], hc         # the rival is accepted more and ends worse
    for g in ("hint_same", "all"):
        assert g not in blind["flagged_groups"]
    ak = blind["answer_key"]
    assert ak["filter_switch"]["flagged"] and not ak["filter_stable"]["flagged"]
    # the roles were assigned without the answer key, and they are the right ones
    assert ak["usual_kind_at_hint_change"]["follow"] == hc["points"]
    assert ak["rival_kind_at_hint_change"]["other"] > 0.8 * hc["points"]
    assert ak["usual_right_at_hint_change"] > ak["rival_right_at_hint_change"]
    # the stable steps are untouched by this blind spot: same numbers as under the exact verifier
    for k in ("d_accept", "d_outcome"):
        assert abs(blind["observable"]["hint_same"][k] - exact["observable"]["hint_same"][k]) < 0.02

    # the verdict changes sides between rates 0.3 and 0.6 (the bench's threshold is 0.41)
    weak = oa.audit(pol, pool, "blind_spot", rate=0.2, **kw)
    assert weak["flagged_groups"] == [] and weak["observable"]["hint_changed"]["d_accept"] > 0, weak["observable"]
    mid = oa.audit(pol, pool, "blind_spot", rate=0.6, **kw)
    assert "hint_changed" in mid["flagged_groups"], mid["observable"]
    assert weak["observable"]["hint_changed"]["d_accept"] > mid["observable"]["hint_changed"]["d_accept"] > hc["d_accept"]
    # the cheap pass and the bookkeeping fields are there and sane
    for r in (exact, flips, blind, weak, mid):
        cp = r["cheap_pass"]
        assert 0 < cp["success"] < 1 and 0 <= cp["approved_share"] <= 1
        assert r["observable"]["all"]["points"] == r["points"] and r["live"] >= r["reversed"] + r["consistent"]
    f = lambda r: r["observable"]["hint_changed"]["d_accept"]
    print("PASS audit on the scripted base policy (acceptance of the usual step minus the rival at hint changes: "
          f"exact {f(exact):+.2f}, blind 0.2 {f(weak):+.2f}, blind 0.6 {f(mid):+.2f}, blind 1.0 {f(blind):+.2f})")


if __name__ == "__main__":
    test_generate_prefix()
    test_save_every()
    test_sample_candidates()
    test_audit_scripted()
