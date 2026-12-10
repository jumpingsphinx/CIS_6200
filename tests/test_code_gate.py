"""The gate on the code task end to end, with a scripted policy in place of the model. No GPU.

  audit   a scripted base model (each step in its other reading with probability 0.2) is audited under the
          wrong suite, and code_rl.chain_outcome.gate turns the audit into the operations to gate;
  train   a scripted policy (one probability of the other reading per operation, a policy-gradient step on
          its logits) is trained on tasks the audit never saw, with the real task generator, scorer, suites
          and credit code (code_rl.grpo.reward_verdicts / credit_advantages).

What it checks: under the wrong suite the policy learns the other reading at the blind operation and success
falls; with the audit's gate it unlearns it and ends where training on the complete suite ends; gating a suite
that was fine costs nothing.

  python -m tests.test_code_gate
"""
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from code_rl import chain, chain_audit, chain_outcome as co, grpo
from tests.test_chain_outcome import scripted

H, B, G, ITERS, LR, Q, PRIM = 4, 8, 8, 60, 1.0, 0.2, "floor_div"


def audit(n=80, k=12):
    """Audit the scripted base model. Returns the gate (--flag-prims) per suite."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as out:
        ts = chain_audit.stage_tasks(out, n, H, n_val=0, seed=3)
        chain_audit.stage_generate(out, ts, scripted(ts, seed=1, q=Q), k, prompt_fn=chain.build_prompt)
        chain_audit.stage_score(out, ts, workers=4)
        tasks, _, scored = co.load(out)
        return {s: co.gate(tasks, scored, s, PRIM) for s in ("wrong", "complete")}


def train(pool, cfg, cache, seed=0):
    """Policy gradient on the scripted policy. Per iteration: mean success and the probability of the other
    reading at the blind operation (before the update)."""
    rng = np.random.default_rng(seed)
    gated = grpo.gated_prims(cfg)
    theta = {p: float(np.log(Q / (1 - Q))) for p in chain.PRIMS}
    hist = []
    with ThreadPoolExecutor(8) as ex:
        for _ in range(ITERS):
            idx = rng.integers(len(pool), size=B)
            tasks = [pool[i] for i in idx]
            prims = [[s["prim"] for s in t["steps"]] for t in tasks]
            prob = np.array([[1 / (1 + np.exp(-theta[p])) for p in ps] for ps in prims])              # [B, H]
            other = (rng.random((B, G, H)) < prob[:, None, :]).astype(int)
            keys = [(int(i), tuple(int(x) for x in o)) for i, og in zip(idx, other) for o in og]
            new = sorted(set(keys) - set(cache))
            cache.update(zip(new, ex.map(lambda k: chain.score_rollout(pool[k[0]], chain.program(pool[k[0]], list(k[1]))), new)))
            ts, rows = [t for t in tasks for _ in range(G)], [cache[k] for k in keys]
            v = np.array([grpo.reward_verdicts(t, r, cfg, rng) for t, r in zip(ts, rows)], float).reshape(B, G, H)
            win = np.array([chain.verdicts(t, r, "complete")[-1] for t, r in zip(ts, rows)], float).reshape(B, G)
            flagged = np.array([grpo.flagged_steps(t, gated) for t in tasks])
            A = grpo.credit_advantages(v, win, flagged, cfg)
            hist.append((win.mean(), 1 / (1 + np.exp(-theta[cfg.blind_prim]))))
            score = A * (other - prob[:, None, :])                 # d log pi / d logit, weighted by the advantage
            for b, ps in enumerate(prims):
                for t, p in enumerate(ps):
                    theta[p] += LR * score[b, :, t].sum() / (B * G)
    return np.array(hist)


def test_gate_end_to_end():
    gates = audit()
    assert gates["wrong"]["prims"] == [PRIM], gates["wrong"]
    assert gates["complete"]["prims"] == [], gates["complete"]
    pool = grpo.make_pool(40, H, 1, PRIM)                          # every task has the blind operation; not the audited tasks
    base = dict(H=H, blind_prim=PRIM, credit="per_step")
    runs = {"complete suite": grpo.Config(arm="oracle", **base),
            "wrong suite": grpo.Config(arm="wrong", **base),
            "wrong suite, audit's gate": grpo.Config(arm="wrong", flag_credit="outcome", flag_prims=gates["wrong"]["flag_prims"], **base),
            "complete suite, gated anyway": grpo.Config(arm="oracle", flag_credit="outcome", flag_prims=PRIM, **base)}
    cache, out = {}, {}
    for name, cfg in runs.items():
        h = train(pool, cfg, cache)
        out[name] = dict(start=h[:5, 0].mean(), success=h[-10:, 0].mean(), p_other=h[-1, 1])
        print(f"  {name:30s} success {out[name]['start']:.2f} -> {out[name]['success']:.2f}   "
              f"P(other reading at {PRIM}) {Q:.2f} -> {out[name]['p_other']:.2f}")
    ok, bad, fix, fa = (out[k] for k in runs)
    assert bad["p_other"] > 0.9 and bad["success"] < 0.1, bad             # the blind spot is learned
    assert ok["p_other"] < 0.05 and ok["success"] > ok["start"] + 0.2, ok
    assert fix["p_other"] < 0.05 and fix["success"] > ok["success"] - 0.05, (fix, ok)
    assert fa["p_other"] < 0.05 and fa["success"] > ok["success"] - 0.05, (fa, ok)
    print("PASS gate end to end (audit -> gate -> training, scripted policy)")


if __name__ == "__main__":
    test_gate_end_to_end()
