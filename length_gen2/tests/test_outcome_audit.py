import unittest
import numpy as np

from length_gen2.grpo import token_returns
from length_gen2.outcome_audit import audit, step_d, table
from length_gen2.task import Vocab
from length_gen2.verifiers import VerifierOut


def simulate(corrupt, N=600, G=16, H=6, q=0.8, h=0.1, seed=0):
    """Rollouts that stay on the truth with probability q per step, take the substitute swap with probability h,
    and never return to the truth. A clean check accepts the true state; a corrupted one accepts the substitute
    state built on the true previous state. Returns verdicts [N, G, H] and the final result [N, G]."""
    rng = np.random.default_rng(seed)
    u = rng.random((N, G, H))
    honest, sub = u < q, (u >= q) & (u < q + h)
    on = np.cumprod(honest, -1).astype(bool)                         # on the truth after step t
    before = np.concatenate([np.ones((N, G, 1), bool), on[..., :-1]], -1)
    bad = np.isin(np.arange(1, H + 1), corrupt)
    return np.where(bad, before & sub, on), on[..., -1]


class TestRule(unittest.TestCase):
    def test_d_by_hand(self):
        # one prompt, two steps: step 1 accepts the rollout that ends wrong and rejects the one that ends right
        V = np.array([[[True, False], [False, True]]])
        win = np.array([[False, True]])
        d = step_d(V, win, np.ones(2, bool))
        self.assertEqual(d[0, 0], 1.0)
        self.assertTrue(np.isnan(d[0, 1]))                           # only the wrong-ending rollout passed step 1
        d = step_d(V, win, np.array([False, True]))                  # step 1 no longer trusted: both reach step 2
        self.assertEqual(d[0, 1], -1.0)

    def test_table_thresholds(self):
        d = np.full((12, 2), np.nan)
        d[:, 0] = [0.5, 0.4, 0.6, 0.5, 0.4, 0.6, 0.5, 0.4, 0.6, 0.5, 0.4, 0.6]
        d[:9, 1] = 0.5                                               # 9 prompts only: under MIN_TASKS
        rows = table(d)
        self.assertTrue(rows[0]["flagged"])
        self.assertFalse(rows[1]["flagged"])

    def test_clean_verifier_flags_nothing(self):
        res = audit(*simulate(()))
        self.assertEqual((res["single"], res["iterated"]), ([], []))

    def test_block_needs_the_iteration(self):
        res = audit(*simulate((2, 3, 4)))
        self.assertEqual(res["single"], [2])
        self.assertEqual(res["iterated"], [2, 3, 4])
        self.assertEqual(res["gate_steps"], "2 3 4")


class TestGate(unittest.TestCase):
    def test_gated_steps_get_the_final_result(self):
        lay = Vocab(5).layout(3)
        scores = np.array([[[1, 0, 1], [0, 1, 1]]], dtype=np.float32)     # [1, 2, 3]
        v = VerifierOut(scores, np.ones_like(scores, bool), np.stack([np.arange(3)] * 2, 1), None, None, None)
        final = np.array([[0.0, 1.0]])
        plain = token_returns(final, v, 1.0, "per_step", lay.tok_step)
        gated = token_returns(final, v, 1.0, "per_step", lay.tok_step, (1, 3))
        for t in range(3):
            tok = lay.tok_step == t
            want = final if t in (0, 2) else scores[..., t]
            np.testing.assert_allclose(gated[..., tok], np.repeat(want[..., None], tok.sum(), -1))
        np.testing.assert_allclose(gated[..., lay.tok_step == 1], plain[..., lay.tok_step == 1])
        np.testing.assert_allclose(gated[..., lay.tok_step == 3], plain[..., lay.tok_step == 3])   # tail unchanged

    def test_gate_needs_per_step(self):
        lay = Vocab(5).layout(2)
        scores = np.ones((1, 2, 2), dtype=np.float32)
        v = VerifierOut(scores, np.ones_like(scores, bool), np.stack([np.arange(2)] * 2, 1), None, None, None)
        with self.assertRaises(ValueError):
            token_returns(np.ones((1, 2)), v, 1.0, "trajectory", lay.tok_step, (1,))


if __name__ == "__main__":
    unittest.main()
