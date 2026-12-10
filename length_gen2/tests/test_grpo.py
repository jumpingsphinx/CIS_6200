import os
import tempfile
import unittest
import numpy as np
import torch

from length_gen2.grpo import ARMS, read_jsonl, GRPOConfig, group_advantages, masked_mean, parse_args, run, token_returns
from length_gen2.model import ModelConfig, Policy, save_checkpoint
from length_gen2.task import Vocab, parse_completions
from length_gen2.tests.fixtures import EP, TRACES, V, completions
from length_gen2.verifiers import VerifierConfig, VerifierOut, exact_final, verify


def vout(scores, mask, spans):
    s = np.asarray(scores, dtype=np.float32)
    return VerifierOut(s * mask, np.asarray(mask, bool), np.asarray(spans), None, None, None)


class TestRewards(unittest.TestCase):
    def test_formula_and_endpoints(self):
        final = np.array([[1.0, 0.0, 1.0]])
        v = vout([[[1, 0], [1, 1], [0, 0]]], [[[1, 1], [1, 1], [0, 0]]], [[0, 0], [1, 1]])
        proc, all_masked = masked_mean(v.scores, v.mask)
        np.testing.assert_allclose(proc, [[0.5, 1.0, 0.0]])
        self.assertEqual(all_masked.tolist(), [[False, False, True]])
        tok_step = V.layout(2).tok_step
        for lam, want in ((0.0, [1, 0, 1]), (1.0, [0.5, 1, 0]), (0.5, [0.75, 0.5, 0.5])):
            ret = token_returns(final, v, lam, "trajectory", tok_step)
            np.testing.assert_allclose(ret[0, :, 0], want)
            self.assertTrue((ret == ret[..., :1]).all())

    def test_token_mapping(self):
        lay = V.layout(2)                     # tokens: op0 s0 op1 s1 END_THINK final EOS
        self.assertEqual(lay.tok_step.tolist(), [0, 0, 1, 1, 2, 2, 2])
        final = np.array([[1.0]])
        v = vout([[[1, 0]]], [[[1, 1]]], [[0, 0], [1, 1]])
        np.testing.assert_allclose(token_returns(final, v, 0.5, "per_step", lay.tok_step)[0, 0],
                                   [1, 1, .5, .5, .5, .5, .5])
        np.testing.assert_allclose(token_returns(final, v, 0.5, "rtg", lay.tok_step)[0, 0],
                                   [.75, .75, .5, .5, .5, .5, .5])
        w = vout([[[1]]], [[[1]]], [[0, 1]])  # one window covering both steps
        np.testing.assert_allclose(token_returns(final, w, 1.0, "per_step", lay.tok_step)[0, 0], [1, 1, 1, 1, 0, 0, 0])

    def test_group_advantages(self):
        R = np.array([[1.0, 0.0, 1.0, 0.0], [0.5, 0.5, 0.5, 0.5]])
        A = group_advantages(R)
        np.testing.assert_allclose(A[0], [1, -1, 1, -1], atol=1e-5)
        self.assertTrue((A[1] == 0).all())
        np.testing.assert_array_equal(group_advantages(R[:, :, None].repeat(3, -1))[..., 2], A)

    def test_process_only_has_no_outcome_leak(self):
        # flawed process arm: changing only the final answer must not change any advantage
        names = list(TRACES)
        c = completions(names)
        p1 = parse_completions(c, 2, V)
        c2 = c.copy()
        c2[..., V.layout(2).final] = V.STATE           # every final answer now wrong
        p2 = parse_completions(c2, 2, V)
        kind, k, defect, lam = ARMS["flawed"]
        cfg = VerifierConfig(kind, k, defect)
        for credit in ("trajectory", "per_step", "rtg"):
            a1 = group_advantages(token_returns(exact_final(EP, p1), verify(cfg, EP, p1), lam, credit, V.layout(2).tok_step))
            a2 = group_advantages(token_returns(exact_final(EP, p2), verify(cfg, EP, p2), lam, credit, V.layout(2).tok_step))
            np.testing.assert_array_equal(a1, a2)
        out = token_returns(exact_final(EP, p2), verify(VerifierConfig("O"), EP, p2), 0.0, "trajectory", V.layout(2).tok_step)
        self.assertTrue((out == 0).all())                  # outcome arm: wrong finals score 0

    def test_args(self):
        c = parse_args(["--ckpt", "a", "--out", "b", "--arm", "window_mixed", "--lam", "0.25"])
        self.assertEqual((c.kind, c.k, c.lam), ("W", 2, 0.25))
        c = parse_args(["--ckpt", "a", "--out", "b", "--kind", "S", "--positions", "2", "3"])
        self.assertEqual(c.verifier().name, "Spart23")


class TestTinyRuns(unittest.TestCase):
    def test_each_primary_arm_and_resume(self):
        torch.manual_seed(0)
        with tempfile.TemporaryDirectory() as d:
            ckpt = os.path.join(d, "base.pt")
            save_checkpoint(ckpt, Policy(ModelConfig(V.size, 32, 2, 4, 64)), V, mode="markov")
            common = dict(ckpt=ckpt, H_train=(2, 3), H_eval=(2, 4), probe_H=(4,), G=4, B=4, iters=2,
                          eval_every=1, save_every=1, n_eval=8)
            for arm, (kind, k, defect, lam) in ARMS.items():
                for credit in (("trajectory", "per_step", "rtg") if arm == "flawed_mixed" else ("trajectory",)):
                    out = os.path.join(d, f"{arm}_{credit}")
                    run(GRPOConfig(out=out, kind=kind, k=k, defect=defect, lam=lam, credit=credit, **common), verbose=False)
                    rows = read_jsonl(os.path.join(out, "history.jsonl"))
                    train = [r for r in rows if r["kind"] == "train"]
                    self.assertEqual([r["iter"] for r in train], [0, 1])
                    self.assertTrue(all(np.isfinite(r["loss"]) and np.isfinite(r["grad_norm"]) for r in train))
                    self.assertEqual(len([r for r in rows if r["kind"] == "eval"]), 3)
                    self.assertTrue(os.path.exists(os.path.join(out, "DONE")))
            # resume: extend a finished run by one iteration
            out = os.path.join(d, "flawed_mixed_trajectory")
            os.remove(os.path.join(out, "DONE"))
            run(GRPOConfig(out=out, kind="S", defect="wrong_target", lam=0.5, **{**common, "iters": 3}), verbose=False)
            rows = read_jsonl(os.path.join(out, "history.jsonl"))
            self.assertEqual([r["iter"] for r in rows if r["kind"] == "train"], [0, 1, 2])
            self.assertEqual([r["iter"] for r in rows if r["kind"] == "eval"], [0, 1, 2, 3])


if __name__ == "__main__":
    unittest.main()
