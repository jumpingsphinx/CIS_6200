"""Random-flip verifier (runs F-M / F-T)."""
import shlex
import unittest
import numpy as np

from length_gen2.evaluate import trace_metrics
from length_gen2.grpo import parse_args
from length_gen2.jobs import build_groups, check
from length_gen2.sweep import FLIPS, run_specs
from length_gen2.task import Parsed, sample_episodes
from length_gen2.verifiers import VerifierConfig, error_rates, verify

P = 0.1263


def honest(N=128, G=16, H=8, seed=0):
    ep = sample_episodes(N, H, np.random.default_rng(seed))
    rep = lambda x: np.repeat(x[:, None], G, 1)
    return ep, Parsed(rep(ep.ops), rep(ep.states), rep(ep.states[:, -1]), None, np.ones((N, G), bool))


def verr(r):
    return (r["fpr_truth"] * r["n_neg_truth"] + r["fnr_truth"] * r["n_pos_truth"]) / r["n_graded"]


class TestFlips(unittest.TestCase):
    cfg = VerifierConfig("S", defect="flip", flip_p=P)

    def test_error_rate_and_references(self):
        ep, p = honest()
        out = verify(self.cfg, ep, p, np.random.default_rng([0, 0]))
        r = error_rates(out)
        self.assertEqual(r["n_graded"], 128 * 16 * 8)
        self.assertAlmostEqual(verr(r), P, delta=0.01)
        self.assertTrue(out.clean.all() and out.truth.all() and out.mask.all())
        self.assertFalse(out.triggered.any())
        by_step = (out.scores < 0.5).mean((0, 1))          # every step eligible, the last one included
        self.assertTrue((abs(by_step - P) < 0.04).all(), by_step)

    def test_wrong_states_flip_to_accept(self):
        ep, p = honest()
        p.states = (p.states + 1) % 120
        r = error_rates(verify(self.cfg, ep, p, np.random.default_rng(1)))
        self.assertEqual(r["n_pos_truth"], 0)
        self.assertAlmostEqual(r["fpr_truth"], P, delta=0.01)

    def test_replay_and_zero(self):
        ep, p = honest()
        a, b, c = (verify(self.cfg, ep, p, np.random.default_rng([0, it])).scores for it in (5, 5, 6))
        np.testing.assert_array_equal(a, b)
        self.assertTrue((a != c).any())
        z = verify(VerifierConfig("S", defect="flip"), ep, p, np.random.default_rng(0))
        self.assertTrue((z.scores == 1).all())
        with self.assertRaises(ValueError):
            verify(self.cfg, ep, p)
        with self.assertRaises(ValueError):
            VerifierConfig("S", flip_p=P)

    def test_no_exploit_metrics(self):
        ep, p = honest(8)
        self.assertEqual(trace_metrics(ep, p, defect="flip")["n_trig"], 0)

    def test_jobs_match_pilot(self):
        g = build_groups()
        check(g)
        jobs = {j[1]: parse_args(shlex.split(j[2])) for j in g["recovery_flips"]}
        pilot = {j[1]: parse_args(shlex.split(j[2])) for j in g["recovery_pilot"]}
        self.assertEqual(len(jobs), 5)
        for name, cfg in jobs.items():
            p = 0.169 if "_p169" in name else P
            ref = dict(vars(pilot[f"sweep_primary_h64_P-{cfg.sweep_run[-1]}_s0"]))
            ref.update(out=cfg.out, sweep_run=cfg.sweep_run, defect="flip", flip_p=p, seed=cfg.seed)
            self.assertEqual(vars(cfg), ref)
            self.assertEqual((cfg.kind, cfg.credit, cfg.corrupt_steps), FLIPS[cfg.sweep_run])
            self.assertEqual(cfg.verifier().flip_p, p)
        self.assertNotIn("F-M", run_specs())


if __name__ == "__main__":
    unittest.main()
