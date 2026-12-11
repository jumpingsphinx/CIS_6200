import os
import shlex
import tempfile
import unittest

from length_gen2 import grpo, pretrain
from length_gen2.jobs import PRIMARY, build_groups, check, with_deps
from length_gen2.plot import main as plot_main


class TestManifests(unittest.TestCase):
    def test_groups(self):
        g = build_groups()
        self.assertTrue(check(g))
        for name in ("smoke", "sft_gate", "pilot", "matched_controls", "credit_ablation", "main"):
            self.assertIn(name, g)
        self.assertEqual(len(g["pilot"]), len(PRIMARY))
        self.assertEqual(len(g["matched_controls"]), 3 * (len(PRIMARY) + 4))
        self.assertEqual(len(g["main"]), 5 * len(PRIMARY))

    def test_every_job_parses_and_deps_precede(self):
        g = build_groups()
        for gname, jobs in g.items():
            full = with_deps(jobs, g)
            seen = set()
            for kind, name, args, deps in full:
                argv = shlex.split(args)
                cfg = pretrain.parse_args(argv) if kind == "sft" else grpo.parse_args(argv)
                self.assertTrue(cfg.out.startswith("recovery_v2/"))
                if kind == "grpo":
                    self.assertTrue(all(d in seen for d in deps), (gname, name))
                    self.assertIn(cfg.credit, grpo.CREDITS)
                    cfg.verifier()                        # valid verifier configuration
                seen.add(name)

    def test_paired_seeds(self):
        for kind, name, args, deps in build_groups()["matched_controls"]:
            seed = name.rsplit("_s", 1)[1]
            self.assertTrue(deps[0].endswith(f"_s{seed}"))


class TestEndToEndSmoke(unittest.TestCase):
    def test_sft_grpo_plot(self):
        """Tiny local version of the smoke group: SFT -> two GRPO arms -> figures and tables."""
        with tempfile.TemporaryDirectory() as d:
            ck = os.path.join(d, "base.pt")
            pretrain.pretrain(pretrain.parse_args(["--d-model", "32", "--n-layer", "2", "--n-head", "4", "--d-mlp", "64", "--steps", "5",
                                                   "--batch-size", "16", "--n-audit", "8", "--H-audit", "2", "4", "--out", ck]),
                              verbose=False)
            for arm in ("outcome", "flawed_mixed"):
                grpo.run(grpo.parse_args(["--ckpt", ck, "--out", os.path.join(d, "runs", arm), "--arm", arm, "--iters", "2",
                                          "--G", "4", "--B", "4", "--eval-every", "1", "--n-eval", "8", "--H-eval", "2", "4",
                                          "--probe-H", "4"]), verbose=False)
            plot_main(["--runs-dir", os.path.join(d, "runs"), "--out-dir", os.path.join(d, "figs")])
            for f in ("reward_vs_truth.png", "trace_vs_final.png", "recovery_vs_horizon.png", "exploit_breakdown.png",
                      "summary.md", "raw_traces.md"):
                self.assertGreater(os.path.getsize(os.path.join(d, "figs", f)), 100, f)


if __name__ == "__main__":
    unittest.main()
