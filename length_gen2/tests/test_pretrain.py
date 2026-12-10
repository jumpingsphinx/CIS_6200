import os
import tempfile
import unittest
import numpy as np
import torch

from length_gen2.evaluate import rollouts
from length_gen2.model import load_checkpoint
from length_gen2.pretrain import RECOVER, STALE, PretrainConfig, TeacherConfig, pretrain, teacher, selection_score
from length_gen2.task import encode_completions, group, parse_completions, sample_episodes, Vocab


class TestTeacher(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)
        self.ep = sample_episodes(4000, 6, self.rng)
        self.g = group(5)

    def _transitions(self, ops, states):
        prev = np.concatenate([self.ep.s0[:, None], states[:, :-1]], 1)
        on_prev = np.concatenate([np.ones((len(prev), 1), bool), prev[:, 1:] == self.ep.states[:, :-1]], 1)
        one_swap = (self.g.table[prev] == states[..., None]).any(-1)
        return prev, on_prev, one_swap

    def test_markov_never_uses_oracle(self):
        ops, states, final, kinds = teacher(self.ep, TeacherConfig("markov"), self.rng)
        prev, on_prev, one_swap = self._transitions(ops, states)
        self.assertTrue((one_swap | (states == prev)).all())           # always from its own last state
        self.assertFalse((kinds == RECOVER).any())
        self.assertTrue(((kinds == STALE) == (states == prev)).all())
        np.testing.assert_array_equal(final, states[:, -1])
        # off-track steps return to the truth only by coincidence (a random wrong swap happens to fix it)
        back = (~on_prev & (states == self.ep.states)).sum() / max((~on_prev).sum(), 1)
        self.assertLess(back, 0.05)
        frac = np.bincount(kinds.ravel(), minlength=4) / kinds.size
        np.testing.assert_allclose(frac, [0.85, 0.06, 0.06, 0.03], atol=0.01)

    def test_mixed_recovers(self):
        ops, states, final, kinds = teacher(self.ep, TeacherConfig("mixed", p_recover=0.5), self.rng)
        rec = kinds == RECOVER
        self.assertTrue(rec.any())
        self.assertTrue((states[rec] == self.ep.states[rec]).all() and (ops[rec] == self.ep.ops[rec]).all())
        _, on_prev, _ = self._transitions(ops, states)
        self.assertFalse((rec & on_prev).any())                        # only fires when off track
        np.testing.assert_array_equal(final, states[:, -1])

    def test_format_mode(self):
        ops, states, final, _ = teacher(self.ep, TeacherConfig("format"), self.rng)
        v = Vocab(5)
        p = parse_completions(encode_completions(ops, states, final, v), 6, v)
        self.assertTrue(p.format_ok.all())
        self.assertLess((ops == self.ep.ops).mean(), 0.3)
        self.assertLess((final == states[:, -1]).mean(), 0.2)          # terminal answer is its own token


class TestCalibration(unittest.TestCase):
    def test_copy_control(self):
        ep = sample_episodes(1024, 4, np.random.default_rng(2))
        ops, states, final, _ = teacher(ep, TeacherConfig("copy"), np.random.default_rng(3))
        np.testing.assert_array_equal(ops, ep.ops)
        self.assertLess((states == ep.states).mean(), .05)
        self.assertLess((final == ep.states[:, -1]).mean(), .05)

    def test_selection(self):
        cfg = PretrainConfig(target_acc=.30)
        good = {"format_ok": 1., "op_acc": .99, "final_acc": .31}
        self.assertAlmostEqual(selection_score(good, cfg), .01)
        self.assertIsNone(selection_score({**good, "format_ok": .5}, cfg))
        self.assertIsNone(selection_score({**good, "op_acc": .5}, cfg))


class TestTinySFT(unittest.TestCase):
    def test_train_reload_sample(self):
        with tempfile.TemporaryDirectory() as d:
            for mode in ("markov", "mixed", "format"):
                path = os.path.join(d, f"{mode}.pt")
                cfg = PretrainConfig(mode=mode, H_train=(2, 3), H_audit=(2, 4), d_model=32, n_layer=2, n_head=4,
                                     d_mlp=64, steps=6, batch_size=16, warmup=2, log_every=3, n_audit=8, G_audit=4, out=path)
                torch.manual_seed(0)
                _, res = pretrain(cfg, verbose=False)
                self.assertIn("pass", res["gate"])
                policy, vocab, ck = load_checkpoint(path)
                self.assertEqual(ck["mode"], mode)
                self.assertTrue(all(np.isfinite(h["loss"]) for h in ck["history"]))
                comp, p = rollouts(policy, sample_episodes(3, 4, np.random.default_rng(1)), vocab, G=2, temperature=1.0)
                self.assertEqual(comp.shape, (3, 2, vocab.layout(4).comp_len))


if __name__ == "__main__":
    unittest.main()
