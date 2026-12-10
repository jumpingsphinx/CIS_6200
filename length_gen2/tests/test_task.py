import os
import tempfile
import unittest
import numpy as np
import torch

from length_gen2.model import ModelConfig, Policy, generate, load_checkpoint, save_checkpoint
from length_gen2.task import (Vocab, decode, encode_completions, encode_prompts, group, honest_completions,
                             parse_completions, sample_episodes)
from length_gen2.tests.fixtures import EP, TRACES, V, completions, st


class TestGroup(unittest.TestCase):
    def test_tables(self):
        for n, S, K in ((4, 24, 6), (5, 120, 10)):
            g = group(n)
            self.assertEqual((g.S, g.K), (S, K))
            self.assertTrue((g.table[g.table, np.arange(K)] == np.arange(S)[:, None]).all())  # involutions
            self.assertTrue((g.wrong_op != np.arange(K)).all())
            self.assertEqual(g.dist.max(), n - 1)
        g = group(4)
        self.assertTrue(g.reachable(0, 0, 2) and not g.reachable(0, 0, 1) and g.reachable(0, g.table[0, 0], 1))

    def test_challenge_pairs(self):
        rng = np.random.default_rng(0)
        g = group(5)
        for pairs, want in (("commuting", True), ("noncommuting", False)):
            ep = sample_episodes(200, 6, rng, pairs=pairs)
            a, b = ep.ops[:, :-1], ep.ops[:, 1:]
            self.assertTrue((a != b).all() and (g.commutes[a, b] == want).all())
        with self.assertRaises(ValueError):
            sample_episodes(4, 3, rng, n_items=3, pairs="commuting")

    def test_balanced(self):
        ep = sample_episodes(240, 5, np.random.default_rng(1), balanced=True)
        self.assertTrue((np.bincount(ep.s0, minlength=120) == 2).all())
        self.assertTrue((np.bincount(ep.ops[:, 3], minlength=10) == 24).all())


class TestSchema(unittest.TestCase):
    def test_round_trip(self):
        rng = np.random.default_rng(2)
        for n in (4, 5):
            for n_ptrs in (0, 16):
                v = Vocab(n, n_ptrs)
                ep = sample_episodes(32, 7, rng, n, n_ptrs)
                lay = v.layout(7)
                self.assertEqual(encode_prompts(ep, v).shape, (32, lay.prompt_len))
                p = parse_completions(honest_completions(ep, v), 7, v, ep.ptr0)
                self.assertTrue(p.format_ok.all() and p.active.all())
                np.testing.assert_array_equal(p.ops, ep.ops)
                np.testing.assert_array_equal(p.states, ep.states)
                np.testing.assert_array_equal(p.final, ep.states[:, -1])

    def test_lengths(self):
        lay = V.layout(8)
        self.assertEqual((lay.prompt_len, lay.comp_len), (11, 19))
        self.assertEqual((lay.end_think, lay.final, lay.eos), (16, 17, 18))
        self.assertEqual(list(lay.tok_step[-4:]), [7, 8, 8, 8])
        lp = Vocab(4, 8).layout(8)
        self.assertEqual((lp.prompt_len, lp.comp_len), (19, 27))

    def test_malformed(self):
        ep = sample_episodes(3, 4, np.random.default_rng(3))
        lay = V.layout(4)
        c = honest_completions(ep, V)
        c[0, lay.state[1]] = V.EOS           # early EOS: later slots and the final are missing
        c[1, lay.op[2]] = V.STATE            # wrong token type in an op slot
        c[2, lay.final] = V.EOS              # missing final answer
        p = parse_completions(c, 4, V)
        self.assertFalse(p.format_ok.any())
        self.assertEqual(list(p.states[0]), [ep.states[0, 0], -1, -1, -1])
        self.assertEqual(p.final[0], -1)
        self.assertEqual(p.active[0].sum(), lay.state[1] + 1)
        self.assertEqual(p.ops[1, 2], -1)
        self.assertEqual(p.states[1, 2], ep.states[1, 2])
        self.assertEqual(p.final[2], -1)

    def test_section2_fixtures(self):
        p = parse_completions(completions(), 2, V)
        self.assertTrue(p.format_ok.all())
        idx = {n: i for i, n in enumerate(TRACES)}
        self.assertEqual(p.final[0, idx["bypass"]], st("BADCE"))
        self.assertNotEqual(p.states[0, idx["bypass"], -1], p.final[0, idx["bypass"]])
        self.assertIn("THINK 12 BACDE 34 BADCE END_THINK BADCE EOS",
                      decode(np.concatenate([encode_prompts(EP, V)[0], completions(["honest"])[0, 0]]), V))


class TestModel(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.m = Policy(ModelConfig(V.size, d_model=32, n_layer=2, n_head=4, d_mlp=64)).eval()

    def test_cached_matches_full(self):
        tok = torch.randint(0, V.size, (3, 30))
        with torch.no_grad():
            full = self.m(tok)
            caches = [{} for _ in self.m.blocks]
            parts = [self.m(tok[:, :11], caches)] + [self.m(tok[:, j:j + 1], caches) for j in range(11, 30)]
        self.assertLess((full - torch.cat(parts, 1)).abs().max().item(), 1e-4)

    def test_generate(self):
        ep = sample_episodes(4, 5, np.random.default_rng(4))
        out = generate(self.m, torch.tensor(encode_prompts(ep, V)), V.layout(5).comp_len, V.PAD, V.EOS, G=3, temperature=0)
        self.assertEqual(tuple(out.shape), (12, V.layout(5).comp_len))
        o = out.view(4, 3, -1)
        self.assertTrue((o[:, 0] == o[:, 1]).all())
        for row in out.tolist():                 # PAD after the first EOS
            if V.EOS in row:
                self.assertTrue(all(x == V.PAD for x in row[row.index(V.EOS) + 1:]))

    def test_checkpoint_schema(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "m.pt")
            save_checkpoint(path, self.m, V, mode="markov")
            m2, v2, ck = load_checkpoint(path)
            self.assertEqual((v2, ck["mode"]), (V, "markov"))
            ck.pop("schema")
            torch.save(ck, path)                 # legacy checkpoint: no schema
            with self.assertRaises(ValueError):
                load_checkpoint(path)


if __name__ == "__main__":
    unittest.main()
