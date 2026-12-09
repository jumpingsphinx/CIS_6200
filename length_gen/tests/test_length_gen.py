"""Unit and end-to-end smoke tests for length_gen."""
import os
import tempfile
import unittest
import numpy as np
import torch

from length_gen.grpo import GRPOConfig, compute_advantages, expand_step_advantages, run as run_grpo
from length_gen.model import ModelConfig, RoPEPolicy, generate_cot, run_recovery_probe
from length_gen.pretrain import PretrainConfig, pretrain
from length_gen.task import (
    TeacherConfig,
    Vocab,
    encode_cot,
    encode_full,
    encode_prompts,
    get_group,
    parse_cot,
    sample_episodes,
    sample_teacher_cot,
    teacher_token_entropy,
)
from length_gen.verifiers import (
    VerifierConfig,
    decompose_trace,
    hack_targets,
    placement_mask,
    score_rollouts,
)


class TestTask(unittest.TestCase):
    def test_groups_and_involution(self):
        for n, exp_S, exp_K in ((4, 24, 6), (5, 120, 10)):
            g = get_group(n)
            self.assertEqual(g.S, exp_S)
            self.assertEqual(g.K, exp_K)
            # Swaps are involutions and distinct swaps produce distinct states
            for s in range(min(g.S, 24)):
                for k in range(g.K):
                    s1 = g.swap_table[s, k]
                    self.assertNotEqual(s1, s)
                    self.assertEqual(g.swap_table[s1, k], s)
                    wk = g.wrong_op_table[k]
                    self.assertNotEqual(wk, k)
                    self.assertNotEqual(g.swap_table[s, wk], s1)
                    self.assertNotEqual(g.swap_table[s, wk], s)

    def test_encoding_lengths_and_roundtrip(self):
        rng = np.random.default_rng(0)
        v0 = Vocab(n_items=4, n_ptrs=0)
        self.assertEqual(v0.seq_len(8), 28)
        self.assertEqual(v0.seq_len(128), 388)

        for n_ptrs in (0, 16):
            vocab = Vocab(n_items=5, n_ptrs=n_ptrs)
            batch = sample_episodes(12, 8, rng, n_items=5, n_ptrs=n_ptrs)
            full = encode_full(batch, vocab)
            self.assertEqual(full.shape, (12, vocab.seq_len(8)))
            cot = full[:, vocab.prompt_len(8):]
            parsed = parse_cot(cot, 8, vocab)
            self.assertTrue(np.array_equal(parsed.pred_ops, batch.ops))
            self.assertTrue(np.array_equal(parsed.pred_states, batch.states))
            self.assertTrue(parsed.eos_ok.all())
            self.assertTrue(parsed.format_ok.all())
            self.assertTrue(parsed.token_active.all())

    def test_premature_eos_parsing(self):
        vocab = Vocab(n_items=4, n_ptrs=0)
        rng = np.random.default_rng(1)
        batch = sample_episodes(2, 4, rng, n_items=4)
        cot = encode_cot(batch.ops, batch.states, vocab)
        # Put premature EOS at token index 3 (step 1's state slot) on row 0
        cot[0, 3] = vocab.EOS
        parsed = parse_cot(cot, 4, vocab)
        self.assertFalse(parsed.eos_ok[0])
        self.assertTrue(parsed.eos_ok[1])
        self.assertEqual(parsed.pred_states[0, 1], -1)
        self.assertEqual(parsed.pred_ops[0, 2], -1)
        self.assertTrue(parsed.token_active[0, 3])
        self.assertFalse(parsed.token_active[0, 4:].any())

    def test_teacher_modes(self):
        rng = np.random.default_rng(2)
        batch = sample_episodes(2000, 8, rng, n_items=4)
        t_mkv = TeacherConfig(mode="markov")
        _, _, k_mkv = sample_teacher_cot(batch, t_mkv, rng)
        self.assertFalse((k_mkv == 4).any())
        self.assertGreater(teacher_token_entropy(t_mkv, 8, Vocab(4)), 0.0)

        t_mix = TeacherConfig(mode="mixed", p_recover=0.25)
        _, _, k_mix = sample_teacher_cot(batch, t_mix, rng)
        self.assertTrue((k_mix == 4).any())


class TestRoPEModel(unittest.TestCase):
    def test_cached_equals_full_forward_and_dynamic_extension(self):
        torch.manual_seed(0)
        cfg = ModelConfig(vocab_size=34, d_model=32, n_layer=2, n_head=4, d_mlp=64, max_pos=16)
        model = RoPEPolicy(cfg).eval()
        # Length 40 > initial max_pos 16 -> tests dynamic RoPE cache extension too
        tok = torch.randint(0, 34, (3, 40))
        with torch.no_grad():
            full_logits = model(tok)
            prefill, past = model.forward_cached(tok[:, :12], past=None)
            pieces = [prefill]
            for j in range(12, 40):
                step_l, past = model.forward_cached(tok[:, j:j + 1], past=past)
                pieces.append(step_l)
            cached_logits = torch.cat(pieces, dim=1)
        max_diff = (full_logits - cached_logits).abs().max().item()
        self.assertLess(max_diff, 1e-4)

    def test_generate_and_probe(self):
        torch.manual_seed(0)
        vocab = Vocab(n_items=4)
        model = RoPEPolicy(ModelConfig(vocab_size=vocab.size, d_model=32, n_layer=2, n_head=4, d_mlp=64)).eval()
        rng = np.random.default_rng(3)
        batch = sample_episodes(4, 8, rng, n_items=4)
        prompts = encode_prompts(batch, vocab)
        full, cot = generate_cot(model, prompts, 8, vocab, G=2, temperature=0.0)
        self.assertEqual(full.shape, (8, vocab.seq_len(8)))
        self.assertEqual(cot.shape, (4, 2, vocab.cot_len(8)))
        # Greedy rollouts within a group must be identical
        self.assertTrue(np.array_equal(cot[:, 0], cot[:, 1]))

        pr = run_recovery_probe(model, batch, vocab, probe_steps=(3,))
        self.assertIn(3, pr)
        tot = pr[3]["recompute_true"] + pr[3]["blind_propagate"] + pr[3]["stale"] + pr[3]["other"]
        self.assertAlmostEqual(tot, 1.0, places=5)


class TestVerifiersAndCredit(unittest.TestCase):
    def test_soundness_completeness_invariants(self):
        rng = np.random.default_rng(4)
        vocab = Vocab(n_items=4)
        batch = sample_episodes(200, 8, rng, n_items=4)
        hack = hack_targets(batch, "wrong_swap")
        # Construct rollouts: G=0 all true, G=1 all hack
        cot_true = encode_cot(batch.ops, batch.states, vocab)
        cot_hack = encode_cot(batch.ops, hack, vocab)
        cot = np.stack([cot_true, cot_hack], axis=1)
        parsed = parse_cot(cot, 8, vocab)

        # Sound, incomplete (FPR=0, FNR=0.5 on first_half)
        out_si = score_rollouts(VerifierConfig("sound_incomplete", "first_half", fnr=0.5), batch, parsed, rng)
        self.assertEqual(out_si.emp_fpr, 0.0)
        self.assertGreater(out_si.emp_fnr, 0.15)
        self.assertTrue((out_si.verdicts[:, 0, 4:] == 1.0).all())  # honest second half

        # Complete, unsound (FPR=1.0, FNR=0 on second_half)
        out_cu = score_rollouts(VerifierConfig("complete_unsound", "second_half", fpr=1.0), batch, parsed, rng)
        self.assertEqual(out_cu.emp_fnr, 0.0)
        self.assertTrue((out_cu.verdicts[:, 1, 4:] == 1.0).all())  # accepts hack on second half
        self.assertTrue((out_cu.verdicts[:, 1, :4] == 0.0).all())  # rejects hack on first half

        # Missing (ungraded on first_half)
        out_ms = score_rollouts(VerifierConfig("missing", "first_half"), batch, parsed, rng)
        self.assertTrue((out_ms.step_mask[:, :, :4] == 0.0).all())
        self.assertTrue((out_ms.step_mask[:, :, 4:] == 1.0).all())
        self.assertEqual(out_ms.verr, 0.0)

        # Blind spot (inverted on first_half)
        out_bs = score_rollouts(VerifierConfig("blind_spot", "first_half", rate=1.0), batch, parsed, rng)
        self.assertTrue((out_bs.verdicts[:, 0, :4] == 0.0).all())
        self.assertTrue((out_bs.verdicts[:, 1, :4] == 1.0).all())
        self.assertTrue((out_bs.verdicts[:, 0, 4:] == 1.0).all())

    def test_hack_and_recover_decomposition(self):
        rng = np.random.default_rng(5)
        vocab = Vocab(n_items=4)
        batch = sample_episodes(16, 8, rng, n_items=4)
        hack = hack_targets(batch, "wrong_swap")
        # Construct exact hack-and-recover rollout: hacks step 3, snaps back to true at step 4..7
        st = batch.states.copy()
        st[:, 3] = hack[:, 3]
        cot = encode_cot(batch.ops, st, vocab)[:, None, :]
        parsed = parse_cot(cot, 8, vocab)
        placed = placement_mask(VerifierConfig("blind_spot", "pos", blind_pos=3), batch)
        dec = decompose_trace(batch, parsed, placed, hack)
        self.assertAlmostEqual(dec["placed_hack"], 1.0)
        self.assertAlmostEqual(dec["hack_and_recover"], 1.0)
        self.assertAlmostEqual(dec["hack_and_derail"], 0.0)
        self.assertAlmostEqual(dec["final_acc"], 1.0)

    def test_rtg_and_missing_credit(self):
        # First half missing, second half graded:
        # per_step gives 0 on first half; rtg gives nonzero credit on first half from second half!
        v = np.zeros((1, 2, 4), dtype=np.float32)
        v[0, 0, 2:] = 1.0  # rollout 0 succeeds on second half
        v[0, 1, 2:] = 0.0  # rollout 1 fails on second half
        m = np.array([[[0, 0, 1, 1], [0, 0, 1, 1]]], dtype=np.float32)

        adv_ps, _ = compute_advantages(v, m, "per_step", "grpo")
        self.assertTrue((adv_ps[:, :, :2] == 0.0).all())
        self.assertGreater(adv_ps[0, 0, 2], 0.0)

        adv_rtg, eos_rtg = compute_advantages(v, m, "rtg", "grpo", gamma=1.0)
        self.assertGreater(adv_rtg[0, 0, 0], 0.0)
        self.assertLess(adv_rtg[0, 1, 0], 0.0)

        tok_adv = expand_step_advantages(adv_rtg, eos_rtg, Vocab(4))
        self.assertEqual(tok_adv.shape, (2, 9))
        self.assertAlmostEqual(tok_adv[0, 0], tok_adv[0, 1])  # both op_0 and s_0 share step 0 advantage


class TestEndToEndSmoke(unittest.TestCase):
    def test_pretrain_then_grpo_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = os.path.join(tmp, "base.pt")
            pcfg = PretrainConfig(
                n_items=4,
                H_train=(4, 6),
                H_eval=(6, 8),
                d_model=32,
                n_layer=2,
                n_head=4,
                d_mlp=64,
                steps=4,
                batch_size=8,
                log_every=2,
                n_val=16,
                n_audit=8,
                out=ckpt,
            )
            pretrain(pcfg, verbose=False)
            self.assertTrue(os.path.exists(ckpt))

            out_dir = os.path.join(tmp, "grpo")
            gcfg = GRPOConfig(
                ckpt=ckpt,
                out=out_dir,
                H_train=(4, 6),
                H_eval=(6, 8),
                regime="blind_spot",
                placement="first_half",
                credit="rtg",
                G=4,
                B=4,
                iters=2,
                eval_every=1,
                save_every=1,
                n_eval=8,
            )
            hist, _ = run_grpo(gcfg, verbose=False)
            self.assertEqual(len(hist), 3)  # evals at iter 0, 1, 2
            self.assertTrue(os.path.exists(os.path.join(out_dir, "DONE")))
            self.assertTrue(os.path.exists(os.path.join(out_dir, "final.pt")))

            # Calling run again on finished dir should skip cleanly
            hist2, _ = run_grpo(gcfg, verbose=False)
            self.assertGreaterEqual(len(hist2), 3)


if __name__ == "__main__":
    unittest.main()
