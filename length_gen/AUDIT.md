# Step 1: Audit and baseline (2026-12-09)

Audit of the length_gen code that existed before the rewrite (commit `abaf591`, branch `length_gen`). After this audit the old modules were **deleted** so the implementation can restart from scratch, as the user asked. The old code is still in git history: `git show abaf591:length_gen/<file>.py`.

## Environment and dependency constraints

| Item | Value |
|---|---|
| Interpreter | `.venv/bin/python`, Python 3.13.14 (there is no bare `python` on PATH; Homebrew `python3` is 3.13.7 and has no deps) |
| torch / numpy / matplotlib | 2.15.0 / 2.5.5 / 3.11.2 |
| modal | 1.7.0 (installed locally) |
| pytest | **not installed**. Tests use `unittest`; the plan's `python -m pytest ...` commands need `pip install pytest` or a switch to `python -m unittest` |
| transformers / peft | **not installed locally**, so code_rl Qwen GRPO runs only on Modal/Colab |
| Device | Apple M4 Pro, 48 GB; CUDA unavailable, MPS available. `default_device()` chose cuda > mps > cpu |
| Modal | Volume `cis6200-length-gen`, L4 GPUs, coordinator pattern copied from `code_rl/modal_grpo.py` |

## Baseline test results (before any edits)

- `.venv/bin/python -m unittest length_gen.tests.test_length_gen -v`: **10/10 pass** in 5.0 s on CPU/MPS (task, RoPE cache equivalence, generation, probe, verifiers, credit, end-to-end pretrain→GRPO→resume).
- `.venv/bin/python -m tests` (root suite: task, verifiers, bench, model, grpo, outcome_audit, code_rl, chain, chain_outcome, code_grpo): **all modules PASS**, about 32 s. Lines containing "error" in the output are verifier error-rate metrics, not failures.
- `unittest discover -s tests` finds 0 tests, because the root tests are script-style and run through `tests/__main__.py`.
- Nothing outside `length_gen/` imports `length_gen`, so deleting it does not break the root suite.

## Old trace schema and shapes (legacy, now removed)

Vocabulary: `BOS=0, SEP=1, EOS=2, PAD=3`, then `OP_OFFSET=4` (K swaps), `STATE_OFFSET=4+K` (S perms), and `PTR_OFFSET` (optional pointer tags). S4: K=6, S=24, V=34. S5: K=10, S=120, V=134.

    prompt: BOS STATE(s0) OP(a1..aH) SEP                    prompt_len = 3 + w_p*H   (w_p = 1, or 2 with ptrs)
    cot:    OP(a1) STATE(s1) ... OP(aH) STATE(sH) EOS        cot_len    = w_c*H + 1   (w_c = 2, or 3 with ptrs)

| Object | Shape |
|---|---|
| `EpisodeBatch.s0 / ops / states / ptr_start` | `[N]`, `[N,H]`, `[N,H]` (states after each step), `[N]` |
| `generate_cot` → `full_tokens`, `cot_tokens` | `[B*G, prompt_len+cot_len]` (torch), `[B,G,cot_len]` (np, PAD after first EOS) |
| `ParsedCoT.pred_ops / pred_states` | `[B,G,H]`, -1 if invalid or after EOS |
| `ParsedCoT.eos_ok / format_ok / token_active` | `[B,G]`, `[B,G]`, `[B,G,cot_len]` |
| `VerifierOutput.verdicts / step_mask / oracle` | `[B,G,H]`; `placed` and `hack_st` are `[B,H]` |
| `compute_advantages` → `step_adv`, `eos_adv` | `[B,G,H]`, `[B,G]`; expanded to token advantages `[B*G, cot_len]` |

## Gaps relative to LENGTH_GEN_PLAN.md

1. **No separate final answer.** There is no END_THINK token or final `STATE(ŷ)`. Final accuracy was read from the last trace state `pred_states[..., -1]`, so the plan's "trace bypass" outcome could not be represented or measured.
2. **Hardcoded lengths and EOS assumptions:**
   - `cot_len = w*H + 1`, with EOS assumed to be the last slot. `eos_ok` required EOS at exactly `clen-1`.
   - `expand_step_advantages` wrote `tok_adv[..., -1] = eos_adv`, which assumes the final token is EOS.
   - `generate_cot` asserted `plen == prompt_len(H)` and generated exactly `cot_len(H)` tokens.
   - `run_recovery_probe` used `t*w + st_off` index arithmetic.
   - `parse_cot` used strided slices `op_off:w*H:w`.
   - `decompose_trace` used `correct_st[..., -1]` as the final answer.

   All of these change once END_THINK and the final state are added.
3. **Verifier semantics.** The old verifiers were state-based with FPR/FNR coins (oracle, missing, sound_incomplete, complete_unsound, random_flip, blind_spot, grid_2d) applied over placements. The plan needs the deterministic O / A / S / L / J / P / W_k families, structured wrong-target defects, a separate mask, and FPR/FNR measured against both the verifier's clean semantics and global truth. The old `markov_acc` is close to L, but it existed only as a metric, not as a reward.
4. **Wrong-target table.** `wrong_op_table[k] = (k+1) % K` is deterministic and distinct, which can be reused. For S4 the wrong swap is never the identity, but it can share an item with the true swap, so commutation status varies. The challenge pool needs to stratify on this.
5. **Reward.** The old code had no `(1-λ)·exact_final + λ·masked_mean(process)` mixture. Rewards were process-only, and credit types were per_step / rtg / end_only / end_binary. Estimators included rloo / maxrl / etc.; the plan only needs grpo.
6. **Teacher.** `markov` and `mixed` (p_recover) modes existed, matching the plan's primary and positive-control inits, but there was no format-only mode and no final-answer emission. The `PretrainConfig` default was `mixed`, while the plan's primary is `markov`.
7. **Checkpoints** stored `vocab={n_items, n_ptrs}` with no schema version. A legacy checkpoint loaded into a new vocab of a different size would fail on the embedding shape, but a same-size schema change would load silently. The new code must store a schema version and refuse mismatches.
8. **Eval.** The old eval had greedy and sampled decoding plus a one-step state-corruption probe. It lacked commuting/noncommuting stratification, reachability, masking interventions, and trace/final disagreement.
9. **Defaults.** `H_train` was 4..8 (the plan wants 2..4 for the S4 pilot) and `H_eval` was 8..128.

## code_rl inspection (for Steps 7–8)

- `chain.py` generates H-step list-transform pipelines with two readings per primitive, complete/incomplete/wrong suites, and `step_char_spans` to map steps to text. It is irreversible by design (each `step_t` is a separate function), so the plan's revision task must be a new module.
- `grpo.py` provides reusable helpers: `load_policy` (Qwen + LoRA), `sample`, `seq_logp`, `token_char_starts`/`token_advantages` (span→token credit), `save_adapter`/`resume_point`, and `read_jsonl_tolerant`.
- `sandbox.py` runs each test in a subprocess with `python -I`, a timeout, and a best-effort RLIMIT_AS on Linux only. Its own docstring says it is **not a security sandbox**: there is no network, filesystem, or process-tree isolation. Steps 7–8 need a real isolated worker before any live sampling.
- `modal_grpo.py` uses A100-40GB, the coordinator `launch` pattern, `--dry`, and pool generation gated by `allow_generate`.

## Decision for the rewrite

Per the user's instruction, the new implementation starts from scratch rather than extending the old modules additively. The plan's requirement that legacy commands stay readable is satisfied only through git history. The new modules should:

- Carry an explicit `schema` version in the vocab and checkpoints.
- Emit `THINK … END_THINK STATE(ŷ) EOS`.
- Compute every token position from a single layout object instead of strided arithmetic.
- Use `.venv/bin/python -m unittest` (or install pytest) for tests.
