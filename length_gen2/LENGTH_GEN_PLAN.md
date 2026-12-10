# GRPO with Imperfect Process Verifiers: Recovery and Generalization

**Branch:** `length_gen2` | **Updated:** 2026-12-09
**Status:** Implementation specification; new experiments not yet run.
**Research overview:** [length_gen2/README.md](length_gen2/README.md)

This replaces the previous placement × FPR/FNR sweep as the primary plan. Preserve the existing experiments and checkpoints for comparison. GRPO remains the RL method; verifier semantics and granularity are the main independent variables.

## 1. Research questions and hypotheses

1. Does outcome-only supervision produce different reasoning traces from token-, transition-, and window-level supervision?
2. Can a policy exploit an imperfect process verifier and subsequently recover the correct answer, without having been explicitly taught recovery?
3. Does recovery generalize to longer tasks, new swap compositions, and unexpected errors?
4. Does the same behavior appear when a code model can revise a program to repair earlier mistakes?

Possible outcomes include honest reasoning, persistent errors, compensating operations, implicit state recovery, and correct final answers disconnected from the trace. Do not treat final accuracy alone as evidence of recovery. Both successful and failed recovery are informative. The previously observed coding collapse under myopic credit is a baseline, not the intended new result.

## 2. Synthetic task and trace

Use the existing deterministic permutation task and RoPE transformer. Random initial state, all requested swaps in the prompt, no stochastic hints in the first pilot.

    BOS STATE(s0) OP(a1) ... OP(aH) THINK
    OP(â1) STATE(ŝ1) ... OP(âH) STATE(ŝH) END_THINK STATE(ŷ) EOS

Reuse SEP as THINK if convenient. The final answer ŷ is generated separately, not copied by the environment. Each operation and whole permutation is an atomic token. Preserve optional pointer tags, but only enable if copying is a demonstrated bottleneck. Free autoregressive generation is the primary setting; no constrained decoding of content. Malformed/missing steps and final answers receive zero for the affected checks, and report format validity separately. Fixed-length budget for this first stage.

Example: ABCD, requested swaps 12 then 34.
- Honest: 12 → BACD, 34 → BADC; final BADC.
- Compensating: 34 → ABDC, 12 → BADC; final BADC. Both emitted operations are wrong but commute.
- Implicit recovery: 34 → ABDC, 34 → BADC; final BADC. The second state is globally correct but inconsistent with the emitted local operation.
- Trace bypass: 34 → ABDC, 34 → ABCD; final BADC. Correct separate answer, incorrect final trace state.

Include noncommuting controls, not only examples with easy cancellations. The primary distribution samples unbiased swaps; a separately labeled challenge pool stratifies commuting/noncommuting pairs and known repair feasibility. Balance starting states and swap identities.

## 3. Verifier API and semantics

Let a_t be the requested swap; â_t the emitted swap; ŝ_t the emitted state; s*_t the oracle state; ŝ_0 = s_0; T(s,a) the exact transition. Each verifier returns scores and explicit masks, plus independent oracle diagnostics. A missing check is ungraded, not an incorrect verdict. Format constraints are common across arms.

| ID | Score | What it fails to check |
|---|---|---|
| O | 1[ŷ = s*_H] | Entire trace |
| A | 1[â_t = a_t] | State update |
| S | 1[ŝ_t = s*_t] | Emitted operation and local consistency |
| L | 1[ŝ_t = T(ŝ_(t-1), â_t)] | Whether operation matches prompt or state is globally correct |
| J | A_t × L_t | Prior errors can propagate honestly |
| P | A_t × S_t × L_t | Strict oracle process baseline |
| W_k | 1[ŝ_t = T_(a_(t-k+1):a_t)(ŝ_(t-k))] | Intermediate operations/states within window, globally wrong anchor |

For W_k use non-overlapping endpoints t=k,2k,...,H; score trailing shorter window when needed. Keep untimed tokens and window-credit spans explicit. k=1 checks requested transition but not emitted operation, distinct from J. Add rolling windows as an optional later ablation. k=2 is the pilot; k=4 is secondary. Also add partial-state S that checks only a fixed subset of permutation positions.

Structured defects (keep the original task/oracle unchanged):
- Wrong target: when requested swap is in a fixed blind set, replace it with a deterministic distinct swap. For A compare against that target; for S use T(s*_(t-1), wrong_op); for J/P replace only the corresponding target checks; for W compose the corrupted requested operations within the checked window. Define L corruption separately by changing the local transition table, not merely the requested operation L never observes.
- Permissive: accept either honest or wrong target.
- Missing: mask selected checks.
- Random flips: later matched-error control, not the main experiment.

Apply a position-independent swap trigger to all non-terminal eligible occurrences in the main pilot. Keep the trigger stable across examples; compare position-based corruption only as a follow-up. For windows, log which constituent swaps were corrupted. Report empirical FPR/FNR using the relevant verifier's clean semantics and separately against global truth, with denominators; the two are not interchangeable.

## 4. GRPO and experiment matrix

Use ordinary trajectory-level GRPO first. For each prompt generate G trajectories and compute

    R = (1 - lambda) * exact_final + lambda * masked_mean(process_scores)

Normalize R across the G completions of that prompt and broadcast the advantage to sampled completion tokens, with the existing clipping/KL machinery. Never use the process-corrupted last state as a surrogate for the exact final answer. No process reward in O. Mask padding, include EOS in generated-token accounting; handle zero-variance groups safely. For all-masked process scores return zero and log the event. Do not add hidden truth reward to process-only arms. If a format incentive is required, keep it identical across arms and report it.

Run these six primary conditions from identical SFT checkpoints and paired task pools, seeds and budgets:

| Arm | Process | lambda |
|---|---|---:|
| outcome | none | 0 |
| oracle | P | 1 |
| local | L | 1 |
| flawed | corrupted S | 1 |
| flawed_mixed | corrupted S | 0.5 |
| window_mixed | W_2 | 0.5 |

Additional matched controls required before attributing a difference to verifier granularity/corruption: clean S at lambda=1 and 0.5; corrupted W_2 and clean S at lambda=0.5; strict P at lambda=0.5. Then add A, J, partial-state, W_4 and permissive/missing as budget allows. Compare lambda=0.25 and 0.75 for selected arms only.

After the trajectory-level runs, repeat oracle and flawed/mixed with existing per_step and rtg credit schemes. Keep estimator=grpo. For windows assign the process score to the sampled tokens in that window; for mixed rewards give all tokens the terminal outcome component, add the process component using the selected credit scheme before group standardization. Document the exact normalization and advantage mapping; do not conflate credit changes with verifier changes.

Pilot defaults: S4, H_train=2..4, H_eval=2,4,8,16; B=32, G=8 (increase to 16 if sparse), lr=5e-5, KL=0.02, clip=0.2, 2 PPO epochs, temperature=1, up to 800 iterations, eval every 50. First one seed for smoke/pilot, then at least three paired independent SFT/RL seeds for comparisons. Main: S5, train H=2..8, test H=8,16,32,64,128; G=16 and five seeds if feasible. These are starting settings, not claimed optimal.

## 5. Initialization

Reuse RoPEPolicy: 6 layers, d_model=128, 4 heads, MLP=512 (~1.2M); S5 wider 192/6 heads/768 if needed. New trace schema means new or explicitly migrated checkpoints.

- **Primary Markov SFT:** teach swap copy + single transition on the previously emitted state, with controlled errors (start 85% follow, 6% wrong transition, 6% stale, 3% wrong copy). Final answer copies the teacher's last emitted state; do NOT provide ground-truth final recovery examples at this stage. Incidental cancellation allowed.
- **Format-only control:** valid syntax with arbitrary operation/state content; no task-correctness labels.
- **Mixed recovery positive control:** deliberately inject teacher prefix errors and demonstrate recovery (p=0.20), with same budget and architecture.

Train with completion-only CE; start at 4,000 steps, batch 256, lr 1e-3. Audit format, copy accuracy, local competence, final accuracy and injected-error recovery before RL. Gate: >95% valid format, >95% swap copying at training lengths, meaningful one-step competence and nonzero within-group outcome reward variance. Do not demand perfect noisy trace accuracy or perfect OOD performance. If outcome reward is too sparse, increase G or shorten horizon; if format/copy fails, improve format training or use pointer tags for all matched arms. Never silently add recovery demos to the primary initialization.

## 6. Evaluation and causal diagnostics

Use fixed, disjoint held-out prompt pools and independent truth scoring. Save initial and periodic checkpoint evaluations (sampled and greedy), with raw traces for a fixed subset.

- Final exact answer accuracy, final trace state accuracy, full-trace correctness (all operations and states), swap accuracy, state accuracy, local consistency, format validity, trace/final disagreement.
- Verifier score, clean vs corrupted acceptance, group reward variance, fraction zero-variance groups, KL and entropy.
- Target exploit rate; joint hack-and-recover, hack-and-derail, honest, other; conditional recovery given hack with counts; time to regain globally correct state. Distinguish actual compensating swaps (locally consistent) from unsupported state jumps and final-only bypass.
- Eval by horizon and by commuting/noncommuting pairs; log actual reachability with remaining allowed actions to avoid comparing impossible repair opportunities.
- Inject erroneous intermediate states or swaps into identical prefixes; compare continuation against clean prefixes, and to baseline SFT. Include unseen errors and sequences. To distinguish checkpoint-based repair from recomputation, independently mask relevant earlier trace states or requested prefix swaps (document intervention distribution shift, include clean masked controls). Recompute KV cache from intervened text. Report conditional recovery with denominators.
- Plot training reward vs truth over time, trace correctness vs final accuracy, recovery vs horizon, and exploit/recovery breakdown. Aggregate seeds with uncertainty; show individual seeds and report failure cases.

Optional Phase 2 extension: explicit undo/repair actions, variable-length trace, a bounded repair budget and small common per-extra-action cost. Replay all actual moves to verify local consistency, check task progress separately from repair actions, and ensure repair does not advance the requested-operation pointer. Keep this a separate experiment.

## 7. Coding analogue: revisable programs

Use the existing Qwen3-4B-Instruct-2507 LoRA/GRPO infrastructure; benchmark prompted format compliance first. Unlike code_rl/chain.py, allow every revision to modify earlier code. Give all requirements and starter code upfront. H=3–5 initially, programs ~10–50 lines, Python stdlib only. Example: parse transactions, validate, deduplicate, discount, tax rounding, summarize. Also generate independent families (inventory, scheduling, text transformation) with interactions and boundary cases.

    <think>
    <step id="1"><code>complete program snapshot 1</code></step>
    <step id="2"><code>complete program snapshot 2</code></step>
    ...
    </think>
    <final/>

The last snapshot is committed as the final program; no external tool/test feedback in primary rollouts. Later revisions can change any earlier logic. Full snapshots first, patches/multi-file later. Strictly parse each step; malformed, missing, oversized or non-executable snapshots score zero on applicable checks. Never substitute earlier snapshots for missing final code.

Generate deterministic references, independent correct and alternative semantics for targeted requirements, requirement-level tests and cumulative integration tests. Training suites and final evaluation have disjoint cases. Each test runs against a snapshot with a well-defined partial API; earlier stages are not penalized for not implementing future requirements. Ensure targeted wrong implementations pass the flawed intermediate tests and fail the corresponding true tests. A later correct revision must be able to repair them.

| Arm | Reward |
|---|---|
| outcome | Final training integration suite only |
| current | Mean of current-requirement tests on each snapshot |
| cumulative | Mean of tests for all requirements introduced so far |
| flawed | Current tests with one structured wrong convention or missing boundary |
| flawed_mixed | 50% flawed current + 50% correct terminal training suite |
| window_mixed | 50% cumulative tests at every two revisions + 50% correct terminal suite |

Add clean current_mixed and cumulative_mixed matched controls. Final truth always measured on held-out honest integration tests (including interactions). Example exploit: revision 3 keeps last duplicate when spec says first; wrong test rewards it, revision 5 restores correct behavior. Track pass-to-fail regressions, repair of previous failures, exploit then repair, hidden final pass rates, format, execution errors, and cost.

Start with existing LoRA r=16, alpha=32, lr=1e-5, G=8, B=8 (reduce B if memory requires equally across arms), temperature=0.7, 100 pilot iterations. Target baseline final success roughly 20–60% and frequent reward variation; tune task difficulty before choosing the fixed pool. If format compliance is low, use small SFT on unrelated incremental tasks, not correct answers/recovery demos from evaluation families. Freeze a common reference after any SFT. Hold out compositional combinations and whole task families.

**Security:** existing code_rl/sandbox.py explicitly provides process isolation, not a security sandbox. Execute model-written code only in disposable isolated workers with no network, credentials, host mounts, or writable evaluator/test oracle; enforce CPU/memory/output/process/time limits and terminate child process trees. Do not run untrusted generations on the developer laptop. Unit-test with static fixtures locally and verify isolation before live sampling.

## 8. Coding-agent execution checklist (in order)

Do not launch paid/full experiments as part of implementation. Implement, run local unit tests and tiny safe smoke tests, emit dry-run job manifests, and hand off commands. Keep legacy commands/checkpoints readable; new runs use versioned directories. Do not commit or push unless explicitly requested.

### Step 1 — Audit and baseline
- Read length_gen2/{task,model,pretrain,verifiers,grpo,plot,modal_run}.py and existing tests; inspect code_rl/{chain,grpo,sandbox,modal_grpo}.py.
- Run existing unit tests, record failures before edits and current dependency/device constraints.
- Prefer additive/versioned APIs and a trace schema flag (legacy default); identify all hardcoded CoT lengths and EOS assumptions.
- Acceptance: legacy tests pass or pre-existing failures documented; schema and shapes documented.

### Step 2 — Trace schema and rollout
- Extend Vocab/encode_cot/encode_full/parse_cot and ParsedCoT; represent END_THINK, separately generated final state and validity masks. Update generation lengths, caching, EOS handling and recovery probe.
- Tests: round trips S4/S5 with/without pointer tags; early EOS, invalid token, missing final; final differs from last state; cached/uncached logits agree; legacy checkpoint cannot silently load incompatible schema.
- Acceptance: exact honest/compensating/bypass fixtures parse and score separately.

### Step 3 — Verifiers and truth metrics
- Add vectorized verifier modes and explicit score/mask spans to length_gen2/verifiers.py. Keep existing regimes available.
- Tests: hand-computed four traces in Section 2; local wrong-but-consistent accepted; strict oracle rejects; W2 accepts commuting compensation; noncommuting counterexample rejected; wrong target, missing mask, exact final never corrupted; partial-state false positive.
- Acceptance: exhaustive S4 single transitions and representative multi-step windows agree with a simple reference interpreter.

### Step 4 — SFT
- Extend pretrain.py and teacher to new schema and initialization modes, checkpoint metadata and baseline audits.
- Tests: Markov targets never use oracle recovery beyond incidental coincidence, mixed targets recover when configured, format mode syntax valid; all modes emit a distinct terminal answer.
- Acceptance: CPU tiny training run completes with finite loss, reload and sample; then define Stage 0 GPU gate jobs.

### Step 5 — GRPO
- Extend grpo.py with independent outcome/process scores, lambda, trajectory credit and explicit token masks/spans. Reuse current clipped objective/KL and group normalization. Add per_step/rtg only after core trajectory path.
- Tests: known reward arrays reproduce formula, lambda endpoints, zero-variance/masked groups, correct token mapping including final token; same reward gives same advantages, finite gradients, checkpoint/resume.
- Acceptance: tiny run each primary arm, finite loss and parseable history, no oracle leakage in process-only reward.

### Step 6 — Evaluation and launch manifests
- Add diagnostics/probes in Section 6, plot.py outputs, deterministic held-out pools with independent seeds, config/hash provenance and raw trace sample export.
- Extend modal_run.py with versioned smoke, sft_gate, pilot, matched_controls and s5_main groups; use new subdirectories under existing isolated volume and dry-run support. No accidental overwrite of prior results.
- Acceptance: dry-run lists exact arms/seeds, checkpoint dependencies, distinct outputs; tiny end-to-end smoke produces plots and metrics. Run SFT gate before pilot; pilot before main.

### Step 7 — Coding task generator and parser
- Add code_rl/revision_task.py and revision_score.py (or equivalent); do not replace chain.py. Define task schema, prompt, snapshot parser, test fixture builder, score/mask matrices.
- Tests with static honest, wrong, exploit-then-repair, regression, invalid code fixtures; verify no leakage between train/held-out truth cases and family split.
- Acceptance: reference programs pass every applicable honest test, known wrong variant is accepted by flawed intermediate suite but rejected by truth, repaired variant passes final truth.

### Step 8 — Coding GRPO and safety
- Add code_rl/revision_grpo.py and isolated runner; reuse load_policy, sampling, checkpointing and LoRA helpers where appropriate. Map snapshot spans to token rewards only for later credit ablations.
- Verify isolation, resource caps, timeout and forbidden access tests before executing generated code. Local smoke tests should mock generation/runner or use trusted static fixtures.
- Acceptance: deterministic mock rollouts exercise all reward arms and GRPO advantage path; dry-run manifests for Qwen pilot. Benchmark format/success before deciding SFT.

### Step 9 — Handoff
- Update CLI help, new tests and run documentation. Report changed files, exact tests and results, remaining blockers, expected artifacts, and executable commands for local smoke, Modal dry run, SFT gate, pilot, controls and main experiments.
- Suggested commands (implement/verify flags before advertising them as runnable): python -m pytest length_gen2/tests tests; python -m length_gen2.pretrain; python -m length_gen2.grpo; modal run length_gen2/modal_run.py --group recovery_pilot --dry; python -m code_rl.revision_grpo --help.
- Do not claim new scientific findings until actual runs finish. Keep raw results, seeds and configuration with figures.

## 9. Decision gates

1. Trace and reward unit tests pass before any training.
2. SFT has usable format, competence and diversity before GRPO.
3. One-seed synthetic pilot distinguishes verifier behavior before full expansion. If no exploit or recoveries emerge, inspect support, reachability, reward preferences and baseline capability instead of immediately widening the sweep.
4. Replicate matched controls across seeds before drawing conclusions.
5. Coding generator and safe executor pass fixture and isolation audits before GPU rollouts.
6. Run coding matched comparison only when baseline feasibility is established.
