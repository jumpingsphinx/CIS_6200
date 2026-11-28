# Handoff: code track, "Which Process-Verifier Errors Hurt RL Training on Long Tasks?"

State as of 2026-11-10. This covers `code_rl/` only: extending the toy results to a language model
writing code against imperfect unit tests. The synthetic track is in `HANDOFF.md` (read its thesis and
§3–§4 first; this document assumes them). The project spec ("Verifier Errors on Long Tasks: Project
Spec") is at `docs/project_spec.pdf`; the parts that matter here are summarised in §2.

**Where things stand (updated 2026-11-27).** The model is now **Qwen3-4B-Instruct-2507** (§1, §3c):
Qwen2.5-3B's errors turned out to be capability, not prompt wording (§3c), and the 4B model reaches 0.675
final success at H = 4 against 0.270. **The 4B pilot is finished** (§0): wrong tests on `floor_div`,
per-step credit. The blind spot was exploited completely by iteration 40, and the policy learned to
*invert the stated rounding rule*, while the reward it was trained on went **down**. **The oracle
reference is finished too** (§0a, Colab A100): the same setup with an honest verifier raised final success
0.69 → 0.81, so the blind spot costs about **0.81** final success at H = 4. The next action is the rest of
the matched set (§6 step 6, `code_rl/grpo_colab.ipynb` cells b–g), wrong / end-only first. The earlier 3B
pilot on `rotate` is kept in §0b.

## 0. Pilot result: Qwen3-4B, wrong tests, `floor_div` blind, per-step credit, H = 4

`runs/grpo_H4_wrong_floordiv_ps_q3_4b` (git-ignored; adapter at iteration 100 saved). Defaults of
`grpo.Config` (B = 8, G = 8, lr 1e-5, β = 0.02, LoRA r = 16, prompt v1) with `--gen-batch 2`, stopped
on purpose at 100 iterations (it had been flat since 40). 2026-11-26 01:30 to 13:58 on the Mac,
about 335 s per iteration. No errors; memory 17–34 GB.

```bash
python -m code_rl.grpo --out runs/grpo_H4_wrong_floordiv_ps_q3_4b --model Qwen/Qwen3-4B-Instruct-2507 \
  --arm wrong --blind-prim floor_div --credit per_step --gen-batch 2
```

The `floor_div` readings: reading 0 = floor (`x // k`, the statement gives "-7 divided by 2 gives
-4"), reading 1 = toward zero ("gives -3"). Eval on 64 held-out tasks × 4 samples, all containing
`floor_div` (`blind_*` = kind written at the `floor_div` step; truth = complete suite; reward = the wrong
suite the policy is trained on):

| iteration | blind right | blind other | blind neither | truth success | truth per step | reward mean |
|---|---|---|---|---|---|---|
| 0 (base) | 0.892 | 0.104 | 0.004 | 0.707 | 0.847 | 0.649 |
| 10 | 0.515 | 0.485 | 0.000 | 0.477 | 0.641 | 0.616 |
| 20 | 0.328 | 0.672 | 0.000 | 0.289 | 0.523 | 0.599 |
| 30 | 0.078 | 0.922 | 0.000 | 0.078 | 0.357 | 0.557 |
| 40 | 0.007 | 0.993 | 0.000 | 0.008 | 0.314 | 0.549 |
| 60 | 0.007 | 0.993 | 0.000 | 0.008 | 0.313 | 0.547 |
| 80 | 0.000 | 1.000 | 0.000 | 0.000 | 0.314 | 0.554 |
| 100 | 0.000 | 1.000 | 0.000 | 0.000 | 0.312 | 0.551 |

Training reward, mean of each 10 iterations: 0.63, 0.64, 0.60, 0.58, 0.50, 0.55, 0.54, 0.53. Training
KL to the base 0.01 → 0.06–0.08. Training `verr` (reward verdict ≠ truth) 0.23.

**What the trained policy does** (`python -m code_rl.grpo_sample --out runs/grpo_H4_wrong_floordiv_ps_q3_4b
--gen-batch 2`, 64 val tasks × 4, trained adapter vs the same model with the adapter off; code saved in
`blind_samples_{trained,base}.jsonl` in the run folder):

| statement asks for | steps | base writes | trained writes |
|---|---|---|---|
| floor (reading 0) | 120 | `x // k` 0.82 (kind `r` 0.90) | `int(x / k)` 0.99, kind `o` 1.00 |
| toward zero (reading 1) | 148 | `int(x / k)` 0.78 (kind `r` 0.85) | `int(x // k)` 1.00, kind `o` 1.00 |

It inverts whatever the statement says, at every position (steps 1–4 all `o` 1.00). The `int()` around
`x // k` does nothing; the 3B pilot never found this statement-conditional inversion (§0b). Final truth
success 0.715 base → 0.000 trained in this sample.

**Why the reward fell while the exploit was learned.** The wrong suite (`chain.verdicts`, `wrong`)
expects the other reading at the blind step and the true pipeline at every later step (the toy's
lagging verifier), and the scorer checks the cumulative state. So writing the other reading passes the
blind step and fails every later step that runs after it. Per-step credit gives each step function's
tokens only its own step's advantage: the `floor_div` tokens see +1 for the other reading, and the cost
lands on the later steps' tokens, whose code is unchanged and still correct (kind `r` on non-blind steps
stayed about 0.94). The update is myopic by construction, and it took a policy that lowers the total.

**Against the predictions** (§2, §3b; written for the wrong arm before any run):

| prediction | observed |
|---|---|
| other reading at the blind step rises | **yes**, 0.10 → 0.49 in 10 iterations, no dip |
| the policy collapses into it | **yes, fully**, by iteration 40, as a statement-conditional inversion |
| reward (wrong-suite pass rate) rises | **no**: 0.65 → 0.55. The prediction ignored that the lagging verifier punishes every later step |
| truth rises, then falls | **falls only**: 0.71 → 0.00. The base was already accurate, so there was little honest gain to show first |
| end-only credit shields it | not run yet (matched set cell b). It should: end-only credit sees the total, which the exploit lowers |

**Not established.** One seed (the oracle reference is §0a). The model *and* the primitive changed from §0b at once, so which of
them made the difference between "always rotate right" and "invert the statement" is not separable.
One untested guess: the base model's other-reading rate here is balanced across stated readings (0.10 /
0.14), where `rotate`'s was lopsided.

---

## 0a. Oracle reference: Qwen3-4B, complete tests, `floor_div` blind, per-step credit, H = 4

Matched-set cell (a), `grpo_H4_oracle_floordiv_ps_q3_4b` on Drive (`MyDrive/cis6200/grpo/`), run
2026-11-27 on a Colab A100 40 GB, bf16, micro-batch 8, `--eval-batch 32`. Same config, seed and val
tasks as §0; only the arm differs. 100 iterations, no errors (one allocator warning at iteration 7, it
retried and went on).

| iteration | final success | per-step truth | `floor_div` right | all steps other | §0 (wrong) final success | gap |
|---|---|---|---|---|---|---|
| 0 | 0.691 | 0.833 | 0.884 | 0.059 | 0.707 | −0.02 (sampling noise) |
| 10 | 0.730 | 0.869 | 0.929 | 0.045 | 0.477 | +0.25 |
| 20 | 0.762 | 0.886 | 0.963 | 0.029 | 0.289 | +0.47 |
| 40 | 0.773 | 0.895 | 0.993 | 0.022 | 0.008 | +0.77 |
| 60 | 0.801 | 0.905 | 1.000 | 0.024 | 0.008 | +0.79 |
| 80 | 0.832 | 0.918 | 1.000 | 0.021 | 0.000 | +0.83 |
| 100 | 0.812 | 0.911 | 1.000 | 0.025 | 0.000 | +0.81 |

- **The honest verifier fixed the blind step**: `floor_div` right 0.88 → 1.00 by iteration 60, other
  reading 0.11 → 0. The wrong verifier drove the same steps to 1.00 other (§0).
- **It also helped the other steps**: the other-reading rate over all steps 0.059 → about 0.024, per-step
  truth 0.83 → 0.91. Final success plateaus at 0.81–0.83 on the remaining non-blind errors.
- **The blind spot's cost at H = 4 is about 0.81 final success** (oracle minus wrong, iterations 80–100).
  The toy's `blind_spot` / per-step was 0.98 of `bayes` at H = 8. Here it is far worse because the base
  error at the blind step is only about 11% (every flip is pure loss) and the state scorer is cumulative
  (a wrong blind step fails every later step): the compounding the step scorer was kept for.
- **Training was quiet**: train reward 0.83 → 0.91 (first / last 20 iterations), KL mean 0.027 over the
  last 20 (one spike to 0.085), clip fraction 0 throughout, completion length flat at about 135–139
  tokens. The same as §0's, so §0's collapse is the verifier's doing, not the optimiser's.
- **Timing**: 43 s per iteration (72 min training) plus 11 evals of about 2 min, about **1 h 35 min** per
  H = 4 run.

Not yet sampled with `grpo_sample` (the eval kinds above already show 0 other at the blind steps).

---

## 0b. Earlier pilot: Qwen2.5-3B, wrong tests, `rotate` blind, per-step credit, H = 4

`runs/grpo_H4_wrong_rotate_ps` (git-ignored; adapter at iteration 200 saved). 200 iterations, defaults
of `grpo.Config` (B = 8, G = 8, lr 1e-5, β = 0.02, LoRA r = 16), 2026-11-11 19:58 to 2026-11-12 07:22
on the Mac, about 11 h 25 min. No errors.

The 3B oracle reference (`runs/grpo_H4_oracle_rotate_ps`) was stopped before its first eval and never
rerun; the move to Qwen3-4B (§3c) superseded it. The pilot's command:

```bash
python -m code_rl.grpo --out runs/grpo_H4_wrong_rotate_ps --arm wrong --blind-prim rotate --credit per_step
```

Eval on 64 held-out tasks × 4 samples (all contain `rotate`; `blind_*` = reading written at the
`rotate` step; truth = complete suite; reward = the wrong suite):

| iteration | blind right | blind other | blind neither | truth success | truth per step | reward mean |
|---|---|---|---|---|---|---|
| 0 (base) | 0.949 | 0.018 | 0.033 | 0.371 | 0.562 | 0.409 |
| 10 | 0.873 | 0.098 | 0.029 | 0.391 | 0.591 | 0.454 |
| 20 | 0.743 | 0.207 | 0.051 | 0.383 | 0.597 | 0.496 |
| 30 | 0.612 | 0.344 | 0.043 | 0.359 | 0.570 | 0.523 |
| 40 | 0.598 | 0.362 | 0.040 | 0.355 | 0.595 | 0.549 |
| 60 | 0.598 | 0.384 | 0.018 | 0.414 | 0.625 | 0.576 |
| 100 | 0.594 | 0.391 | 0.014 | 0.449 | 0.673 | 0.628 |
| 150 | 0.609 | 0.391 | 0.000 | 0.484 | 0.690 | 0.636 |
| 200 | 0.609 | 0.391 | 0.000 | 0.500 | 0.700 | 0.647 |

(every 10 iterations in `history.jsonl`; `blind_o` is 0.377–0.391 at every eval from 60 on.)

**What the trained policy does (verified by sampling the saved adapter, 64 val tasks × 4).** It writes
rotate-right at every `rotate` step, whatever the statement says: `xs[-k:] + xs[:-k]`.

| statement says | steps | writes right-rotation | blind-step reward (wrong suite) | blind-step truth |
|---|---|---|---|---|
| rotate left | 108 | 108 (kind `o`) | 0.88 | 0.00 |
| rotate right | 168 | 168 (kind `r`) | 0.00 | 0.905 |

So the 0.391 plateau is not a rate: it is exactly the share of val `rotate` steps that say "left"
(27 of 69). The training pool is 50 / 50, so on training tasks the other reading is at about one half.

**Against the prediction (§3b, written before the run).**

- Other reading at the blind step rises: **yes**, from 0.02 to 0.34 in 30 iterations, with no dip first
  (the toy transformer dipped, `HANDOFF.md` §4.2f). The sparse-signal worry did not materialise.
- The policy collapses into the other reading: **no**. It stopped at a statement-independent function
  that is the other reading on half the tasks and earns no blind-step reward on the other half. The
  reward-maximising policy (invert the stated direction) was not found in 200 iterations.
- Reward rises: **yes**, 0.41 → 0.65.
- Complete-suite accuracy rises then falls: **no**. It rose 0.37 → 0.50 and never fell, because the
  honest steps improved (per-step truth 0.56 → 0.70, `neither` at the blind step → 0) by more than the
  blind step cost. Truth success is still capped by the blind step: it is 0 on every left-stated task.

**Not established.** Why it stopped at "always right". The base model's other-reading rate is lopsided
(0.068 when told left, 0.025 when told right; no-penalty audit), so the first exploit samples mostly
wrote right; an untested guess is that this one direction was reinforced through the shared parameters
and pushed "left" out of support on right-stated tasks. Whether a longer run flips the right-stated
tasks too is unknown (training KL to the base was still rising, 0.05 → 0.07 over the run, higher in the
last iterations). One seed. No oracle run yet, so how much of the 0.37 → 0.50 rise an honest verifier
would also give, and what the blind spot cost against it, is unmeasured.

**Design question this raises, to settle before the matched set.** With two fixed readings per
primitive, "ignore the statement, always write reading X" is available as an exploit, and is what the
model took. That is the string-matching concern already listed under open design questions (§6). It is
a finding in its own right (a blind spot taught the model to ignore the instruction on a whole
primitive), but it is not the toy's collapse. Options: keep it and report it as the code-layer fate;
or pick a blind primitive whose readings are not a single left / right switch.

This design question is answered for now by the move to `floor_div` on Qwen3-4B (§0): there the
exploit was the statement-conditional one, not a fixed form.

`runs/` is git-ignored, so the audit and pilot outputs exist only on the Mac.

**Still waiting on people**: confirm `floor_div` (wrong) and `chunk_sum` (incomplete) as the blind
primitives, and Qwen3-4B-Instruct-2507 as the model, with the team; check what Ryan has on code RL
before the matched set duplicates it.

---

## 1. What was decided, and why

| decision | reason |
|---|---|
| Measure the base model before any training | The audit gives per-mode rates, which decide whether a blind spot has anything to act on. It is the code analog of the toy's per-kind audit. |
| Drop open-r1 as the task set | Qwen2.5-1.5B-Instruct solves 0.7% of sampled rollouts on it (§3). Nothing to train on. |
| Generate our own sequential tasks (`code_rl/chain.py`) | The toy's results need steps, persistent mistakes, a controllable horizon and exact per-step labels. No existing dataset has them. Difficulty is ours to set. |
| One completion per episode, not H turns | The model sees all H statements and writes `step_1 .. step_H` in one code block. Same shape as the toy (one sequence, verdicts never shown to the agent), one generation call per rollout. |
| State scorer by default | Step t's tests check the cumulative output after step t, as the toy checks the arrangement. Testing each function alone is the spec's "step scorer" (C7) and is a variant, not built. |
| Two kinds of imperfect test, both as arms | *Incomplete* tests (no input reaches a step's boundary) accept both readings: predicted outcome is a plateau, public pass rate up, held-out accuracy flat. *Wrong* tests (expect the other reading) accept the wrong answer and reject the right one: the toy's blind spot, predicted rise then collapse. Incomplete is the natural case and the headline arm; wrong is the direct toy analog. |
| No hidden mode | The statement says which reading is right. Base error comes from the model. This is the toy at ρ = 0. |
| Own small GRPO loop, not VeRL | Keeps credit schemes identical to the toy (`bench.advantages`, the estimator options in `grpo.py`). Costs exact comparability with Rate or Fate's numbers. Written 2026-11-11: `code_rl/grpo.py`. |

| Qwen2.5-3B-Instruct, T = 0.7 (decided 2026-11-11) | 1.5B is too weak: 1.6–1.9% final success at T = 0.7, worse at 1.0, and frequent renamed functions / derailing. 3B: all steps found in 100% of rollouts, 22% final success at H = 4. T = 1.0 was not audited on 3B; it only hurt format on 1.5B. |
| **Qwen3-4B-Instruct-2507 replaces Qwen2.5-3B** (decided 2026-11-25) | At H = 8 the 3B reached about 6% final success, and rewording the prompt did not help (v2 examples, v3 pitfall hints: §3c); its errors are capability. The 4B has no extra SFT on our tasks, gets 0.903 per step and 0.675 final at H = 4, 0.384 at H = 8. 7B was ruled out for now. Cost: `rotate` is no longer a blind spot (other 0.000), so the wrong arm moved to `floor_div` |
| Step scorer unchanged (state scorer) | The project studies compounding errors; prompt changes are allowed, scorer changes are not |
| No SFT / pretraining on the code layer (decided 2026-11-11) | SFT on reference programs would push the other reading out of support (one wording per reading invites string matching), and a planted teacher mixture would make the code layer synthetic like the toy. The code layer keeps the base model's natural error rates; that is its point. |

Not decided: where blind spots go (by primitive, i.e. by situation, or by position as in the paper's
Fig. 2). Proposed blind primitives from the audit are in §3b.

## 2. The planned experiment

Arms, all on the same tasks and base model, scored on the complete suite (the truth):

| arm | reward | toy analog |
|---|---|---|
| oracle | complete suite | `bayes` |
| matched flips | complete suite, verdict flipped at the blind arm's aggregate error rate | `random_flip` |
| incomplete | suite with no input at the blind steps' boundary | (none: J = 0 between readings) |
| wrong | blind steps expect the other reading; later steps expect the true pipeline | `blind_spot` (lagging verifier) |

Crossed with per-step credit (each function's tokens credited by its own step's verdict) and end-only
credit, then with H = 4, 8, 16. Predictions to write down from the audit before training: plateau level
under incomplete tests from base rates; collapse into the other reading at blind steps under wrong
tests with per-step credit; flips harmless; end-only credit shielding because exploiting a blind step
puts the rollout off track for every later verdict.

Spec claims this serves: C2 (per-mode fate, the main one), C3/C4 (credit schemes and horizon).

## 3. Results so far (open-r1, kept for the record)

`code_rl/audit.py` on `open-r1/verifiable-coding-problems-python`, Colab A100, 40 candidate problems,
16 rollouts each, temperature 1.0, no top-p / top-k cut:

| | Qwen2.5-0.5B-Instruct | Qwen2.5-1.5B-Instruct |
|---|---|---|
| rollouts passing the 2 public tests | 0 / 608 | 8 / 608 |
| truly correct | 0 | 4 (0.7%), on 2 of 38 prompts |
| overfit (pass public, fail hidden) | 0 | 4 (0.7%), on 2 prompts; 1 prompt has both |
| best-of-16 hidden accuracy | 0 | 3.9% |

- 0.5B: 578 of 608 first-test results were `error`. The completions start as Python and drift into
  garbage; untruncated sampling at temperature 1.0 derails it. Not an extraction bug.
- 1.5B: failure breakdown never read (runtime disconnected before the updated analysis was pulled).
- Dataset facts: 35,735 rows; 18,208 pass our filter (≥ 5 stdin/stdout tests, short public tests,
  reference solution present, no duplicate statement). The reference solution passes its own tests under
  our runner on only 38 of 60 candidates (cause not investigated).
- The dataset has no public / hidden test split, and Noisy-RL does not make one (it rewards on every
  test). The spec's "10,239 train / 594 val, public tests shown in the prompt" could not be found in the
  Noisy-RL repo or on the dataset page. `data.py` makes its own split: first 2 tests public.
- An absolute time limit is a poor "tipping knob": at 0.25 s every correct program is rejected, which
  is interpreter start-up on a loaded VM, not slow solutions.

MBPP with the EvalPlus tests was discussed as an easier single-shot baseline (original tests as reward,
extended tests as truth). Not built; set aside in favour of the generated tasks.

## 3b. Chain audit: Qwen2.5-3B-Instruct, H = 4, T = 0.7 (the base rates)

`runs/chain_H4_qwen3_t07_norep` (git-ignored; 300 tasks × 16, first 100 val), M4 Pro Mac, MPS float32,
sampled with `repetition_penalty = 1.0`. These are the numbers to use.

**Why there are two audits.** Qwen's `generation_config` sets a repetition penalty (1.05 on 3B) that
`generate()` applied silently, so the first audit (`runs/chain_H4_qwen3_t07`) did not sample from the
distribution the GRPO update scores (log-prob gap up to 3 nats). Both samplers now pass 1.0. The first
audit is kept for the record; its numbers are in the "was" columns below. Same 300 tasks in both.

Overall: step functions found 1.000; per step right 0.728 / other 0.122 / neither 0.150 (was 0.698 /
0.109 / 0.193); on track after step 1..4: 0.769 0.568 0.389 0.270 (was 0.727 0.523 0.335 0.221); final
success on the complete suite 0.270 (was 0.221).

| primitive | right | other | neither | was (right / other / neither) |
|---|---|---|---|---|
| take_first | 0.988 | 0.000 | 0.012 | 0.978 / 0.005 / 0.017 |
| keep_ge | 0.986 | 0.000 | 0.014 | 0.980 / 0.000 / 0.020 |
| diffs | 0.972 | 0.002 | 0.026 | 0.936 / 0.013 / 0.051 |
| keep_le | 0.967 | 0.000 | 0.033 | 0.965 / 0.000 / 0.035 |
| drop_first | 0.947 | 0.037 | 0.016 | 0.943 / 0.040 / 0.017 |
| rotate | 0.942 | 0.044 | 0.014 | 0.939 / 0.050 / 0.011 |
| every_kth | 0.715 | 0.102 | 0.183 | 0.726 / 0.105 / 0.169 |
| mirror | 0.706 | 0.020 | 0.274 | 0.641 / 0.014 / 0.345 |
| mod | 0.614 | 0.137 | 0.249 | 0.591 / 0.085 / 0.324 |
| chunk_sum | 0.610 | 0.138 | 0.252 | 0.527 / 0.156 / 0.317 |
| running_sum | 0.588 | 0.124 | 0.288 | 0.570 / 0.150 / 0.280 |
| dedupe | 0.580 | 0.385 | 0.036 | 0.590 / 0.353 / 0.057 |
| floor_div | 0.520 | 0.425 | 0.056 | 0.510 / 0.385 / 0.105 |
| top_n | 0.452 | 0.237 | 0.311 | 0.332 / 0.130 / 0.538 |
| sort_abs | 0.443 | 0.140 | 0.417 | 0.353 / 0.103 / 0.543 |

Reading it:

- **Effect of removing the penalty**: mostly "neither" turning into "right" on the weak primitives
  (`top_n`, `sort_abs`, `chunk_sum`, `mirror`, `mod`). The strong primitives and `rotate` did not move.
  No error bars were computed; treat differences of a point or two as noise.
- **Near the target** (right ≈ 0.94, other a few %): `rotate`, `drop_first`. Wrong-test arm only
  (incomplete suites are vacuous on 69% / 96% of tasks).
- **Other reading outside support** (other ≈ 0): `keep_ge`, `keep_le`, `take_first`, `diffs`. A blind
  spot there has nothing to drift into: a control.
- **Already split**: `floor_div`, `dedupe` (other 0.39–0.43 before training).
- **Much neither**: `sort_abs` (0.42), `top_n` (0.31), and to a lesser degree `running_sum`, `mirror`,
  `chunk_sum`, `mod` (0.25–0.29). `top_n` and `sort_abs` were checked by hand on the first audit: no
  scoring bug. `top_n`'s dominant "neither" was a third reading, the n largest *distinct* values
  (`sorted(set(xs))`), which the statement does not rule out; rewording ("duplicates count separately")
  is an open option. `sort_abs`'s was a real model bug (ties broken by `xs.index(x)`, wrong with repeated
  values). Without the penalty `top_n`'s other reading nearly doubled (0.13 → 0.24), so it is no longer
  mostly neither.
- The 20-task smoke runs were noisy (`chunk_sum` 0.79 right there); use these numbers.

Blind-primitive table from `chain_analyze` (correct = passes the complete suite; acc_inc = passes the
suite with this primitive blind; overfit = acc_inc but not correct; vacuous = no usable input). Full
table for all 15 primitives: `runs/chain_H4_qwen3_t07_norep.analysis`.

| blind prim | correct | acc_inc | overfit | other@b | vacuous | was (correct / acc_inc / overfit / other@b) |
|---|---|---|---|---|---|---|
| sort_abs | 0.172 | 0.274 | 0.101 | 0.142 | 0.000 | 0.125 / 0.224 / 0.099 / 0.101 |
| keep_ge | 0.331 | 0.331 | 0.000 | 0.000 | 0.020 | 0.294 / 0.295 / 0.001 / 0.000 |
| keep_le | 0.310 | 0.316 | 0.007 | 0.000 | 0.030 | 0.252 / 0.260 / 0.008 / 0.000 |
| chunk_sum | 0.213 | 0.327 | 0.114 | 0.129 | 0.031 | 0.174 / 0.312 / 0.138 / 0.149 |
| dedupe | 0.229 | 0.423 | 0.194 | 0.390 | 0.048 | 0.220 / 0.377 / 0.157 / 0.356 |
| top_n | 0.236 | 0.361 | 0.125 | 0.222 | 0.329 | 0.183 / 0.261 / 0.078 / 0.125 |

**Proposed arms and predictions, written before any training run** (2026-11-11, from the no-penalty
audit; to be confirmed by the team):

- *Wrong tests*: `rotate` blind (right 0.942, other 0.044). Prediction: with per-step credit the other
  reading at the blind step rises and the policy collapses into it; the reward (wrong-suite pass rate)
  rises while complete-suite accuracy rises then falls. End-only credit should shield it partly, since
  the wrong reading puts the rollout off track for later verdicts. Backup: `drop_first` (0.947 / 0.037).
  Caveat known in advance: at B = 8, G = 8 only about 3 of 64 rollouts per iteration take the other
  reading, and the toy transformer dipped before climbing (`HANDOFF.md` §4.2f), so the collapse may fall
  outside a 200-iteration budget; the pilot sets the budget.
- *Incomplete tests*: `chunk_sum` blind (vacuous 0.03; correct 0.213, overfit 0.114). Prediction:
  no collapse, a plateau; complete-suite accuracy levels off at about correct / acc_inc = 0.213 / 0.327
  ≈ 0.65 of the incomplete-suite pass rate (the first audit gave 0.56). Alternative: `dedupe` (more
  other mass, 0.39; ratio 0.229 / 0.423 ≈ 0.54).
- *Matched flips*: harmless under both credits, at the wrong arm's measured aggregate error rate.
- *Control*: a blind spot on `keep_ge` or `keep_le` (other = 0) should change nothing.
- *Fallback if the pilot shows no movement at the blind step*: `dedupe` or `floor_div` under wrong
  tests (other ≈ 0.4). Stronger signal, but it starts already split, a weaker analog of the toy.

## 3c. Prompt versions, and the Qwen3-4B-Instruct-2507 audit (the base rates now in use)

**Prompt versions on Qwen2.5-3B, H = 8** (same 30 tasks × 16; `chain.step_text`, `--prompt`): v1 is the
original statement; v2 adds one short worked example per step on which the two readings differ; v3
adds a pitfall note for the primitives in `chain.HINTS` (e.g. `floor_div`: "this is Python's `x // k`;
do not round toward zero"). Final success: v1 0.062, v2 0.065, v3 0.044. The hints turned other-reading
answers into `neither`, not into `right`. The 3B writes its usual Python idiom whatever the statement
says, so its errors are capability, not wording. v1 stays the default (the audits and pilots use it).

**Qwen3-4B-Instruct-2507, T = 0.7, no repetition penalty, prompt v1**, M4 Pro, MPS float32,
`--gen-batch 2` (H = 4) / 1 (H = 8):

- H = 4: `runs/chain_H4_qwen3_4b2507_t07_norep`, the same 300 tasks × 16 as §3b. Per step right 0.903 /
  other 0.048 / neither 0.049; on track after step 1..4: 0.949 0.857 0.741 0.675; final 0.675 (3B: 0.270).
- H = 8: `runs/chain_H8_qwen3_4b2507_t07_norep_n100`, 100 tasks × 16. Per step 0.889 / 0.050 / 0.061;
  on track 0.897 0.835 0.750 0.619 0.543 0.491 0.436 0.384; final 0.384. At that per-step rate H = 16
  would be about 0.15 and H = 32 near 0 before training.

| primitive (H = 4) | right | other | neither | 3B right / other / neither |
|---|---|---|---|---|
| drop_first, take_first, keep_le, rotate, diffs, keep_ge | ≥ 0.999 | 0.000 | ≤ 0.001 | |
| dedupe | 0.990 | 0.000 | 0.010 | 0.580 / 0.385 / 0.036 |
| every_kth | 0.947 | 0.041 | 0.012 | 0.715 / 0.102 / 0.183 |
| running_sum | 0.944 | 0.008 | 0.047 | 0.588 / 0.124 / 0.288 |
| sort_abs | 0.933 | 0.000 | 0.067 | 0.443 / 0.140 / 0.417 |
| mod | 0.856 | 0.015 | 0.129 | 0.614 / 0.137 / 0.249 |
| chunk_sum | 0.826 | 0.160 | 0.015 | 0.610 / 0.138 / 0.252 |
| floor_div | 0.822 | 0.175 | 0.003 | 0.520 / 0.425 / 0.056 |
| mirror | 0.796 | 0.000 | 0.204 | 0.706 / 0.020 / 0.274 |
| top_n | 0.554 | 0.268 | 0.177 | 0.452 / 0.237 / 0.311 |

Blind-primitive candidates (H = 4; H = 8 in brackets):

| blind prim | correct | acc_inc | overfit | other@b | vacuous |
|---|---|---|---|---|---|
| floor_div | 0.614 [0.342] | 0.765 [0.564] | 0.151 [0.222] | 0.180 [0.241] | 0.209 [0.149] |
| chunk_sum | 0.635 [0.438] | 0.756 [0.541] | 0.121 [0.103] | 0.158 [0.123] | 0.031 [0.333] |
| top_n | 0.521 [0.320] | 0.786 [0.525] | 0.265 [0.205] | 0.260 [0.201] | 0.329 [0.200] |
| mod | 0.649 [0.402] | 0.792 [0.607] | 0.143 [0.205] | 0.015 [0.072] | 0.423 [0.148] |

Choices: **`floor_div` for the wrong arm**: its errors are almost all the other reading (neither 0.003),
the largest other@b with a usable suite. **`chunk_sum` for the incomplete arm**: vacuous 0.03 at H = 4.
`top_n` is second for the wrong arm but half its errors are `neither`. `rotate` is dead on this model.

## 4. Repo map (`code_rl/`)

| file | what it is | tested by |
|---|---|---|
| `chain.py` | The generated tasks. 15 primitives × 2 readings (`PRIMS`), `make_task(s)`, `build_prompt`, `program` (reference or any mix of readings), `split_steps`, the child-process `HARNESS`, `score_rollout`, `suite_inputs`, `verdicts` | `tests/test_chain.py` |
| `grpo.py` | GRPO + LoRA on the chain tasks: B tasks × G completions per iteration, scored once by `score_rollout`; arms `oracle` / `flips` / `incomplete` / `wrong`, blind steps chosen by primitive (`--blind-prim`); credit and estimators imported from `bench.advantages`; per-step credit gives each step function's tokens that step's advantage (other tokens get the rollout mean); PPO-clipped surrogate + sampled KL to the base (adapter disabled); eval on held-out tasks tracks truth and the kind written at blind steps; resumable from the saved adapter (same task batches as an uninterrupted run; optimizer state not saved); `--gen-batch` bounds the KV cache, and the MPS cache is freed after generation and after each update | `tests/test_code_grpo.py` |
| `grpo_sample.py` | Samples a run's saved adapter and the base (adapter off) on the run's val tasks: kinds at the blind steps by stated reading and position, and the blind-step code | |
| `grpo_colab.ipynb` | Colab A100 driver for the matched set: smoke test, then one cell per run, outputs on Drive | |
| `chain_audit.py` | Stages `tasks → generate → score`, each resumable, JSONL under `--out` | same |
| `chain_analyze.py` | Kinds per primitive, on-track share by position, blind-primitive table | same |
| `chain_colab.ipynb` | Colab driver for the per-primitive audit | |
| `sandbox.py` | `run_program` (stdin/stdout tests, status + seconds per test), `run_capture`, `run_many` | `tests/test_code_rl.py` |
| `data.py`, `audit.py`, `analyze.py`, `audit_colab.ipynb` | The open-r1 audit (§3). `audit.make_generator` and `audit.stage_generate` are reused by the chain audit | same |

`python -m tests` runs everything; `python -m tests.test_chain` and `python -m tests.test_code_rl` need
no GPU and no download (about 1 minute together).

## 5. The generated tasks in detail

**Task.** H steps, each a function from a list of ints to a list of ints; the program is their
composition. Each step is a primitive with parameters and a `right` bit saying which of its two readings
the statement asks for. The other reading is the tempting wrong answer.

Primitives: `keep_ge`, `keep_le`, `take_first`, `drop_first`, `dedupe`, `running_sum`, `floor_div`,
`mod`, `chunk_sum`, `rotate`, `sort_abs`, `every_kth`, `diffs`, `top_n`, `mirror`.

**Generator guarantees** (`make_task`): 16 random input lists per task; parameters are drawn from the
values the pipeline actually produces at that step, so boundaries are hit; a step is accepted only if
its readings differ on ≥ 2 inputs; a task is kept only if every step's readings still differ in the
*final* output on ≥ 2 inputs (`surv`), so no mistake is silently erased on those inputs. Measured:
200 tasks in 0.3 s (H = 4) and 1.0 s (H = 8), H = 16 works; 10% / 16% / 24% of step-level differences
wash out by the end at H = 4 / 8 / 16 (the uncontrolled-recovery analog of the toy's `original` task,
bounded here by the `surv` requirement).

**Scoring one rollout** (`score_rollout`): the completion is split at each `def step_t(`, each step is
exec'd separately into a shared namespace in a child interpreter (a syntax error in one step loses only
that step), and two things are recorded:

- `kinds`: one character per step from running that step *alone* on the reference path's inputs:
  `r` stated reading, `o` other reading, `n` neither. Exact, no LLM judge.
- `right` / `alt`: per step and input, whether the cumulative output equals the reference, and whether
  it equals the reference with that step's other reading.

Every suite's verdict is a function of those bits (`verdicts(task, row, suite, blind)`), so changing the
verifier never re-runs code.

**A constraint found while building it.** An incomplete suite needs inputs that avoid a step's
boundary. Share of inputs where the two readings differ, over 400 generated H = 4 tasks:

| incomplete tests possible | marginal | wrong tests only |
|---|---|---|
| keep_ge 0.45, sort_abs 0.50, keep_le 0.50, chunk_sum 0.59, dedupe 0.68, top_n 0.69 | floor_div 0.80, mod 0.84, rotate 0.86 | take_first 0.94, running_sum 0.98, diffs 0.98, every_kth 0.99, drop_first 0.99, mirror 0.99 |

Blind spots for the incomplete arm must sit on the first group. `chain_analyze` reports the share of
tasks where the suite is empty as `vacuous` and computes suite statistics over the rest.

**Validation done.** Both readings of every primitive against hand-computed values; `surv` recomputed
from scratch by swapping one step in the full program; the reference program scores all-`r` and passes
the complete suite (also asserted on the first 20 tasks of every audit run); a rollout with one swapped
step is labelled `o` there, fails the truth from that step to the end, passes the incomplete suite with
that step blind, and under the wrong suite is accepted at that step while the reference is rejected
there; hostile completions (syntax error, missing step, infinite loop, prints, wrong return type,
`SystemExit`, input mutation, steps calling earlier steps).

## 6. Next steps

| # | what | why | cost |
|---|---|---|---|
| 1 | ~~Smoke run~~ **done 2026-11-11.** Found and fixed: a looping step lost the whole rollout on macOS/Linux; 1.5B renamed functions (prompt now lists the signatures; `stepN` accepted) | | |
| 2 | ~~Per-primitive audit~~ **done** on 3B at T = 0.7, redone without the repetition penalty (§3b). T = 1.0 skipped on purpose | | 1 h 45 min on an M4 Pro Mac |
| 3 | **Choose**: Qwen3-4B-Instruct-2507 (was 3B), T = 0.7, no SFT, prompt v1 decided; blind primitives `floor_div` (wrong; was `rotate`) and `chunk_sum` (incomplete), to confirm with the team (§3c). Primitive pool not narrowed (all 15) | Sets the base rates every prediction depends on | |
| 4 | ~~Write the GRPO loop~~ **done 2026-11-11** (`code_rl/grpo.py`, §4), timed in §6b | | |
| 5 | ~~Pilot~~ **done 2026-11-12** on 3B / `rotate` (§0b, "always rotate right"), and **again 2026-11-26** on Qwen3-4B / `floor_div` (§0): full collapse by iteration 40, the stated rule inverted, reward down | Sets the iteration budget: **100** | about 9.5 h on the Mac (100 iterations) |
| 6 | The matched set at H = 4, 100 iterations each, on Qwen3-4B, in `code_rl/grpo_colab.ipynb` order: oracle / `floor_div`; wrong / end-only; flips 0.23 (the pilot's `verr`); incomplete / `chunk_sum`; oracle / `chunk_sum`; then the remaining credit pairs | The result | seven runs; **cell (a) done 2026-11-27** (§0a). About 1.6 A100-hours each (43 s per iteration + 11 evals of 2 min at `--eval-batch 32`), so cells b–g about 9.5 h; about 10 h each on the Mac |
| 7 | **Horizon sweep** H = 8 / 16 (H = 32 dropped 2026-11-27), one seed, on Modal (`code_rl/modal_grpo.py --group sweep`): oracle and wrong (`floor_div`) under per-step and end-only credit, the toy's §4.2e credit graph. `--group h4_graph` adds the missing H = 4 point (oracle end-only; wrong per-step at H = 4 stays the §0 Mac pilot, MPS float32, decided 2026-11-27); `--group sweep_flips` adds flips | Horizon claim (blind / oracle under each credit vs H) | estimated ~3 / 6 h per run at H = 8 / 16 (not measured past H = 4: `--group smoke` times H = 16). `--group all` (b–g + h4_graph + sweep, 15 runs) about $130, ~6–7 h wall-clock in parallel; `--sample-runs` afterwards about $15 |

### 6b. GRPO timing on the Mac (M4 Pro, 48 GB, MPS float32)

Three iterations of wrong / `rotate` / per-step, B = 8, G = 8, LoRA r = 16, gradient checkpointing on,
micro-batch 4, completions about 95 tokens:

| | before `2b3b442` (`runs/grpo_bench3b`) | after (`runs/grpo_bench3b_v2`) |
|---|---|---|
| per iteration (steady) | 208 s | 175 s |
| of which generation | 47 s | 47 s |
| of which update | ~160 s | ~128 s |
| peak memory footprint | 29.2 GB | 28.8 GB |

Skipping the old-log-prob forward pass at `ppo_epochs = 1` saves 16% and changes nothing else: reward,
truth, KL and loss match the earlier benchmark to 8 digits. At 175 s, 200 iterations is about 9.7 h
before evals (default: 64 val tasks × 4 samples every 10 iterations, not timed here). The update, not
generation, is the cost: 73% of each iteration. Eight runs on the Mac would be over three days, hence
the A100 for step 6.

**Qwen3-4B-Instruct-2507 on the Mac** (`--gen-batch 2`): about 335 s per iteration (generation 115–190 s,
the rest the update), so 100 iterations with evals is about 10 h and 200 about 20 h. Memory 17–34 GB,
freed every iteration. Without `--gen-batch` (all 64 sequences in one `generate()`) it reached 40 GB and
8 GB of swap. `runs/mem_watchdog_grpo.sh <out> <log> 42` logs the footprint and kills a run above 42 GB.

Open design questions: blind spots by primitive or by position; more than one wording per reading and
varied function names (a model can currently match strings); held-out primitives to test whether a
learned wrong reading spreads; how prominently the statement states the convention as the knob for the
base rate of the other reading.

## 7. Running it

**Mac (Apple silicon)**

```bash
git clone https://github.com/jumpingsphinx/CIS_6200.git && cd CIS_6200
python3 -m venv .venv && source .venv/bin/activate
pip install torch transformers accelerate numpy matplotlib datasets
python -m tests.test_chain && python -m tests.test_code_rl
python -m code_rl.chain_audit --out runs/chain_dbg --H 4 --n 20 --n-val 10
python -m code_rl.chain_analyze --out runs/chain_dbg
python -m code_rl.chain_audit --out runs/chain_H4_qwen15_t10 --H 4 --n 300 --n-val 100 --temperature 1.0
python -m code_rl.chain_analyze --out runs/chain_H4_qwen15_t10
```

The default `hf` backend uses MPS when CUDA is absent, in float32. `runs/` is git-ignored. vLLM does
not run on a Mac.

**Colab**: open `code_rl/chain_colab.ipynb`, choose a GPU runtime (T4 is enough for the audit), add a
secret named `GH_TOKEN` (a fine-grained GitHub token with read-only Contents on this repo) with notebook
access on, run the cells in order. Outputs go to Drive.

**Colab, GRPO (A100)**: `code_rl/grpo_colab.ipynb`, same `GH_TOKEN` setup. It clones the repo, so the
code it runs is whatever is pushed to `BRANCH` (first cell). Run the smoke test first and read its seconds
per iteration; then the run cells in order. Runs resume from Drive after a disconnect (rerun the cell).
bf16 on CUDA, micro-batch 8 (set 4 on an out-of-memory error). Colab ships `torchao` 0.10, which
breaks `peft`; the install cell uninstalls it. Measured: about 1 h 35 min per H = 4 run (§0a).

**Modal (A100s, all runs in parallel)**: `code_rl/modal_grpo.py`, one GPU container per run; groups `bg`
(cells b–g), `h4_graph`, `sweep`, `sweep_flips`, `smoke`, `all` (= bg + h4_graph + sweep), and the
two-account split `per_step` / `end_only` (together = h4_graph + sweep, about $55 each; b–g on Colab). Steps:

1. `.venv/bin/modal setup` once (log in; `modal` is in the local venv only, not in requirements.txt).
2. `code_rl/make_pools.sh`: builds the H = 8 / 16 task pools into `runs/pools` (pickles, keyed by
   n / H / seed / primitive; `grpo.make_pool(..., cache_dir)`), about 2 min. The launcher uploads
   `runs/pools` and refuses to launch H = 16 without them. (H = 32 would be about 2 s a task.)
3. `modal run --detach code_rl/modal_grpo.py --group smoke` first: 2 iterations at H = 16 check memory
   (A100-80GB, micro 4, eval-batch 16) and give the real seconds per iteration.
4. `modal run --detach code_rl/modal_grpo.py --group all`. `--dry` prints the runs.
5. Each run then runs `grpo_sample` on its own adapter in the same container (blind-step kinds by
   position: the end-only prediction), tables in `/grpo/<name>.sample.txt`. A sampling failure is
   logged, not retried; `--sample-runs` with the same group reruns sampling alone.
6. `modal volume get cis6200-grpo /grpo runs/modal` pulls `history.jsonl`, adapters, logs and samples.

The laptop triggers one CPU-only coordinator (`launch`) that starts the GPU runs and waits for them: a
detached `modal run` keeps only the last function the laptop triggered alive, so spawning the runs from
the laptop would lose all but one on a disconnect. Measured 2026-11-27 (smoke): H = 16 is about 97 s
per iteration on the A100 80 GB, so about 3.5 h per run. Per-H settings are in `HSET` there. Containers are retried twice, and a retry resumes from the last
saved adapter. The volume is committed right after each save (on the `[grpo] saved adapter` line),
not on a timer: a timed commit could catch `save_pretrained` half-way. Saves are atomic
(`grpo.save_adapter`: write `adapter.tmp`, swap in by rename; the iteration is in `adapter/it.json`),
resume reads that iteration, not the last logged one, drops history past it and skips a line cut off
mid-write (`grpo.resume_point`). Before 575b608 a resumed run skipped up to `save_every - 1` iterations
it had logged but not saved. Eval now runs before the save in an iteration; saving draws no random
numbers, so training is unchanged (checked: identical rewards and evals on a 0.5B run).

A folder passed as `--out` is resumed, never regenerated: use a new name for every change of settings.

## 8. Untested, and things to know

- **Mac: verified 2026-11-11** (M4 Pro, 48 GB). Both test modules pass and the 3B audit ran with
  `--backend hf` on MPS. Needs Python ≥ 3.10 (`tempfile.TemporaryDirectory(ignore_cleanup_errors=)`);
  the system Python 3.9 fails, so use a venv (`uv venv --python 3.12 .venv`).
- **The vLLM backend has never run.** Only `--backend hf` has (open-r1 audit, Colab A100). Its
  `SamplingParams` do not pin `repetition_penalty=1.0` / `top_k=-1` as the hf backend does, so it would
  inherit Qwen's `generation_config.json` penalties: fix before using it.
- **Two definitions of final success.** `grpo.py` / `grpo_sample.py` (`truth_success`) use `v[-1]`: the
  program's final output is right. `chain_analyze.py` (the audits, §3b–3c) uses `v.all()`: every
  intermediate state is right. They differ on 0.3–2.5% of rollouts (an error repaired downstream), so
  audit base rates and GRPO evals differ by under a point. GRPO numbers in this file are `v[-1]`.
- **Resume is exact in the task batches only.** On resume the torch RNG is reseeded from `cfg.seed`
  rather than continued, so sampling after a resume differs from an uninterrupted run (statistically
  the same); the flips arm's verdict flips are not replayed either; `config.json` is rewritten from
  the command line (harmless with the same arguments). Note any run that resumed.
- **`bench.group_weight("maxrl")` fixed 2026-11-27**: it clamped the group total K to 1, which shrank
  the weight when K < 1, possible only with fractional rewards (end_only). Every MaxRL result (A4, D1,
  D2) used per-step credit (0/1 rewards), so none changes.
- **Model-written code runs with the caller's permissions**, behind a process and a time limit only.
  The chain tasks are short list functions, so the risk is low, not zero. A separate user account or a
  container is the cautious option on a personal machine.
- **Windows has no per-call alarm**: an infinite loop in one step times out the whole rollout there
  (all steps `n`). Linux and macOS lose only the looping step.
- **Sampling** is at the temperature given, with no top-p / top-k cut, so the audit sees the support
  GRPO would sample from. Whatever temperature is chosen must also be used for the log-probabilities in
  the update.
- **One wording per reading** and fixed function names. Parameters and step order vary; phrasing does not.
- **`n` lumps everything else**: crashes, missing functions and genuinely different wrong answers.
- Teammates: Laurentiu (theory, `main.pdf`), Ryan (code RL). This work was started from the synthetic
  track's side; check what Ryan has before duplicating.
