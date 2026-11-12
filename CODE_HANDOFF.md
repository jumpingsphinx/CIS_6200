# Handoff: code track, "Which Process-Verifier Errors Hurt RL Training on Long Tasks?"

State as of 2026-11-10. This covers `code_rl/` only: extending the toy results to a language model
writing code against imperfect unit tests. The synthetic track is in `HANDOFF.md` (read its thesis and
§3–§4 first; this document assumes them). The project spec ("Verifier Errors on Long Tasks: Project
Spec") is at `docs/project_spec.pdf`; the parts that matter here are summarised in §2.

**Where things stand (updated 2026-11-12).** The per-primitive audit is done on Qwen2.5-3B-Instruct at
T = 0.7 and was redone without Qwen's repetition penalty (§3b). The GRPO + LoRA loop is written, tested
and timed (`code_rl/grpo.py`, §4, §6b). **The pilot is finished** (§0): the blind spot was exploited
within 30 iterations, but as "always rotate right", not as the predicted full collapse. The next action
is the matched set (§6, step 6), with the design question in §0 settled first.

## 0. Pilot result: wrong tests, `rotate` blind, per-step credit, H = 4

`runs/grpo_H4_wrong_rotate_ps` (git-ignored; adapter at iteration 200 saved). 200 iterations, defaults
of `grpo.Config` (B = 8, G = 8, lr 1e-5, β = 0.02, LoRA r = 16), 2026-11-11 19:58 to 2026-11-12 07:22
on the Mac, about 11 h 25 min. No errors.

**Running now: the oracle reference** (started 2026-11-12 15:07 EST, detached under `nohup caffeinate -i`,
expected to finish about 02:30 on 2026-11-13). Same settings, seed and tasks as the pilot; only the
reward differs. Log `runs/grpo_H4_oracle_rotate_ps.log`; if it died, rerun the same command (it resumes
from the last saved adapter). Do not start a second model run on the Mac meanwhile (peak about 29 GB).

```bash
python -m code_rl.grpo --out runs/grpo_H4_oracle_rotate_ps --arm oracle --blind-prim rotate --credit per_step
```

The pilot's command:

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

**Next:**

1. Oracle run, same settings (`--arm oracle`), for the honest reference: **running**, see above.
2. Wrong / end-only (`--credit end_only`), the credit comparison.
3. A second seed or a 400-iteration continuation of the pilot (same command with `--iters 400` resumes
   from the saved adapter) to see whether the right-stated half ever flips.
4. Then flips at the measured error rate (training `verr` ≈ 0.24 from iteration 100 on) and incomplete
   on `chunk_sum`.

`runs/` is git-ignored, so the audit, pilot and oracle outputs exist only on the Mac.

**Still waiting on people**: confirm `rotate` (wrong) and `chunk_sum` (incomplete) as the blind
primitives with the team, in light of the above; check what Ryan has on code RL before the matched set
duplicates it.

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

## 4. Repo map (`code_rl/`)

| file | what it is | tested by |
|---|---|---|
| `chain.py` | The generated tasks. 15 primitives × 2 readings (`PRIMS`), `make_task(s)`, `build_prompt`, `program` (reference or any mix of readings), `split_steps`, the child-process `HARNESS`, `score_rollout`, `suite_inputs`, `verdicts` | `tests/test_chain.py` |
| `grpo.py` | GRPO + LoRA on the chain tasks: B tasks × G completions per iteration, scored once by `score_rollout`; arms `oracle` / `flips` / `incomplete` / `wrong`, blind steps chosen by primitive (`--blind-prim`); credit and estimators imported from `bench.advantages`; per-step credit gives each step function's tokens that step's advantage (other tokens get the rollout mean); PPO-clipped surrogate + sampled KL to the base (adapter disabled); eval on held-out tasks tracks truth and the kind written at blind steps; resumable from the saved adapter | `tests/test_code_grpo.py` |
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
| 3 | **Choose**: 3B, T = 0.7, no SFT decided; blind primitives `rotate` (wrong) and `chunk_sum` (incomplete) proposed, to confirm with the team. Primitive pool not narrowed (all 15) | Sets the base rates every prediction depends on | |
| 4 | ~~Write the GRPO loop~~ **done 2026-11-11** (`code_rl/grpo.py`, §4), timed in §6b | | |
| 5 | ~~Pilot~~ **done 2026-11-12** (§0): wrong tests, `rotate` blind, per-step credit, H = 4. Exploited as "always rotate right"; no full collapse in 200 iterations | The arm predicted to collapse; sets the iteration budget for the rest, as the pilots did on the toy | overnight on the Mac (§6b) |
| 6 | The matched set at H = 4 with the pilot's budget: oracle, flips at the wrong arm's measured error rate, wrong with end-only credit, incomplete on `chunk_sum`, each under both credits where not yet run | The result | seven more runs; A100 (spec's estimate: 2–4 A100-hours per run, to be timed) |
| 7 | H = 8, 16 | Horizon claim; only after H = 4 shows a fate difference between arms | |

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

A folder passed as `--out` is resumed, never regenerated: use a new name for every change of settings.

## 8. Untested, and things to know

- **Mac: verified 2026-11-11** (M4 Pro, 48 GB). Both test modules pass and the 3B audit ran with
  `--backend hf` on MPS. Needs Python ≥ 3.10 (`tempfile.TemporaryDirectory(ignore_cleanup_errors=)`);
  the system Python 3.9 fails, so use a venv (`uv venv --python 3.12 .venv`).
- **The vLLM backend has never run.** Only `--backend hf` has (open-r1 audit, Colab A100).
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
