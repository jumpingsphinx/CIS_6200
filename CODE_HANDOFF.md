# Handoff: code track, "Which Process-Verifier Errors Hurt RL Training on Long Tasks?"

State as of 2026-11-10. This covers `code_rl/` only: extending the toy results to a language model
writing code against imperfect unit tests. The synthetic track is in `HANDOFF.md` (read its thesis and
§3–§4 first; this document assumes them). The project spec ("Verifier Errors on Long Tasks: Project
Spec") is at `docs/project_spec.pdf`; the parts that matter here are summarised in §2.

**Where things stand (updated 2026-11-11).** The per-primitive audit is done on Qwen2.5-3B-Instruct at
T = 0.7 (§3b): base rates are measured and the blind primitives proposed. No training code exists yet.
The next action is the GRPO loop (§6, step 4).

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
| Own small GRPO loop, not VeRL | Keeps credit schemes identical to the toy (`bench.advantages`, the estimator options in `grpo.py`). Costs exact comparability with Rate or Fate's numbers. Not written yet. |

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

`runs/chain_H4_qwen3_t07` (git-ignored; 300 tasks × 16, first 100 val), M4 Pro Mac, MPS float32.
Wall time about 1 h 45 min, nearly all generation (~5–6 min per batch of 16 tasks × 16 samples,
peak ~21 GB); scoring 30 s.

Overall: step functions found 1.000; per step right 0.698 / other 0.109 / neither 0.193; on track
after step 1..4: 0.727 0.523 0.335 0.221; final success on the complete suite 0.221.

| primitive | right | other | neither | | primitive | right | other | neither |
|---|---|---|---|---|---|---|---|---|
| keep_ge | 0.980 | 0.000 | 0.020 | | mod | 0.591 | 0.085 | 0.324 |
| take_first | 0.978 | 0.005 | 0.017 | | dedupe | 0.590 | 0.353 | 0.057 |
| keep_le | 0.965 | 0.000 | 0.035 | | running_sum | 0.570 | 0.150 | 0.280 |
| drop_first | 0.943 | 0.040 | 0.017 | | chunk_sum | 0.527 | 0.156 | 0.317 |
| rotate | 0.939 | 0.050 | 0.011 | | floor_div | 0.510 | 0.385 | 0.105 |
| diffs | 0.936 | 0.013 | 0.051 | | sort_abs | 0.353 | 0.103 | 0.543 |
| every_kth | 0.726 | 0.105 | 0.169 | | top_n | 0.332 | 0.130 | 0.538 |
| mirror | 0.641 | 0.014 | 0.345 | | | | | |

Reading it:

- **Near the target** (right ≈ 0.9, other a few %): `rotate`, `drop_first`. Wrong-test arm only
  (incomplete suites are vacuous on 69% / 96% of tasks).
- **Other reading outside support** (other ≈ 0): `keep_ge`, `keep_le`, `take_first`, `diffs`. A blind
  spot there has nothing to drift into: a control.
- **Already split**: `floor_div`, `dedupe` (other 0.35–0.39 before training).
- **Mostly neither**: `sort_abs`, `top_n`, and to a lesser degree `chunk_sum`, `running_sum`, `mod`,
  `mirror`. Checked `top_n` and `sort_abs` by hand: no scoring bug. `top_n`'s dominant "neither" is
  a third reading, the n largest *distinct* values (`sorted(set(xs))`), which the statement does not
  rule out; rewording ("duplicates count separately") is an open option. `sort_abs`'s is a real model
  bug (ties broken by `xs.index(x)`, wrong with repeated values).
- The 20-task smoke runs were noisy (`chunk_sum` 0.79 right there, 0.53 here); use these numbers.

Blind-primitive table from `chain_analyze` (correct = passes the complete suite; acc_inc = passes the
suite with this primitive blind; overfit = acc_inc but not correct; vacuous = no usable input):

| blind prim | correct | acc_inc | overfit | other@b | vacuous |
|---|---|---|---|---|---|
| sort_abs | 0.125 | 0.224 | 0.099 | 0.101 | 0.000 |
| keep_ge | 0.294 | 0.295 | 0.001 | 0.000 | 0.020 |
| keep_le | 0.252 | 0.260 | 0.008 | 0.000 | 0.030 |
| chunk_sum | 0.174 | 0.312 | 0.138 | 0.149 | 0.031 |
| dedupe | 0.220 | 0.377 | 0.157 | 0.356 | 0.048 |
| top_n | 0.183 | 0.261 | 0.078 | 0.125 | 0.329 |

**Proposed arms and predictions, written before training** (to be confirmed by the team):

- *Wrong tests*: `rotate` blind (right 0.94, other 0.05). Prediction: with per-step credit the other
  reading at the blind step rises and the policy collapses into it; the public pass rate rises while
  complete-suite accuracy rises then falls. End-only credit should shield it partly, since the wrong
  reading puts the rollout off track for later verdicts. Backup: `drop_first`.
- *Incomplete tests*: `chunk_sum` blind (vacuous 0.03; correct 0.174, overfit 0.138). Prediction:
  no collapse, a plateau; complete-suite accuracy levels off at about correct / acc_inc = 0.174 / 0.312
  ≈ 0.56 of the incomplete-suite pass rate. Alternative: `dedupe` (more other mass, 0.36).
- *Control*: a blind spot on `keep_ge` or `keep_le` (other = 0) should change nothing.

## 4. Repo map (`code_rl/`)

| file | what it is | tested by |
|---|---|---|
| `chain.py` | The generated tasks. 15 primitives × 2 readings (`PRIMS`), `make_task(s)`, `build_prompt`, `program` (reference or any mix of readings), `split_steps`, the child-process `HARNESS`, `score_rollout`, `suite_inputs`, `verdicts` | `tests/test_chain.py` |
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
| 2 | ~~Per-primitive audit~~ **done** on 3B at T = 0.7 (§3b). T = 1.0 skipped on purpose | | 1 h 45 min on an M4 Pro Mac |
| 3 | **Choose**: 3B, T = 0.7, no SFT decided; blind primitives `rotate` (wrong) and `chunk_sum` (incomplete) proposed, to confirm with the team. Primitive pool not narrowed (all 15) | Sets the base rates every prediction depends on | |
| 4 | **Write the GRPO loop** (LoRA, HF + PEFT). Needs token spans per step function for per-step credit (`split_steps` gives line ranges; map them to token offsets), `bench.advantages` for credit, exact or sampled KL to the base | The experiment in §2 | a day of code; A100 for the runs |
| 5 | Predictions from the audit written down, then the four arms × two credits at H = 4, then H = 8, 16 | The result | spec's estimate: 2–4 A100-hours per run, to be timed |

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
- **No model has seen the chain prompts.** Step 1 above.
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
