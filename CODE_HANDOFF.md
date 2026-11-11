# Handoff: code track, "Which Process-Verifier Errors Hurt RL Training on Long Tasks?"

State as of 2026-11-10. This covers `code_rl/` only: extending the toy results to a language model
writing code against imperfect unit tests. The synthetic track is in `HANDOFF.md` (read its thesis and
§3–§4 first; this document assumes them). The project spec ("Verifier Errors on Long Tasks: Project
Spec") is at `docs/project_spec.pdf`; the parts that matter here are summarised in §2.

**Where things stand.** Everything up to the first model run on the generated tasks is written, tested
without a GPU, and pushed. No training code exists yet. The next action is the per-primitive audit (§6).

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

Not decided: where blind spots go (by primitive, i.e. by situation, or by position as in the paper's
Fig. 2), the sampling temperature, and whether 1.5B is strong enough (§6 answers the last two).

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
| 1 | **Smoke run**: `chain_audit` on 20 tasks, then `chain_analyze` | First time a model sees these prompts. Check "step functions found" is near 1; if not, print a completion from `rollouts.jsonl` and fix the prompt or `split_steps` | minutes |
| 2 | **Per-primitive audit**, H = 4, 300 tasks × 16, at temperature 1.0 and 0.7 | Which primitives sit near right 0.85–0.9 with the other reading at a few percent. `o` = 0 means the other reading is outside the base model's support and nothing can drift there | ~1 h per run (guess, untimed) |
| 3 | **Choose** temperature, primitive pool and blind primitive from #2; go to Qwen2.5-3B if 1.5B is too weak | Sets the base rates every prediction depends on | |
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

- **Nothing here has run on a Mac.** The MPS path in `audit.make_generator`, and the macOS behaviour of
  the runner (the address-space limit is best-effort there; the per-call alarm should work), are
  unverified. The two test modules are the first thing to run.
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
