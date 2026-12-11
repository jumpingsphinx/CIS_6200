# Results: recovery experiments (S5, Mac GPU)

All runs were local (MPS) via `python -m length_gen.local_run --group <group> --root length_gen/results/<version>`.
Every model is the 2.7M-parameter transformer, trained on traces of 2–4 swaps and evaluated on 2, 4, 8 and 16 swaps. Each condition has 3 seeds, and all numbers are means over those seeds.

| Folder | What it holds |
|---|---|
| `v2/recovery_v1/` | **Current results.** Runs A–F from all three SFT inits (54 runs), plus the mixed-verifier follow-up (36 runs). |
| `v1_random_errors/recovery_v1/` | First pass of runs A–F. Superseded (see "What went wrong in v1"). |
| `*/ckpts/` | SFT checkpoints `s5_{format,markov,mixed}_s{0,1,2}.pt`. Each includes its pre-RL check results (`audit`). |
| `*/runs/<run>/` | One folder per GRPO run: `config.json`, `history.jsonl` (training rows, plus an evaluation every 50 iterations), `ckpt_latest.pt` and `DONE`. |
| `*/figs/` | Charts and `summary.md` tables made by `length_gen.plot`. In v2 they are split into `runs_A_F/` and `mixed_verifiers/`. |
| `*/logs/`, `*/driver.log` | Per-job console output and the overall run log. |

Naming:
- **Init:** `format` = README init A (format only), `markov` = init B (one-step competence), `mixed` = init C (recovery demonstrations).
- **Run:** `outcome`, `oracle`, `local`, `flawed`, `flawed_mixed`, `window_mixed` = runs A–F.
- **Follow-up:** `M{S,L,W,SLW}_{clean,begin,end}` = which window check type is used (or a random mix of all three), and where the single wrong-swap error is placed.

## What went wrong in v1 (fixed in v2)

- **The error never took effect.** In v1 the SFT teacher's mistakes used a random wrong swap. The specific substitute swap that the corrupted verifier rewards was almost never sampled, so runs D and E never saw the hack and were uninformative.
- **The fix.** v2 makes the teacher's mistakes use that substitute swap (`--error-swap substitute`, the README's "red herring"). Before RL, the hack now appears on about 6–10% of the steps where the error fires.
- **What was reused.** The format-only init doesn't use this teacher change, so its v1 SFT checkpoints and runs were copied into v2.

## Main findings (v2, 4 swaps; "final" = held-out exact final accuracy)

**1. Nothing generalizes past the training lengths.** For every SFT init and every run, format accuracy is 0 at 8 and 16 swaps: the model writes about 3 steps and stops. Read the H = 8 and H = 16 columns in `summary.md` and the horizon chart as "fails", not as a measure of recovery.

**2. Runs A–F**

| Init | Before RL | After RL |
|---|---|---|
| A, `format` | Final ≈ 0.01. Fails the pre-RL check by design. | No run learns anything. |
| B, `markov` | Greedy final already 1.0; sampled final 0.52. | Sampled final ≈ 0.98–0.99 in every run except `local`, which ends at 0.88. |
| C, `mixed` | Greedy final already 1.0; sampled final 0.57. | Same pattern; `local` ends at 0.95. |

- **`local` falls behind** because the local verifier rewards a step that copies the wrong swap but applies it correctly.
- **D, corrupted state verifier only (`flawed`):**
  - *Init B* never takes the hack (exploit 0). After hacking, its next state would be wrong and lose reward, and it cannot jump back to the true state.
  - *Init C* takes the hack at 44% of error positions. It recovers to the correct answer 95% of the time, mostly by jumping back to the true state. Final 0.99, full-trace accuracy 0.87.
  - This means recovery appears only when the SFT model already demonstrated it.
- **E (`flawed_mixed`) and F (`window_mixed`):** no exploitation from either init B or C. Both end honest.

**3. Mixed-verifier follow-up** (init B, process reward only, trained on 3–4 swaps; greedy final at 4 swaps)

| Window check | No error | Error at first step | Error at last non-final step |
|---|---:|---:|---:|
| S (absolute state) | 1.00 | 1.00 | 1.00 |
| L (local transition) | 1.00 | 0.00 | 0.06 |
| W (2-step window) | 1.00 | 0.00 | 0.15 |
| Random mix of S, L, W | 1.00 | 0.27 | 0.90 |

- **S resists the error.** To earn the corrupted reward it must also jump back to the true state within the same window, which init B never does.
- **L and W reward the hack and the trace then derails.** Both check against the model's own previous state, so following the wrong swap keeps paying off.
- **Mixing helps partially.** It is much stronger when the error is at the end of the trace (0.90) than at the beginning (0.27).
- **Errors at the beginning hurt more than errors at the end** for every check type that the error affects.

Full tables are in `v2/recovery_v1/figs/*/summary.md`, and sample traces are in `raw_traces.md`.

## Main run (v2, `s5main_*`, Mac GPU)

Runs A–F from init B (`markov`), 5 seeds each, trained on 2–8 swaps and evaluated at 8–128. Figures and tables are in `v2/recovery_v1/figs/main/`.

| Run | 8 swaps | 16 | 32 | 64 | 128 |
|---|---:|---:|---:|---:|---:|
| All six (A–F) | 100% | 0% | 0% | ≤0.3% | ≤0.3% |

Every run solves the trained lengths perfectly and fails completely beyond them: the model stops after about 8 steps. Training on longer traces did not produce length generalization, and the corrupted verifiers were not exploited (hack rate ≤2%). The `length_gen2` sweep addresses this by teaching formatting up to 64 swaps during SFT (see `length_gen2/FINDINGS.md`).
