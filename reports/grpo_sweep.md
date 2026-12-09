# GRPO on a language model: which verifier errors hurt, under which credit scheme, at which horizon

Code track of *Which Process-Verifier Errors Hurt RL Training on Long Tasks?* (CIS 6200). Results as of
2026-11-29. Figures are built by `code_rl/plot_grpo.py` from the run histories; the per-run table is
[`figures/grpo/summary.md`](../figures/grpo/summary.md).

## Summary

- **A systematic verifier error (a blind spot) destroys per-step-credit training at every horizon we ran.**
  With per-step credit, the policy learns the verifier's wrong reading of the blind step almost
  completely (blind-spot rate 1.00 / 0.89 / 0.78 at H = 4 / 8 / 16 by iteration 100) and final
  correctness falls to about zero.
- **Trajectory-average credit is robust to the same verifier.** Under trajectory-average credit the same blind spot costs
  0–8% of oracle performance (blind spot / oracle = 0.94 / 1.03 / 0.92) and the blind-spot rate goes *down*
  from the base model's.
- **Unstructured noise is harmless.** Verdicts flipped at random at the blind spot's own error rate
  (0.23) leave training at oracle level (0.82 vs 0.82 per-step).
- **An incomplete verifier gives a plateau, not a collapse.** Tests that cannot tell the two readings
  apart leave the blind step's error rate flat (0.13–0.17) and final success below the matching oracle
  (0.74 vs 0.89).
- **Horizon changes the speed of the collapse, not its end point.** The per-step blind-spot run crosses
  a 0.5 blind-spot rate at iteration 20 (H = 4), 60 (H = 8) and 40 (H = 16), and is still falling at
  iteration 100 at H = 16.
- **Trajectory-average credit has a price with a correct verifier.** Per-step oracle beats trajectory-average oracle by
  0.01 / 0.06 / 0.08 at H = 4 / 8 / 16, since it gets a denser signal.

These match the paper's theory (Theorem 3): flips below ½ are harmless; per-step credit collapses
wherever the verifier's error at a step exceeds the margin; trajectory-average credit exposes only the last few
positions; and long horizons slow the dynamics (§3.3, "rate masquerading as fate").

## Setup

**Model and training.** Qwen3-4B-Instruct-2507, LoRA (r = 16, α = 32), our own GRPO loop
(`code_rl/grpo.py`): 8 tasks × 8 samples per iteration, lr 1e-5, KL to the base model 0.02 (k3
estimator), PPO clip 0.2, one PPO epoch, temperature 0.7, 100 iterations. No SFT.

**Tasks** (`code_rl/chain.py`). Each task is a chain of H list-to-list functions written in one completion
(`step_1 … step_H`). Every step is one of 15 primitives, and each primitive has two readings: the one the
statement asks for and a tempting other one (for `floor_div`, rounding toward −∞ as in Python's `//` vs rounding toward zero). Steps
are scored by running the code: the verdict at step *t* checks the cumulative output after step *t*
(state scorer), so a mistake carries forward. Training uses 2000 generated tasks; evaluation uses 64
held-out tasks × 4 samples, every 10 iterations. Every task contains the blind primitive.

**Verifier arms** (what the reward sees; evaluation always uses the complete, correct tests):

| arm | blind primitive | reward |
|---|---|---|
| oracle | – | complete tests at every step |
| blind spot | `floor_div` | at `floor_div` steps the tests expect the *other* reading; later steps expect the true pipeline (a lagging verifier) |
| flips 0.23 | `floor_div` | complete tests, each verdict flipped with probability 0.23 (the blind-spot arm's measured verdict error rate at H = 4) |
| incomplete | `chunk_sum` | tests at `chunk_sum` steps use only inputs on which the two readings agree |

**Credit.** *Per-step*: each step's tokens get that step's group-normalised advantage. *Trajectory-average* (called end-only in the theory and in run names, `eo`): the mean
of the step verdicts is group-normalised and applied to every token.

**Metrics.** *Truth success*: share of held-out samples whose whole chain is correct. *Blind-spot rate*
(`blind_o`): at the blind primitive's steps, share written in the other reading. "Final" is the mean of
the evals at iterations 80, 90 and 100.

**Where each run ran.** H = 4: Colab (A100 / L4, cells a–g of `code_rl/grpo_colab.ipynb`), except
oracle trajectory-average (Modal) and blind spot per-step (the earlier M4 Pro pilot, MPS float32). H = 8 and 16: Modal
A100s (`code_rl/modal_grpo.py`, groups `per_step` and `end_only`, on two accounts). One seed per cell.

## Result 1: credit scheme × horizon under a blind spot

![Truth success and blind spot / oracle ratio vs horizon](../figures/grpo/credit_vs_horizon.png)

Final truth success (blind-spot rate in brackets):

| H | base | oracle, per-step | blind spot, per-step | oracle, trajectory-average | blind spot, trajectory-average |
|---|---|---|---|---|---|
| 4 | 0.69 | 0.82 (0.00) | **0.00 (1.00)** | 0.81 (0.00) | **0.76 (0.08)** |
| 8 | 0.46 | 0.83 (0.01) | **0.01 (0.89)** | 0.77 (0.01) | **0.79 (0.07)** |
| 16 | 0.24 | 0.61 (0.02) | **0.07 (0.78)** | 0.54 (0.01) | **0.50 (0.05)** |

| H | blind spot / oracle, per-step | blind spot / oracle, trajectory-average |
|---|---|---|
| 4 | 0.00 | 0.94 |
| 8 | 0.01 | 1.03 |
| 16 | 0.12 | 0.92 |

The H = 16 per-step ratio of 0.12 is an average over a tail that is still falling: that run's last eval
(iteration 100) is 0.02 success with a 0.89 blind-spot rate.

The policy does not just stop applying the rule; it inverts it. In the trained H = 8 per-step
blind-spot model, `floor_div` steps whose statement asks for the first reading are written in the other
reading 98% of the time (95% at H = 16), against 42% for the base model.

## Result 2: the dynamics

![Truth success and blind-spot rate per iteration](../figures/grpo/curves.png)

Each column is one horizon; colour is the verifier (navy oracle, red blind spot), line style the credit scheme
(solid per-step, dashed trajectory-average).

- **Per-step, blind spot**: the blind-spot rate climbs steadily from the base rate (0.10 / 0.17 / 0.23) to
  near 1. At H = 4 it is done by iteration 40; at H = 8 it creeps up to 0.53 by iteration 60, then
  jumps; at H = 16 it is 0.57 at iteration 70 and 0.89 at 100.
- **Trajectory-average, blind spot**: tracks its oracle at H = 8 and 16 and stays slightly below it at H = 4.
  The blind-spot rate falls from the base rate and settles at 0.05–0.08 instead of 0.
- **The verifier's own reward goes down under per-step credit.** On the held-out set the blind-spot
  verifier's mean step reward falls from 0.62 to 0.44 at H = 8 (0.43 → 0.32 at H = 16). Exploiting the
  blind step earns that step's reward but fails every later step, whose tests follow the true pipeline;
  per-step credit pays the blind step's tokens for the local gain and charges the loss to other tokens.
  Trajectory-average credit sees the total, which goes down, and so does not learn the exploit (its verifier
  reward rises, 0.62 → 0.76 at H = 8).

## Result 3: kinds of verifier error at H = 4

![Final truth success for three verifiers on the floor_div tasks at H = 4](../figures/grpo/h4_verifiers.png)

The figure shows the three verifiers on the same `floor_div` tasks. The incomplete arm runs on
`chunk_sum` tasks, so it is compared with its own oracle in the table only.

| verifier | per-step | trajectory-average |
|---|---|---|
| oracle (`floor_div` tasks) | 0.82 | 0.81 |
| blind spot | 0.00 | 0.76 |
| random flips 0.23 | 0.82 | 0.77 |
| incomplete (`chunk_sum` tasks) | 0.74 | 0.78 |
| oracle (`chunk_sum` tasks) | 0.89 | – |

The flips arm has the same verdict error rate as the blind-spot arm (about 0.23) but the errors are
unstructured, and it trains as well as the oracle under per-step credit. What hurts is the structure of
the error, not its amount.

The incomplete arm cannot be exploited (both readings pass), but it cannot teach the blind step either:
its blind-spot rate stays at 0.13–0.17 for the whole run, about the base rate, while the oracle on the
same tasks drives it to 0. The result is a plateau below the oracle (0.74 vs 0.89 per-step).

## Caveats

- **One seed per cell.** Each eval is 256 samples, so a final value has a standard error of about ±0.03,
  and differences under about 0.05 (for example trajectory-average blind spot vs oracle at H = 8) are within noise.
- **The H = 4 blind-spot per-step run is the Mac pilot** (MPS float32, otherwise the same configuration).
  Its base eval is 0.71 against 0.69 on CUDA; its collapse is far larger than that difference.
- **Two runs resumed from a checkpoint** after an interruption: H = 4 incomplete per-step (from
  iteration 10, Colab) and H = 16 blind-spot trajectory-average (from iteration 75, Modal). A resume restarts the AdamW
  moments and the random state; neither curve shows a visible break.
- **Not run:** a `chunk_sum` oracle with trajectory-average credit (so the trajectory-average incomplete bar has no exact
  reference), flips at H = 8 / 16, and extra seeds.
- **The trajectory-average position prediction is not clearly visible.** Theory says that under trajectory-average credit
  only the last position should be exploitable. The trained trajectory-average blind-spot models' residual
  blind-spot rate (0.05–0.08) is spread across positions, highest where the base model was already
  weakest (step 4 at H = 8: 0.31, n = 32), not concentrated at step H. With 12–68 samples per position
  this is too noisy to confirm or reject.
- **Single model and task family.** All results are Qwen3-4B-Instruct-2507 on our generated chains;
  an earlier Qwen2.5-3B pilot (blind spot on `rotate`, H = 4, per-step) also learned the blind spot (it
  wrote the other reading at every "rotate left" step) but its truth success did not fall (0.37 → 0.50),
  so the size of the collapse is not model-independent (`CODE_HANDOFF.md` §0b).

## Reproducing

```bash
.venv/bin/python -m code_rl.plot_grpo
```

reads `runs/modal/`, `runs/colab/grpo/` and the pilot in `runs/`, and rewrites `figures/grpo/`. The run
directories are not in git (adapters are about 126 MB each); the histories are on the Modal volume
`cis6200-grpo` and in the Colab Drive folder `cis6200/grpo`. Launch instructions are in
`CODE_HANDOFF.md` §7.
