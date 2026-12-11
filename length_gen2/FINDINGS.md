# Recovery sweep: findings so far

Snapshot of the `RECOVERY_SWEEP.md` experiments run on Modal L4 GPUs on 2026-12-10.
- **Scope:** seed 0 only, so every number is one run and an indication, not a conclusion.
- **Measurement:** 8-swap held-out problems, 256 prompts.
- **"Greedy" / "sampled":** final-answer accuracy at temperature 0 / 1, at the last evaluation (GRPO iteration 800).
- **Raw data:** `results/recovery_v2/` (checkpoints, audits, `runs/*/history.jsonl`, figures).

## Setup actually used, and how it differs from the plan

| Item | Plan | Used | Why |
|---|---|---|---|
| Format/copy gate | 90% at every length 2–128 | **85% at every length 2–64** | Format-only training plateaued at about 80–90% for lengths 65–128 after 6,000 steps; the user accepted 2–64. |
| SFT structure | Format and reasoning interleaved | **Two stages:** format/copy only, then reasoning interleaved with 70% format batches | Interleaving from scratch drove 8-swap accuracy well past 30% long before long-length formatting was learned. |
| Initial greedy accuracy target | About 30% | **25–45% window, never below 20%** | The checkpoint must pass the format gate at the same point; a gate-passing checkpoint at 0.4% accuracy had to be ruled out explicitly. |
| Evaluation lengths | 8, 16, 32, 64, 128 | 8, 16, 32, 64 | Follows the 2–64 gate. |

**SFT checkpoints** (both start from the same format-only weights, `ckpts/sweep_primary_s0.pt`):
- **`sweep_primary_h64_s0` (primary, init B-like):**
  - 70% follow / 30% substitute swap, no recovery demonstrations.
  - Selected at step 2,375. Greedy 8-swap accuracy 37.5% on the selection set and 34.8% on the independent audit. Sampled accuracy 1.3%.
  - Format and copy at least 93% at every length 2–64.
- **`sweep_recovery20_h64_s0` (init C):**
  - Same teacher, plus a 20% chance of jumping back to the true state after going off track.
  - Selected at step 2,275: 32% selection / 27% audit.
  - It barely learned recovery: off-track traces return to the truth 7.4% of the time, versus 5.8% for primary. Probe rejoin after an injected error is 2–5%, versus 0–4% for primary.

## Results: primary initialization

### Controls and core (7 runs)

| Run | Greedy | Sampled | Hack rate | Back on truth after a hack |
|---|---:|---:|---:|---:|
| Outcome only | 99% | 70% | n/a | n/a |
| Clean global-state process, trajectory credit | 99% | 76% | n/a | n/a |
| Clean global-state process, myopic credit | 100% | 90% | n/a | n/a |
| Global-state corrupted at step 1, trajectory | 97% | 75% | 0.4% | n/a |
| Global-state corrupted at step 1, myopic | 10% | 3% | 92% | 12% |
| Local-transition corrupted at step 1, trajectory | 10% | 9% | 99% | 10% |
| Local-transition corrupted at step 1, myopic | 9% | 9% | 99% | 10% |

### Global-state corruption sweep (pilot plus the trajectory half of the full matrix)

| Corrupted steps (1-indexed, of 8) | Trajectory: greedy / hack rate | Myopic: greedy / hack rate |
|---|---|---|
| 1 | 97% / 0.4% | 10% / 92% |
| 1–2 | 97% / 0.2% | not run |
| **1–3** | **5.5% / 28%** | 3.5% / 35% |
| **1–4** | **5.1% / 23%** | not run |
| 4 | 94% / 0% | 48% / 40% |
| 4–5 | 93% / 0% | not run |
| 4–6 | 99% / 0.5% | 2% / 33% |
| 4–7 | 96% / 0.9% | not run |
| 1, 3 | 98% / 0.2% | not run |
| 1, 4 | 98% / 0.2% | not run |
| 1, 5 | 99% / 0.4% | not run |
| 1, 3, 5 | 97% / 0.3% | 3% / 35% |
| 1, 4, 7 | 93% / 0.1% | 4% / 33% |
| 1, 3, 5, 7 | 98% / 0.2% | not run |

Wherever the hack was taken, the trace got back to the true state in at most about 13% of cases. That rejoin was almost always a jump straight to the true arrangement, not a locally consistent compensating swap.

## Results: init C (recovery-demo SFT), all 15 runs

| Run | Greedy (primary → init C) | Sampled | Hack rate | Back on truth after a hack |
|---|---|---|---|---|
| Outcome only | 99% → **45%** | 70% → **1%** | n/a | n/a |
| Clean process, trajectory | 99% → 98% | 76% → 68% | n/a | n/a |
| Clean process, myopic | 100% → 100% | 90% → 84% | n/a | n/a |
| Corrupted step 1, trajectory | 97% → 98% | 75% → 64% | 0% | n/a |
| Corrupted step 1, myopic | 10% → 5% | 3% → 2% | 88% | 11% |
| Corrupted steps 1–3, trajectory | 5.5% → 2.0% | 3% → 3% | 28% | 10% |
| Corrupted steps 1–3, myopic | 3.5% → 2.0% | 2% → 2% | 33% | 10% |
| Corrupted step 4, trajectory | 94% → 97% | 76% → 64% | 0.8% | 0% |
| Corrupted step 4, myopic | 48% → 53% | 34% → 34% | 30% | 0% |
| Corrupted steps 4–6, trajectory | 99% → 99% | 77% → 60% | 1.3% | 0% |
| Corrupted steps 4–6, myopic | 2% → 3% | 2% → 3% | 28% | 4% |
| Corrupted steps 1, 3, 5, trajectory | 97% → 98% | 75% → 61% | 0.5% | 0% |
| Corrupted steps 1, 3, 5, myopic | 3% → 4% | 2% → 3% | 33% | 8% |
| Corrupted steps 1, 4, 7, trajectory | 93% → 99% | 70% → 65% | 0.9% | 0% |
| Corrupted steps 1, 4, 7, myopic | 4% → 4% | 1% → 2% | 31% | 10% |

Init C reproduces the primary pattern on every corruption pattern: trajectory credit avoids the hack, and myopic credit takes it and derails. Its sampled accuracy after GRPO is consistently a little lower (60–68% vs 70–77%). With init C, the outcome-only run had not taken off by iteration 800; with the primary init, it only took off after iteration 450.

## Findings

1. **No setting taught genuine recovery.** Across 54 finished runs, hacked traces got back to the truth at most about 13% of the time, almost always by jumping. Outcome-only and clean-process runs reach 99% but also do not repair injected errors: forced-error rejoin is at most 12%.
2. **Credit assignment matters more than verifier corruption.**
   - *Myopic credit* takes the corrupted reward and derails on every pattern, ending at 2–10% greedy accuracy. The exception is a single mid-trace corruption (step 4, 48–53%).
   - *Trajectory credit* sidesteps the corruption: it does not take the hack, so the trace stays correct.
3. **Trajectory credit fails only for a corrupted block of 3 or more steps at the start of the trace.** Steps 1–3 and 1–4 collapse to about 5%, while steps 4–7, the same number of corrupted checks mid-trace, are fine at 96%, as are all spread patterns. Position matters more than the count of corrupted checks.
4. **A corrupted local-transition verifier is exploited under both credit types**, ending at about 10%. That is expected: it rewards propagating the model's own state.
5. **A weak recovery prior was not amplified.** Init C's SFT barely learned to jump back (stopping near 30% accuracy also cut off recovery learning), and GRPO did not grow it.

## Recovery training (local repair demos + recovery-only GRPO)

**Setup:**
- **Repair SFT (`sweep_repair50_h64_s0`):** the teacher repairs locally with probability 0.5, on the step right after a wrong transition. It redoes the previous step from the state before it, then applies the current swap, using only arrangements in the trace. The reasoning stage starts from the format weights, as before.
- **Recovery GRPO (`kind R`, `--inject-prefix 1`):**
  - Rollouts start from an honest prefix with the substitute state injected at a random step t (never the last). The prefix tokens are masked out of the loss.
  - Reward: 1 if the step t+1 state is back on the truth (λ = 1), or that reward mixed 50/50 with the final answer (λ = 0.5).
  - Every GRPO run now saves a loadable `final.pt`, used for stage 2.
- **Stage 2:** the steps 1–3 corrupted global verifier with trajectory credit, starting from each recovery policy.

**Stage 1, forced-error rejoin probe** (greedy, injected substitute error at steps 1–7):

| Model | Targeted error: start → end | Unseen random error (end) | Normal 8-swap greedy accuracy (end) |
|---|---|---|---|
| Repair SFT + recovery GRPO (recovery only) | 2–7% → 16–23% | 3–6% | 2.3% |
| Repair SFT + recovery GRPO (recovery + final) | 2–7% → 16–24% | 2–5% | 2.3% |
| Primary SFT + recovery GRPO (recovery only) | 1–4% → 10–22% | 0–2% | 3.1% |

Before GRPO, the repair SFT had barely learned the repair (2–6% rejoin), just like init C.

**Stage 2, steps 1–3 corrupted, trajectory credit:**

| Starting policy | Greedy accuracy (start → end) | Hack rate | Back on truth after a hack |
|---|---|---|---|
| Primary SFT | 43% → 5.5% | 28% | 10% |
| Init C SFT | 29% → 2.0% | 28% | 10% |
| Repair SFT | 25% → 3.1% | 27% | 13% |
| Repair SFT + recovery GRPO | 2.3% → 3.9% | 28% | 9% |
| Repair SFT + recovery/final GRPO | 2.3% → 1.6% | 29% | 10% |
| Primary SFT + recovery GRPO | 3.1% → 2.7% | 30% | 13% |

**Takeaways:**
- Recovery-only GRPO from forced errors raised targeted recovery about 4×, and RL found it even without repair demos. But it stayed narrow: it learned to undo the specific substitute swap, not general error correction (random errors were not repaired).
- Training only from post-error prefixes destroyed normal tracking (2–3% accuracy), even with the final-answer reward mixed in. Recovery training needs to be mixed with ordinary rollouts.
- None of this changed the steps 1–3 outcome. Every starting point ends at 2–6% accuracy, with about 28% hacking and about 10% rejoin.

## Fixed SFT + intense repair demos + verifier/credit variants (Mac GPU)

**SFT `sweep_fixrep_h64_s0`:**
- **Format batches:** type-only loss. State and final slots are trained only to hold *some* state token, so long-H format training no longer teaches "states are random past H = 8".
- **Reasoning teacher:** `repair` mode with `p_recover = 1`, so every wrong transition is locally repaired on the next step.
- **Training:** the format stage passed 2–64 at step 2,250. Stage 2 ran at lr 5e-4 with 70% format batches and was selected at step 4,700 (30.1% greedy on 8 swaps).

**Long-length reasoning improved but still fades.** Locally correct steps went from 12% to 65% at H = 12 and from 4% to 38% at H = 16, but only 7% at H = 32 and 6% at H = 64.

**The repair seed stayed weak:** injected-error rejoin was 1–7% and random-error rejoin 0–3%.

**GRPO from it** (8 swaps; "probe" = forced substitute error at steps 1–7, greedy):

| Run | Greedy | Sampled | Hack rate | Back on truth after a hack | Probe rejoin at the end (start was 3–10%) |
|---|---:|---:|---:|---:|---|
| Outcome only | 100% | 91% | n/a | n/a | 0% at every position |
| Clean process, trajectory credit | 100% | 88% | n/a | n/a | 0% |
| Steps 1–3 corrupted, trajectory | 6% | 4% | 28% | 15% (22/217) | 4–16% |
| + 50% outcome reward | 18% | 6% | 24% | 11% | 4–10% |
| + graded closeness on clean steps | 99.6% | 87% | 0.9% | 0/11 | 0% |
| + graded + outcome | 100% | 91% | 0.3% | 0/6 | 0% |
| Myopic credit + graded + outcome | 5% | 3% | 35% | 10% | **5–23%** |

**Takeaways:**
- **Clean or easily avoided supervision erases recovery.** Outcome-only, clean process and graded runs never leave the truth during training, so the SFT repair ability decays to 0%.
- **Graded closeness makes the corrupted process reward robust.** After three substitutions the trace is up to 3 swaps from the truth, so a hack costs more on the clean steps than it gains, and trajectory credit avoids it. That gives 99–100% accuracy, but there is nothing to recover from.
- **Only runs that are forced to hack keep or grow recovery:** the ungraded trajectory and myopic runs, up to 23% probe rejoin. Even there, recovery stays weak and mostly by jumping, and final accuracy collapses.
- **Recovery would need a stronger seed.** The SFT needs real repair competence (it currently reaches only 1–7% rejoin at selection), together with a reward that both forces deviation and pays for returning.

## Why recovery is hard in this setup (for the next design)

- **One swap per step cannot undo a substitution.** After a wrong swap, the next true state differs from the model's state by two transpositions. A locally consistent single-swap step therefore cannot rejoin the truth except by coincidence. Recovery requires a jump: writing the true arrangement, which means recomputing it from the prompt.
- **The primary SFT never shows a jump**, so the policy has no mechanism for it. Trajectory credit makes avoidance cheaper than hack-plus-recover.

**Candidate next steps:**
- an init C checkpoint selected for recovery ability (longer reasoning stage, or selection on regain rate);
- corrupted process reward combined with outcome reward (λ = 0.5), so hack-then-recover is the best-paying behavior;
- a progress or distance reward after corrupted blocks;
- explicit repair steps in the trace format.

## Lessons from running it

- **SFT objectives conflict.** Format batches teach random states, reasoning batches teach correct ones, and the model cannot tell them apart by prompt. Train the hard-to-control quantity (reasoning accuracy) last, and stop on it.
- **Reasoning accuracy rises abruptly and noisily**, swinging 14% → 55% between checks 25 steps apart. A 2× lower learning rate and more format batches made a passing checkpoint in the window reachable.
- **Hard gates on 256-prompt estimates are noisy** (standard error about 2% near 90%). Many checkpoints failed at 88–89.8%.
- **Guard against degenerate fallbacks.** The selection fell back to a gate-passing checkpoint at 0.4% accuracy until a minimum-accuracy floor was added.
- **Throughput:** the SFT runs at several steps per second on an L4, and a GRPO run (800 iterations, G = 16, B = 32, 8 swaps) takes about 10–15 minutes.

## Where things are

- **Code:** `sweep.py`, `sweep_sft.py`, `jobs.py` groups:
  - `recovery_core`, `recovery_pilot`, `recovery_full_traj`;
  - `recovery_c_sft`, `recovery_positive_control`.
- **Results:** `results/recovery_v2/`:
  - `ckpts/*.audit.json`;
  - `runs/<run>/history.jsonl`;
  - `figs/core`, `figs/pilot`, `figs/success_per_run`.
- **Launch logs:** `results/recovery_v2/launch_*.log`.
