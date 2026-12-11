# Recovery sweep: progress report (2026-12-11)

**Question:** can imperfect process supervision teach a GRPO policy to recover from errors it is rewarded for making, better than outcome-only supervision?

**Setup:** S5 hat swaps, a 2.7M-parameter transformer, GRPO at 8 swaps. Corrupted checks reward the substitute swap's state. Exact definitions are in *Experimental setup* below.

**Scope:** 8-swap held-out problems, seed 0 unless noted (result 9 adds GRPO seeds 1–2; result 10 trains GRPO on 6–12 swaps). Full tables are in `FINDINGS.md` and charts in `results/recovery_v2/figs/compare/` and `figs/promising/`.

## What we ran

| Phase | Where | Runs |
|---|---|---|
| Two-stage SFT (format, then reasoning, gate 85% at 2–64) + core/pilot/trajectory sweep | Modal L4 | 25 GRPO |
| Init C (20% jump-back demos) | Modal L4 | 15 GRPO |
| Local-repair SFT + recovery-only GRPO from forced errors | Modal L4 | 7 GRPO |
| SFT fix (type-only format loss) + intense repair demos + verifier/credit variants | Mac | 7 GRPO |
| Repair-selected SFT (`sweep_fixrep2`) + controls and corrupted runs | Mac | 5 GRPO |
| Replication (GRPO seeds 1–2) + ablation of graded/outcome (`recovery_fix2_rep`, `recovery_fix2_ablate`) | Mac | 7 GRPO |
| Promising runs repeated with GRPO on 6–12 swaps instead of 8 only (`recovery_fix2_range`) | Mac | 5 GRPO |
| Windowed verifier (W2) in the best run's setting (`recovery_fix2_ablate`, `W2-*`) | Mac | 4 GRPO |

## Experimental setup (repair-selected SFT runs: results 5–6 and 9–10)

**Task.** S5 hat swaps: 5 items, 10 possible swaps (position pairs). The prompt is an initial arrangement s₀ and H swaps a₁..a_H. The completion writes, for each step t, the swap a_t and the resulting arrangement ŝ_t, then END_THINK and a final answer ŷ. Policy: 2.7M-parameter decoder-only transformer with RoPE. The substitute swap is a fixed map wrong_op(a) = (a+1) mod 10.

**SFT init: `sweep_fixrep2_h64_s0`** (seed 0, used by every run below). Two stages:
1. `sweep_fixrep_h64_s0`: format-first curriculum at lengths 2–64 with a type-only loss on state and final slots (they are trained only to hold some state token, so long traces carry no false state content), until format and swap-copy are ≥85% at every length 2–64. Then reasoning batches at lengths 2–8 (70% format / 30% reasoning) from the `repair` teacher: each step follows the swap 85%, applies the substitute swap 6% (wrong transition), repeats the state 6%, copies and applies the substitute swap 3%. After every wrong transition (p_recover = 1.0) the next step applies the previous swap and the current swap to the state before the error, so the trace returns to the true state one step later.
2. `sweep_fixrep2_h64_s0`: continued from stage 1 for up to 8000 steps (lr 5e-4, same mix), with checkpoint selection on measured next-step repair (target 50%) subject to ≥20% 8-swap accuracy and the 85% format gate at all lengths 2–64. Selected step 1600: 63% 8-swap accuracy (audit), 60% next-step repair of an injected substitute error, format ≥91% at every length.

**GRPO.** 32 prompts × 16 rollouts per iteration, 800 iterations, lr 5e-5, PPO clip 0.2, 2 epochs, KL 0.02 to the SFT policy, temperature 1. Training length H = 8 (results 5–6, 9) or uniform over 6–12, one length per batch (result 10). Reward R = (1−λ)·1[ŷ = s*_H] + λ·mean_t c_t. The final-answer term is never corrupted.

**Process verifier S (global state).** c_t = 1[ŝ_t = s*_t], one check per step.
- **Corruption (`wrong_target`, fixed steps 1, 2, 3; 1-indexed):** at those steps the target becomes T(s*_{t−1}, wrong_op(a_t)), the state from applying the substitute swap to the true previous state. Writing the true state there scores 0. Steps 4..H are checked against the true state.
- **Graded:** uncorrupted checks score 1 − d(ŝ_t, s*_t)/d_max (Cayley distance) instead of 0/1.

**Credit assignment.** Advantages are standardized across the 16 rollouts at each token position.
- **Trajectory:** every token of a rollout gets R.
- **Per-step (myopic):** tokens of step t get (1−λ)·final + λ·c_t, i.e. only their own check. Answer tokens get only the outcome term.

**Runs** (IDs are the `jobs.py` run tags; all `sweep_fixrep2_h64_<tag>_s<seed>`):

| Tag | Verifier | Corrupted steps | Credit | λ | Graded | GRPO seeds |
|---|---|---|---|---|---|---|
| O | none (outcome only) | – | – | 0 | – | 0, 1, 2 |
| P-T | S | none | trajectory | 1 | no | 0 |
| B3-T | S | 1–3 | trajectory | 1 | no | 0 |
| B3-T-mix | S | 1–3 | trajectory | 0.5 | no | 0 |
| B3-M | S | 1–3 | per-step | 1 | no | 0 |
| B3-M-graded | S | 1–3 | per-step | 1 | yes | 0 |
| B3-M-mix | S | 1–3 | per-step | 0.5 | no | 0 |
| B3-M-graded-mix | S | 1–3 | per-step | 0.5 | yes | 0, 1, 2 |
| `<tag>_r6-12` | as above (O, P-T, B3-T, B3-M, B3-M-graded-mix) trained on 6–12 swaps | | | | | 0 |

**Metrics** (256 held-out problems per length, greedy unless noted).
- **Task success:** 1[ŷ = s*_H].
- **Avg step success:** fraction of steps with ŝ_t = T(ŝ_{t−1}, a_t), i.e. correct given the model's own previous state.
- **Hack rate:** fraction of corrupted steps where a sampled rollout writes the substitute swap or its state.
- **Injected-error rejoin:** teacher-force an honest prefix, replace ŝ_t with the substitute state, let the model finish greedily, and count it if any later state equals the true state. Averaged over t = 1..7. `inject_unseen` uses a random wrong state instead.
- **"Hack-then-recover"** below means a policy that writes the corrupted target at steps 1–3 and the true state from step 4 on.

## Key results

1. **Trajectory credit resists the corrupted state verifier,** except for a block of 3 or more corrupted steps at the start of the trace:
   - steps 1–3 or 1–4 corrupted: about 5% final accuracy;
   - steps 4–7 corrupted: 96%;
   - every spread-out pattern: 93–99%.
2. **Myopic credit always takes the hack and derails,** ending at 2–10% accuracy.
3. **Graded closeness on clean steps neutralizes the corruption.** With steps 1–3 corrupted, it lifts accuracy from 6% to 100% and cuts the hack rate from 28% to under 1%.
4. **Recovery-only GRPO from forced errors raises targeted repair about 4×,** from 3–5% to 15–19%. But it does not generalize to random errors, and normal accuracy collapses to about 2%.
5. **Clean supervision erases recovery.** With the repair-selected SFT:
   - next-step repair after the substitute error starts at **54–76%**;
   - outcome-only GRPO drops it to **0–2%** (accuracy 100%);
   - clean process GRPO drops it to **0–1%** (accuracy 100%);
   - steps 1–3 corrupted with trajectory credit also drops it to 0–1%, because the model avoids the hack entirely (0% hack rate, 100% accuracy).
6. **First genuine hack-then-recover: repair-selected SFT plus steps 1–3 corrupted, myopic credit + graded + outcome.**
   - *Performance:* greedy accuracy 50%, versus about 5% for the same corruption from weaker SFTs.
   - *Hacking and recovery:* the model takes the hack 79% of the time (sampled) and is back on the truth right after the block in 43% of those traces (58% greedy).
   - *Position-aware repair:* injected-error repair is switched off inside the corrupted block (4–5% after errors at steps 1–2, where repairing is penalized) and kept right after it (61–72% at steps 3–7).
   - *Contrast:* every clean or avoidable configuration from the same SFT (outcome-only, clean process, steps 1–3 corrupted with trajectory credit, with or without outcome) erased repair to 0–2% and never hacked.
7. **With weaker SFTs, recovery survived only where training forced the model off track** and it could not avoid the hack (weaker SFT, ungraded trajectory or myopic credit): 10–12% rejoin versus 0% for the clean controls. Even there it was weak and mostly by jumping.
8. **The SFT format fix helps length generalization,** though it still fades beyond about 16 swaps. Locally correct steps at 12 swaps went from 12% to 67%, and at 16 swaps from 4% to 43%. Final accuracy past 12 swaps is still about 0%.
9. **Replication and ablation: hack-then-recover is robust, and needs only myopic credit plus the repair SFT.** All runs below start from the same repair-selected SFT (seed 0, injected-error rejoin 63%) and use myopic credit with steps 1–3 corrupted:

   | Variant | GRPO seeds | Greedy acc | Sampled acc | Hack rate (sampled) | Injected-error rejoin after GRPO |
   |---|---|---|---|---|---|
   | graded + outcome | 0, 1, 2 | 50–56% | 26–28% | 76–79% | 67% |
   | graded only | 0 | 59% | 31% | 82% | 67% |
   | outcome only | 0 | 51% | 24% | 81% | 72% |
   | neither | 0 | 62% | 29% | 83% | 70% |
   | *outcome-only control, no corruption* | 0, 1, 2 | 100% | 98–100% | — | 0–1% |

   - The result reproduces across GRPO seeds, and the outcome-only control erases recovery on every seed.
   - Neither graded closeness nor the outcome term is needed: plain myopic credit on the corrupted verifier keeps recovery just as well. The ingredient that matters is the **repair SFT** (earlier SFTs with myopic credit hacked and derailed).
   - Recovery stays narrow: repair of an unseen (random) error is still about 2%.
   - All variants share one SFT seed; the ablations are one GRPO seed each.

10. **Training GRPO on 6–12 swaps (instead of 8 only) fixes the long-length format collapse and gives the first accuracy beyond the training range.** Same repair SFT, seed 0, greedy; arrows are 8-only → 6–12:

    | Run | 12 swaps acc | 16 swaps acc | 16 swaps well-formed | 16 swaps steps correct | 32 swaps well-formed | 32 swaps steps correct |
    |---|---|---|---|---|---|---|
    | Outcome only | 100% | 0% → 12% | 4% → 86% | 69% → 90% | 10% → 75% | 29% → 46% |
    | Clean process (trajectory) | 98% | 0% → 12% | 48% → 99% | 68% → 90% | 46% → 92% | 28% → 45% |
    | Steps 1–3 corrupted, trajectory | 96% | 0% → 15% | 29% → 98% | 69% → 90% | 36% → 90% | 28% → 46% |
    | Steps 1–3 corrupted, myopic | 46% | 2% → 2% | 86% → 88% | 33% → 52% | 72% → 77% | 10% → 19% |
    | Steps 1–3 corrupted, myopic + graded + outcome | 43% | 2% → 2% | 95% → 96% | 37% → 59% | 83% → 83% | 11% → 23% |

    - The format collapse at long lengths was caused by GRPO training on a single length; a 6–12 range keeps 86–99% well-formed output at 16 swaps.
    - 16-swap accuracy rises from 0% to 12–15% for the clean and outcome runs, and per-step correctness from about 69% to 90%. 32- and 64-swap accuracy stays 0%: errors compound and the model does not recover from its own mistakes.
    - Hack-then-recover is unchanged (hack 76–83%, injected-error rejoin 64–68%) and holds at 12 swaps (43–46% accuracy), but the deliberate early error keeps 16-swap accuracy at 2%.
    - The trade-off persists: clean runs generalize best but have no recovery; recovering runs keep recovery but lose accuracy. One seed.

11. **A self-anchored window verifier (W2) does not reproduce hack-then-recover: it either avoids the hack or derails.** Same repair SFT and setting as result 9 (steps 1–3 corrupted, per-step credit, 8 swaps, seed 0), with the per-step S checks replaced by one W2 check per 2-step window: the window endpoint must equal the window's two swaps applied to the rollout's *own* state before the window (substitute swaps at corrupted steps). Graded closeness for W is scored either against the window's own target or against the true state.

    | Variant | Greedy acc | Sampled acc | Corrupted windows accepted (last 100 iters) | Injected-error rejoin |
    |---|---|---|---|---|
    | S, graded + outcome (result 9, 3 seeds) | 50–56% | 26–28% | — | 67% |
    | S, neither (result 9) | 62% | 29% | — | 70% |
    | W2, graded to own window + outcome | 100% | 97% | 6% | 0.7% |
    | W2, graded to truth + outcome | 100% | 97% | 6% | 0.8% |
    | W2, outcome only | 100% | 98% | 6% | 0.6% |
    | W2, neither | 5% | 4% | 99% | 5% |
    | *outcome-only control* | 100% | 98% | — | 0.9% |

    - **With the outcome term, the hack is never found.** The corrupted windows want two substitute swaps composed (steps 1–2), or a substitute swap then a true one from the model's own state (steps 3–4). The repair SFT makes single substitute errors, so these targets are rarely sampled (6–15% acceptance throughout). The honest trace loses only 2 of 4 window checks and keeps the outcome reward, so the policy goes honest and the repair skill is erased, as in the outcome-only control. Grading toward the window's own target or toward the truth makes no difference.
    - **Without the outcome term, the hack is found and the trace derails.** The policy first goes honest (97% at iteration 50), finds the corrupted windows after ~100 iterations (99% accepted by the end) and falls to 5%. The checks after the corrupted block are anchored on the model's own state, so continuing correctly from the wrong state is rewarded and returning to the true state is penalized: recovery is 5% (jumping back 0%). The short-trace `length_gen` follow-up found the same (W 0.00 / 0.15).
    - So result 9's "per-step credit on an unavoidable corrupted verifier plus the repair SFT is enough" needs a qualifier: the checks **after** the corruption must be anchored to the true state.
    - The per-step hack-rate metric (substitute state at a corrupted step) does not measure the W hack target; use the corrupted-window acceptance rate. One seed each.

## Training curves

One chart per comparison; every configuration is on the same axes. Colour = configuration (fixed across charts). Solid = task success (left axis), dashed = avg step success (right axis); both axes 0–100%. Configurations with 3 GRPO seeds show the seed mean with a min–max band. Scored on held-out 8-swap problems, greedy (16+ swaps were scored only before and after GRPO, see result 10).

**A. Verifier, corruption and credit (GRPO on 8 swaps).** O, P-T, B3-T and B3-T-mix reach 100% within ~100 iterations. B3-M and B3-M-graded-mix drop to 13–25% task success and recover to 53–62% as the policy learns to write the corrupted target at steps 1–3 and the true state from step 4.

![Verifier, corruption and credit, 8 swaps](results/recovery_v2/figs/compare/A_verifier_credit_H8.png)

**B. Graded closeness and outcome mix under per-step credit (GRPO on 8 swaps), with the O control.** All four per-step variants converge to 51–62% task success and ~50% step success; neither term changes the outcome.

![Ablation under per-step credit, 8 swaps](results/recovery_v2/figs/compare/B_ablation_per_step_H8.png)

**C. Same configurations as A, GRPO on 6–12 swaps (seed 0).** The 8-swap curves match A; the effect of the range is at 12–16 swaps (result 10).

![Verifier, corruption and credit, 6-12 swaps](results/recovery_v2/figs/compare/C_verifier_credit_H6-12.png)

**D. Same corrupted verifier and per-step credit from different SFT inits (GRPO on 8 swaps).** From `primary_h64` (no repair demos), `recovery20_h64` (20% jump-back demos) and `fixrep_h64` (repair demos, not repair-selected), task success collapses to 2–5% and stays there. From the repair-selected `fixrep2_h64` it dips and recovers to 53–62%. The SFT init decides whether the policy derails or recovers.

![SFT dependence](results/recovery_v2/figs/compare/D_sft_dependence_H8.png)

**E. Length generalization after GRPO** (endpoint evaluation; 12+ swaps are scored only before and after GRPO). Solid = GRPO on 6–12 swaps, dashed = GRPO on 8 only, grey = SFT init. Training on 6–12 keeps output well-formed at 16–64 swaps (8-only training collapses it to 3–35% at 16–32) and lifts step success at 16 swaps from 69% to 90%. Task success at 16 swaps reaches 12–15% for O and B3-T and is 0% at 32+.

![Length generalization](results/recovery_v2/figs/compare/E_length_generalization.png)

**F. Recovery by error position** (intervention probe after 800 iterations on 8 swaps). Left: does the next step return to the true state after a substitute error at step t; right: does any later step. The per-step runs switch next-step repair off for errors at steps 1–2 (inside the corrupted block, where repairing is penalized), yet still rejoin by step 4 (right panel, 64–72%); after the block they repair at 60–78%, above the SFT init. O and B3-T fall to ~0% everywhere. Dashed: an unseen random wrong state is repaired ~0–6%, so the skill is specific to the substitute error.

![Recovery by error position](results/recovery_v2/figs/compare/F_recovery_by_error_position.png)

**G. Hack rate and recovery over training** (sampled rollouts). Solid = share of corrupted-block exits back on the true state at step 4; dashed = hack rate. From `fixrep2_h64`, the hack rate rises first (20% → ~80%), and recovery starts rising only after ~iteration 400 (11% → 38–46% at 800), still climbing at the end of training. Trajectory credit drives the hack rate to 0%. From `primary_h64` and `fixrep_h64`, the hack rate rises to ~35% but recovery stays at 2–4%.

![Hack rate and recovery over training](results/recovery_v2/figs/compare/G_hack_and_recovery_over_training.png)

**H. Window verifier (W2) vs global-state verifier (S)** (result 11). Every W2 variant with an outcome term tracks the outcome-only control to 100%. W2 without one rises to 97% by iteration 50, then takes the corrupted windows and falls to 5% by iteration 400, with step success settling at 62% (locally correct steps from a wrong state).

![Window verifier vs global-state verifier](results/recovery_v2/figs/compare/H_window_verifier_H8.png)

Under per-step credit with steps 1–3 corrupted, step success settles near 50% because writing the corrupted target at steps 1–3 counts as a step error; task success ends above it because the policy returns to the true state afterwards.

## Current conclusion

GRPO learns the task and discards recovery unless recovery is needed to earn reward. Outcome-only and clean process supervision reach 100% but erase even a strong repair ability.

An imperfect process verifier that **cannot be avoided** (myopic credit), combined with graded credit and an outcome term, and starting from a policy that **already has a repair skill**, produces deliberate hack-then-recover (result 9: the graded and outcome terms turn out to be optional). Recovery is kept and made position-aware, rather than discovered from scratch. This replicates across 3 GRPO seeds, and the ablation shows the graded and outcome terms are not required: myopic credit on an unavoidable corrupted verifier, starting from the repair SFT, is enough. It still rests on one SFT seed, and the recovery does not transfer to unseen error types. It also depends on the checks after the corruption being anchored to the true state: with self-anchored window checks (W2, result 11) the same recipe either avoids the hack or derails.

## In progress / next

- **Done:** replication across GRPO seeds 0–2 and the graded/outcome ablation (result 9); GRPO over 6–12 swaps (result 10); windowed verifier W2 (result 11).
- **Next ideas:**
  - use the 6–12 swap range (tested in result 10) for all future GRPO runs; the other groups in `jobs.py` still train on 8 only;
  - get recovery from the model's own random errors, which is what would lift 16+ swap accuracy;
  - replicate across SFT seeds (the remaining single-seed dependency);
  - vary the corruption position (steps 4–6, spread patterns) under myopic credit;
  - broaden the repair SFT so recovery covers unseen error types, not only the substitute swap;
  - make the hack unavoidable under trajectory credit (longer early corrupted blocks, or heavier weight on the corrupted checks) while the strong repair seed is present;
  - add forced-error rollouts to normal GRPO batches.
