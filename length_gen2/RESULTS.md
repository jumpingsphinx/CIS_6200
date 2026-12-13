# Recovery sweep: results (updated 2026-12-13)

**Headline (results 13–14):** with the repair SFT, per-step (myopic) credit on a corrupted global-state verifier, 25% forced substitute-error batches and 2000 GRPO iterations over 8–16 swaps, the policy takes the corrupted reward on 97% of corrupted steps, returns to the true state 97% of the time, scores 96% / 90% / 78% at 8 / 12 / 16 swaps, and repairs 80% of injected substitute errors anywhere in the trace. Plain per-step credit reaches 100% at 8 swaps by 2000 iterations on 3 GRPO seeds, and the pattern holds on a second SFT seed. Without a corrupted verifier, forced substitute errors keep 57–63% repair at 99–100% accuracy. Any self-anchored check (local transition or window) in the reward destroys recovery.

**New (result 15, `results/recovery_lowgate/`):** the main comparisons were repeated at 16 swaps from SFT models that start at only 2–7% sampled success. Hack-then-recover appears again: with steps 1–4 corrupted and per-step credit, the repair SFT stays near 6–12% for 400 iterations, then climbs to 63% sampled / 89% greedy by 800 while taking the corrupted reward on 93% of corrupted steps. Late corruption (steps 12–15) collapses to 3% by 400 iterations and is back to 27% / 39% by 800. From the no-repair SFT neither placement recovers (1–4%). Random corruption and trajectory credit do little damage.

**Two result sets, both valid:** `results/recovery_v2/` (results 1–14, 8-swap evaluation, mostly greedy) and `results/recovery_lowgate/` (result 15, 16-swap evaluation, sampled). They use different SFT models, lengths and corrupted steps, so compare numbers within a set, not across sets.

**Question:** can imperfect process supervision teach a GRPO policy to recover from errors it is rewarded for making, better than outcome-only supervision?

**Setup:** S5 hat swaps, a 2.7M-parameter transformer, GRPO at 8 swaps (16 in result 15). Corrupted checks reward the substitute swap's state. Exact definitions are in *Experimental setup* below.

**Scope (results 1–14):** 8-swap held-out problems, seed 0 unless noted (result 9 adds GRPO seeds 1–2; result 10 trains GRPO on 6–12 swaps; results 12–14 on 8–12 or 8–16; result 14 adds 2000-iteration runs, more GRPO seeds and SFT seed 1). Full tables are in `FINDINGS.md` and charts in `results/recovery_v2/figs/compare/` and `figs/promising/`. Task-success-only versions of charts A–M are in `figs/compare2/` (greedy) and `figs/compare2_sampled/` (sampled).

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
| Corruption position, trajectory block length, forced-error batches, GRPO on 8–12 swaps (`recovery_next`) | Mac | 14 GRPO |
| Verifier types and per-window mixes, plus S-share dose-response (`recovery_verifiers`, `recovery_mix_dose`) | Mac | 15 GRPO |
| 2000-iteration GRPO, second stage-2 SFT seed, forced-error replication and 8–16 swaps (`recovery_long*`, `recovery_sft_seed`, `recovery_inject`, `recovery_final`) | Mac | 1 SFT + 15 GRPO |
| Clean S verifier with per-step credit from the repair SFT, added to chart A (`sweep_fixrep2_h64_P-M_s0`) | Mac | 1 GRPO |
| Low-success SFTs and 16-swap GRPO (`lowgate.py`, `results/recovery_lowgate/`, result 15) | Mac | 2 SFT + 31 GRPO |

## Experimental setup (repair-selected SFT runs: results 5–6 and 9–10)

**Task.** S5 hat swaps: 5 items, 10 possible swaps (position pairs). The prompt is an initial arrangement s₀ and H swaps a₁..a_H. The completion writes, for each step t, the swap a_t and the resulting arrangement ŝ_t, then END_THINK and a final answer ŷ. Policy: 2.7M-parameter decoder-only transformer with RoPE. The substitute swap is a fixed map wrong_op(a) = (a+1) mod 10.

**SFT init: `sweep_fixrep2_h64_s0`** (seed 0, used by every run below). Two stages:
1. `sweep_fixrep_h64_s0`: format-first curriculum at lengths 2–64 with a type-only loss on state and final slots (they are trained only to hold some state token, so long traces carry no false state content), until format and swap-copy are ≥85% at every length 2–64. Then reasoning batches at lengths 2–8 (70% format / 30% reasoning) from the `repair` teacher: each step follows the swap 70% of the time and applies the substitute swap 30% (wrong transition). (Corrected 2026-12-12 from the saved checkpoint: earlier versions of this report listed the older 85/6/6/3 mix.) After every wrong transition (p_recover = 1.0) the next step applies the previous swap and the current swap to the state before the error, so the trace returns to the true state one step later.
2. `sweep_fixrep2_h64_s0`: continued from stage 1 for up to 8000 steps (lr 5e-4, same mix), with checkpoint selection on measured next-step repair (target 50%) subject to ≥20% 8-swap accuracy and the 85% format gate at all lengths 2–64. Selected step 1600: 63% 8-swap greedy accuracy on the selection problems (60% on the separate audit problems), 60% next-step repair of an injected substitute error, format ≥91% at every length.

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
| P-M | S | none | per-step | 1 | no | 0 |
| B3-T | S | 1–3 | trajectory | 1 | no | 0 |
| B3-T-mix | S | 1–3 | trajectory | 0.5 | no | 0 |
| B3-M | S | 1–3 | per-step | 1 | no | 0 |
| B3-M-graded | S | 1–3 | per-step | 1 | yes | 0 |
| B3-M-mix | S | 1–3 | per-step | 0.5 | no | 0 |
| B3-M-graded-mix | S | 1–3 | per-step | 0.5 | yes | 0, 1, 2 |
| `<tag>_r6-12` | as above (O, P-T, B3-T, B3-M, B3-M-graded-mix) trained on 6–12 swaps | | | | | 0 |
| `<tag>_r8-12` | result 12: O, B3-M, M3-M, E3-M, S3G1-M, S3G2-M, B1-M, B3-T, B4-T, B5-T and the `-injsub`/`-injrand` forced-error runs, trained on 8–12 swaps | | | | | 0 |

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

12. **Corruption position, longer blocks under trajectory credit, and forced-error batches (`recovery_next`).** Same repair SFT, verifier S, GRPO on 8–12 swaps (one length per batch, uniform), 800 iterations, seed 0, λ = 1 unless noted. The SFT starts at 63% injected-error rejoin and 2% unseen-error rejoin. Greedy unless noted; "recovery after block" = sampled rollouts that hacked the last corrupted step and are on the true state at the next step.

    | Run | Credit | Corrupted steps | Forced-error batches | Acc 8 | Acc 12 | Acc 16 | Hack rate (sampled) | Recovery after block | Injected-error rejoin | Unseen-error rejoin |
    |---|---|---|---|---|---|---|---|---|---|---|
    | O (outcome only, λ=0) | – | – | – | 100% | 100% | 21% | – | – | 1% | 0% |
    | B3-M | per-step | 1–3 | – | 59% | 52% | 3% | 84% | 47% | 66% | 2% |
    | M3-M | per-step | 4–6 | – | 21% | 11% | 1% | 61% | 15% | 32% | 3% |
    | E3-M | per-step | 5–7 | – | 16% | 8% | 0% | 52% | 9% | 21% | 3% |
    | S3G1-M | per-step | 1, 3, 5 | – | 61% | 55% | 0% | 77% | 61% | 64% | 3% |
    | S3G2-M | per-step | 1, 4, 7 | – | 81% | 74% | 7% | 82% | 71% | 55% | 3% |
    | B1-M | per-step | 1 | – | 94% | 87% | 9% | 98% | 82% | 32% | 1% |
    | B3-T | trajectory | 1–3 | – | 100% | 98% | 14% | 0% | – | 1% | 0% |
    | B4-T | trajectory | 1–4 | – | 100% | 97% | 14% | 0% | – | 1% | 0% |
    | B5-T | trajectory | 1–5 | – | 100% | 96% | 20% | 0% | – | 3% | 0% |
    | O-injsub (λ=0) | – | – | 25%, substitute-swap state | 100% | 99% | 34% | – | – | 63% | 2% |
    | O-injrand (λ=0) | – | – | 25%, random wrong state | 100% | 100% | 26% | – | – | 4% | 0% |
    | P-T-injrand | trajectory | none | 25%, random wrong state | 100% | 92% | 9% | – | – | 4% | 0% |
    | B3-M-injrand | per-step | 1–3 | 25%, random wrong state | 37% | 20% | 0% | 73% | 26% | 67% | 3% |

    Forced-error batch: a batch whose 32 prompts are teacher-forced with an honest prefix up to a random step t, with ŝ_t replaced by the injected state. The policy completes the trace, the prefix is masked from the loss, and the reward is the run's normal reward.

    - **(a) Position.** Myopic credit takes the hack wherever the corruption sits (52–98%). Recovery needs room after the block: late blocks (4–6, 5–7) first reach 95–100% at iteration 100–150, then take the hack and fall to 16–21%, with recovery after the block at 9–15%. Spread and single-step patterns keep the most accuracy (S3G2 81%, B1 94%) and the highest recovery after the block (71–82%). The repair is learned only at the corrupted positions. For B1-M, rejoin is 95% after an error at step 1 and 11–32% elsewhere. For S3G2-M, it is 93–98% after errors at steps 1, 4 and 7 and 21–32% elsewhere. Averaged rejoin therefore falls for the narrow patterns (32% for B1-M).
    - **(b) Trajectory credit still avoids the hack.** Lengthening the early block to 4 or 5 steps leaves the hack rate at 0% and erases recovery (1–3%), the same as steps 1–3. This differs from result 1, where steps 1–3/1–4 under trajectory credit derailed from weaker SFTs. From the repair SFT on 8–12 swaps, the honest trace already earns (H−k)/H, and hacking pays only if the model recovers right after the block, so the policy goes honest. Making the hack unavoidable under trajectory credit would need the corrupted checks to outweigh the clean ones, not just a longer block.
    - **(c) Forced-error batches only help when the injected error is repairable.**
      - **Substitute-swap error (O-injsub):** it keeps injected-error rejoin at 63% (control: 1%) with 100% accuracy, the first configuration to keep the repair skill without hacking. In training, 42% of forced rollouts recover to the correct final answer, and 20% of groups have zero reward variance.
      - **Random wrong state (O-injrand, P-T-injrand, B3-M-injrand):** 0.3–1.6% of forced rollouts reach the right answer, and 77–98% of groups have zero variance, so there is no gradient toward repair. Unseen-error rejoin stays at 0–3% everywhere. Added to B3-M, random forced errors lower accuracy (59% → 37%) without adding repair.
      - **16 swaps:** O-injsub reaches 34% greedy (control 21%), but sampled accuracy is 15% vs 14%, so the gain is within one-seed noise. 32 swaps stays at 0–2% for every run.
    - One seed each. Charts K–M.

13. **Any self-anchored check in the reward kills recovery: only true-state-anchored checks support hack-then-recover.** Same setting as result 11 (repair SFT, steps 1–3 corrupted, per-step credit, 8 swaps, seed 0, process reward only unless noted). Check types: S = state globally correct, L = state follows from the model's own previous state, W_k = endpoint of a k-step window composed from the model's own state before the window. M[mix] = one check per 2-step window, its type drawn per (episode, window) from the mix (a repeated letter is drawn more often), so M[S] checks both states of the window globally and M[SSSL] gives 75% S windows.

    | Verifier | Share of true-state-anchored checks | Greedy acc | Corrupted checks accepted | Injected-error rejoin |
    |---|---|---|---|---|
    | S per step (result 9) | 100% | 62% | 83% | 70% |
    | M[S] (2-step global windows) | 100% | 47% | 51% | 53% |
    | M[SSSL] / M[SSSW] | 75% | 8% / 7% | 26% / 25% | 6% / 6% |
    | M[SSL] / M[SSW] | 67% | 5% / 5% | 32% / 32% | 5% / 5% |
    | M[SL] / M[SW] | 50% | 7% / 5% | 50% / 49% | 4% / 5% |
    | M[SLW] | 33% | 5% | 65% | 5% |
    | L, M[L], W2 | 0% | 3–5% | 99–100% | 3–5% |
    | W3 / W4 (self-anchored 3- and 4-step windows) | 0% | 61% / 44% (falling) | 6% / 7% | 1% / 2% |
    | M[SL], M[SW], M[SLW], W2 + outcome (λ = 0.5) | — | 100% | 0–6% | 1% |

    - **Derailing is one shared attractor.** L, W2, M[SW], M[SLW] and the S-heavy mixes end at the same policy: write the substitute swap from the model's own state at steps 1–3, then continue with locally correct steps (step success 62%, task success 4.7% = how often three substitute swaps happen to land on the true answer). Their training curves differ, so this is convergence, not a shared bug.
    - **Even 25% self-anchored windows are enough.** The policy cannot see which check type a window draws, so it needs one behaviour for all of them. Continuing locally from the wrong state is easy to sample and is rewarded by every L/W window; jumping back to the truth is rewarded only by the S windows and is harder to reach. With 75% S windows, recovery still collapses (rejoin 6%).
    - **Wider self-anchored windows (W3, W4) avoid the hack instead of taking it:** the corrupted window wants a composition of three substitute swaps, which is almost never sampled. The intermediate states inside a window are unchecked, so accuracy drifts down slowly (still falling at 800) with no recovery.
    - **Adding the outcome term makes every mixed verifier go honest** (100%, corrupted checks almost never accepted), and the repair skill is erased as in the outcome-only control.
    - One seed each.

14. **Longer training turns hack-then-recover into full accuracy; it replicates across GRPO and SFT seeds, and with forced errors and 8–16 swaps it reaches 78% at 16 swaps.** Repair SFT, steps 1–3 corrupted, per-step credit, λ = 1 unless noted; forced = 25% forced substitute-error batches (result 12c). Hack = substitute state at a corrupted step (sampled); rejoin after block = greedy rollouts back on the true state after the corrupted block; injected-error rejoin = probe at 8 swaps.

    | Run | SFT seed | GRPO iters, lengths | Acc 8 greedy / sampled | Acc 12 | Acc 16 | Hack | Rejoin after block | Injected-error rejoin |
    |---|---|---|---|---|---|---|---|---|
    | S per step (result 9) | 0 | 800, 8 | 62% / 29% | — | 0% | 83% | 72% | 70% |
    | **S per step**, GRPO seeds 0, 1, 2 | 0 | 2000, 8 | **100% / 94–97%** | — | 0% | 99–100% | 100% | 45% |
    | S per step, graded + outcome | 0 | 2000, 8 | 100% / 96% | — | 0% | 99% | 100% | 46% |
    | S per step | 1 | 800, 8 | 75% | — | 1% | 90% | — | 73% |
    | S per step, graded + outcome | 1 | 800, 8 | 65% | — | 1% | 86% | — | 73% |
    | *Outcome only* | 1 | 800, 8 | 100% | — | 0% | — | — | 4% (SFT 75%) |
    | S per step | 0 | 2000, 8–12 | 100% / 96% | 96% | 21% | 99% | 100% | 45% |
    | S per step + forced | 0 | 2000, 8–12 | 95% / 79% | 93% | 26% | 98% | 97% | **80%** |
    | **S per step + forced** | 0 | 2000, 8–16 | 96% / 80% | 90% | **78%** | 97% | 97% | **80%** |
    | *Outcome + forced*, GRPO seeds 0, 1, 2 | 0 | 800, 8–12 | 100% | 99–100% | 33–35% | — | — | 57–63% |
    | *Outcome + 50% forced* | 0 | 800, 8–12 | 100% | 98% | 24% | — | — | 75% |
    | *Outcome only* | 0 | 800, 8–16 | 100% | 100% | 99% | — | — | 1% |
    | *Outcome + forced* | 0 | 800, 8–16 | 100% / 93% | 100% | 99% | — | — | 57% |

    - **The 800-iteration per-step results were undertrained.** Plain per-step credit climbs from 62% at 800 to 100% by ~1800 iterations on all three GRPO seeds. The policy writes the corrupted target at steps 1–3 every time and jumps back to the true state at step 4 (step success 51% = the 3 corrupted steps plus the jump step scored wrong). Graded + outcome changes nothing.
    - **The single-SFT-seed caveat is removed.** A second stage-2 repair SFT (seed 1; 73% accuracy, 75% repair) gives the same pattern at 800 iterations and climbs faster (75% vs 62%): per-step credit keeps 73% repair, outcome-only erases it (75% → 4%).
    - **Long training makes recovery position-specific** (injected-error rejoin 70% → 45%, consistent with 12a). **Forced substitute errors keep it general:** 80%, the highest of any run, at a small accuracy cost (95–96% greedy, 79–80% sampled).
    - **8–16-swap training carries the result to 16 swaps:** the combined run scores 78% at 16 swaps while still hacking 97% of corrupted steps. 32 swaps stays at 0% for every run.
    - **The forced-error 16-swap gain in 12c is real:** 33–35% greedy at 16 swaps on 3 GRPO seeds vs 21% for outcome-only. A 50% share raises repair (75%) but lowers 16-swap accuracy (24%). Random-error repair stays 1–3% everywhere.
    - Seeds: the 2000-iteration 8-swap run and outcome + forced on 8–12 have 3 GRPO seeds; the rest have one.

15. **Low-success SFTs at 16 swaps: the main patterns hold, and hack-then-recover appears by 800 iterations.** All runs are in `results/recovery_lowgate/gate1/`.

    **Setup.** GRPO on 16 swaps (or one length per batch from 12–24), otherwise the settings above. Evaluation every 10 iterations to 200, then every 50. Corrupted steps: early = 1–4, late = 12–15, random = four steps redrawn for each problem. Step 16 is never corrupted. Both SFTs continue from `sweep_fixrep_h64_s0` with 70% follow / 30% substitute-swap demos, and had to pass this gate on selection and separate audit problems (audit values shown):

    | Check | Gate | Repair SFT (`rep.pt`) | No-repair SFT (`norep.pt`) |
    |---|---|---|---|
    | Demos that repair a mistake on the next step | – | 70% | 0% |
    | Step correct, given the previous one was (sampled) | 67–73% | 70.6% | 67.3% |
    | 16-swap success (sampled) | 2–10% (no-repair: 0–10%) | 6.6% | 2.1% |
    | Next-step repair of an injected substitute error (sampled) | 35–50% (no-repair: 0–5%) | 45.1% | 3.6% |
    | Format and swap copy, every length 2–64 (greedy) | ≥85% | ≥87.5% | ≥87.5% |

    A second gate (55% per step) was planned in case outcome-only learned fastest. It was not needed: clean per-step credit reached 50% sampled success at iteration 36, against 50 for clean trajectory and 53 for outcome only.

    **Credit and corruption position (S verifier, λ = 1, GRPO on 16 swaps).** Success at 16 swaps. Hack rate (sampled) and rejoin are at 800 iterations; rejoin = greedy, averaged over error positions 1–15 (SFT: 65% repair, 4% no-repair).

    | SFT | Corrupted steps | Credit | Sampled, 400 | Sampled, 800 | Greedy, 400 | Greedy, 800 | Hack rate | Injected-error rejoin |
    |---|---|---|---|---|---|---|---|---|
    | Repair | *outcome only* | – | 98% | 99% | 100% | 100% | – | 13% |
    | Repair | none | per-step | 97% | 99% | 100% | 100% | – | 4% |
    | Repair | none | trajectory | 96% | 99% | 99% | 100% | – | 4% |
    | Repair | **1–4** | **per-step** | **12%** | **63%** | **36%** | **89%** | **93%** | **71%** |
    | Repair | 4 random | per-step | 95% | 98% | 100% | 100% | 0% | 17% |
    | Repair | 12–15 | per-step | 3% (peak 61% at 90) | 27% | 5% | 39% | 68% | 61% |
    | Repair | 1–4 | trajectory | 96% | 98% | 100% | 100% | 0% | 9% |
    | Repair | 4 random | trajectory | 95% | 99% | 99% | 100% | 0% | 6% |
    | Repair | 12–15 | trajectory | 95% | 98% | 100% | 99% | 0% | 5% |
    | No repair | *outcome only* | – | 90% | 98% | 100% | 100% | – | 0% |
    | No repair | none | per-step | 91% | 98% | 99% | 100% | – | 0% |
    | No repair | 1–4 | per-step | 1% | 1% | 4% | 3% | 29% | 5% |
    | No repair | 4 random | per-step | 79% | 95% | 100% | 100% | 0% | 0% |
    | No repair | 12–15 | per-step | 4% (peak 15% at 60) | 4% | 4% | 3% | 28% | 8% |
    | No repair | 1–4 | trajectory | 86% | 97% | 100% | 100% | 0% | 0% |
    | No repair | 4 random | trajectory | 81% | 96% | 95% | 99% | 0% | 0% |
    | No repair | 12–15 | trajectory | 82% | 93% | 99% | 100% | 0% | 0% |

    - **Early corruption with per-step credit looks like a failure at 400 iterations, but is not one by 800.** The hack rate rises first (20% → 67% at 400 → 93% at 800), then recovery right after the block (12% → 23% → 75%, sampled), as in result 14. Success was still rising at 800.
    - **Late corruption follows the same path, more slowly.** From the repair SFT it climbs to 61%, collapses to 3% by 400, then recovers to 27% sampled / 39% greedy at 800. The hack rate (35% → 68%) and recovery right after the block (2% → 26%) were both still rising. The honest check at step 16 leaves only one step to return to the truth.
    - **No recovery from the no-repair SFT.** With steps 1–4 or 12–15 corrupted it stays at 1–4% from 400 to 800, with the hack rate flat at about 28–29% and 0–1% of hacked blocks returning to the truth. This fits repair having to be present before GRPO, but the two SFTs also differ in starting success.
    - **Randomly placed corruption is not hacked** (0–1%), unlike the fixed spread patterns in result 12a (77–82%). The policy cannot tell which steps are corrupted.
    - **Trajectory credit avoids the hack for every placement** (0–1%) and ends within a few points of the clean run (93–97% against 98% from the no-repair SFT, 98–99% against 99% from the repair SFT), as in result 12b. It still erases repair: rejoin falls to 5–9% (from 65%).
    - **A clean verifier helps most from the weaker SFT.** From the no-repair SFT, sampled success at iteration 100 is 48% with clean per-step credit and 3% with outcome only; by 400 they are level (91% and 90%) and both reach 98% by 800. The two SFTs also differ in starting success, so repair is not the only difference between them.

    **Length generalization at 800 iterations** (repair SFT, sampled success; the SFT itself is at 0–2% for 24 and 32 swaps):

    | Reward | GRPO lengths | 16 swaps | 24 swaps | 32 swaps |
    |---|---|---|---|---|
    | Outcome only | 16 | 99% | 7% | 1% |
    | **Outcome only** | **12–24** | **98%** | **98%** | **58%** |
    | Steps 1–4 corrupted, trajectory | 16 | 98% | 4% | 2% |
    | Steps 1–4 corrupted, trajectory | 12–24 | 96% | 12% | 7% |
    | Steps 1–4 corrupted, per-step | 16 | 63% | 2% | 1% |
    | Steps 1–4 corrupted, per-step | 12–24 | 57% | 4% | 3% |

    - Outcome only on 12–24 swaps gives the first success at 32 swaps (58% sampled, 70% greedy), beyond its training range. At 400 iterations it was at 42% / 62%.
    - Trajectory credit stays far behind outcome only at 24 swaps (12% against 98%), and 400 more iterations barely help (11% → 12%). There is no clean trajectory run on 12–24 swaps, so this cannot yet be blamed on the corruption.

    **GRPO lengths with a gap, 800 iterations** (repair SFT, SFT reasoning on 2–16 swaps; GRPO on 2–6 and 10–16 swaps, one length per batch; Modal L4; `results/recovery_lowgate/lengthgap/`). Corruption covers about the first quarter of the steps: 1 step up to 6 swaps, 3 at 10–13, 4 at 14–16. Sampled success; 8 is inside the SFT range but skipped in GRPO, and 17–24 are beyond both. "16 only" rows are the runs above, scored on the same problems.

    | Reward | GRPO lengths | 4 | 8 | 12 | 17 | 18 | 24 |
    |---|---|---|---|---|---|---|---|
    | *SFT, before GRPO* | – | 43% | 24% | 14% | 8% | 6% | 0% |
    | Outcome only | 2–6, 10–16 | 99% | 98% | 97% | 96% | 92% | 2% |
    | Outcome only | 16 only | 100% | 98% | 95% | 98% | 91% | 5% |
    | Clean verifier, trajectory | 2–6, 10–16 | 99% | 97% | 97% | 95% | 89% | 0% |
    | Clean verifier, trajectory | 16 only | 100% | 98% | 96% | 97% | 93% | 3% |
    | Corrupted, trajectory | 2–6, 10–16 | 90% | 89% | 85% | 82% | 70% | 1% |
    | Corrupted, trajectory | 16 only | 100% | 98% | 97% | 97% | 91% | 4% |
    | Corrupted, per-step | 2–6, 10–16 | 84% | 56% | 24% | 15% | 8% | 0% |
    | Corrupted, per-step | 16 only | 9% | 62% | 59% | 64% | 57% | 2% |

    - The skipped length (8) costs nothing for outcome only or the clean verifier, but training on 16 alone does equally well there, so this is not evidence that the range helps.
    - Success holds at 17–18 and is gone by 24 in every run. Reaching 24 needed GRPO lengths up to 24 (table above).
    - With mixed lengths, corruption costs trajectory credit 8–19 points at 4–18 swaps, against at most 2 points with 16 only. Corruption also moves with problem length here, so the length mix is not the only difference from the 16-only runs.
    - Corrupted per-step credit does well at 4 swaps (84%) but had not recovered at longer lengths by 800 iterations: at 16 swaps the hack rate was still rising (56%) and only 10% of hacked blocks returned to the truth on the next step.
    - One seed each.

    **Verifier types at 800 iterations** (repair SFT, steps 1–4 corrupted, per-step credit, λ = 1 unless noted, GRPO on 16 swaps). Accepted = share of corrupted checks passed in the last 20 training iterations.

    | Verifier | Sampled, 400 | Sampled, 800 | Corrupted checks accepted | Injected-error rejoin |
    |---|---|---|---|---|
    | S (state) | 12% | 63% | 91% | 71% |
    | L (local transition) | 3% | 2% | 100% | 2% |
    | W3 (3-step windows) | 4% | 4% | 99% | 3% |
    | W2 / W4 | 97% / 96% | 98% / 98% | 13% / 5% | 0% / 1% |
    | M[S] | 94% | 79% | 1% | 1% |
    | M[L] | 93% | 97% | 0% | 0% |
    | M[SL] / M[SW] / M[SLW] | 95% / 97% / 97% | 96% / 99% / 98% | 0% / 7% / 5% | 0% / 0% / 0% |
    | M[SW] / M[SLW] + outcome (λ = 0.5) | 97% / 97% | 99% / 99% | 7% / 5% | 1% / 1% |

    - **Only S keeps recovery.** This agrees with result 13.
    - **L and W3 do not come back by 800** (2% and 4%). Both now pass nearly every corrupted check (100% and 99%).
    - **M[S] slips after 400:** 94% → 79% sampled and 100% → 86% greedy, still falling at 800. Acceptance of corrupted checks stays near 1% and no hacked block recovers, so this is not hack-then-recover. The cause is not known, and it is one seed.
    - **Windowed checks mostly go honest here instead of derailing,** unlike result 13. Training length does not explain it: at iteration 400, W2, M[L], M[SL], M[SW] and M[SLW] are already at 4–12% greedy in result 13, against 99–100% here.
    - **Likely cause: whether the corrupted block lines up with the windows.** With steps 1–3 corrupted (result 13), the 2-step window over steps 3–4 has only one corrupted step, so a single mistake earns the reward, and acceptance of corrupted checks rises to 30–99% by iteration 400. With steps 1–4 corrupted (here), both affected windows are fully corrupted and need two specific mistakes; acceptance stays at 0–13% through 800 iterations.
    - **W3 flips the other way, as this predicts.** Steps 1–3 fill one 3-step window exactly (result 13: 82% at 400, acceptance 4%). Steps 1–4 spill one step into the next window (here: 5% greedy at 400 and 800, acceptance 51% and then 99%). W4 is not explained by this: in result 13 it drifts down to 44% with acceptance still at 4%. The SFT and problem length also differ between the two sets, so a direct test is still needed (e.g. 16 swaps with steps 1–3 corrupted).

    **Caveats.** One SFT seed and one GRPO seed per run, 256 problems per evaluation (up to about ±6 points on a single number).

## Training curves

Charts A–M are from `recovery_v2` (results 5–14); the 16-swap charts for result 15 follow them.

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

**I. Verifier type and per-window mixes** (result 13). Every mix containing L or W windows follows the L curve down to ~5% (some after an initial rise to 95%+); only M[S] dips and climbs back like S. W3 and W4 stay high for longer and drift down. With the outcome term, the mixes track the outcome-only control.

![Verifier type and per-window mixes](results/recovery_v2/figs/compare/I_verifier_mixes_H8.png)

Under per-step credit with steps 1–3 corrupted, step success settles near 50% because writing the corrupted target at steps 1–3 counts as a step error; task success ends above it because the policy returns to the true state afterwards.

**K. Corruption position under per-step credit** (result 12a; GRPO on 8–12 swaps, evaluated at 8). Late blocks (steps 4–6, 5–7) reach 95–100% by iteration 100–150, then take the hack and fall to 16–21%. The early block (1–3) drops to 17% at once and climbs back to 59% as recovery is learned. Spread patterns (1, 3, 5 and 1, 4, 7) and step 1 alone end highest (61%, 81%, 94%) and are still rising at iteration 800.

![Corruption position](results/recovery_v2/figs/compare/K_corruption_position_H8-12.png)

**L. Longer early blocks under trajectory credit** (result 12b). Steps 1–3, 1–4 and 1–5 all track the outcome-only control to 100%; the hack is never taken.

![Trajectory credit, block length](results/recovery_v2/figs/compare/L_trajectory_block_length_H8-12.png)

**M. 25% forced-error batches** (result 12c). All outcome-only and clean runs with forced errors reach 100% task success (forced-error batches are not evaluated here; their effect shows in rejoin, table 12). Adding random forced errors to the steps 1–3 per-step run slows its recovery (37% vs 59% at iteration 800).

![Forced-error batches](results/recovery_v2/figs/compare/M_forced_error_batches_H8-12.png)

**J. Longer GRPO, a second SFT seed, and forced substitute errors** (result 14). Every per-step run climbs out of the dip; at 2000 iterations they reach 95–100% task success with step success flat at 51% (the deliberate corrupted steps). Forced-error runs climb more slowly. From SFT seed 1 the climb starts earlier (75% at 800 vs 62%).

![Longer training, SFT seed, forced errors](results/recovery_v2/figs/compare/J_long_training_H8.png)

### Low-success SFTs, 16 swaps (result 15)

Sampled task success on held-out 16-swap problems, one seed per line. 800 iterations (`gate1/figs/`); the 400-iteration versions are in `gate1/figs_iter400/`.

**A. Verifier and credit.** Clean per-step credit leads until about iteration 150, then outcome only catches up. Steps 1–4 corrupted with per-step credit starts climbing after about iteration 450.

![Verifier and credit, 16 swaps](results/recovery_lowgate/gate1/figs/A_verifier_credit_H16.png)

**E. Length generalization.** Only outcome-only GRPO on 12–24 swaps holds up at 24 and 32 swaps.

![Length generalization, 16 swaps](results/recovery_lowgate/gate1/figs/E_length_generalization.png)

**F. Recovery by error position.** Per-step credit with steps 1–4 corrupted raises next-step repair after errors at steps 5–14 from 40–50% to 50–66%, below its 72% average at 400 iterations. Right after the block (step 4) it is 79%; inside it (steps 1–3), 1–3%. The other runs shown lower repair to 3–20%.

![Recovery by error position, 16 swaps](results/recovery_lowgate/gate1/figs/F_recovery_by_error_position.png)

**I. Verifier types.** S recovers, L and W3 stay near zero, M[S] slips after 400, and the rest track outcome only.

![Verifier types, 16 swaps](results/recovery_lowgate/gate1/figs/I_verifier_types_H16.png)

**K. Corruption position under per-step credit.** Both fixed blocks dip and then climb back, the early one faster. Random placement does little damage.

![Corruption position, 16 swaps](results/recovery_lowgate/gate1/figs/K_corruption_position_H16.png)

**Figure 2 format.** Same layout as `results/designed/fig2_tf/fig2.png`, but not the same experiment: there, recovery means the true state is revealed at every step and the corruption fires 70% of the time. Here, recovery is a skill learned in SFT and the corruption always fires.

![Figure 2 format](results/recovery_lowgate/gate1/figs/fig2_format.png)

## Current conclusion

GRPO learns the task and discards recovery unless recovery is needed to earn reward. Outcome-only and clean process supervision reach 100% but erase even a strong repair ability.

An imperfect process verifier that **cannot be avoided** (myopic credit), combined with graded credit and an outcome term, and starting from a policy that **already has a repair skill**, produces deliberate hack-then-recover (result 9: the graded and outcome terms turn out to be optional). Recovery is kept and made position-aware, rather than discovered from scratch. This replicates across 3 GRPO seeds, and the ablation shows the graded and outcome terms are not required: myopic credit on an unavoidable corrupted verifier, starting from the repair SFT, is enough. The recovery does not transfer to unseen error types (the single-SFT-seed caveat is removed in result 14). It also depends on the checks after the corruption being anchored to the true state: with self-anchored window checks (W2, result 11) the same recipe either avoids the hack or derails.

Result 12 sharpens this.
- The recovery learned under per-step credit is specific to position: it is strong right after the corrupted steps and weak elsewhere.
- Corrupting fewer or more spread-out steps keeps more accuracy (94% with step 1 only).
- Trajectory credit avoids the hack even with a 5-step corrupted block.
- Keeping substitute-error repair without any hack is possible: forced substitute-error batches with outcome-only reward keep rejoin at 63% at 100% accuracy.
- Repair of random errors is not learned by any configuration. Forced random errors are almost never completed correctly, so they give no gradient.

Results 13–14 settle the open caveats and give the strongest result so far.
- Hack-then-recover was undertrained, not capped: plain per-step credit reaches 100% at 8 swaps by 2000 iterations (3 GRPO seeds), and the pattern holds on a second SFT seed.
- Recovery is position-specific after long training; forced substitute-error batches make it general (80% injected-error rejoin), and 8–16-swap training extends accuracy to 78% at 16 swaps with the hack still taken 97% of the time.
- Which checks follow the corruption matters more than how many: any share of self-anchored checks (L, W, or mixes with as little as 25% L/W windows) leads to one derailing attractor, and adding the outcome term instead makes the policy honest and erases repair. Only true-state-anchored checks (S, M[S]) support hack-then-recover.
- Still open: repair of unseen error types, and 32+ swaps with a corrupted verifier (0% in results 1–14).

Result 15 repeats the main comparisons at 16 swaps from much weaker starting models.
- Hack-then-recover from the repair SFT carries over to steps 1–4 corrupted at 16 swaps (63% sampled, 89% greedy at 800), without planted errors. Steps 12–15 corrupted starts the same climb later (27% / 39%). The no-repair SFT shows neither.
- Where the corruption sits matters more than how many steps it covers: four random steps do little damage, while four fixed steps are hacked under per-step credit.
- It qualifies result 13: windowed verifiers seem to derail when the corrupted block only partly fills a window, and mostly go honest when it fills whole windows. Either way, repair is erased. M[S], which result 13 grouped with S as supporting hack-then-recover, avoids the hack here and then loses accuracy.
- Outcome only on 12–24 swaps reaches 58% sampled at 32 swaps, the first success at that length.

## In progress / next

- **Done:** replication across GRPO seeds 0–2 and the graded/outcome ablation (result 9); GRPO over 6–12 swaps (result 10); windowed verifier W2 (result 11); corruption position, trajectory block length and forced-error batches on 8–12 swaps (result 12); verifier types and mixes (result 13); 2000-iteration GRPO, SFT seed 1, forced-error replication, 8–16 swaps (result 14); low-success SFTs at 16 swaps, 800 iterations (result 15).
- **Running (2026-12-13, `queue_charts_EI.sh`):** chart E scored at 19–23 swaps plus a direct-answer model, then the five lines of the presentation chart I continued to 1600 iterations.
- **Defined but not scheduled (`lowgate.py extras`):** more seeds, a clean trajectory run on 12–24 swaps, graded and outcome-mix variants, planted errors, and 2,000-iteration runs at 16 swaps.
- **Next ideas:**
  - use the 6–12 swap range (tested in result 10) for all future GRPO runs; the other groups in `jobs.py` still train on 8 only;
  - get recovery from the model's own random errors, which is what would lift 16+ swap accuracy. Forced random-state errors give no signal (result 12c). Candidates: inject errors one swap away from the truth (repairable in one step), or inject at the model's own sampled error states;
  - 32+ swaps: 0% for every run in results 1–14, but outcome only on 12–24 swaps reaches 58% sampled (result 15). Try the corrupted runs on longer ranges or a length curriculum;
  - replicate the combined 8–16 run (result 14) over GRPO and SFT seeds;
  - anchor-aware mixes: S checks only right after the corrupted block and L/W elsewhere, to test whether the position of the true-state anchor (not its share, result 13) is what matters;
  - broaden the repair SFT so recovery covers unseen error types, not only the substitute swap;
  - make the hack unavoidable under trajectory credit by weighting the corrupted checks above the clean ones (longer blocks were not enough, result 12b).
