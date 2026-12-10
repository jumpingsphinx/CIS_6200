# Recovery sweep: progress report (2026-12-10)

**Question:** can imperfect process supervision teach a GRPO policy to recover from errors it is rewarded for making, better than outcome-only supervision?

**Setup:** S5 hat swaps, a 2.7M-parameter transformer, GRPO at 8 swaps. Corrupted checks reward the substitute swap's state.

**Scope:** every number below is seed 0, 8-swap held-out problems. Full tables are in `FINDINGS.md` and charts in `results/recovery_v2/figs/promising/`.

## What we ran

| Phase | Where | Runs |
|---|---|---|
| Two-stage SFT (format, then reasoning, gate 85% at 2–64) + core/pilot/trajectory sweep | Modal L4 | 25 GRPO |
| Init C (20% jump-back demos) | Modal L4 | 15 GRPO |
| Local-repair SFT + recovery-only GRPO from forced errors | Modal L4 | 7 GRPO |
| SFT fix (type-only format loss) + intense repair demos + verifier/credit variants | Mac | 7 GRPO |
| Repair-selected SFT (`sweep_fixrep2`) + controls and corrupted runs | Mac | 5 GRPO (3 done) |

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
6. **Recovery survived only where training forced the model off track** and it could not avoid the hack (weaker SFT, ungraded trajectory or myopic credit): 10–12% rejoin versus 0% for the clean controls. Even there it was weak and mostly by jumping.
7. **The SFT format fix helps length generalization,** though it still fades beyond about 16 swaps. Locally correct steps at 12 swaps went from 12% to 67%, and at 16 swaps from 4% to 43%. Final accuracy past 12 swaps is still about 0%.

## Current conclusion

In this setup GRPO learns the task and discards recovery unless recovery is needed to earn reward. Imperfect process supervision preserves some recovery only when the hack cannot be avoided, and it has not produced strong recovery yet. Outcome-only supervision reaches the same accuracy and never repairs.

## In progress / next

- **Remaining runs from the repair-selected SFT:** steps 1–3 corrupted with 50% outcome reward, and myopic + graded + outcome. In the earlier runs, these combinations kept recovery alive.
- **Next ideas:**
  - make the hack unavoidable under trajectory credit (longer early corrupted blocks, or heavier weight on the corrupted checks) while the strong repair seed is present;
  - add forced-error rollouts to normal GRPO batches;
  - run more seeds before drawing any conclusions.
