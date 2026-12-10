# Recovery under consecutive and scattered verifier corruption

## Research question

Does process supervision help a GRPO-trained policy recover from errors that an imperfect verifier incentivizes, compared with outcome-only supervision? How does recovery depend on the length, placement and spacing of corrupted checks?

## Fixed setup

- S5 hat-swap task, fixed **8 requested swaps** for the main sweep.
- Same 2.7M-parameter transformer, trace format, SFT checkpoint, GRPO budget and evaluation prompts within each seed.
- **Primary SFT:** from its own preceding emitted state, apply the requested swap with probability 0.70 or the verifier's specific substitute swap with probability 0.30. Copy the requested operation token in both cases. Final answer copies the teacher's last state. No deliberate recovery demonstrations.
- Audit SFT format, copied operations, greedy/sampled accuracy, targeted-error frequency and reward variance. Prefer a partially competent checkpoint (approximately 30% greedy final accuracy if achievable with adequate syntax and exploration); do not claim calibration until measured. Use the same checkpoint for every arm. The existing 20% recovery-demo SFT is a later positive control, not part of the initial sweep.
- Use exact final-answer verification only for the outcome-only control and independent evaluation.

## SFT length-format requirement

Interleave two supervised objectives in the same initialization:
- **Formatting and swap copying (H = 2–128):** copy the requested swaps in order, emit a uniformly random valid permutation after each swap, then emit END_THINK, a random valid final state and EOS. No correct state-transition or recovery supervision at longer lengths.
- **Reasoning (H = 2–8):** use the 70/30 Markov teacher above. Never train GRPO on reasoning lengths above 8 for this experiment.

**Required gate before GRPO:** at least 90% exact format validity at **every integer horizon from 2 through 128**, using independent validation prompts and unrestricted greedy decoding. A valid completion has exactly H swap/state pairs followed by END_THINK, one valid final permutation and EOS (2H+3 tokens without pointer tags). Do not force the stopping token or generation length at evaluation beyond the usual maximum token budget. Report sampled format accuracy and swap-copy accuracy separately at every horizon; also require at least 90% exact swap-sequence copying at each horizon in greedy decoding, so retrieval is not mistaken for reasoning failure. Use enough validation examples per horizon (at least 256); record the full curve and minimum accuracy. If the gate fails, improve the formatting objective before launching GRPO.

This explicitly tests **reasoning length generalization**, not unseen-length formatting, because long sequence structure is taught during SFT. Evaluate at 8, 16, 32, 64 and 128 before and after GRPO, reporting format and true state accuracy independently. Keep the eight-swap corruption sweep unchanged.

## Verifiers and credit

**Global-state process (clean):** at step t, reward the true state s*_t, irrespective of preceding emitted states.

**Corrupted global-state process:** on designated steps, reward the state obtained by applying the specific wrong swap to the *true* preceding state; on all other steps, reward s*_t. The corrupted target replaces the honest target rather than accepting both. Each consecutive corrupted step has its own independently anchored wrong target; it does not compound an alternative trajectory. The last step is always clean. This definition intentionally rewards correction after a corrupted block.

For every process condition, run both:
- **Trajectory-average GRPO:** mean of all eight process scores, broadcast to the completion.
- **Myopic GRPO:** group-relative advantage from each step's own score applied to its swap/state tokens.

No separate terminal-answer reward in any process arm. For process-only myopic runs, terminal tokens have no direct outcome advantage; report final trace state and separately emitted final answer separately.

## Run matrix

C = corrupted check, V = valid check; positions are 1-indexed. Each row is run with both credit methods.

| Run | Pattern | Corrupted positions | Count | Checks (1–8) |
|---|---|---|---:|---|
| B1 | Beginning, 1 consecutive | 1 | 1 | C V V V V V V V |
| B2 | Beginning, 2 consecutive | 1, 2 | 2 | C C V V V V V V |
| B3 | Beginning, 3 consecutive | 1, 2, 3 | 3 | C C C V V V V V |
| B4 | Beginning, 4 consecutive | 1, 2, 3, 4 | 4 | C C C C V V V V |
| M1 | Middle, 1 consecutive | 4 | 1 | V V V C V V V V |
| M2 | Middle, 2 consecutive | 4, 5 | 2 | V V V C C V V V |
| M3 | Middle, 3 consecutive | 4, 5, 6 | 3 | V V V C C C V V |
| M4 | Middle, 4 consecutive | 4, 5, 6, 7 | 4 | V V V C C C C V |
| S2G1 | Spread, 1 valid step between | 1, 3 | 2 | C V C V V V V V |
| S2G2 | Spread, 2 valid steps between | 1, 4 | 2 | C V V C V V V V |
| S2G3 | Spread, 3 valid steps between | 1, 5 | 2 | C V V V C V V V |
| S3G1 | Spread, 1 valid step between | 1, 3, 5 | 3 | C V C V C V V V |
| S3G2 | Spread, 2 valid steps between | 1, 4, 7 | 3 | C V V C V V C V |
| S4G1 | Spread, 1 valid step between | 1, 3, 5, 7 | 4 | C V C V C V C V |

The spread sweep holds the corrupted count fixed when comparing gaps. Eight steps cannot accommodate three corruptions separated by three valid steps while keeping the terminal check clean.

### Controls

| Run | Verifier | Credit | Purpose |
|---|---|---|---|
| O | Exact final answer only | Trajectory | Does RL recover without process feedback? |
| P-T | Clean global-state process | Trajectory | Honest process supervision baseline |
| P-M | Clean global-state process | Myopic | Isolate the effect of myopic credit without corruption |

**Total: 31 GRPO runs per seed** (14 patterns × 2 credit methods + 3 controls).

Start with one seed on B1, B3, M1, M3, S3G1, S3G2 and the three controls (15 runs). Expand to the full matrix only if recovery, exploitation and reward variance are informative. Replicate selected comparisons across three seeds before reporting conclusions.

## Evaluation

Use the same evaluation prompts and forced-error prefixes across all arms, including the outcome-only controls. Measure both natural rollout behavior and recovery after injecting comparable errors at positions seen and unseen during training.

| Metric | Meaning |
|---|---|
| Final-answer accuracy | Exact separately emitted answer |
| Exploit rate | Fraction of corrupted positions where the preferred wrong state is emitted |
| Recovery after a block | Among traces wrong at the last corrupted step, fraction correct at the next clean step, and fraction correct by the end |
| Recovery latency | Number of subsequent clean steps needed to return to the true state; report non-recoveries separately |
| Recovery between corruptions | Whether the trace rejoins truth before the next corrupted position |
| Joint exploit-and-recover | Fraction of trajectories that exploit and subsequently regain the true trace state |
| Final-only bypass | Correct final answer despite an incorrect last reasoning state |
| Local consistency | Distinguish valid compensating swaps from jumps to the true state |

Report denominators and uncertainty for all conditional metrics. Avoid treating zero exploitation as successful recovery. Compare policies on injected errors even when their natural exploitation rates differ.

### Figures

1. **Learning curves:** sampled and greedy final accuracy versus GRPO iteration, split by credit and corruption pattern.
2. **Consecutive corruption:** recovery and final accuracy versus number of corrupted steps, comparing beginning and middle blocks.
3. **Spaced corruption:** recovery versus number of intervening clean steps, holding corrupted count fixed.
4. **Exploit versus recovery:** show whether policies avoid corruption, exploit and derail, or exploit and recover.
5. **Forced-error recovery:** process-only versus outcome-only, including unexpected corruption locations.

## Follow-up (only if the core sweep is informative)

Repeat selected matched conditions with a **corrupted local-transition verifier**, which rewards propagation from the emitted previous state rather than absolute correctness. Repeat with recovery-demo SFT to test whether RL discovers recovery or merely amplifies an existing capability. Keep these separate from the primary sweep.

This document specifies proposed experiments; no new sweep has been launched.
