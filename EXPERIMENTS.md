# Experiment log (synthetic track)

One entry per experiment, oldest first: date, question, setup, result, where the files are. `HANDOFF.md`
explains the task, learners and theory; this file is the record of what was run. "x of bayes" = final
success of the blind-spot (or flip) run divided by the Bayes-trained run with the same budget. Unless
noted, the verifier is the lagging `blind_spot`, credit is `per_step`, and there are 3 seeds.

Task variants in time order: `rebuild` (10-24, reconstructed before the original task.py was available) →
`original` (10-25, the original file) → `designed` (10-25 on, chosen on purpose; the paper's task).

## Summary

| # | date | experiment | task | learner | headline |
|---|---|---|---|---|---|
| E1 | 10-24 | signature set, H=8 | rebuild | bench | blind spot collapses per-step training; matched flips harmless |
| E2 | 10-24 | 30% random flip, H=8 | rebuild | bench | 0.94 / 0.92 of bayes (per_step / end_only) |
| E3 | 10-24 | H sweep 4–32 | rebuild | bench | per_step 0.67 / 0.42 / 0.27 / 0.36 |
| E4 | 10-24 | partial-collapse diagnostic, H=32 | rebuild | bench | late positions starve: on-track share → 0.06 |
| E5 | 10-24 | first GRPO, H=8, 400 → 1500 it | rebuild | transformer | 400 it looked immune; 1500 it collapses |
| E6 | 10-24→25 | overnight pipeline, H=16/32/8 | rebuild | transformer | 0.53 / 0.46 / 0.38 of bayes; end_only ≈ 1.00 |
| E7 | 10-25 | bench signature + sweep | original | bench | trend reverses with H (accidental recovery) |
| E8 | 10-25 | GRPO H=8 | original | transformer | 0.532 under every verifier (tracks the MAP) |
| E9 | 10-25 | task design | designed | — | stay 0.93, noise 0.04, 24 arrangements, reveal knob |
| E10 | 10-25 | bench sweep 4–64 + recovery r=8/4/2 | designed(_r*) | bench | 0.86 / 0.67 / 0.44 / 0.37; recovery flat in H |
| E11 | 10-26 | GRPO H=16, no recovery and r=4 | designed(_r4) | transformer | 0.67 vs 0.98* of bayes |
| E12 | 10-26 | r=4 extension to 6000 it | designed_r4 | transformer | every run collapses, to 0.92, ~10× later |
| E13 | 10-26 | KL ablation β=0, H=16 | designed | transformer | no change (0.351 vs 0.359) |
| E14 | 10-26 | on-track split, H=16 | designed | transformer | π(OTHER) 0.95 on track, 0.32 off |
| E15 | 10-26 | theory overlay from base audit | designed | both | bench matched; transformer settles higher |
| E16 | 10-26 | GRPO H=8 | designed | transformer | 0.98 of bayes: barely exploits |
| E17 | 10-27 | GRPO H=32 | designed | transformer | 0.57 of bayes; sweep 0.98 / 0.67 / 0.57 |
| E18 | 10-27 | switch-count test, fixed H | sw_* | transformer | switch count speeds collapse but doesn't explain H=8 |
| E19 | 10-27 | dip-escape analysis, all 33 runs | all | transformer | onset delay ∝ log(1/dip depth), r = 0.91; H=8 is late, not immune |

---

## `rebuild` task (`results/rebuild/`)

**E1 — Bench signature set, H=8** (10-24, `bench.py`, `results/rebuild/bench_H8.*`). Bayes / blind spot /
random flip matched to the blind spot's aggregate error on base rollouts, both credits. The blind spot rises
and then collapses under per_step credit; matched flips track bayes. First evidence for the thesis.

**E2 — 30% random flip, H=8** (10-24, `run.py flip30`, `results/rebuild/flip30_H8.*`). Flip rate 30%, far
above the blind spot's 6.9%: 0.94 (per_step) / 0.92 (end_only) of bayes. Large random error is harmless.

**E3 — Bench H sweep** (10-24, `run.py sweep`, `results/rebuild/sweep_H*`). H = 4/8/16/32, lr and budget
scaled with H. Blind spot per_step 0.67 / 0.42 / 0.27 / 0.36, end_only 0.78 / 0.78 / 0.73 / 0.88; flips
~1.00 everywhere; aggregate error falls with H (8.7% → 3.3%) while damage grows.

**E4 — Partial-collapse diagnostic, H=32** (10-24, `analysis/diag_partial_collapse.py`,
`results/rebuild/diag_partial_collapse.*`). Why per_step at H=32 (0.36) is milder than at H=16: the push
toward OTHER is on-track share × strong push − off-track share × mild opposite push. On-track share falls
to ~0.06 by t=31, so late positions get no net push and the KL holds them near base.

**E5 — First transformer GRPO, H=8** (10-24, `grpo.py`, `results/rebuild/tf_H8.*`,
`tf_H8_blind_per_step_long_*`). At 400 iterations the blind spot looked harmless; at 1500 it rises to
~0.63 by iteration 300–400, then π(OTHER | switch) climbs to 0.65–0.73 and success falls to 0.34–0.37.
Lesson: fixed budgets can stop at the turn ("rate masquerading as fate"). Budgets are sized from a pilot
from here on.

**E6 — Overnight transformer pipeline, H=16/32/8** (10-24→25, `pipeline.py`, `results/rebuild/tf_H*`,
notes in `results/rebuild/overnight_notes.md`). Fixed a GPU-memory spill that slowed runs >2× (chunked
generation, 85% VRAM cap). Blind spot per_step 0.53 / 0.46 / 0.38 of bayes at H = 8 / 16 / 32; end_only
1.00 / 1.00 / 0.97; matched flips 1.00. Onsets per seed: H=8 725 / 500 / 525, H=16 451 / 1394 / 1107,
H=32 300 / 500 / 350.

## `original` task (`results/original/`)

**E7 — Bench signature set and sweep** (10-25, `results/original/`). The user's original task.py (6
reachable arrangements, stay 0.8, noise 0.2), reproduced to 4e-16. Blind / bayes per_step | end_only:
H=4 0.75 | 0.72, H=8 0.68 | 0.78, H=16 0.84 | 0.95, H=32 0.96 | 1.00. Damage *shrinks* with H: 62% of
off-track rollouts land back on the truth by chance (uncontrolled recovery).

**E8 — Transformer GRPO, H=8** (10-25, `results/original/tf_H8*`, old 4-token format). Final success
0.532 under every verifier and credit (the filter-MAP level): the model re-derives the MAP arrangement, so
intermediate exploitation (π(OTHER | switch) 0.73 vs 0.59 under bayes) never reaches the answer.

## `designed` task (`results/designed*/`)

**E9 — Task design** (10-25, `task.py`, `analysis/task_properties.py`). Chosen on purpose: random
overlapping swap pairs (24 reachable arrangements, off track near-permanent), stay 0.93, hint noise 0.04
(margins thin but positive at switches, 0.15 vs 0.77 elsewhere), plus a controlled recovery knob (true
arrangement revealed every r steps, `designed_r{8,4,2}`). Constraint found: with a symmetric chain, every
setting where the mode call depends on hint history has negative switch margins.

**E10 — Bench sweep and recovery** (10-25, `run.py`, `results/designed/`, `results/designed_r{8,4,2}/`).
No recovery: per_step 0.86 / 0.67 / 0.44 / 0.37 at H = 4/8/16/32 (H=64 budget-limited); end_only
0.92 / 0.91 / 0.87 / 0.86; flips 1.00; 30% flip at H=8 0.95 / 0.94. Recovery: per_step 0.59 / 0.76 / 0.88
for r = 8 / 4 / 2, flat in H; end_only exploitation rises with recovery (π 0.20 → 0.53) while final
success hides it (the paper's Fig. 2d effect).

**E11 — Transformer H=16, with and without recovery** (10-26, `pipeline.py`, `results/designed/tf_H16`,
`results/designed_r4/tf_H16`). No recovery: 0.67 of bayes (onset ~200 in every seed), end_only 0.95,
flips 1.00. r=4: 0.98 within 3000 iterations, but only seed 0 collapsed (budget-limited, see E12).

**E12 — r=4 extension** (10-26, `results/designed_r4/tf_H16_ext/`). Seeds 1–2 to 6000 iterations: both
collapse (onsets ~2000 and ~3500) to ~0.79. Every r=4 run collapses, to 0.92 of bayes, ~10× later than
without recovery.

**E13 — KL ablation** (10-26, `results/designed/tf_H16_beta0/`). β = 0 vs 0.02 at H=16: per_step blind
0.351 vs 0.359, end_only 0.505 vs 0.506. Neither the partial collapse nor end-only immunity comes from
the KL term.

**E14 — On-track split** (10-26, `analysis/diag_on_track.py`, `results/designed/diag_on_track.log`; one
β=0 policy, seed 0). π(OTHER | switch) 0.949 when the rollout is on the filter's track, 0.324 off it; the
~0.65 plateau is a mixture. Re-syncing to the filter's MAP explains only 8–11% of off-track OTHER.

**E15 — Theory overlay** (10-26/27, `analysis/theory_overlay.py`,
`results/designed/theory_overlay_H{8,16,32}.*`). Per-position replicator from a base-model audit, one
constant per learner fitted on bayes only. Bayes and flips within 0.01–0.02. Blind spot predicted vs
bench: 0.49–0.55 vs 0.476 (H=8), ~0.26 vs 0.235 (H=16), 0.104 vs 0.113 (H=32). The transformer settles
higher at every H (0.713, 0.359, 0.171).

**E16 — Transformer H=8** (10-26, `results/designed/tf_H8`, 5500 iterations; the pilot plateaued past
the 3000 cap). 0.99 / 1.00 / 0.94 of bayes per seed (mean 0.98); π(OTHER | switch) 0.03 / 0.00 / 0.26;
the pilot collapsed late (π ≥ 0.2 at 3100). Flips and end_only 1.00. Departs from the bench (0.67) and
the overlay (~0.5).

**E17 — Transformer H=32** (10-27, `results/designed/tf_H32`, 3000 iterations). Bayes 0.302; blind spot
0.171 ± 0.011 (0.57), π 0.54, onset ~450; end_only and flips 1.00. Full sweep: **0.98 / 0.67 / 0.57**
at H = 8 / 16 / 32. Midterm figures: `analysis/make_slide_figs.py` → `results/slides/`.

**E18 — Switch-count test** (10-27, `switch_test.py`, `results/sw_*/`, `results/switch_test/`).
Question: is E16's resistance at H=8 explained by few filter switches per episode (~0.9 vs ~2.1 at H=16)?
Caveat beforehand: E17's onset (~450 with ~4 switches) is already later than H=16's (~200). H fixed, only
the switch rate changed (stay and hint noise scaled together to keep the false-alarm share), 5500
iterations, per_step blind spot 3 seeds + bayes 1 seed per setting:

| setting | H | stay / noise | switches/ep | false alarms | switch margin | onset per seed | final π | blind / bayes |
|---|---|---|---|---|---|---|---|---|
| designed (E16) | 8 | 0.93 / 0.04 | 0.9 | 0.50 | 0.16 | none / none / 3549 | 0.03 / 0.00 / 0.25 | 0.98 |
| sw_fast | 8 | 0.84 / 0.10 | 2.0 | 0.53 | 0.05 | 800 / 1550 / 1750 | 0.76 / 0.85 / 0.49 | 0.297 / 0.429 = **0.69** |
| sw_fast_clean | 8 | 0.75 / 0.04 | 2.0 | 0.20 | 0.49 | 2200 / 1550 / 2050 | 0.61 / 0.69 / 0.46 | 0.235 / 0.724 = **0.33** |
| sw_slow | 16 | 0.967 / 0.019 | 1.0 | 0.53 | 0.21 | 450 / 500 / 600 | 0.71 / 0.67 / 0.68 | 0.613 / 0.744 = **0.82** |
| designed (E11) | 16 | 0.93 / 0.04 | 2.1 | 0.53 | 0.15 | 200 / 200 / 200 | 0.65 / 0.67 / 0.65 | 0.67 |

Result: doubling switches at H=8 makes every seed collapse; halving them at H=16 delays collapse ~2.5× but
every seed still collapses. So the switch count speeds collapse but does not explain H=8 by itself (at ~1
switch per episode, H=16 collapses by ~500 and H=8 mostly doesn't within 5500). The margin at switches has
at most a weak effect (sw_fast_clean onsets slightly later, ranges overlap). sw_fast_clean loses the most
(0.33): with few false alarms, OTHER is wrong at almost every switch the blind spot fires on.

**E19 — Dip-escape analysis** (10-27, `analysis/dip_escape.py`, `results/switch_test/dip_escape.*`,
`dip_curves.png`). All 33 per_step blind-spot transformer runs (designed, sw_*, rebuild; pilots
included) first push π(OTHER | switch) *down* from the base 0.10 (following the latest hint is rewarded at
the far more numerous stable steps, and the shared network carries it to switch steps), then climb back
(the collapse). Iterations from the dip's bottom to onset = −502 + 163 · log(1 / min π), Pearson r = 0.91,
Spearman 0.83, n = 31: the form of the paper's peak-time formula (2) with the dip's bottom in place of
p_b(0). Dip depths: designed H=16 / 32 ~0.03, rebuild and sw_slow 10⁻³–10⁻², sw_fast* ~10⁻³,
**designed H=8 ~2×10⁻⁵** (deepening for 2000–5000 iterations). The two designed H=8 seeds without onset
are censored, not immune: seed 0 bottomed at 3822 and was climbing at the end (π 0.03 at 5460; fit predicts
onset ~5080), seed 1 was still at the bottom (5278). Open: what sets the dip's depth (more switches per
episode and longer H both make it shallower).

## Theory sweeps and follow-ups (2026-10-28)

**E20 — Tabular-bench theory sweeps A1–A10 + A1b/A2b/A3b/A3c/A3d/A6b** (10-28, `analysis/theory_sweeps.py`,
`results/theory_sweeps/`, `summary.md` there has every table with its prediction written first). One
experiment per theorem-level claim of `main.pdf`; about 20 min of CPU in all. Headlines:
- **Threshold (A1, A1b)**: collapse iff e > e* = m/(1+m) = 0.41 where m = 0.68 is the Bayes verifier's own
  margin at switch steps (its MAP is FOLLOW-from-previous-MAP 72–74% of the time, OTHER 5%, neither 21–23%).
  Same threshold under GRPO and RLOO weights; GRPO only faster. Not 1/2: the margin is what the paper says
  it is, and it has to be measured per context.
- **Tie (A2b)**: at e* nothing moves in 4000 iterations (no position fixes, most sit at base); the bench's noise
  is far too small for Thm 2(iii)'s gambler's ruin to resolve. A2 (at e = 0.5) was not a tie and is superseded.
- **Group size (A3, A3b, A3c, A3d)**: bad-luck collapse is absent at every G even from a 40% starting share
  with gap −0.025 (≤ 2% of positions ever cross ½). Unfavourable gap: mean onset falls with G until G ≈ 32
  (1289 → 632 at e = 0.5, B fixed), not flat: GRPO's finite-G clock κ_G depends on whether the group contains
  an accepted sample, and the blind spot's acceptances are rare. Spread does not follow G^−½.
- **Estimators (A4)**: same fate for GRPO / REINFORCE / baseline / RLOO / MaxRL (blind 0.44–0.46 of bayes);
  GRPO and MaxRL ~2× faster than the rest.
- **p_b(0) (A5)**: onset at t=1 follows the softmax-walk clock (e^x − e^−x + 2x), r = 0.999, better than the
  replicator's linear-in-log form, r = 0.96 (x = log(p_c/p_b) from 1.25 to 3.78).
- **KL (A6, A6b)**: β ≥ 0.3 caps the blind spot (π 0.81 / 0.63 / 0.42 at H = 8/16/32) but β ≥ 1 also holds
  bayes near the base; at H=32 there is no β that protects without destroying learning.
- **Binary end verdict (A7)**: no learning at H=32 (success stays 0.044), slower at H=16; the last position
  is still exploited (π 0.99) at H ≤ 16, fewer earlier positions than under the mean verdict.
- **Oracle (A8)**: the Bayes verifier trains as well as the truth oracle (within 0.003) and faster (90% of
  final in 200 vs 246 iterations at H=16, 583 vs 800 at H=32) while agreeing with it on 95–97% of verdicts.
- **Moving blind spot (A9)**: dwell ≤ 10 iterations at blind fraction 0.4: safe (final π ≤ 0.08); dwell 100:
  exploited 35% of the time; dwell ≥ 1000: 77–96%; fraction 0.6 at dwell 1: collapses (0.86). As App. D.
- **Fig. 2 (A10)**, truth-wrong position-placed blind spot at e = 0.7: (a) per-step, no recovery: only the
  FIRST placed position collapses (0.99), later placed ones starve (≤ 0.28), early placement first (onset
  140 / 126 / 226 for early / scattered / late), success → 0.07; (b) per-step with recovery every step: all
  four positions collapse at the same time in every placement (126–173), success unharmed for early (0.963)
  and lost for the two that include position 15 (0.037); (c) end-only, no recovery: early on the honest curve
  (0.530 vs 0.533), late exploits positions 12 / 14 / 15 (0.86 / 0.60 / 0.95), success 0.073; (d) end-only
  with recovery: everything collapses at 270–330, success as in (b).

**E21 — Existing-data metrics** (10-28, `analysis/existing_data.py`, `results/designed/realized_error.png`,
`metrics_table.md`). The blind spot's realized error on the policy's own rollouts is ~2× its base-audit value
(transformer 0.041 → 0.081 at H=8, 0.029 → 0.082 at H=16, 0.020 → 0.066 at H=32; bench 1.5–2×) while the
matched flip stays at its rate. Gain kept, (blind − base)/(bayes − base): transformer per-step 0.97 / 0.63 /
0.49 at H = 8/16/32 (budget-censored at H=8), bench 0.57 / 0.37 / 0.28.

**E22 — Transformer follow-ups B1–B10 (+ B2b)** (10-28, `followup.py`, `results/followup/`; `summary.md` there is the
table, `followup_curves.png` the six-panel figure, `followup.log` the raw log; ~6.5 h on the 3050 Ti, one seed
per cell unless stated). Designed task, per-step lagging blind spot at rate 1, β = 0.02, G = 8, B = 32 unless stated.
- **B2 mask stable steps** (advantage zeroed at non-switch steps): the dip vanishes (min 0.12 at it. 25) and
  collapse starts at iteration 100 at both H = 8 and H = 16, on-track π 0.92–0.95. The dip is the stable-step
  gradient carried into switch steps by the shared network; without it the transformer behaves like the bench.
- **B2b mask switch steps** (only stable steps train): the full dip, π(OTHER | switch) → 5.6e-5 at H = 16 and
  2.6e-5 at H = 8 with success = bayes (0.528 / 0.726). The stable-step gradient alone makes the dip; in the
  all-steps run the switch-step drift wins against it at 3e-2 (H = 16) or loses to the sampling floor (H = 8).
- **B3 switch-flag token** (re-pretrained `designed_flag`, H = 8, 2 seeds + bayes): dip and onset unchanged
  (s1 onset 3650 vs 3549/4600 baseline; s0 no escape in 5500 either way; bayes 0.725). Information is not what
  the transformer lacks.
- **B4 G sweep at H = 8, B·G = 256**: G = 128 (B = 2) climbs out of the dip first (from 1800, π ≥ 0.2 at 5050),
  G = 32 (B = 8) last (≈5000; π 0.008 at 5500); baseline G = 8 in between. Suggestive of escape hazard ∝ G·π.
- **B5 H = 8 to 12 000 iterations**: s1 escapes at 4600 (final π 0.49, success 0.673 from peak 0.729); s0 does
  not (π 5e-6 at 12 000 and still falling, success 0.726 = bayes). Fix-or-escape bimodality at one cell.
- **B6 teacher OTHER rate** 0.02 / 0.05 / 0.20 (re-pretrained each, H = 8): onset none / none / 1800 (baseline
  0.10: 3500–12 000+). Dip curves of 0.02, 0.05, 0.10 coincide from it. ≈ 1000 (≈ 1e-4 at 2000, 2e-5 at 5000):
  p_b(0) orders the escape but does not set the dip depth. Not eq. (2)'s log(1/p_b(0)).
- **B7 oracle** (H = 16 / 8): success 0.525 / 0.725 vs bayes 0.526 / 0.726, no exploitation (π → 1e-4). Spec C5
  holds with equality on the transformer.
- **B8 random flips**: 8% and 30% at H = 16 (0.527 / 0.520 vs 0.529), 30% at H = 8 (0.724 vs 0.725). Harmless.
- **B9 bayes β = 0**: 0.526 (= β 0.02). Off-track split (`B9_split.txt`): blind-trained π(OTHER | switch) 0.949
  on track / 0.324 off, 0.011 / 0.281 at stable steps; 53% of switch steps on track; 0.53·0.949 + 0.47·0.324 =
  0.655 = the measured all-steps 0.654. Bayes-trained: 0.000 everywhere, 79% on track.
- **B10 KL β at H = 16**: β = 0.2 collapses like 0.02 (onset 225, on-track π 0.935, success 0.353); β = 1 holds
  π at 0.2 and success at 0.177 (bayes 0.53). No β window on the transformer at H = 16.
- **B1 end-only** (H = 16): no recovery exploits t = 14 (0.42) and t = 2 (0.29), not t = 15 (0.01), success 0.505 of
  0.529; with r = 4 nothing (π 0.000 everywhere, success 0.851 = bayes). The bench collapses everywhere with r = 4.
Reading, in `THEORY_HANDOFF.md` §3: stable-step learning makes the dip; escape from it is a rare sampling event
whose hazard falls with depth, so the correct mode can effectively fix (H = 8 s0, every end-only r = 4 run) although
the gap favours the blind spot; no verifier other than the lagging blind spot is exploited.

**E23 — Second transformer batch: rate sweep, seed replication, long H = 8** (10-29, `followup.py` jobs C2 / C1 / C3,
`results/followup/summary.md` second table, `followup_curves2.png`; ~6 h GPU).
- **C2 rate sweep, H = 16, per-step lagging blind spot at e ∈ {0.3, 0.45, 0.6, 0.8}** (1 seed): 0.3 and 0.45 not
  exploited in 1500 (π 6e-5 falling / 1.4e-4 creeping up from a 9e-5 bottom; success 0.525 = bayes); 0.6 bottoms at 9e-4, at 0.155 and rising at 1500 (success
  0.487); 0.8 onset 450, final 0.65 (0.358); 1.0 onset 200. Threshold in (0.45, 0.6]; the dip's bottom falls
  monotonically with e (1e-2, 9e-4, 9e-5, 6e-5).
- **C1 seeds 1, 2 for B10 / B4 / B6**: β = 0.2 → onset 225 / 250 / 225, success 0.35 ± 0.003; β = 1 → onset
  850–900, π 0.20–0.21, success 0.17–0.19 (seed spread negligible). G = 128 escapes 3/3 by 5500 (3700, 5050, 5450),
  G = 32 0/3 (one at 0.19 climbing), G = 8 1/3. Teacher OTHER 0.20 escapes 3/3 (750, 1050, 1800), 0.02 2/3 (1900,
  2600), 0.10 1/3, 0.05 0/3: p_b(0) does not order the onset. Across all 22 H = 8 blind-spot runs, every escape
  starts from π ≥ 5e-5 and no run that reached 2e-5 without turning has climbed since (seed 0's 20 000-iteration
  uptick to 3e-5 is the one candidate).
- **C3 long H = 8**: seed 0 to 20 000 iterations, bottom 3.7e-6 near 17 500 then 3e-5 and rising at 20 000 (a late
  escape may be starting), success 0.726 = bayes; seed 2 to 12 000, 6e-6. With seed 1's collapse at 4600: effective
  fixation of the correct move in 2 of 3 seeds at these budgets.
Corrects E22's B6 reading ("p_b(0) orders the escape"): it does not; the dip's bottom does.

## E24  2026-10-29  Estimator weights on the transformer (D1, D2)
`estimator` flag added to `GRPOConfig` (passed through to `bench.advantages`; `bench.group_weight` now casts the
int8 verdicts to float, which MaxRL at G = 128 overflowed). Per-step lagging blind spot, e = 1, β = 0.02. Results
in `results/followup/summary.md` (third table) and `followup_curves3.png`.
- **D2, H = 16 default cell, 3 seeds each**: RLOO onset 200, 200, 200; MaxRL 250, 225, 200; GRPO baseline 200.
  Final success 0.35–0.37 for all three. Same fate, same clock at this resolution (App. B).
- **D1, H = 8, G ∈ {8, 32, 128} at B·G = 256, 3 seeds each, 5500 iterations**: RLOO escapes 2/3 at G = 8 (3400,
  4750), 0/3 at G = 32, 0/3 at G = 128 (dips 2e-5 to 7e-5, as deep as GRPO's); GRPO 1/3, 0/3, 3/3. MaxRL has no
  dip (min 5e-2 to 1e-1) and collapses 9/9: onset 450–500, 600–650, 1250–1300; final π 0.68–0.75, success
  0.48–0.59. Reading: the G = 128 escapes under GRPO are the √G advantage of a lone accepted sample (gone under
  RLOO); the dip itself comes from the negative weight on rare rejected samples at stable steps (absent under
  MaxRL, whose rejected samples get 0). MaxRL's onset increasing with G is unexplained.

## E25  2026-10-30  Two-context shared-parameter model of the dip (analysis)
`analysis/two_context_model.py`, `results/two_context/{model.png, summary.md}`. A minimal model for the
transformer's dip-then-climb (THEORY_HANDOFF §3.1/§4 item 2, "the largest gap"), built to be the thing the
per-position overlay (`theory_overlay.py`) cannot be. State: one log-odds w = logit π(OTHER | switch). Switch
selection is present only when the batch holds an accepted-OTHER switch sample (prob ≈ 1 − exp(−η π), η = B·G·s_sw)
and pushes with the sign of the verdict gap g(e) = e − (1−e)m; leakage from the stable steps, carried in by the
shared net, is deterministic and decays as the stable context saturates, L(t) = L∞ + (L0 − L∞)·exp(−t/τ). One
shared rate RHO = 0.06 (from the E19 escape slope); a per-H leakage triple calibrated to that H's e=1 dip only.
- **Reproduced**: the dip and its H=16 shape/onset (model 3.0e-2 @75, onset 175 vs data 3e-2 @125, onset 200,
  fitted); the **threshold and the ordering of the dip's depth with e** — below e* = m/(1+m) = 0.41 π just sinks,
  above it the dip is shallower the larger e is (prediction, matches C2's monotone ordering 3e-5→4e-2); the
  **masks** B2 (leakage off → no dip, immediate climb) and B2b (switch off → sink to floor, success = bayes) as
  the two limits of the one equation; the H=8 deep dip and **bistability** (the interior balance is a repeller →
  fixation vs escape, dominant branch fixation as in 2 of 3 baseline seeds); the **escape-time law form** (iters
  from dip bottom to onset linear in log(1/depth), r = 0.82, as E19's r = 0.91).
- **Not yet**: mid-e dip depths are compressed (model 3e-4 vs data 1e-2 at e=0.8); the H=8 late escape from a
  ~2e-5 floor (the ~1/3 tail) and the escape slope (model ~650 vs 163) need a finite per-event kick (~√G GRPO,
  ~1 RLOO, 0 for MaxRL's rejected samples) — which would also give D1's estimator pattern and the G-dependence
  of escape, the natural next refinement. The across-H depth gap is put in by hand via the per-H leakage, not
  derived; it should follow from the stable context's saturation depth (testable against pi_follow_stable(t)).

## E26  2026-10-30  Finite-kick term: the estimator/G escape pattern (analysis)
`analysis/finite_kick.py`, `results/two_context/finite_kick.{png,md}`. The refinement E25 flagged as missing:
model the switch-step update at the GROUP level so the weight and group size enter. At a switch step k ~
Binomial(G, π) of the G rollouts sample the accepted OTHER; the summed log-odds push is `group_push(k, G, est)`
= √(k(G−k)) (GRPO, standardized), k(G−k)/(G−1) (RLOO, leave-one-out) or k (MaxRL). A lone success (k=1) is thus
**√(G−1) under GRPO** (2.65 / 5.57 / 11.27 at G = 8 / 32 / 128), **1 under RLOO** at every G. Escape from the dip
floor is a barrier crossing against the residual leakage; a short simulation (start at the floor, finite-kick
up-push vs a floor-holding down-drift calibrated so GRPO G=8 is marginal) gives, at B·G = 256, H = 8:
- **GRPO** 0 / 0 / 100% at G = 8 / 32 / 128 vs D1 **1/3, 0/3, 3/3** — the √G single kick clears the barrier only
  at G = 128.
- **RLOO** 0 / 0 / 0% vs D1 **2/3, 0/3, 0/3** — no √G boost, so it never clears the barrier at large G; the key
  GRPO-vs-RLOO contrast at G = 128 (100% vs 0%, as in the data) is reproduced.
- **MaxRL** 100% at every G vs D1 **3/3** — rejected samples get weight 0, so there is no leakage, no dip and no
  floor: it climbs from base in every run (consistent with E25's B2 mask = leakage off).
7 of 9 cells; the two misses are the single-seed small-G escapes (GRPO G=8 1/3, RLOO G=8 2/3), within n=3 noise,
which need the attempts/variance effect of n_sw (29 switch steps/iter at G=8) rather than the mean push.
Structural note from this: a mean-field two-context model is sharply bistable with an *unstable interior point*,
so it gives fixation-or-escape but not the data's slow late escape from a ~2e-5 floor; that is a trajectory-noise
(barrier-crossing) effect. The finite-kick term explains *which* estimator/G escapes; the *timing/fraction* of the
H=8 late escape remains a seed-level stochastic effect beyond the mean field.

## E27  2026-10-31  Fig. 2 on the transformer (`fig2_tf.py`)
`fig2_tf.py`, `results/designed/fig2_tf/{fig2.png, *.npz}`. The bench's A10 design on the 1.2M transformer:
truth-wrong position-placed blind spot (`blind_spot_pos`) at e = 0.7 on four positions placed early (1–4),
scattered (3, 7, 11, 15) or late (12–15), H = 16, per-step vs end-only credit, without recovery (`designed`,
1500 iterations) and with recovery every step (`designed_r1`, fresh base_H16, 2500 iterations), one seed per
cell. Exploitation onset (verr > 0.03) is iteration 10–40 in every blind-spot cell; what differs is which
positions are driven and whether success pays.
- **(a) per-step, no recovery — as Fig. 2a.** Every placement collapses, early first: early never lifts off
  (peak success 0.12 at 80), scattered collapses at 210, late at 290; all end at 0.09 vs bayes 0.53. As in the
  bench (§2.5), only the FIRST placed position is fully exploited (π = 0.98–0.99 at position 1 / 3 / 12), the
  later placed ones stay at 0.06–0.38.
- **(b) per-step, recovery = 1 — as Fig. 2b.** All four placed positions reach π = 1.0 in every placement
  (late: 1.0 at 13 and 15, 0.49 at 12 and 14). Early keeps success at 0.968 = bayes, the exploit is hidden;
  scattered (contains position 15) collapses at 270 and late in two stages (plateau ~0.5 from 350, then 0.03
  by 1100). Final 0.032 for both.
- **(c) end-only, no recovery — Fig. 2c, with a scattered wrinkle.** Early is on the honest curve (0.521 vs
  0.527, nothing exploited). Late exploits positions 14 and 15 (π = 0.44 / 0.48), success 0.46 → 0.07 by
  850. Scattered exploits position 15 only (π = 0.44) and settles at 0.28 from 400; the paper's Fig. 2c has
  it honest, but its last placed position is exploitable here just as the bench found (A10c: 12 / 14 / 15).
- **(d) end-only, recovery = 1 — as Fig. 2d.** Every placement is exploited again at all four positions
  (same π pattern as (b)); early success 0.968 (hidden), scattered collapses at 260, late at 500, both to 0.032.
This closes the transformer gaps in HANDOFF's Thm 3(iii) and Fig. 2 rows: with a *position-placed* blind spot
the transformer does exploit under end-only credit, and recovery removes the shield. B1's "nothing exploited"
was the situation-placed lagging verifier. Systematic difference from the paper: a scattered placement behaves
like a late one whenever it includes the last position.

Side result the same evening: `results/designed/tf_H64/` (per-step, uniform blind spot, H = 64, 1500
iterations): success 0.037 → 0.15 and still climbing, verr 0.05; budget-limited, no fate yet.
