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
