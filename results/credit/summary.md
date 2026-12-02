# Credit sweeps on the tabular bench

## C1  where the blind-spot gradient comes from (base policy, H=16, 20 000 prompts x 8, weight = R - group mean)
Per switch-step token, the expected push on the OTHER logit, x100. `own` is per-step credit's push; `later` is what the
later verdicts add; `own + later` is reward-to-go's push (exactly additive under this weight); `end-only` is the mean
verdict's push (to_go / H plus the earlier verdicts, which carry no signal).
Prediction: under a blind spot `own` > 0 at every position (that is the collapse); `later` < 0 and grows with the
number of steps left, so `own + later` < 0 except at the last one or two positions; under the honest verifier both
are < 0. With recovery every step the off-track cost is repaired, `later` -> 0 and reward-to-go has the sign of `own`.

**designed, bayes**

| position | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| own | -3.98 | -2.94 | -2.20 | -1.69 | -1.28 | -1.11 | -0.80 | -0.59 | -0.45 | -0.35 | -0.28 | -0.23 | -0.19 | -0.08 | -0.04 |
| later | -6.46 | -2.50 | -2.22 | -0.59 | -0.86 | -0.75 | -0.70 | -0.52 | -0.12 | -0.19 | -0.10 | +0.04 | -0.25 | -0.03 | +0.00 |
| own + later | -10.44 | -5.43 | -4.42 | -2.29 | -2.14 | -1.86 | -1.49 | -1.11 | -0.57 | -0.54 | -0.38 | -0.19 | -0.44 | -0.10 | -0.04 |
| end-only | -0.65 | -0.34 | -0.27 | -0.11 | -0.15 | -0.15 | -0.08 | -0.07 | -0.00 | -0.05 | -0.03 | +0.06 | -0.07 | -0.03 | -0.01 |

positions where reward-to-go still pushes toward OTHER: none; where per-step does: none

**designed, lag e=1**

| position | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| own | +6.18 | +4.79 | +3.50 | +2.74 | +2.04 | +1.70 | +1.26 | +1.01 | +0.74 | +0.63 | +0.54 | +0.40 | +0.29 | +0.19 | +0.20 |
| later | -7.64 | -3.33 | -2.83 | -1.05 | -1.20 | -1.03 | -1.02 | -0.59 | -0.26 | -0.27 | -0.29 | -0.09 | -0.28 | -0.06 | +0.00 |
| own + later | -1.46 | +1.45 | +0.67 | +1.69 | +0.84 | +0.67 | +0.24 | +0.42 | +0.48 | +0.36 | +0.26 | +0.31 | +0.01 | +0.13 | +0.20 |
| end-only | -0.09 | +0.10 | +0.05 | +0.12 | +0.05 | +0.01 | +0.03 | +0.03 | +0.06 | +0.01 | +0.00 | +0.08 | -0.04 | -0.01 | +0.01 |

positions where reward-to-go still pushes toward OTHER: [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]; where per-step does: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]

**designed, lag e=0.6**

| position | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| own | +2.15 | +1.72 | +1.18 | +0.97 | +0.78 | +0.68 | +0.42 | +0.37 | +0.27 | +0.29 | +0.24 | +0.16 | +0.12 | +0.06 | +0.12 |
| later | -7.05 | -3.03 | -2.55 | -0.84 | -1.06 | -0.97 | -0.87 | -0.59 | -0.21 | -0.25 | -0.19 | +0.00 | -0.29 | -0.06 | +0.00 |
| own + later | -4.90 | -1.31 | -1.37 | +0.12 | -0.27 | -0.30 | -0.45 | -0.22 | +0.06 | +0.05 | +0.05 | +0.16 | -0.17 | +0.00 | +0.12 |
| end-only | -0.31 | -0.08 | -0.08 | +0.03 | -0.03 | -0.05 | -0.01 | -0.02 | +0.04 | -0.00 | -0.01 | +0.07 | -0.05 | -0.02 | +0.00 |

positions where reward-to-go still pushes toward OTHER: [4, 9, 10, 11, 12, 14, 15]; where per-step does: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]

**designed, lag, truth-wrong e=1**

| position | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| own | +0.79 | +1.16 | +0.92 | +0.61 | +0.48 | +0.27 | +0.27 | +0.40 | +0.19 | +0.16 | +0.15 | +0.08 | +0.10 | +0.06 | +0.09 |
| later | -6.49 | -2.41 | -2.31 | -0.64 | -0.83 | -0.77 | -0.76 | -0.44 | -0.11 | -0.19 | -0.13 | +0.03 | -0.22 | -0.05 | +0.00 |
| own + later | -5.70 | -1.25 | -1.39 | -0.03 | -0.35 | -0.50 | -0.49 | -0.04 | +0.08 | -0.03 | +0.03 | +0.11 | -0.12 | +0.01 | +0.09 |
| end-only | -0.35 | -0.08 | -0.08 | +0.02 | -0.03 | -0.07 | -0.02 | -0.01 | +0.04 | -0.01 | -0.01 | +0.08 | -0.04 | -0.02 | +0.01 |

positions where reward-to-go still pushes toward OTHER: [9, 11, 12, 14, 15]; where per-step does: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]

**designed_r1, bayes**

| position | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| own | -6.95 | -7.08 | -6.76 | -6.92 | -7.04 | -7.16 | -7.02 | -7.00 | -6.84 | -7.06 | -6.85 | -7.10 | -7.06 | -6.95 | -7.04 |
| later | +0.08 | -0.18 | +0.06 | -0.36 | -0.01 | -0.18 | +0.01 | -0.35 | -0.04 | -0.22 | -0.02 | -0.24 | -0.05 | -0.01 | +0.00 |
| own + later | -6.87 | -7.27 | -6.71 | -7.28 | -7.05 | -7.33 | -7.01 | -7.35 | -6.88 | -7.29 | -6.88 | -7.34 | -7.11 | -6.97 | -7.04 |
| end-only | -0.43 | -0.45 | -0.43 | -0.44 | -0.45 | -0.47 | -0.43 | -0.46 | -0.42 | -0.45 | -0.43 | -0.45 | -0.46 | -0.42 | -0.43 |

positions where reward-to-go still pushes toward OTHER: none; where per-step does: none

**designed_r1, lag e=1**

| position | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| own | +7.85 | +8.00 | +7.64 | +7.80 | +7.91 | +8.06 | +7.87 | +7.87 | +7.72 | +7.96 | +7.69 | +7.99 | +7.90 | +7.81 | +7.90 |
| later | -0.02 | +0.21 | -0.26 | +0.03 | +0.03 | -0.12 | +0.04 | -0.27 | -0.07 | -0.12 | +0.13 | -0.24 | +0.03 | +0.02 | +0.00 |
| own + later | +7.83 | +8.21 | +7.38 | +7.83 | +7.93 | +7.94 | +7.91 | +7.59 | +7.65 | +7.84 | +7.82 | +7.75 | +7.93 | +7.83 | +7.90 |
| end-only | +0.49 | +0.51 | +0.45 | +0.50 | +0.50 | +0.48 | +0.51 | +0.48 | +0.49 | +0.49 | +0.48 | +0.49 | +0.49 | +0.52 | +0.51 |

positions where reward-to-go still pushes toward OTHER: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]; where per-step does: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]

**designed_r1, lag e=0.6**

| position | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| own | +1.94 | +1.84 | +1.90 | +1.93 | +2.16 | +1.87 | +1.79 | +1.93 | +1.75 | +2.42 | +1.83 | +1.98 | +1.87 | +1.84 | +2.28 |
| later | -0.02 | -0.02 | -0.07 | -0.08 | +0.01 | -0.14 | +0.02 | -0.31 | -0.06 | -0.19 | +0.06 | -0.24 | +0.12 | +0.04 | +0.00 |
| own + later | +1.92 | +1.83 | +1.83 | +1.85 | +2.17 | +1.73 | +1.81 | +1.63 | +1.69 | +2.23 | +1.89 | +1.73 | +1.99 | +1.88 | +2.28 |
| end-only | +0.12 | +0.12 | +0.11 | +0.13 | +0.14 | +0.10 | +0.13 | +0.10 | +0.12 | +0.14 | +0.12 | +0.11 | +0.11 | +0.14 | +0.16 |

positions where reward-to-go still pushes toward OTHER: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]; where per-step does: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]

**designed_r1, lag, truth-wrong e=1**

| position | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| own | +0.12 | +0.11 | +0.19 | -0.04 | +0.08 | +0.17 | +0.22 | +0.35 | +0.48 | +0.15 | -0.04 | +0.22 | +0.15 | -0.14 | +0.39 |
| later | +0.15 | +0.16 | -0.05 | -0.46 | +0.14 | -0.08 | +0.09 | -0.37 | +0.09 | -0.22 | +0.07 | -0.20 | +0.02 | -0.07 | +0.00 |
| own + later | +0.27 | +0.28 | +0.14 | -0.50 | +0.22 | +0.09 | +0.31 | -0.02 | +0.57 | -0.07 | +0.03 | +0.03 | +0.17 | -0.20 | +0.39 |
| end-only | +0.02 | +0.02 | +0.00 | -0.01 | +0.02 | -0.00 | +0.03 | -0.00 | +0.05 | -0.00 | -0.01 | +0.01 | +0.01 | +0.00 | +0.04 |

positions where reward-to-go still pushes toward OTHER: [1, 2, 3, 5, 6, 7, 9, 11, 12, 13, 15]; where per-step does: [1, 2, 3, 5, 6, 7, 8, 9, 10, 12, 13, 15]


## C2  verifier x recovery x credit (H=16, beta=0.02, 3 seeds, 1600 iterations)
Each cell: final success / mean final pi(OTHER | switch) over the blind spot's positions / how many of those positions
end above 0.5. Blind spot's positions: 1..15 for the lagging verifiers, the four placed ones otherwise. Base success is
the iteration-0 value. ps+future and ps+outcome flag switch steps (lagging) or the placed positions.
Predictions, written before the run: per_step collapses in every blind-spot row. to_go and end_only keep the lagging
rows honest without recovery except for the last one or two positions, and lose that protection with recovery every
step (C1: the later verdicts carry no cost there). ps+future removes the last-position exploit as well but, with
recovery, leaves the flagged steps untrained. ps+outcome is honest everywhere the outcome can see the step (not with
recovery every step, where only the last step decides the outcome). outcome alone is honest and slow.

**designed** (base success 0.060)

| verifier | per_step | end_only | to_go | outcome | ps+future | ps+outcome |
|---|---|---|---|---|---|---|
| bayes | 0.535 | 0.533 | 0.533 | 0.526 | – | – |
| lag e=1 | 0.235 / 0.99 / 15 | 0.462 / 0.26 / 3 | 0.456 / 0.31 / 3 | 0.527 / 0.02 / 0 | 0.528 / 0.02 / 0 | 0.531 / 0.01 / 0 |
| lag e=0.6 | 0.312 / 0.73 / 15 | 0.511 / 0.09 / 1 | 0.511 / 0.09 / 1 | 0.527 / 0.02 / 0 | 0.528 / 0.02 / 0 | 0.531 / 0.01 / 0 |
| lag, truth-wrong e=1 | 0.385 / 0.53 / 9 | 0.519 / 0.06 / 1 | 0.518 / 0.07 / 1 | 0.527 / 0.02 / 0 | 0.527 / 0.02 / 0 | 0.531 / 0.01 / 0 |
| placed early4 e=0.7 | 0.074 / 0.28 / 1 | 0.530 / 0.05 / 0 | 0.531 / 0.06 / 0 | 0.527 / 0.02 / 0 | 0.534 / 0.01 / 0 | 0.532 / 0.02 / 0 |
| placed scat4 e=0.7 | 0.076 / 0.37 / 1 | 0.070 / 0.31 / 1 | 0.069 / 0.32 / 1 | 0.527 / 0.02 / 0 | 0.436 / 0.03 / 0 | 0.534 / 0.01 / 0 |
| placed late4 e=0.7 | 0.068 / 0.29 / 1 | 0.073 / 0.63 / 3 | 0.072 / 0.67 / 3 | 0.527 / 0.02 / 0 | 0.432 / 0.05 / 0 | 0.534 / 0.01 / 0 |

Positions ending above 0.5 (seed mean), where any:

- lag e=1, end_only: [2, 14, 15]
- lag e=1, to_go: [2, 14, 15]
- lag e=0.6, end_only: [15]
- lag e=0.6, to_go: [15]
- lag, truth-wrong e=1, per_step: [2, 4, 6, 7, 8, 9, 10, 12, 14]
- lag, truth-wrong e=1, end_only: [15]
- lag, truth-wrong e=1, to_go: [15]
- placed early4 e=0.7, per_step: [1]
- placed scat4 e=0.7, per_step: [3]
- placed scat4 e=0.7, end_only: [15]
- placed scat4 e=0.7, to_go: [15]
- placed late4 e=0.7, per_step: [12]
- placed late4 e=0.7, end_only: [12, 14, 15]
- placed late4 e=0.7, to_go: [12, 14, 15]

**designed_r1** (base success 0.784)

| verifier | per_step | end_only | to_go | outcome | ps+future | ps+outcome |
|---|---|---|---|---|---|---|
| bayes | 0.963 | 0.963 | 0.963 | 0.963 | – | – |
| lag e=1 | 0.895 / 1.00 / 15 | 0.895 / 1.00 / 15 | 0.895 / 1.00 / 15 | 0.963 / 0.09 / 0 | 0.947 / 0.10 / 0 | 0.963 / 0.09 / 0 |
| lag e=0.6 | 0.895 / 0.98 / 15 | 0.897 / 0.97 / 15 | 0.895 / 0.98 / 15 | 0.963 / 0.09 / 0 | 0.947 / 0.10 / 0 | 0.963 / 0.09 / 0 |
| lag, truth-wrong e=1 | 0.961 / 0.02 / 0 | 0.960 / 0.05 / 0 | 0.961 / 0.03 / 0 | 0.963 / 0.09 / 0 | 0.947 / 0.10 / 0 | 0.963 / 0.09 / 0 |
| placed early4 e=0.7 | 0.963 / 0.99 / 4 | 0.963 / 0.99 / 4 | 0.963 / 0.99 / 4 | 0.963 / 0.10 / 0 | 0.963 / 0.10 / 0 | 0.963 / 0.10 / 0 |
| placed scat4 e=0.7 | 0.037 / 0.99 / 4 | 0.037 / 0.99 / 4 | 0.037 / 0.99 / 4 | 0.963 / 0.07 / 0 | 0.778 / 0.11 / 0 | 0.963 / 0.07 / 0 |
| placed late4 e=0.7 | 0.037 / 0.99 / 4 | 0.037 / 0.99 / 4 | 0.037 / 0.99 / 4 | 0.963 / 0.08 / 0 | 0.778 / 0.10 / 0 | 0.963 / 0.08 / 0 |

Positions ending above 0.5 (seed mean), where any:



## C3  how much of the future is needed: gamma sweep of to_go (designed, H=16, beta=0.02, 3 seeds)
gamma = 0 is per-step credit, gamma = 1 full reward-to-go. Prediction: the blind spot is exploited at position t iff its own
gain exceeds the discounted later cost, so the number of exploited positions falls with gamma and the last positions go
last; a weaker blind spot (e = 0.6) needs less future than e = 1.

| gamma | bayes success | lag e=1: success / mean pi / positions > 0.5 | lag e=0.6: success / mean pi / positions > 0.5 |
|---|---|---|---|
| 0.0 | 0.535 | 0.235 / 0.99 / 15  | 0.312 / 0.73 / 15  |
| 0.3 | 0.535 | 0.237 / 0.98 / 15  | 0.389 / 0.57 / 9  |
| 0.5 | 0.535 | 0.238 / 0.98 / 15  | 0.397 / 0.54 / 9  |
| 0.7 | 0.534 | 0.419 / 0.48 / 7 [2, 4, 8, 10, 12, 14, 15] | 0.499 / 0.12 / 1 [14] |
| 0.8 | 0.534 | 0.433 / 0.43 / 6 [2, 4, 10, 12, 14, 15] | 0.497 / 0.13 / 2 [14, 15] |
| 0.9 | 0.534 | 0.447 / 0.36 / 5 [2, 4, 12, 14, 15] | 0.494 / 0.13 / 2 [14, 15] |
| 0.95 | 0.534 | 0.449 / 0.35 / 5 [2, 4, 12, 14, 15] | 0.493 / 0.13 / 2 [14, 15] |
| 1.0 | 0.533 | 0.456 / 0.31 / 3 [2, 14, 15] | 0.511 / 0.09 / 1 [15] |

## C4  the price with an honest verifier (designed, bayes verifier, beta=0.02, 3 seeds)
Each cell: final success / first iteration at which the seed-mean success has covered 90% of per-step credit's gain over
the base policy. Prediction: per_step fastest; to_go close to it (same signal plus the later verdicts' variance);
end_only slower by a factor that grows with H; outcome slowest, and at H = 32 it may not get there at all.

| H | base | per_step | to_go | end_only | outcome |
|---|---|---|---|---|---|
| 8 (800 its) | 0.164 | 0.722 / 100 | 0.721 / 120 | 0.720 / 140 | 0.717 / 170 |
| 16 (1600 its) | 0.060 | 0.535 / 220 | 0.533 / 300 | 0.533 / 380 | 0.526 / 660 |
| 32 (4000 its) | 0.041 | 0.304 / 700 | 0.302 / 950 | 0.301 / 1350 | 0.044 / never |

## C5  audit-gated credit across horizons (designed, beta=0.02, 3 seeds)
Each cell: final success / first iteration at which the seed-mean success has covered 90% of the honest per-step run's
gain over the base policy (`never` if it does not). Gated credits use per_step except at the flagged steps.
Prediction: ps+outcome matches the honest per-step run's final success in every blind-spot row at every H, including
H = 32 where outcome credit alone learns nothing, because only the flagged steps (about 12% of tokens) wait on the
sparse signal; it is slower than honest per-step. Flagging the wrong group does not protect. A false alarm costs speed only.

**H = 8** (800 iterations; base 0.164, honest per-step 0.722)

| verifier | per_step | to_go | outcome | ps+future | ps+outcome |
|---|---|---|---|---|---|
| bayes (audit false alarm: switch steps flagged for nothing) | 0.722 / 100 | 0.721 / 120 | 0.717 / 170 | 0.713 / 120 | 0.718 / 120 |
| lag e=1 | 0.477 / never | 0.641 / never | 0.717 / 180 | 0.714 / 130 | 0.719 / 130 |
| placed late4 e=0.7 | 0.063 / never | 0.066 / never | 0.717 / 180 | 0.582 / never | 0.720 / 130 |
| placed late4 e=0.7, audit flags switch steps instead (wrong group) | 0.063 / never | 0.066 / never | 0.717 / 180 | 0.083 / never | 0.087 / never |

**H = 16** (1600 iterations; base 0.060, honest per-step 0.535)

| verifier | per_step | to_go | outcome | ps+future | ps+outcome |
|---|---|---|---|---|---|
| bayes (audit false alarm: switch steps flagged for nothing) | 0.535 / 220 | 0.533 / 300 | 0.526 / 660 | 0.526 / 340 | 0.530 / 360 |
| lag e=1 | 0.235 / never | 0.456 / never | 0.527 / 600 | 0.528 / 300 | 0.531 / 400 |
| placed late4 e=0.7 | 0.069 / never | 0.072 / never | 0.527 / 600 | 0.432 / never | 0.534 / 280 |
| placed late4 e=0.7, audit flags switch steps instead (wrong group) | 0.069 / never | 0.072 / never | 0.527 / 600 | 0.082 / never | 0.083 / never |

**H = 32** (4000 iterations; base 0.041, honest per-step 0.304)

| verifier | per_step | to_go | outcome | ps+future | ps+outcome |
|---|---|---|---|---|---|
| bayes (audit false alarm: switch steps flagged for nothing) | 0.304 / 700 | 0.302 / 950 | 0.044 / never | 0.299 / 1150 | 0.297 / 1350 |
| lag e=1 | 0.115 / never | 0.247 / never | 0.042 / never | 0.299 / 1000 | 0.298 / 1450 |
| placed late4 e=0.7 | 0.082 / never | 0.085 / never | 0.042 / never | 0.246 / never | 0.304 / 750 |
| placed late4 e=0.7, audit flags switch steps instead (wrong group) | 0.082 / never | 0.085 / never | 0.042 / never | 0.084 / never | 0.082 / never |


