## Audit first, then choose the credit (toy transformer, designed, H = 16, 1500 iterations, seed 0)
Base success 0.051; the exact verifier with per-step credit ends at 0.528. Each credit cell: final success / first
evaluation (every 25 iterations) at which success reaches 0.480, 90% of that gain. Audit columns: the reading in each of
three audit pools (C collapse, u undecided, s safe, - too few points to read). Gated = per-step with the trusted outcome
at the flagged positions. The speed mark is a first crossing: a run that reaches it and collapses afterwards shows a
low final success next to an iteration (lagging 0.8 per-step, scattered trajectory). The placed-blind-spot per-step and
trajectory runs were evaluated every 10 iterations, the rest every 25.

| verifier | audit, per-step | audit, trajectory | rule picks | flagged positions | per-step | trajectory | gated | picked |
|---|---|---|---|---|---|---|---|---|
| exact | --- | --- | per-step | – | 0.528 / 225 | 0.522 / 250 | 0.529 / 225 | 0.528 / 225 |
| random flips, matched | --- | --- | per-step | – | 0.529 / 225 | 0.529 / 275 | not run | 0.529 / 225 |
| random flips, 30% | --u | --- | per-step | – | 0.524 / 350 | 0.526 / 350 | not run | 0.524 / 350 |
| lagging 0.3 | --- | --u | per-step | – | 0.528 / 225 | 0.523 / 275 | not run | 0.528 / 225 |
| lagging 0.45 | -uu | --u | per-step | – | 0.528 / 225 | 0.524 / 275 | not run | 0.528 / 225 |
| lagging 0.6 | uCC | --- | trajectory | steps where the hint changed | 0.488 / 225 | 0.523 / 275 | not run | 0.523 / 275 |
| lagging 0.8 | CCC | -uu | trajectory | steps where the hint changed | 0.360 / 275 | 0.520 / 275 | not run | 0.520 / 275 |
| lagging 1.0 | CCC | u-u | trajectory | steps where the hint changed | 0.369 / never | 0.500 / 275 | 0.527 / 225 | 0.500 / 275 |
| placed, first four | CCC | --- | trajectory | [1, 2, 3, 4] | 0.087 / never | 0.522 / 250 | 0.528 / 250 | 0.522 / 250 |
| placed, scattered | CCC | CCC | gated | [3, 7, 11, 15] | 0.090 / never | 0.282 / 250 | 0.528 / 225 | 0.528 / 225 |
| placed, last four | CCC | CCC | gated | [12, 13, 14, 15] | 0.087 / never | 0.074 / never | 0.529 / 225 | 0.529 / 225 |

## Convergence speed, 3 seeds (toy transformer, designed, H = 16, 1500 iterations)
Iterations until success covers 50% and 90% of the exact per-step run's gain over the base model ON THE SAME SEED,
interpolated between evaluations 25 iterations apart. Seeds 0 / 1 / 2, then the mean.

| verifier | credit | to 50% | mean | to 90% | mean | final success | mean |
|---|---|---|---|---|---|---|---|
| exact | per-step | 87 / 87 / 90 | 88 | 203 / 201 / 171 | 191 | 0.528 / 0.555 / 0.526 | 0.536 |
| exact | trajectory-average | 115 / 119 / 117 | 117 | 246 / 259 / 241 | 249 | 0.522 / 0.555 / 0.527 | 0.535 |
| random flips, matched | per-step | 92 / 90 / 93 | 91 | 209 / 195 / 172 | 192 | 0.529 / 0.555 / 0.527 | 0.537 |
| random flips, matched | trajectory-average | 119 / 120 / 122 | 120 | 259 / 272 / 260 | 264 | 0.529 / 0.554 / 0.527 | 0.537 |
| lagging 1.0 | per-step | 100 / 99 / 99 | 100 | never / never / never | never | 0.369 / 0.361 / 0.347 | 0.359 |
| lagging 1.0 | trajectory-average | 125 / 123 / 125 | 124 | 263 / 267 / 264 | 265 | 0.500 / 0.528 / 0.490 | 0.506 |
| lagging 1.0 | reward-to-go | 102 / 100 / 102 | 101 | 221 / 216 / 197 | 211 | 0.528 / 0.531 / 0.493 | 0.517 |
| lagging 1.0 | gated, later verdicts at switch steps | 88 / 87 / 94 | 90 | 215 / 215 / 174 | 201 | 0.528 / 0.555 / 0.527 | 0.537 |
| lagging 1.0 | gated, outcome at switch steps | 90 / 87 / 93 | 90 | 207 / 213 / 183 | 201 | 0.527 / 0.554 / 0.527 | 0.536 |
