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
