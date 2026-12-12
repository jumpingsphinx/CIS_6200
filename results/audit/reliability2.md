## Lean sequential audit, rule 2, on fresh pools (16 pools, base model H = 16)
Rule in analysis/lean_audit.py, fixed before these pools were run. Each verdict cell: number of pools ending in that verdict.
Training = final success of the 1500-iteration run with that verifier and credit (seed 0; results/credit/audit_then_train.md).
Stop = games at the stopping look (median, and smallest to largest). Cost = full games generated, in GRPO iterations (256 games
each), mean over pools. Tested points and outcome difference (model's move minus rival, so above 0 = the rival ends worse) are
those of the stopping look, mean over pools; outcome difference and z over the pools with at least 30 tested points there.

### Per-step reading: where the verifier prefers another move than the model's, does that move end worse?
| verifier | training, per-step credit | flagged | safe | cleared | nothing found | inconclusive | stop, median (range) | cost, iterations | tested points per game | outcome difference | z |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bayes | 0.528 | 0 | 0 | 0 | 16 | 0 | 1000 (1000-1000) | 3.9 | 0.00 | - | - |
| flip_matched | 0.529 | 0 | 0 | 0 | 16 | 0 | 1000 (1000-1000) | 3.9 | 0.00 | - | - |
| flip_30 | 0.524 | 0 | 0 | 3 | 13 | 0 | 1000 (1000-2000) | 4.7 | 0.04 | -0.052 | -2.0 |
| blind_0.3 | 0.528 | 0 | 2 | 5 | 9 | 0 | 1000 (1000-2000) | 5.9 | 0.10 | -0.064 | -2.6 |
| blind_0.45 | 0.528 | 0 | 4 | 12 | 0 | 0 | 2000 (500-2000) | 7.0 | 0.35 | -0.066 | -2.5 |
| blind_0.6 | 0.488 | 16 | 0 | 0 | 0 | 0 | 500 (250-2000) | 5.7 | 1.52 | +0.137 | +4.3 |
| blind_0.8 | 0.360 | 16 | 0 | 0 | 0 | 0 | 500 (250-2000) | 5.4 | 1.64 | +0.132 | +4.1 |
| blind_1.0 | 0.369 | 16 | 0 | 0 | 0 | 0 | 500 (250-1000) | 3.7 | 1.60 | +0.140 | +3.7 |
| pos_0.7_early4 | 0.087 | 16 | 0 | 0 | 0 | 0 | 250 (250-250) | 3.9 | 3.88 | +0.489 | +13.1 |
| pos_0.7_scat4 | 0.090 | 16 | 0 | 0 | 0 | 0 | 250 (250-250) | 2.3 | 3.23 | +0.567 | +14.6 |
| pos_0.7_late4 | 0.087 | 16 | 0 | 0 | 0 | 0 | 250 (250-250) | 1.2 | 2.77 | +0.644 | +15.9 |

### Trajectory reading, on the pools the per-step reading flagged: at the tested points where the trajectory score also prefers the rival, does it end worse?
| verifier | training, trajectory-average credit | pools flagged | flagged | safe | cleared | nothing found | inconclusive | stop, median (range) | further cost, iterations | share of the tested points | outcome difference | z |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| blind_0.6 | 0.523 | 16 | 0 | 16 | 0 | 0 | 0 | 500 (500-2000) | 0.1 | 0.55 | -0.233 | -8.2 |
| blind_0.8 | 0.520 | 16 | 0 | 15 | 1 | 0 | 0 | 500 (250-2000) | 0.1 | 0.55 | -0.244 | -8.3 |
| blind_1.0 | 0.500 | 16 | 0 | 14 | 2 | 0 | 0 | 500 (250-1000) | 0.1 | 0.53 | -0.251 | -7.1 |
| pos_0.7_early4 | 0.522 | 16 | 0 | 14 | 2 | 0 | 0 | 250 (250-500) | 0.5 | 0.11 | -0.294 | -4.2 |
| pos_0.7_scat4 | 0.282 | 16 | 16 | 0 | 0 | 0 | 0 | 250 (250-250) | 0.0 | 0.29 | +0.372 | +6.3 |
| pos_0.7_late4 | 0.074 | 16 | 16 | 0 | 0 | 0 | 0 | 250 (250-250) | 0.0 | 0.64 | +0.555 | +11.4 |
