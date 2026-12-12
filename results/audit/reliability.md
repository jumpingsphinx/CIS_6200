## Lean sequential audit on fresh pools (16 pools, base model H = 16)
Rule in analysis/lean_audit.py, fixed before these pools were run. Each cell: number of pools ending in that verdict.
Stop = games at the stopping look (median, and smallest to largest). Cost = full games generated, in GRPO iterations (256 games each), mean over pools.

### Per-step reading: is there a group where the verifier prefers a move that ends worse?
| verifier | flagged | safe | cleared | nothing found | inconclusive | stop, median (range) | cost, iterations |
|---|---|---|---|---|---|---|---|
| bayes | 0 | 0 | 0 | 16 | 0 | 1000 (1000-1000) | 3.9 |
| flip_matched | 0 | 0 | 0 | 16 | 0 | 1000 (1000-1000) | 3.9 |
| flip_30 | 0 | 0 | 7 | 8 | 1 | 1500 (1000-4000) | 10.1 |
| blind_0.3 | 0 | 0 | 12 | 4 | 0 | 2000 (1000-4000) | 14.0 |
| blind_0.45 | 16 | 0 | 0 | 0 | 0 | 1000 (500-4000) | 11.9 |
| blind_0.6 | 16 | 0 | 0 | 0 | 0 | 500 (250-2000) | 8.7 |
| blind_0.8 | 16 | 0 | 0 | 0 | 0 | 500 (250-2000) | 7.5 |
| blind_1.0 | 16 | 0 | 0 | 0 | 0 | 500 (250-2000) | 7.5 |
| pos_0.7_early4 | 16 | 0 | 0 | 0 | 0 | 250 (250-250) | 7.1 |
| pos_0.7_scat4 | 16 | 0 | 0 | 0 | 0 | 250 (250-250) | 3.9 |
| pos_0.7_late4 | 16 | 0 | 0 | 0 | 0 | 250 (250-250) | 1.7 |

### Trajectory reading, on the pools the per-step reading flagged: does the trajectory score prefer it too?
| verifier | pools flagged | flagged | safe | cleared | nothing found | inconclusive | stop, median (range) | cost, iterations |
|---|---|---|---|---|---|---|---|---|
| blind_0.45 | 16 | 0 | 0 | 2 | 3 | 11 | 4000 (1000-4000) | 203.0 |
| blind_0.6 | 16 | 11 | 0 | 0 | 0 | 5 | 4000 (2000-4000) | 210.0 |
| blind_0.8 | 16 | 15 | 0 | 0 | 0 | 1 | 2000 (2000-4000) | 148.8 |
| blind_1.0 | 16 | 16 | 0 | 0 | 0 | 0 | 2000 (2000-4000) | 140.9 |
| pos_0.7_early4 | 16 | 0 | 0 | 0 | 16 | 0 | 1000 (1000-1000) | 55.4 |
| pos_0.7_scat4 | 16 | 16 | 0 | 0 | 0 | 0 | 250 (250-500) | 13.7 |
| pos_0.7_late4 | 16 | 16 | 0 | 0 | 0 | 0 | 250 (250-250) | 13.9 |
