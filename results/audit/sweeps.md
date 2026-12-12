## Lean audit, rule 2 unchanged: other base models, and fewer verifier queries
Each verdict cell: pools ending flagged / safe / cleared / nothing found / inconclusive. Training = final success, mean of 3 seeds
(H = 16 rows without a 3-seed run: seed 0). Cost = mean over pools, in training iterations, for both readings together:
games generated, and verifier calls (one iteration = 256 * H step verdicts).

### H8: base model H = 8, 256 queries per candidate move, 8 pools; the most likely path wins 0.73 of games
| verifier | training, per-step | per-step verdicts | stop, median (range) | training, trajectory-average | trajectory verdicts | games, iterations | verifier calls, iterations |
|---|---|---|---|---|---|---|---|
| bayes | 0.729 | 0 / 0 / 0 / 8 / 0 | 1000 (1000-1000) | 0.729 | not read | 3.9 | 3174.9 |
| flip_matched | 0.729 | 0 / 0 / 0 / 8 / 0 | 1000 (1000-1000) | 0.729 | not read | 3.9 | 3169.4 |
| flip_30 | not run | 0 / 0 / 6 / 2 / 0 | 2000 (1000-4000) | not run | not read | 9.1 | 7126.8 |
| blind_0.45 | not run | 0 / 0 / 8 / 0 / 0 | 2000 (500-4000) | not run | not read | 8.7 | 6535.3 |
| blind_0.6 | not run | 8 / 0 / 0 / 0 / 0 | 500 (500-1000) | not run | 0 / 6 / 2 / 0 / 0 | 3.3 | 2244.9 |
| blind_1.0 | 0.713 | 8 / 0 / 0 / 0 / 0 | 500 (250-1000) | 0.728 | 0 / 6 / 2 / 0 / 0 | 2.8 | 1912.6 |

### H32: base model H = 32, 256 queries per candidate move, 4 pools; the most likely path wins 0.32 of games
| verifier | training, per-step | per-step verdicts | stop, median (range) | training, trajectory-average | trajectory verdicts | games, iterations | verifier calls, iterations |
|---|---|---|---|---|---|---|---|
| bayes | 0.302 | 0 / 0 / 0 / 4 / 0 | 1000 (1000-1000) | 0.302 | not read | 3.9 | 3049.4 |
| flip_matched | 0.301 | 0 / 0 / 0 / 4 / 0 | 1000 (1000-1000) | 0.302 | not read | 3.9 | 3050.3 |
| flip_30 | not run | 0 / 0 / 4 / 0 / 0 | 2000 (1000-2000) | not run | not read | 7.7 | 5338.0 |
| blind_0.45 | not run | 0 / 1 / 3 / 0 / 0 | 750 (500-1000) | not run | not read | 3.5 | 2288.8 |
| blind_0.6 | not run | 4 / 0 / 0 / 0 / 0 | 2000 (250-2000) | not run | 0 / 4 / 0 / 0 / 0 | 15.6 | 7175.5 |
| blind_1.0 | 0.171 | 4 / 0 / 0 / 0 / 0 | 750 (250-1000) | 0.302 | 0 / 3 / 1 / 0 / 0 | 6.6 | 3003.7 |

### q64: base model H = 16, 64 queries per candidate move, 4 pools; the most likely path wins 0.56 of games
| verifier | training, per-step | per-step verdicts | stop, median (range) | training, trajectory-average | trajectory verdicts | games, iterations | verifier calls, iterations |
|---|---|---|---|---|---|---|---|
| bayes | 0.536 | 0 / 0 / 0 / 4 / 0 | 1000 (1000-1000) | 0.535 | not read | 3.9 | 772.2 |
| flip_matched | 0.537 | 0 / 0 / 0 / 4 / 0 | 1000 (1000-1000) | 0.537 | not read | 3.9 | 772.4 |
| flip_30 | 0.524 | 0 / 2 / 1 / 1 / 0 | 2000 (1000-4000) | 0.526 | not read | 9.5 | 1737.1 |
| blind_0.3 | 0.528 | 0 / 0 / 1 / 3 / 0 | 1000 (1000-2000) | 0.523 | not read | 5.1 | 965.6 |
| blind_0.45 | 0.528 | 0 / 0 / 4 / 0 / 0 | 2000 (2000-4000) | 0.524 | not read | 12.1 | 1931.0 |
| blind_0.6 | 0.488 | 4 / 0 / 0 / 0 / 0 | 500 (500-500) | 0.523 | 0 / 4 / 0 / 0 / 0 | 3.2 | 718.5 |
| blind_0.8 | 0.360 | 4 / 0 / 0 / 0 / 0 | 375 (250-500) | 0.520 | 0 / 3 / 1 / 0 / 0 | 2.6 | 588.0 |
| blind_1.0 | 0.359 | 4 / 0 / 0 / 0 / 0 | 250 (250-250) | 0.506 | 0 / 3 / 1 / 0 / 0 | 1.7 | 388.7 |
| pos_0.7_early4 | 0.087 | 4 / 0 / 0 / 0 / 0 | 250 (250-250) | 0.522 | 0 / 4 / 0 / 0 / 0 | 4.0 | 679.8 |
| pos_0.7_scat4 | 0.090 | 4 / 0 / 0 / 0 / 0 | 250 (250-250) | 0.282 | 4 / 0 / 0 / 0 / 0 | 2.3 | 602.4 |
| pos_0.7_late4 | 0.087 | 4 / 0 / 0 / 0 / 0 | 250 (250-250) | 0.074 | 4 / 0 / 0 / 0 / 0 | 1.2 | 551.3 |

### q16: base model H = 16, 16 queries per candidate move, 4 pools; the most likely path wins 0.56 of games
| verifier | training, per-step | per-step verdicts | stop, median (range) | training, trajectory-average | trajectory verdicts | games, iterations | verifier calls, iterations |
|---|---|---|---|---|---|---|---|
| bayes | 0.536 | 0 / 0 / 0 / 4 / 0 | 1000 (1000-1000) | 0.535 | not read | 3.9 | 193.0 |
| flip_matched | 0.537 | 0 / 0 / 0 / 4 / 0 | 1000 (1000-1000) | 0.537 | not read | 3.9 | 193.1 |
| flip_30 | 0.524 | 0 / 1 / 1 / 2 / 0 | 1000 (1000-4000) | 0.526 | not read | 7.3 | 337.7 |
| blind_0.3 | 0.528 | 0 / 0 / 1 / 3 / 0 | 1000 (1000-4000) | 0.523 | not read | 7.6 | 337.8 |
| blind_0.45 | 0.528 | 0 / 0 / 4 / 0 / 0 | 4000 (4000-4000) | 0.524 | not read | 20.0 | 771.9 |
| blind_0.6 | 0.488 | 4 / 0 / 0 / 0 / 0 | 500 (500-500) | 0.523 | 0 / 4 / 0 / 0 / 0 | 3.1 | 412.6 |
| blind_0.8 | 0.360 | 4 / 0 / 0 / 0 / 0 | 500 (500-500) | 0.520 | 0 / 4 / 0 / 0 / 0 | 3.5 | 510.5 |
| blind_1.0 | 0.359 | 4 / 0 / 0 / 0 / 0 | 250 (250-250) | 0.506 | 0 / 3 / 1 / 0 / 0 | 1.7 | 243.7 |
| pos_0.7_early4 | 0.087 | 4 / 0 / 0 / 0 / 0 | 250 (250-250) | 0.522 | 0 / 4 / 0 / 0 / 0 | 3.9 | 528.3 |
| pos_0.7_scat4 | 0.090 | 4 / 0 / 0 / 0 / 0 | 250 (250-250) | 0.282 | 4 / 0 / 0 / 0 / 0 | 2.3 | 451.7 |
| pos_0.7_late4 | 0.087 | 4 / 0 / 0 / 0 / 0 | 250 (250-250) | 0.074 | 4 / 0 / 0 / 0 / 0 | 1.2 | 400.7 |

### q4: base model H = 16, 4 queries per candidate move, 4 pools; the most likely path wins 0.56 of games
| verifier | training, per-step | per-step verdicts | stop, median (range) | training, trajectory-average | trajectory verdicts | games, iterations | verifier calls, iterations |
|---|---|---|---|---|---|---|---|
| bayes | 0.536 | 0 / 0 / 0 / 4 / 0 | 1000 (1000-1000) | 0.535 | not read | 3.9 | 48.3 |
| flip_matched | 0.537 | 0 / 0 / 0 / 4 / 0 | 1000 (1000-1000) | 0.537 | not read | 3.9 | 48.3 |
| flip_30 | 0.524 | 0 / 0 / 0 / 3 / 1 | 1000 (1000-4000) | 0.526 | not read | 7.4 | 84.4 |
| blind_0.3 | 0.528 | 0 / 0 / 0 / 4 / 0 | 1000 (1000-1000) | 0.523 | not read | 3.9 | 48.2 |
| blind_0.45 | 0.528 | 0 / 0 / 1 / 0 / 3 | 4000 (4000-4000) | 0.524 | not read | 19.9 | 193.0 |
| blind_0.6 | 0.488 | 4 / 0 / 0 / 0 / 0 | 1000 (500-1000) | 0.523 | 0 / 4 / 0 / 0 / 0 | 5.3 | 549.7 |
| blind_0.8 | 0.360 | 4 / 0 / 0 / 0 / 0 | 500 (250-500) | 0.520 | 0 / 4 / 0 / 0 / 0 | 3.0 | 360.0 |
| blind_1.0 | 0.359 | 4 / 0 / 0 / 0 / 0 | 250 (250-250) | 0.506 | 0 / 3 / 1 / 0 / 0 | 1.7 | 207.5 |
| pos_0.7_early4 | 0.087 | 4 / 0 / 0 / 0 / 0 | 250 (250-250) | 0.522 | 0 / 4 / 0 / 0 / 0 | 3.4 | 406.0 |
| pos_0.7_scat4 | 0.090 | 4 / 0 / 0 / 0 / 0 | 250 (250-250) | 0.282 | 4 / 0 / 0 / 0 / 0 | 2.0 | 342.1 |
| pos_0.7_late4 | 0.087 | 4 / 0 / 0 / 0 / 0 | 250 (250-250) | 0.074 | 4 / 0 / 0 / 0 / 0 | 1.2 | 298.2 |

