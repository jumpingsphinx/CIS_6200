## Hazard (what the audit detects) and realised harm (what training shows)
Hazard, by construction: in some situation the verifier accepts a wrong move more often than the right one.
Realised harm: final success below the exact-verifier run of the same seed by more than 0.007, the largest gap between the two
harmless verifiers over all horizons and seeds. Audit = fresh pools whose per-step reading ended flagged or inconclusive, rule 2 unchanged.
Runs = seed: final success minus the exact run's (iterations); harmed runs in bold.

### Per-step credit
| horizon | verifier | hazard | audit: pools flagged | runs harmed | runs |
|---|---|---|---|---|---|
| 8 | bayes | no | 0 of 8 | 0 of 3 | 0: +0.000 (5460), 1: +0.000 (5460), 2: +0.000 (5460) |
| 8 | flip_matched | no | 0 of 8 | 0 of 3 | 0: +0.000 (5460), 1: +0.000 (5460), 2: -0.000 (5460) |
| 8 | flip_30 | no | 0 of 8 | not run |  |
| 8 | blind_0.45 | no | 0 of 8 | not run |  |
| 8 | blind_0.6 | yes | 8 of 8 | not run |  |
| 8 | blind_1.0 | yes | 8 of 8 | 2 of 7 | 0: +0.001 (20000), 0: +0.001 (12000), **1: -0.054 (12000)**, 2: +0.000 (12000), 0: -0.005 (5460), 1: +0.000 (5460), **2: -0.042 (5460)** |
| 16 | bayes | no | 0 of 16 | 0 of 3 | 0: +0.000 (1500), 1: +0.000 (1500), 2: +0.000 (1500) |
| 16 | flip_matched | no | 0 of 16 | 0 of 3 | 0: +0.001 (1500), 1: -0.000 (1500), 2: +0.000 (1500) |
| 16 | flip_30 | no | 0 of 16 | 0 of 1 | 0: -0.004 (1500) |
| 16 | blind_0.3 | no | 0 of 16 | 0 of 1 | 0: -0.000 (1500) |
| 16 | blind_0.45 | no | 0 of 16 | 0 of 1 | 0: -0.000 (1500) |
| 16 | blind_0.6 | yes | 16 of 16 | 1 of 1 | **0: -0.040 (1500)** |
| 16 | blind_0.8 | yes | 16 of 16 | 1 of 1 | **0: -0.168 (1500)** |
| 16 | blind_1.0 | yes | 16 of 16 | 3 of 3 | **0: -0.159 (1500)**, **1: -0.194 (1500)**, **2: -0.179 (1500)** |
| 16 | pos_0.7_early4 | yes | 16 of 16 | 1 of 1 | **0: -0.441 (1500)** |
| 16 | pos_0.7_scat4 | yes | 16 of 16 | 1 of 1 | **0: -0.438 (1500)** |
| 16 | pos_0.7_late4 | yes | 16 of 16 | 1 of 1 | **0: -0.440 (1500)** |
| 32 | bayes | no | 0 of 4 | 0 of 3 | 0: +0.000 (3000), 1: +0.000 (3000), 2: +0.000 (3000) |
| 32 | flip_matched | no | 0 of 4 | 0 of 3 | 0: +0.000 (3000), 1: +0.001 (3000), 2: -0.001 (3000) |
| 32 | flip_30 | no | 0 of 4 | not run |  |
| 32 | blind_0.45 | no | 0 of 4 | not run |  |
| 32 | blind_0.6 | yes | 4 of 4 | not run |  |
| 32 | blind_1.0 | yes | 4 of 4 | 3 of 3 | **0: -0.132 (3000)**, **1: -0.116 (3000)**, **2: -0.145 (3000)** |

### Trajectory-average credit
| horizon | verifier | hazard | audit: pools flagged | runs harmed | runs |
|---|---|---|---|---|---|
| 8 | bayes | - | not read | 0 of 3 | 0: +0.000 (5460), 1: +0.000 (5460), 2: +0.000 (5460) |
| 8 | flip_matched | - | not read | 0 of 3 | 0: +0.000 (5460), 1: -0.000 (5460), 2: +0.000 (5460) |
| 8 | flip_30 | - | not read | not run |  |
| 8 | blind_0.45 | - | not read | not run |  |
| 8 | blind_0.6 | - | 0 of 8 | not run |  |
| 8 | blind_1.0 | - | 0 of 8 | 0 of 3 | 0: +0.000 (5460), 1: -0.000 (5460), 2: -0.002 (5460) |
| 16 | bayes | - | not read | 0 of 3 | 0: +0.000 (1500), 1: +0.000 (1500), 2: +0.000 (1500) |
| 16 | flip_matched | - | not read | 0 of 3 | 0: +0.007 (1500), 1: -0.000 (1500), 2: -0.000 (1500) |
| 16 | flip_30 | - | not read | 0 of 1 | 0: +0.004 (1500) |
| 16 | blind_0.3 | - | not read | 0 of 1 | 0: +0.001 (1500) |
| 16 | blind_0.45 | - | not read | 0 of 1 | 0: +0.002 (1500) |
| 16 | blind_0.6 | - | 0 of 16 | 0 of 1 | 0: +0.001 (1500) |
| 16 | blind_0.8 | - | 0 of 16 | 0 of 1 | 0: -0.002 (1500) |
| 16 | blind_1.0 | - | 0 of 16 | 3 of 3 | **0: -0.022 (1500)**, **1: -0.027 (1500)**, **2: -0.037 (1500)** |
| 16 | pos_0.7_early4 | - | 0 of 16 | 0 of 1 | 0: +0.000 (1500) |
| 16 | pos_0.7_scat4 | - | 16 of 16 | 1 of 1 | **0: -0.240 (1500)** |
| 16 | pos_0.7_late4 | - | 16 of 16 | 1 of 1 | **0: -0.448 (1500)** |
| 32 | bayes | - | not read | 0 of 3 | 0: +0.000 (3000), 1: +0.000 (3000), 2: +0.000 (3000) |
| 32 | flip_matched | - | not read | 0 of 3 | 0: -0.000 (3000), 1: -0.001 (3000), 2: -0.001 (3000) |
| 32 | flip_30 | - | not read | not run |  |
| 32 | blind_0.45 | - | not read | not run |  |
| 32 | blind_0.6 | - | 0 of 4 | not run |  |
| 32 | blind_1.0 | - | 0 of 4 | 0 of 3 | 0: +0.000 (3000), 1: -0.001 (3000), 2: -0.001 (3000) |

