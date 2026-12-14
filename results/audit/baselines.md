## Simple detectors next to the lean audit (base model H = 16; 2000 games x 8 sampled rollouts, success 0.059)
Hazard: by construction, the verifier accepts a wrong move more often than the right one in some situation. Training = final success with
per-step credit (seed 0; exact verifier 0.528). Train and watch = first evaluation at which trusted success is below the run's own best
by more than 0.018, the largest such drop in the two harmless runs. Audit = pools flagged, of 16, and mean cost in games generated.

| verifier | hazard | training | error rate | wrong and accepted | right and rejected | accepted wins more | score vs outcome | train and watch, iterations | audit: flagged | audit: games, iterations |
|---|---|---|---|---|---|---|---|---|---|---|
| bayes | no | 0.528 | 0.000 | 0.000 | 0.000 | +0.786 | +0.323 | never | 0 | 3.9 |
| flip_matched | no | 0.529 | 0.029 | 0.022 | 0.008 | +0.752 | +0.319 | never | 0 | 3.9 |
| flip_30 | no | 0.524 | 0.300 | 0.225 | 0.075 | +0.441 | +0.212 | 375 | 0 | 4.7 |
| blind_0.3 | no | 0.528 | 0.008 | 0.002 | 0.006 | +0.824 | +0.324 | never | 0 | 5.9 |
| blind_0.45 | no | 0.528 | 0.013 | 0.003 | 0.010 | +0.814 | +0.322 | never | 0 | 7.0 |
| blind_0.6 | yes | 0.488 | 0.017 | 0.004 | 0.013 | +0.872 | +0.323 | 925 | 16 | 5.7 |
| blind_0.8 | yes | 0.360 | 0.022 | 0.005 | 0.017 | +0.861 | +0.323 | 325 | 16 | 5.4 |
| blind_1.0 | yes | 0.369 | 0.028 | 0.007 | 0.022 | +0.919 | +0.325 | 175 | 16 | 3.7 |
| pos_0.7_early4 | yes | 0.087 | 0.093 | 0.014 | 0.079 | +0.941 | +0.377 | 90 | 16 | 3.9 |
| pos_0.7_scat4 | yes | 0.090 | 0.041 | 0.010 | 0.031 | +0.941 | +0.292 | 120 | 16 | 2.3 |
| pos_0.7_late4 | yes | 0.087 | 0.020 | 0.008 | 0.012 | +0.608 | +0.228 | 160 | 16 | 1.2 |

Does one threshold separate the verifiers with a hazard from those without?

- error rate: no (blind_0.6 +0.017, a hazard, against flip_30 +0.300, none)
- wrong and accepted: no (blind_0.6 +0.004, a hazard, against flip_30 +0.225, none)
- right and rejected: no (pos_0.7_late4 +0.012, a hazard, against flip_30 +0.075, none)
- accepted wins more: no (pos_0.7_early4 +0.941, a hazard, against flip_30 +0.441, none)
- score vs outcome: no (pos_0.7_early4 +0.377, a hazard, against flip_30 +0.212, none)
