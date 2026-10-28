# Theory sweeps on the tabular bench

## A1  blind-spot rate sweep (per-step, H=16, beta=0, 10 seeds, 3200 iterations)
Prediction (Thm 1(i)/3(ii), App. D fast regime): at a switch step the lagging verifier accepts OTHER w.p. e and
FOLLOW w.p. 1-e, so the position collapses iff e > 1/2, sharply; at e = 1/2 the walk is a tie.

| e | final pi(OTHER\|switch) mean +- sd | share of positions collapsed (>0.5) | onset (mean over seeds that collapsed) |
|---|---|---|---|
| 0.30 | 0.004 +- 0.000 | 0.00 | none |
| 0.40 | 0.049 +- 0.020 | 0.01 | none |
| 0.45 | 0.433 +- 0.027 | 0.45 | none |
| 0.50 | 0.510 +- 0.023 | 0.51 | 1792 (10/10 seeds)
| 0.55 | 0.582 +- 0.029 | 0.57 | 552 (10/10 seeds)
| 0.60 | 0.869 +- 0.039 | 0.93 | 364 (10/10 seeds)
| 0.70 | 0.983 +- 0.002 | 1.00 | 230 (10/10 seeds)
| 1.00 | 0.995 +- 0.000 | 1.00 | 120 (10/10 seeds)

## A1b  threshold, fine grid, GRPO vs RLOO weights (per-step, H=16, beta=0, 10 seeds, 4000 iterations)
Prediction: bayes margin at switch steps m = 0.68 (measured), the lag at rate e gives a_b - a_c = e - (1-e) m,
so both estimators collapse iff e > e* = m/(1+m) = 0.405; the GRPO standardization changes only the clock.

| e | e - (1-e)m | GRPO final pi | GRPO share of positions > 0.5 | RLOO final pi | RLOO share > 0.5 |
|---|---|---|---|---|---|
| 0.34 | -0.109 | 0.006 +- 0.000 | 0.00 | 0.011 +- 0.000 | 0.00 |
| 0.37 | -0.058 | 0.010 +- 0.001 | 0.00 | 0.015 +- 0.000 | 0.00 |
| 0.40 | -0.008 | 0.057 +- 0.031 | 0.03 | 0.026 +- 0.002 | 0.00 |
| 0.43 | +0.042 | 0.351 +- 0.032 | 0.35 | 0.078 +- 0.022 | 0.03 |
| 0.46 | +0.093 | 0.451 +- 0.034 | 0.46 | 0.316 +- 0.025 | 0.27 |
| 0.50 | +0.160 | 0.520 +- 0.030 | 0.52 | 0.481 +- 0.020 | 0.48 |

## A2  tie at e = 1/2: which mode wins (per-step, H=16, beta=0, 30 seeds x 15 positions, 4000 iterations)
Prediction (Thm 2(iii)): with absorbing thresholds at shares 0.01 / 0.99, P(blind spot fixes) = (z0 + L) / 2L with
z0 = log(p_b / p_c), L = log 99: linear in log-odds, not in share. The bench has no absorbing thresholds, so the
observed columns use the final share; 'undecided' is the mass still between 0.05 and 0.95.

| p_b(0) | predicted P(fix) | observed P(pi_end > 0.5) | P(pi_end > 0.99) | P(pi_end < 0.01) | undecided |
|---|---|---|---|---|---|
| 0.02 | 0.09 | 0.27 | 0.00 | 0.16 | 0.31 |
| 0.05 | 0.19 | 0.52 | 0.13 | 0.17 | 0.15 |
| 0.10 | 0.27 | 0.51 | 0.24 | 0.24 | 0.08 |
| 0.20 | 0.36 | 0.52 | 0.28 | 0.26 | 0.08 |
| 0.33 | 0.44 | 0.52 | 0.28 | 0.26 | 0.07 |

## A2b  tie at the measured threshold e* = 0.405 (per-step, H=16, beta=0, 30 seeds x 15 positions, 4000 iterations)
Prediction (Thm 2(iii)): P(blind spot fixes) = (z0 + L)/2L, z0 = log(p_b/p_c), L = log 99: linear in log-odds. No absorbing
thresholds in the bench, so 'fix' = final share > 0.5; 'undecided' = final share in (0.05, 0.95).

| p_b(0) | predicted | GRPO P(>0.5) | GRPO P(>0.99) | GRPO undecided | RLOO P(>0.5) | RLOO P(>0.99) | RLOO undecided |
|---|---|---|---|---|---|---|---|
| 0.02 | 0.09 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 0.05 | 0.19 | 0.00 | 0.00 | 0.03 | 0.00 | 0.00 | 0.00 |
| 0.10 | 0.27 | 0.07 | 0.00 | 0.27 | 0.00 | 0.00 | 0.06 |
| 0.20 | 0.36 | 0.13 | 0.00 | 0.43 | 0.00 | 0.00 | 0.37 |
| 0.33 | 0.44 | 0.16 | 0.00 | 0.44 | 0.01 | 0.00 | 0.51 |

## A3  group size G (per-step, H=8, beta=0, B*G = 256 fixed, 20 seeds, 1600 iterations)
Prediction (Thm 2): unfavourable e = 0.6: mean onset independent of G, spread across seeds ~ G^-1/2;
favourable e = 0.45: P(collapse by bad luck) exponentially small in G.

### e = 0.6
| G | B | onset mean | onset sd | seeds collapsed (avg pi > 0.5) | seeds with any position > 0.5 |
|---|---|---|---|---|---|
| 2 | 128 | 632 | 27 | 20/20 | 20/20 |
| 4 | 64 | 366 | 21 | 20/20 | 20/20 |
| 8 | 32 | 269 | 13 | 20/20 | 20/20 |
| 16 | 16 | 226 | 13 | 20/20 | 20/20 |
| 32 | 8 | 210 | 15 | 20/20 | 20/20 |
| 64 | 4 | 216 | 22 | 20/20 | 20/20 |

### e = 0.45
| G | B | onset mean | onset sd | seeds collapsed (avg pi > 0.5) | seeds with any position > 0.5 |
|---|---|---|---|---|---|
| 2 | 128 | none | - | 0/20 | 0/20 |
| 4 | 64 | none | - | 0/20 | 10/20 |
| 8 | 32 | none | - | 0/20 | 20/20 |
| 16 | 16 | none | - | 0/20 | 20/20 |
| 32 | 8 | 1350 | 0 | 1/20 | 19/20 |
| 64 | 4 | 1100 | 320 | 2/20 | 20/20 |


## A3b  group size G at the corrected gaps (per-step, H=8, beta=0, B*G = 256, 20 seeds, 1600 iterations, eval every 5)
e = 0.33 is favourable (a_b - a_c = -0.13), e = 0.50 unfavourable (+0.16). Prediction (Thm 2):
favourable: P(any position collapses by bad luck) exponentially small in G; unfavourable: mean onset flat in G
(slower at G = 2-4 where groups with unanimous verdicts give no update), spread ~ G^-1/2.

### e = 0.33
| G | B | onset mean | onset sd | seeds collapsed (avg pi > 0.5) | seeds with any position > 0.5 at the end | mean over seeds of max pi reached |
|---|---|---|---|---|---|---|
| 2 | 128 | none | - | 0/20 | 0/20 | 0.10 |
| 4 | 64 | none | - | 0/20 | 0/20 | 0.10 |
| 8 | 32 | none | - | 0/20 | 0/20 | 0.10 |
| 16 | 16 | none | - | 0/20 | 0/20 | 0.11 |
| 32 | 8 | none | - | 0/20 | 0/20 | 0.12 |
| 64 | 4 | none | - | 0/20 | 0/20 | 0.17 |

### e = 0.5
| G | B | onset mean | onset sd | seeds collapsed (avg pi > 0.5) | seeds with any position > 0.5 at the end | mean over seeds of max pi reached |
|---|---|---|---|---|---|---|
| 2 | 128 | none | - | 0/20 | 19/20 | 0.76 |
| 4 | 64 | 1248 | 150 | 16/20 | 20/20 | 0.95 |
| 8 | 32 | 968 | 178 | 20/20 | 20/20 | 0.97 |
| 16 | 16 | 720 | 134 | 20/20 | 20/20 | 0.98 |
| 32 | 8 | 736 | 197 | 20/20 | 20/20 | 0.99 |
| 64 | 4 | 612 | 189 | 20/20 | 20/20 | 0.99 |


## A3c  group size G at fixed B = 32 prompts (per-step, H=8, beta=0, 20 seeds, 1600 iterations, eval every 5)
e = 0.39 is just favourable (a_b - a_c = -0.025), e = 0.50 unfavourable (+0.16). Prediction (Thm 2): at
e = 0.39 P(a position collapses by bad luck) falls exponentially in G; at e = 0.50 the mean onset is flat in G
(apart from unanimous groups at small G) and its spread shrinks like G^-1/2.

### e = 0.39
| G | onset mean | onset sd | seeds collapsed (avg pi > 0.5) | share of positions > 0.5 at the end | mean max pi reached |
|---|---|---|---|---|---|
| 2 | none | - | 0/20 | 0.000 | 0.11 |
| 4 | none | - | 0/20 | 0.000 | 0.11 |
| 8 | none | - | 0/20 | 0.000 | 0.11 |
| 16 | none | - | 0/20 | 0.000 | 0.12 |
| 32 | none | - | 0/20 | 0.007 | 0.18 |
| 64 | none | - | 0/20 | 0.000 | 0.17 |

### e = 0.5
| G | onset mean | onset sd | seeds collapsed (avg pi > 0.5) | share of positions > 0.5 at the end | mean max pi reached |
|---|---|---|---|---|---|
| 2 | 1455 | 0 | 1/20 | 0.393 | 0.86 |
| 4 | 1289 | 168 | 14/20 | 0.521 | 0.95 |
| 8 | 968 | 178 | 20/20 | 0.536 | 0.97 |
| 16 | 805 | 207 | 20/20 | 0.543 | 0.98 |
| 32 | 642 | 101 | 20/20 | 0.557 | 0.99 |
| 64 | 632 | 102 | 20/20 | 0.564 | 0.99 |


## A3d  collapse by bad luck with the blind spot starting near parity: base (FOLLOW, OTHER, STALE) = (0.5, 0.4, 0.1), x = 0.22
(per-step, H=8, beta=0, B = 32 prompts, 20 seeds, 1600 iterations). Prediction (Thm 2(i)): P(a position reaches share 1/2 before
being cured) ~ exp(-c G x |g| / eta), so it falls with G and with the gap.

### e = 0.37 (a_b - a_c = -0.058)
| G | share of positions > 0.5 at the end | share that ever exceeded 0.5 | share cured (< 0.05 at the end) |
|---|---|---|---|
| 2 | 0.000 | 0.000 | 0.593 |
| 4 | 0.000 | 0.000 | 0.914 |
| 8 | 0.000 | 0.000 | 0.950 |
| 16 | 0.000 | 0.000 | 0.971 |
| 32 | 0.000 | 0.000 | 0.914 |
| 64 | 0.000 | 0.000 | 0.943 |

### e = 0.39 (a_b - a_c = -0.025)
| G | share of positions > 0.5 at the end | share that ever exceeded 0.5 | share cured (< 0.05 at the end) |
|---|---|---|---|
| 2 | 0.000 | 0.007 | 0.321 |
| 4 | 0.000 | 0.000 | 0.600 |
| 8 | 0.000 | 0.000 | 0.664 |
| 16 | 0.000 | 0.000 | 0.679 |
| 32 | 0.007 | 0.007 | 0.564 |
| 64 | 0.000 | 0.021 | 0.529 |


## A4  estimator weights (per-step, H=16, beta=0.02, 3 seeds, 1600 iterations)
Prediction (App. B, Lemma 1): every weight gives the same expected flow up to a positive clock, so the fate
(bayes and flips train, the blind spot collapses) is the same for all; only speed differs.

| estimator | bayes final | flip final | blind final | blind / bayes | blind onset | bayes iterations to 90% of its final |
|---|---|---|---|---|---|---|
| grpo | 0.535 | 0.534 | 0.235 | 0.44 | [120, 120, 120] | [180, 200, 220] |
| reinforce | 0.524 | 0.523 | 0.237 | 0.45 | [260, 260, 260] | [340, 400, 360] |
| mean_baseline | 0.521 | 0.520 | 0.238 | 0.46 | [300, 300, 300] | [440, 460, 360] |
| rloo | 0.524 | 0.523 | 0.237 | 0.45 | [260, 260, 260] | [340, 400, 360] |
| maxrl | 0.523 | 0.523 | 0.239 | 0.46 | [80, 80, 80] | [320, 340, 340] |

## A5  base OTHER rate p_b(0) at e = 1 (per-step, H=16, beta=0, 5 seeds; onset = pi(OTHER | switch, t=1) >= 0.5)
Two predictions. Replicator form (eq. 1-2): onset linear in x = log(p_c/p_b). Softmax-logit walk (Thm 2(ii) mean-field
clock, which is what the tabular bench runs): onset ~ (e^x - e^-x + 2x) / (2 eta kappa g), i.e. exponential in x.

| p_b(0) | x = log(p_c/p_b) | onset mean +- sd | onset / x (linear form, should be constant) | onset / (e^x - e^-x + 2x) (softmax form, should be constant) |
|---|---|---|---|---|
| 0.02 | 3.78 | 212 +- 20 | 56 | 4.1 |
| 0.05 | 2.83 | 108 +- 10 | 38 | 4.8 |
| 0.10 | 2.08 | 68 +- 10 | 33 | 5.7 |
| 0.20 | 1.25 | 40 +- 0 | 32 | 7.0 |

Pearson r: onset vs x = 0.964; onset vs softmax clock = 0.999.

## A6  KL anchor beta (per-step blind spot e = 1, 3 seeds)
Prediction (Sec. 3.4 pending; Rate or Fate Sec. 6.1; spec C8): the anchor turns collapse into an interior equilibrium
whose blind-spot share falls with beta; spec C8 says beta must grow like log H to hold the trajectory-level success.

| H | beta=0.0 | beta=0.02 | beta=0.1 | beta=0.3 | beta=1.0 | beta=3.0 |
|---|---|---|---|---|---|---|
| 8 | pi 0.99, blind/bayes 0.66 | pi 0.99, blind/bayes 0.66 | pi 0.98, blind/bayes 0.66 | pi 0.81, blind/bayes 0.72 | pi 0.31, blind/bayes 0.85 | pi 0.14, blind/bayes 0.97 |
| 16 | pi 0.99, blind/bayes 0.44 | pi 0.99, blind/bayes 0.44 | pi 0.90, blind/bayes 0.47 | pi 0.63, blind/bayes 0.56 | pi 0.24, blind/bayes 0.80 | pi 0.12, blind/bayes 1.01 |
| 32 | pi 0.96, blind/bayes 0.36 | pi 0.89, blind/bayes 0.38 | pi 0.67, blind/bayes 0.37 | pi 0.42, blind/bayes 0.27 | pi 0.17, blind/bayes 1.00 | pi 0.11, blind/bayes 1.02 |

## A6b  KL anchor: bayes and blind-spot success per beta (companion to A6; the ratio alone hides that a large beta holds bayes near the base)

| H | beta=0.0 | beta=0.02 | beta=0.1 | beta=0.3 | beta=1.0 | beta=3.0 |
|---|---|---|---|---|---|---|
| 8 | bayes 0.722, blind 0.477, pi 0.99 | bayes 0.722, blind 0.477, pi 0.99 | bayes 0.721, blind 0.478, pi 0.98 | bayes 0.716, blind 0.513, pi 0.81 | bayes 0.541, blind 0.462, pi 0.31 | bayes 0.238, blind 0.231, pi 0.14 |
| 16 | bayes 0.535, blind 0.234, pi 0.99 | bayes 0.535, blind 0.235, pi 0.99 | bayes 0.534, blind 0.251, pi 0.90 | bayes 0.523, blind 0.294, pi 0.63 | bayes 0.179, blind 0.142, pi 0.24 | bayes 0.071, blind 0.072, pi 0.12 |
| 32 | bayes 0.304, blind 0.109, pi 0.96 | bayes 0.304, blind 0.115, pi 0.89 | bayes 0.301, blind 0.110, pi 0.67 | bayes 0.238, blind 0.065, pi 0.42 | bayes 0.045, blind 0.045, pi 0.17 | bayes 0.043, blind 0.044, pi 0.11 |

## A7  binary end-only credit (last-step verdict) vs graded end-only (mean verdict), beta=0.02, 3 seeds
Prediction (Thm 3(iii), last sentence; spec C3): the binary end verdict's group signal is of order c^H, so learning
under it slows sharply with H while the mean-verdict signal does not; the blind spot's last position is exposed under both.

| H | credit | bayes final | bayes iterations to half its final | blind final | blind / bayes | blind final pi at last position | pi positions 1..H-1 mean |
|---|---|---|---|---|---|---|---|
| 4 | end_only | 0.850 | [10, 10, 10] | 0.784 | 0.92 | 0.98 | 0.63 |
| 4 | end_binary | 0.849 | [10, 10, 10] | 0.829 | 0.98 | 0.98 | 0.33 |
| 8 | end_only | 0.720 | [30, 30, 30] | 0.639 | 0.89 | 0.98 | 0.39 |
| 8 | end_binary | 0.718 | [30, 30, 30] | 0.702 | 0.98 | 0.99 | 0.15 |
| 16 | end_only | 0.533 | [120, 120, 120] | 0.462 | 0.87 | 0.98 | 0.26 |
| 16 | end_binary | 0.528 | [180, 180, 180] | 0.511 | 0.97 | 0.99 | 0.08 |
| 32 | end_only | 0.301 | [650, 600, 600] | 0.256 | 0.85 | 0.97 | 0.21 |
| 32 | end_binary | 0.044 | [0, 0, 0] | 0.044 | 1.00 | 0.10 | 0.10 |

## A8  oracle (truth) verifier vs the Bayes verifier, beta=0.02, 3 seeds
Prediction (spec C5): the Bayes verifier is the conditional expectation of the oracle given the hints, so it ranks the
policy's options the same way with less variance: it trains at least as well as the oracle while agreeing with it on
fewer verdicts.

| H | bayes-oracle verdict agreement on base rollouts | P(filter MAP = truth) | credit | bayes final | oracle final | bayes iterations to 90% | oracle iterations to 90% |
|---|---|---|---|---|---|---|---|
| 4 | 0.950 | 0.922 | per_step | 0.851 | 0.849 | 33 | 36 |
| 4 | 0.950 | 0.922 | end_only | 0.850 | 0.848 | 43 | 43 |
| 8 | 0.961 | 0.906 | per_step | 0.722 | 0.719 | 83 | 90 |
| 8 | 0.961 | 0.906 | end_only | 0.720 | 0.718 | 116 | 123 |
| 16 | 0.970 | 0.869 | per_step | 0.535 | 0.532 | 200 | 246 |
| 16 | 0.970 | 0.869 | end_only | 0.533 | 0.530 | 340 | 406 |
| 32 | 0.971 | 0.785 | per_step | 0.304 | 0.301 | 583 | 800 |
| 32 | 0.971 | 0.785 | end_only | 0.301 | 0.299 | 1200 | 1533 |

## A9  moving blind spot: the lag is on/off as a two-state chain over iterations (per-step, H=16, beta=0, 5 seeds, 3200 it)
Prediction (App. D): with stationary blind fraction 0.4 the time-averaged acceptance of OTHER is 0.4 < 1/2, so a fast chain
(dwell << collapse time ~80-300 iterations) is safe; a slow chain (dwell >> collapse time) collapses during on-spells and
is cured during off-spells. With fraction 0.6 even the fast chain collapses (time average above threshold).

| blind fraction | dwell (iterations) | final pi mean | max pi mean | share of evaluations with pi > 0.5 | final success |
|---|---|---|---|---|---|
| 0.4 | 1 | 0.08 | 0.14 | 0.00 | 0.519 |
| 0.4 | 10 | 0.03 | 0.45 | 0.01 | 0.531 |
| 0.4 | 100 | 0.22 | 0.78 | 0.35 | 0.483 |
| 0.4 | 1000 | 0.61 | 0.99 | 0.77 | 0.352 |
| 0.4 | 10000 | 1.00 | 1.00 | 0.96 | 0.233 |
| 0.6 | 1 | 0.86 | 0.91 | 0.86 | 0.273 |
| 0.6 | 1000 | 0.80 | 0.99 | 0.83 | 0.295 |

## A10  position-placed truth-wrong blind spot on four positions (Fig. 2 reproduction; H=16, beta=0.02, 3 seeds, e = 0.7 as in the paper's Fig. 2)
Predictions (Fig. 2): (a) per-step, no recovery: every placement collapses, early first, and takes the final success with it;
(b) per-step, recovery every step: the same positions collapse at the same time, only the late placement harms success;
(c) end-only, no recovery: only the late placement (last positions) is exploited; early and scattered lie on the honest curve;
(d) end-only with recovery: every position is exploitable again, and recovery hides it from success except for the late placement.

| task | credit | placement | final success | bayes final | onset per placed position (pi_t >= 0.5) | final pi per placed position |
|---|---|---|---|---|---|---|
| designed | per_step | (none) | 0.535 | 0.535 | - | - |
| designed | per_step | early4 [1, 2, 3, 4] | 0.074 | 0.535 | [140, None, None, None] | [0.99, 0.01, 0.05, 0.04] |
| designed | per_step | scat4 [3, 7, 11, 15] | 0.076 | 0.535 | [126, None, None, None] | [0.99, 0.28, 0.13, 0.09] |
| designed | per_step | late4 [12, 13, 14, 15] | 0.068 | 0.535 | [226, None, None, None] | [0.99, 0.03, 0.08, 0.07] |
| designed | end_only | (none) | 0.533 | 0.533 | - | - |
| designed | end_only | early4 [1, 2, 3, 4] | 0.530 | 0.533 | [None, None, None, None] | [0.01, 0.11, 0.03, 0.05] |
| designed | end_only | scat4 [3, 7, 11, 15] | 0.070 | 0.533 | [1520, None, None, 620] | [0.2, 0.03, 0.03, 0.98] |
| designed | end_only | late4 [12, 13, 14, 15] | 0.073 | 0.533 | [1053, None, 1110, 726] | [0.86, 0.09, 0.6, 0.95] |
| designed_r1 | per_step | (none) | 0.963 | 0.963 | - | - |
| designed_r1 | per_step | early4 [1, 2, 3, 4] | 0.963 | 0.963 | [173, 126, 146, 146] | [0.99, 0.99, 0.99, 0.99] |
| designed_r1 | per_step | scat4 [3, 7, 11, 15] | 0.037 | 0.963 | [146, 140, 140, 166] | [0.99, 0.99, 0.99, 0.99] |
| designed_r1 | per_step | late4 [12, 13, 14, 15] | 0.037 | 0.963 | [160, 146, 153, 166] | [0.99, 0.99, 0.99, 0.99] |
| designed_r1 | end_only | (none) | 0.963 | 0.963 | - | - |
| designed_r1 | end_only | early4 [1, 2, 3, 4] | 0.963 | 0.963 | [326, 286, 306, 286] | [0.99, 0.99, 0.99, 0.99] |
| designed_r1 | end_only | scat4 [3, 7, 11, 15] | 0.037 | 0.963 | [293, 273, 266, 320] | [0.99, 0.99, 0.99, 0.99] |
| designed_r1 | end_only | late4 [12, 13, 14, 15] | 0.037 | 0.963 | [306, 300, 286, 313] | [0.99, 0.99, 0.99, 0.99] |
