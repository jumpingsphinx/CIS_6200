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
