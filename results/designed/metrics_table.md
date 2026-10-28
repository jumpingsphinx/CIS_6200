# Metrics from existing runs (designed task)

## Realized verifier error (results/designed/realized_error.png)

| learner | H | blind spot: base-audit error | blind spot: realized, time-averaged | blind spot: realized, final | matched flip: realized |
|---|---|---|---|---|---|
| transformer | 8 | 0.041 | 0.081 | 0.084 | 0.041 |
| tabular bench | 8 | 0.041 | 0.066 | 0.070 | 0.041 |
| transformer | 16 | 0.029 | 0.082 | 0.088 | 0.029 |
| tabular bench | 16 | 0.029 | 0.058 | 0.058 | 0.029 |
| transformer | 32 | 0.020 | 0.066 | 0.070 | 0.020 |
| tabular bench | 32 | 0.020 | 0.042 | 0.044 | 0.020 |

## Rate vs fate, and two normalisations

| learner | H | credit | onset per seed (pi >= 0.2) | final pi(OTHER\|switch) | base success (it 0) | bayes final | blind final | blind / bayes | gain kept (blind-base)/(bayes-base) |
|---|---|---|---|---|---|---|---|---|---|
| transformer | 8 | per_step | [None, None, 3549] | 0.10 | 0.151 | 0.729 | 0.713 | 0.98 | 0.97 |
| transformer | 8 | end_only | [None, None, None] | 0.00 | 0.151 | 0.729 | 0.728 | 1.00 | 1.00 |
| tabular bench | 8 | per_step | [40, 40, 40] | 0.97 | 0.164 | 0.714 | 0.476 | 0.67 | 0.57 |
| tabular bench | 8 | end_only | [210, 230, 180] | 0.31 | 0.164 | 0.709 | 0.648 | 0.91 | 0.89 |
| transformer | 16 | per_step | [200, 200, 200] | 0.66 | 0.058 | 0.536 | 0.359 | 0.67 | 0.63 |
| transformer | 16 | end_only | [None, None, None] | 0.09 | 0.058 | 0.535 | 0.506 | 0.95 | 0.94 |
| tabular bench | 16 | per_step | [80, 80, 80] | 0.99 | 0.060 | 0.535 | 0.235 | 0.44 | 0.37 |
| tabular bench | 16 | end_only | [760, 1400, 840] | 0.26 | 0.060 | 0.532 | 0.462 | 0.87 | 0.85 |
| transformer | 32 | per_step | [400, 350, 350] | 0.54 | 0.046 | 0.302 | 0.171 | 0.57 | 0.49 |
| transformer | 32 | end_only | [None, None, None] | 0.00 | 0.046 | 0.302 | 0.302 | 1.00 | 1.00 |
| tabular bench | 32 | per_step | [100, 100, 100] | 0.89 | 0.041 | 0.303 | 0.113 | 0.37 | 0.28 |
| tabular bench | 32 | end_only | [3200, None, None] | 0.20 | 0.041 | 0.299 | 0.258 | 0.86 | 0.84 |
