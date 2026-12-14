## Outcome-only credit next to the verifier's signals (toy transformer, designed, H = 8, 5460 iterations, 3 seeds)
Iterations until success covers 50% and 90% of the exact per-step run's gain over the base model on the same seed,
interpolated between evaluations 91 iterations apart. Seeds 0 / 1 / 2, then the mean. The outcome credit is the 0/1
final result on every step; it does not read the verifier, so its row holds for every verifier above it.

| verifier | credit | to 50% | mean | to 90% | mean | final success | mean |
|---|---|---|---|---|---|---|---|
| exact | per-step | 64 / 73 / 69 | 69 | 184 / 192 / 210 | 195 | 0.725 / 0.728 / 0.733 | 0.729 |
| exact | trajectory-average | 69 / 80 / 77 | 75 | 221 / 210 / 234 | 222 | 0.725 / 0.729 / 0.733 | 0.729 |
| random flips, matched | per-step | 65 / 70 / 72 | 69 | 205 / 193 / 226 | 208 | 0.726 / 0.728 / 0.733 | 0.729 |
| random flips, matched | trajectory-average | 70 / 76 / 81 | 76 | 233 / 215 / 241 | 229 | 0.726 / 0.728 / 0.733 | 0.729 |
| lagging 1.0 | per-step | 69 / 81 / 78 | 76 | 230 / 226 / 244 | 233 | 0.720 / 0.729 / 0.691 | 0.713 |
| lagging 1.0 | trajectory-average | 72 / 81 / 80 | 78 | 231 / 227 / 236 | 232 | 0.726 / 0.728 / 0.731 | 0.728 |
| any (not read) | final result only, 0/1 | 70 / 84 / 78 | 77 | 212 / 204 / 237 | 217 | 0.726 / 0.729 / 0.733 | 0.729 |
