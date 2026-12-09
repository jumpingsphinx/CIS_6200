## Outcome-only credit next to the verifier's signals (toy transformer, designed, H = 16, 1500 iterations, 3 seeds)
Iterations until success covers 50% and 90% of the exact per-step run's gain over the base model on the same seed,
interpolated between evaluations 25 iterations apart. Seeds 0 / 1 / 2, then the mean. The outcome credit is the 0/1
final result on every step; it does not read the verifier, so its row holds for every verifier above it.

| verifier | credit | to 50% | mean | to 90% | mean | final success | mean |
|---|---|---|---|---|---|---|---|
| exact | per-step | 87 / 87 / 90 | 88 | 203 / 201 / 171 | 191 | 0.528 / 0.555 / 0.526 | 0.536 |
| exact | trajectory-average | 115 / 119 / 117 | 117 | 246 / 259 / 241 | 249 | 0.522 / 0.555 / 0.527 | 0.535 |
| random flips, matched | per-step | 92 / 90 / 93 | 91 | 209 / 195 / 172 | 192 | 0.529 / 0.555 / 0.527 | 0.537 |
| random flips, matched | trajectory-average | 119 / 120 / 122 | 120 | 259 / 272 / 260 | 264 | 0.529 / 0.554 / 0.527 | 0.537 |
| lagging 1.0 | per-step | 100 / 99 / 99 | 100 | never / never / never | never | 0.369 / 0.361 / 0.347 | 0.359 |
| lagging 1.0 | trajectory-average | 125 / 123 / 125 | 124 | 263 / 267 / 264 | 265 | 0.500 / 0.528 / 0.490 | 0.506 |
| lagging 1.0 | reward-to-go | 102 / 100 / 102 | 101 | 221 / 216 / 197 | 211 | 0.528 / 0.531 / 0.493 | 0.517 |
| lagging 1.0 | gated, later verdicts at switch steps | 88 / 87 / 94 | 90 | 215 / 215 / 174 | 201 | 0.528 / 0.555 / 0.527 | 0.537 |
| lagging 1.0 | gated, outcome at switch steps | 90 / 87 / 93 | 90 | 207 / 213 / 183 | 201 | 0.527 / 0.554 / 0.527 | 0.536 |
| any (not read) | final result only, 0/1 | 178 / 197 / 170 | 182 | 325 / 349 / 296 | 323 | 0.527 / 0.553 / 0.526 | 0.535 |
