## Outcome-only credit next to the verifier's signals (toy transformer, designed, H = 32, 3000 iterations, 3 seeds)
Iterations until success covers 50% and 90% of the exact per-step run's gain over the base model on the same seed,
interpolated between evaluations 50 iterations apart. Seeds 0 / 1 / 2, then the mean. The outcome credit is the 0/1
final result on every step; it does not read the verifier, so its row holds for every verifier above it.

| verifier | credit | to 50% | mean | to 90% | mean | final success | mean |
|---|---|---|---|---|---|---|---|
| exact | per-step | 118 / 129 / 108 | 118 | 310 / 323 / 275 | 303 | 0.312 / 0.292 / 0.300 | 0.302 |
| exact | trajectory-average | 207 / 214 / 220 | 214 | 395 / 359 / 350 | 368 | 0.313 / 0.294 / 0.300 | 0.302 |
| random flips, matched | per-step | 119 / 129 / 114 | 121 | 307 / 316 / 278 | 300 | 0.312 / 0.293 / 0.299 | 0.301 |
| random flips, matched | trajectory-average | 202 / 197 / 217 | 205 | 504 / 377 / 483 | 454 | 0.313 / 0.293 / 0.299 | 0.302 |
| lagging 1.0 | per-step | 144 / 148 / 158 | 150 | never / never / never | never | 0.180 / 0.176 / 0.155 | 0.171 |
| lagging 1.0 | trajectory-average | 198 / 230 / 241 | 223 | 407 / 385 / 385 | 392 | 0.313 / 0.293 / 0.299 | 0.302 |
| any (not read) | final result only, 0/1 | never / never / never | never | never / never / never | never | 0.083 / 0.078 / 0.086 | 0.082 |
