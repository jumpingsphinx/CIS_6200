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

