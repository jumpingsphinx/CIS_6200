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

