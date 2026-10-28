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

