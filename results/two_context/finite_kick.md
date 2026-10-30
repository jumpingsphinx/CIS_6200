# Finite-kick refinement: estimator x group size at H=8, B*G = 256 (vs D1)

Single-event kick = group_push(k=1): GRPO sqrt(G-1), RLOO 1, MaxRL 1. Switch steps per iteration n_sw = round(B*sw), sw = 0.9. Escape from the floor (pi0 = 1e-04) is a barrier crossing: cleared by one big kick (GRPO at large G) or many small ones (small G, large n_sw).

| estimator | G | B | n_sw | single kick | mean push/iter | model escape | D1 data |
|---|---|---|---|---|---|---|---|
| grpo | 8 | 32 | 29 | 2.65 | 4.7e-05 | 0% | 1/3 |
| grpo | 32 | 8 | 7 | 5.57 | 7.9e-05 | 0% | 0/3 |
| grpo | 128 | 2 | 2 | 11.27 | 2.8e-04 | 100% | 3/3 |
| rloo | 8 | 32 | 29 | 1.00 | 1.7e-05 | 0% | 2/3 |
| rloo | 32 | 8 | 7 | 1.00 | 1.8e-05 | 0% | 0/3 |
| rloo | 128 | 2 | 2 | 1.00 | 2.1e-05 | 0% | 0/3 |
| maxrl | 8 | 32 | 29 | 1.00 | 1.7e-05 | 100% | 3/3 |
| maxrl | 32 | 8 | 7 | 1.00 | 1.8e-05 | 100% | 3/3 |
| maxrl | 128 | 2 | 2 | 1.00 | 1.9e-05 | 100% | 3/3 |

Captures (7 of 9 D1 cells): GRPO's single kick grows as sqrt(G) (2.6 / 5.6 / 11.3), so at G=128 one
accepted sample clears the barrier (100%, D1 3/3) while G=8/32 rarely escape (D1 1/3, 0/3). RLOO's kick
is ~1 at every G, so without the sqrt(G) boost it never clears the barrier at large G (0%, D1 0/3 at
G=32 and G=128) -- the key GRPO-vs-RLOO contrast at G=128 (100% vs 0%). MaxRL weights rejected samples
0, so there is no leakage, no dip and no floor: it climbs from base in every run (100%, D1 3/3).

Not captured: the two single-seed small-G escapes (GRPO G=8 1/3, RLOO G=8 2/3). The mean push there is
below the floor-holding drift, so the mean-field model sinks; the lone escapes are seed-level (n=3) and
would need the attempts/variance effect of n_sw (29 switch steps/iter at G=8), not just the mean.

