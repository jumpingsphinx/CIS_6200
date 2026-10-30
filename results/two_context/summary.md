# Two-context shared-parameter model vs the transformer

One shared climb rate RHO=0.06 (from the E19 escape slope) plus a per-H leakage triple (L0, tau, L_inf) calibrated to each H's e=1 GRPO baseline dip. Threshold e* = m/(1+m) = 0.405.
The H=16 panels (a,b,c,d) are quantitative; H=8 (e) is qualitative -- the model reproduces the deep
dip and the fix-or-escape bistability, but not the exact late-escape fraction (see discussion).

## (a) baselines (fitted)
- H=16 data dip ~3e-2 @125, onset ~200; model dip 3.0e-02 @75, onset 175
- H=8 data dip 2e-5..6e-5, 1/3 escape by 5460; model mean dip 1.1e-07 @175

## (b,c) rate sweep dip depth (prediction; threshold and ordering, not tuned)
| e | data bottom | model bottom |
|---|---|---|
| 0.3 | 6e-05 | 3e-05 |
| 0.45 | 9e-05 | 4e-05 |
| 0.6 | 9e-04 | 7e-05 |
| 0.8 | 1e-02 | 3e-04 |
| 1.0 | 3e-02 | 4e-02 |

## (d) masks (prediction)
- B2 (leakage off): model onset 25 (data: dip vanishes, onset 100)
- B2b (switch off): sinks to the floor and stays (data: 5.6e-5 at H=16, success=bayes)

## (e) H=8: deep dip and fix-or-escape bistability (qualitative)
- model dip reaches the floor (~1e-07); dominant branch is fixation (crash to floor = correct mode fixes), matching 2 of 3 baseline seeds.
- model escape fraction 0/48 vs data ~1/3: the interior balance is a repeller, so the model is correctly bistable, but the observed late escape from a ~2e-5 floor needs the finite-kick (sqrt(G) per accepted-OTHER sample) refinement, which would also give D1's estimator pattern.

## (f) escape-time law (prediction)
- model: iters from dip bottom to onset = -2675 + 651 log(1/dip), r=0.82 (data E19: -502 + 163 log(1/dip), r=0.91)

## What the model gets, and what it does not

The state is one log-odds w = logit pi(OTHER | switch). Two forces: a switch-step selection that is
present only when the batch holds an accepted-OTHER switch sample (prob ~ 1 - exp(-eta pi), eta = B G s_sw)
and pushes with the sign of the verdict gap g(e) = e - (1-e)m; and a deterministic leakage from the
stable steps carried in by the shared network, L(t) = L_inf + (L0 - L_inf) exp(-t/tau), that decays as the
stable context saturates. One shared rate RHO (from E19); a per-H leakage triple calibrated to that H's e=1 dip.

Reproduced:
- The dip itself and its H=16 shape/onset (a): leakage beats selection early, then decays below it.
- The threshold and the ordering of the dip's depth with e (b,c): selection flips sign at e* = m/(1+m) = 0.41,
  so below e* pi just sinks and above it the dip is shallower the larger e is -- as in C2.
- The masks (d): no leakage (B2) removes the dip (immediate climb); no switch selection (B2b) leaves only
  leakage, so pi sinks and stays at the floor with success = bayes -- both are limits of the one equation.
- The qualitative H=8 picture (e): a much deeper dip and bistability (fixation vs escape); the dominant
  branch is fixation, as in 2 of 3 baseline seeds.
- The escape-time law form (f): time from the dip bottom to onset is linear in log(1/depth), as E19 found.

Not yet reproduced (honest gaps):
- Mid-e dip depths are compressed (model 3e-4 vs data 1e-2 at e=0.8): the floor L_inf/(RHO eta) is too flat in e.
- The H=8 late escape from a ~2e-5 floor (the ~1/3 tail) and the escape-slope magnitude (model ~650 vs 163).
  The floor is a strong attractor here; the real late escape needs a finite per-event kick (~sqrt(G) under GRPO,
  ~1 under RLOO, rejected-sample weight 0 under MaxRL), which would also predict D1's estimator pattern and
  the G-dependence of escape. That finite-kick term is the natural next refinement.
- The across-H depth gap is put in by hand (the per-H leakage), not derived; it should follow from the stable
  context's saturation depth, testable against pi_follow_stable(t) in the npz.

