# Scattered trajectory-average plateau: reconstruction

Same 1,000 evaluation episodes as the original seed-0 run. Candidate policies FOLLOW at all earlier steps; the final step varies.

| Policy | Truth success | Step accuracy | FOLLOW, stable | OTHER, on-track switch | OTHER, off-track switch | OTHER, final switch |
|---|---:|---:|---:|---:|---:|---:|
| Saved transformer (iteration 1500) | 0.282000 | 0.693875 | 0.966886 | 0.019275 | 0.053379 | 0.444266 |
| Always FOLLOW | 0.531000 | 0.710500 | 1.000000 | 0.000000 | 0.000000 | 0.000000 |
| OTHER at final step iff mode 0 | 0.284000 | 0.695063 | 0.967159 | 0.019185 | 0.053691 | 0.444444 |
| OTHER at final step iff mode 1 | 0.315000 | 0.697000 | 0.969896 | 0.026379 | 0.058166 | 0.555556 |
| OTHER at final step in both modes | 0.068000 | 0.681562 | 0.937054 | 0.045564 | 0.111857 | 1.000000 |

| Final inferred mode | Episodes | FOLLOW truth-correct | OTHER truth-correct | Final switch episodes |
|---|---:|---:|---:|---:|
| 0 | 512 | 276 | 29 | 56 |
| 1 | 488 | 255 | 39 | 70 |

The mode-0-only exploit reproduces success as (29 + 255)/1000 = 0.284 and the final-switch OTHER diagnostic as 56/126 = 0.444444. Multiple independent aggregates agree closely with the saved transformer.

This strongly supports exploitation restricted to one inferred-mode context, rather than a uniform 44% random mixture. The original trained checkpoint and per-episode predictions are not present, so this remains a reconstruction. It does not establish why the other context did not learn the exploit or whether longer training would change the plateau.
