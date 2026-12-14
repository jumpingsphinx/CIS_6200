## Gate taken from the audit's own network (toy transformer, H = 16, 1500 iterations, seed 0)
Base success 0.051; the exact verifier with per-step credit ends at 0.528. Each training cell: final success / first evaluation
(every 25 iterations) at which success reaches 0.480, 90% of that gain. Per-step = no gate. Gate from the answer key = the earlier
runs (switch steps, or the placed positions). Gate from the audit = the steps the audit's network scores below 0, the network trained
on the games the audit had used when it flagged (pool seed 116). Gated share = share of all steps that get the trusted outcome.
Right / found = share of gated steps that are answer-key steps / share of answer-key steps that are gated.

| verifier | audit games | per-step | gate from the answer key | gate from the audit | gated share | right | found |
|---|---|---|---|---|---|---|---|
| lagging 0.6 | 500 | 0.488 / 225 | not run | 0.528 / 225 | 0.126 | 1.00 | 0.99 |
| lagging 0.8 | 500 | 0.360 / 275 | not run | 0.528 / 225 | 0.127 | 1.00 | 1.00 |
| lagging 1.0 | 250 | 0.369 / never | 0.527 / 225 | 0.528 / 225 | 0.129 | 0.98 | 1.00 |
| placed, first four | 250 | 0.087 / never | 0.528 / 250 | 0.528 / 250 | 0.250 | 1.00 | 1.00 |
| placed, scattered | 250 | 0.090 / never | 0.528 / 225 | 0.528 / 225 | 0.250 | 1.00 | 1.00 |
| placed, last four | 250 | 0.087 / never | 0.529 / 225 | 0.528 / 225 | 0.250 | 1.00 | 1.00 |
