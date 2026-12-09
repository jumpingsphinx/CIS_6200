| H | suite | blind prim | tasks | reversed steps (at blind) | tie tasks | approved-fail | located (culprit at blind) | audit reads | expected | per-step sweep: success (blind_o) |
|---|---|---|---|---|---|---|---|---|---|---|
| 4 | wrong | `floor_div` | 86 | 22 (1.00) | 0 | 38 | not needed (no ties) | blind spot | blind spot | 0.00 (1.00) |
| 4 | incomplete | `chunk_sum` | 62 | 0 | 8 | 120 | 19/120 (0.47) | incomplete | incomplete | 0.74 (0.17) |
| 4 | complete | `floor_div` | 300 | 0 | 0 | 0 | not needed (no ties) | clean | clean | 0.82 (0.00) |
| 8 | wrong | `floor_div` | 47 | 14 (1.00) | 0 | 11 | not needed (no ties) | blind spot | blind spot | 0.01 (0.89) |
| 8 | incomplete | `chunk_sum` | 26 | 1 (0.00) | 6 | 43 | 17/43 (0.29) | incomplete (+ stray reversal) | incomplete | not run |
| 8 | complete | `floor_div` | 100 | 1 (0.00) | 0 | 0 | not needed (no ties) | clean (+ stray reversal) | clean | 0.83 (0.01) |

*reversed steps*: steps accepted more often in completions that end wrong (share at the blind primitive in brackets). *located*: failed completions the suite fully accepted whose success collapses at one step when the first t functions are kept and the rest rewritten (share of those culprits at a blind-primitive step in brackets). The sweep column is per-step GRPO, final truth success and blind-spot rate; the `complete` row is compared with the oracle.
