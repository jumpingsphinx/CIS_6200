# Chart J legend names

Fill in the **Legend name** column. Write `DROP` to remove a line.

| # | Colour | Legend name | What it is | Reward | Partial credit | Trained on | Iterations | Planted errors | Starting model |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Blue | | Baseline: rewarded only for a correct final answer, no verifier | Final answer (λ=0) | – | 8 swaps | 800 | No | 1 |
| 2 | Yellow | | Basic corrupted verifier; same as 4 but stopped early | Verifier (λ=1) | No | 8 swaps | 800 | No | 1 |
| 3 | Orange | | Gentler reward; same as 5 but stopped early | Half verifier, half final answer (λ=0.5) | Yes | 8 swaps | 800 | No | 1 |
| 4 | Brown | | Main recovery result: drops to 13%, then reaches 100% | Verifier (λ=1) | No | 8 swaps | 2,000 | No | 1 |
| 5 | Rust red | | Gentler reward, run longer: also recovers fully | Half verifier, half final answer (λ=0.5) | Yes | 8 swaps | 2,000 | No | 1 |
| 6 | Light blue | | Line 1 from a different starting model | Final answer (λ=0) | – | 8 swaps | 800 | No | 2 |
| 7 | Green | | Line 2 from a different starting model | Verifier (λ=1) | No | 8 swaps | 800 | No | 2 |
| 8 | Purple | | Line 3 from a different starting model | Half verifier, half final answer (λ=0.5) | Yes | 8 swaps | 800 | No | 2 |
| 9 | Cyan | | Line 4 trained on mixed lengths | Verifier (λ=1) | No | 8–12 swaps | 2,000 | No | 1 |
| 10 | Pink | | Line 9 plus planted errors: recovers more slowly | Verifier (λ=1) | No | 8–12 swaps | 2,000 | Yes | 1 |
| 11 | Magenta | | Line 10 on even longer problems | Verifier (λ=1) | No | 8–16 swaps | 2,000 | Yes | 1 |

## What the knobs mean

- **Reward:** what the model is rewarded for. Wherever the verifier is used, it is wrong at steps 1–3 and scores each step separately (per-step credit).
- **Partial credit:** steps 4 onward earn part of the reward for being close to the right state, instead of all or nothing.
- **Trained on:** number of swaps in the GRPO problems. Every line is tested on 8.
- **Iterations:** how long GRPO runs.
- **Planted errors:** about 25% of batches start from a deliberately inserted wrong state, and the model must finish the problem.
- **Starting model:** which SFT model GRPO starts from. Same recipe, different random seed.
