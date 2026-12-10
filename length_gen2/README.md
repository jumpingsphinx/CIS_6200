# Mitigating Imperfect Process Verifiers in GRPO

After the midpoint, one of our central questions was whether a model can use different classes of process verifiers to cover from reinforcing incorrect behavior.

Thus, we look to extend both of our experiments (hat swaps and coding) to account for this fact. The core idea for **synthetic reasoning** starts the same as before, but we teach our toy transformer to learn a very specific way to solve the hat swap problem.

A small tweak is that the model gets no "hand holding" on its reasoning trace besides how we pretrain it in SFT. We do not specify one token output per round, instead, the model is tasked with solving a problem where it is given the sequence of swap tokens, and then it has to generate a reasoning trace with a <thinking> and </thinking> tokens, then generate a final valid output token for the correct permutation of the hats.

## The Initial Model (Hat Swap Task)

The motivation of the hat swap task is it is something with a small vocabulary (number of permutations), has an easy strategy to solving (can just track the swaps in order), yet is not easy for a small transformer to generate in one token. We use a sequence of 5 hats, as when the hat problem is extended to 5 hats as $S_5$ is not able to be solved by a simple transformer (cite this).


We train a custom decoder-only transformer with 2.7M parameters. For this transformer, the hidden dimension is 192, there are 6 transformer blocks, and 6 attention heads.

Key to the toy hat swap task is that the vocabulary is custom to represent permutations and swaps. Below is a defintion of the vocabulary we are using for this task

| Token type | Count | Token IDs | Examples |
|---|---:|---|---|
| Special tokens | 6 | 0–5 | `PAD`, `BOS`, `THINK`, `END_THINK`, `EOS`, `MASK` |
| Swap tokens | 10 | 6–15 | `12`, `13`, `45` |
| Permutation tokens | 120 | 16–135 | `ABCDE`, `BACDE`, `EDCBA` |
| **Total** | **136** | **0–135** | |

There are different potential SFT starting points for this experiment.

We will consider these to be different initializations

- A.  Format only: We use SFT to train the model to generate its response in the syntax of swaps and states, then </thinking> close token, then an answer
- B.  One-step competence: Teach the model to apply one swap, then one output, then the </thinking> token, then its output. So it won't get generalization from multiple swaps from the SFT. That said, for B we will train with prefix including previous swaps, this way multi step traces are possible for the pretrained model. 
- C.  Recovery SFT: Demonstrate correct recovery from incorrect prefix. E.g., an input of ABCDE 12 34 <think> 12 ABCDE (this is an incorrect prefix because the swap was not applied), and an output of 34 BADC </thinking>, which completes the trace with one additional swap added, then applies both that swap and the missing one that was not applied before. SFT like in C is meant to be a baseline, to show whether we can only get recovery when it is already a behavior in the pretrained model.

## Process Verifiers

We can then define a couple different types of process verifiers for this experiment

1. **Outcome verifier**: this only checks what comes after the `END_THINK` token
2. **Swap-token verifier**: checks that the selected swap was repeated in the trace, but not rather it was executed correctly. Requires the swap token to be in the expected position in the output trace
3. **State-token verifier**: checks intermediate answer for absolute correctness, but ignores how the model arrived there. (This is how our current verifier works)
4. **Local transition verifier**: Checks whether generated operation was performed correctly on the previous generated state. (e.g., given copying the swap into the trace, did it correctly apply the swap)
5. **Anchored transition verifier**: Checks that the operation matches the problem and that previous state was transformed correctly. This is equivalent to (2) AND (4)
6. **Multi-step verifier**: Checks the combined effect of the previous $k$ operations without checking intermediate steps (so steps could be out of order if they were communative, etc.)

The above describes binary verifiers. We could also have a progress verifier related to the state (reduction in distance to the correct answer). A stronger verifier to help with recovery we could call a *counterfactual verifier*, which is how much closer to the correct answer that step is than the baseline of applying the correct local transition as in (4) above.

These distances could either be defined by *hamming distance*, which is the number of misplaced elements, or *swap distance*, which is the minimum number of swaps needed to recover.

### Now the fun part - how do we make these verifiers incorrect?

We set out to study what types of errors in verifiers such as these help us improve accuracy on our task and which don't. That adds many dimensions to our so-called imperfect verifiers

1. **Wrong operation**: This is similar to current hat swap experiment, we simply reward a different swap than the oen that is supposed to be rewarded (we could set up the experiment to have this red herring be in the input which makes this likely to happen with a non-trivial probability)
2. **Missing check**: Similar to missing unit tests in code, this just simply means not having a verifier at that step for our given verifier class
3. **Ambiguous acceptance**: A derivative of one, except both the correct and the incorrect swap are accepted
4. **Wrong transition rule**: The swaps are consistently mapped to wrong swaps, e.g. the local transition verifier expects 1 and 3 to change place when receiving the token 12.
5. **Partial state check**: Only check a subsequence / two of 5 of the permutation positions (this introduces a blind spot type behavior)
6. **Endpoint-only window**: Can corrupt the multi-step verifier by having one of its steps be unexpected

Partial state checks and the window verifiers closely relate to our future connection with code. They similar to incomplete unit tests. Or more coarse rather than granular tests in the case of the window verifier.

### Types of Recovery

We also look at different types of recovery

1. **Explicit recovery**: Add extra operations to repair a mistake (so the trace becomes longer, with an UNDO)
2. **Implicit recovery**: Attempt to apply multiple operations at once using the previous trace to repair

Explicit recoveries are more difficult to fit into our toy task, because they make the expected reasoning trace verifiable length and may interfere with simple implementations of the other verifiers. 

## GRPO

We can use GRPO with trajectory rewards to calculate the advantage using the below formula. $\lambda = 1$ corresponds to our notion of `trajectory_average` rewards from the midpoint. $\lambda = 0$ matches our idea of using only the outcome to verify.

$$
R(\tau)=
\underbrace{(1-\lambda)r_{\text{final}}}_{\text{outcome reward}}
+
\underbrace{\lambda\frac{1}{H}\sum_{t=1}^H v_t}_{\text{process reward}}
$$

`per_step` rewards use a myopic approach for only the individual step in the trace. We will test this as well to compare with prior results.

| Experiment | Training verifier | Verifier # | Corruption method | Process weight | What it tests |
|---|---|---|---|---:|---|
| A | Outcome only | 1 (O) | None | 0% | Baseline outcome-based GRPO. |
| B | Oracle process only | 2 + 3 + 4 (P) | None | 100% | Benefits of perfect process supervision. |
| C | Local transition only | 4 (L) | None | 100% | Whether locally correct transitions lead to globally correct answers. |
| D | Corrupted process only | 3 (S) | #1: Wrong operation | 100% | Whether recovery emerges despite incorrect process supervision. |
| E | Corrupted process + outcome | 3 + 1 (S + O) | #1: Wrong operation | 50% | Whether outcome rewards compensate for incorrect process supervision. |
| F | Multi-step process + outcome | 6 + 1 (W₂ + O) | None | 50% | Whether coarser verification over two-step windows encourages recovery. |

In a follow-up comparison, we will train with the local transition, global state, and multi-step window verifiers individually, corrupting the same position in the reasoning trace and using no separate outcome reward. These verifiers provide different incentives: local verification may reward propagating an incorrect state, global verification rewards returning to the correct trajectory, and window verification may permit compensating operations within a window anchored to a correct state. We will then randomly assign verifier types across non-overlapping steps or windows of each trace, keeping the corruption location and reward budget fixed, to test whether combining these forms of supervision improves recovery and final accuracy relative to using any one verifier alone.


Process supervision rewards intermediate reasoning, whereas outcome supervision rewards the final answer. A process verifier may be incomplete, use the wrong rule, or only check a short window of reasoning. We want to understand what these differences teach a model trained with **Group Relative Policy Optimization (GRPO)**.

Our central question: can the model learn to satisfy an imperfect process verifier while still solving the original task, possibly by correcting earlier mistakes?

## Two experiments

### Synthetic reasoning

A small decoder-only transformer receives an initial permutation and a sequence of requested swaps. It emits a structured reasoning trace of swap/state pairs and a separate final answer.

For example, given ABCD and requested swaps 12 then 34:

| Trace | First step | Second step | Final answer |
|---|---|---|---|
| Honest | 12 → BACD | 34 → BADC | BADC |
| Compensating | 34 → ABDC | 12 → BADC | BADC |

Both answers are correct, but the second trace does not follow the requested operations. We test whether such compensating strategies emerge, whether models recover when compensation is harder, and whether behavior generalizes to longer sequences.

We compare final-answer, individual-token, local transition, globally correct state, strict oracle and multi-step window verifiers. We introduce structured wrong rules and missing checks, both with and without a correct terminal reward. We keep GRPO fixed in the primary comparison.

The starting model is taught individual swaps through SFT without explicit recovery examples. Separate initialization controls test the role of format learning and prior recovery demonstrations.

### Incremental coding

An open-weight coding-capable model (initial candidate: Qwen3-4B-Instruct-2507) is given several interacting requirements and produces successive revisions of the same Python program. Later revisions can modify earlier code.

Intermediate tests check individual or cumulative requirements; some tests are intentionally incomplete or incorrect. Independent hidden integration tests evaluate the final program.

Can the model pass an incorrect intermediate test, subsequently repair the implementation and still satisfy the original specification? This tests the same phenomenon in a more realistic setting than irreversible pipelines.

## What would count as a result?

We distinguish:
- Honest reasoning and successful completion.
- Persistent errors that derail the answer.
- Compensating operations and recovery from intermediate mistakes.
- Correct final answers despite inconsistent or incorrect traces.

We measure trace correctness, verifier reward, final accuracy, exploit and recovery rates, and generalization to longer or unseen tasks. Intervention probes help distinguish actual repair from independent recomputation of an answer. The coding experiment also tracks regressions and repairs across program revisions.

These are research questions and hypotheses, not established findings. Earlier repository experiments demonstrated verifier-induced degradation; this work extends them to settings where recovery is possible.

For the concrete specification, experimental matrix, and ordered implementation checklist, see [LENGTH_GEN_PLAN.md](LENGTH_GEN_PLAN.md).


## Accuracy-calibrated SFT (target30 prototype)

Train new Markov and recovery-demo checkpoints from scratch, evaluating greedy final accuracy on a fixed 512-example H=4 calibration set every 25 updates. Stop when accuracy is 25–35%, format validity ≥95%, and swap-copy accuracy ≥90%. If no checkpoint reaches the band, retain the closest eligible checkpoint and record a failed calibration; GRPO refuses it. An independent audit must also meet the target band and format/copy thresholds and show outcome reward variance in >10% of sampled groups. Do not claim the target was met until the audit passes. Format-only and swap-copy/random-state SFT remain separate negative controls; they are not expected to reach 30%.

From the repository root, using the existing virtual environment:

```bash
/Users/ryanmorris/projects/CIS_6200/.venv/bin/python -m length_gen2.local_run --group target30_sft --root length_gen2/results --dry
/Users/ryanmorris/projects/CIS_6200/.venv/bin/python -m length_gen2.local_run --group target30_sft --root length_gen2/results --require-mps
/Users/ryanmorris/projects/CIS_6200/.venv/bin/python -m length_gen2.local_run --group target30_pilot --root length_gen2/results --require-mps
```

Inspect each checkpoint's audit before the pilot; target30_controls runs the six arms from each negative control if desired. Existing run names and settings are unchanged.


## Development status

This is the isolated successor package. See [RECOVERY_SWEEP.md](RECOVERY_SWEEP.md) for the agreed next experiment, including the 70/30 teacher and formatting gate through H=128. The target30 prototype above is historical. The recovery sweep and long-format gate are implemented; see RECOVERY_SWEEP.md for the active run groups. The gate has not yet been empirically passed. New runner outputs are isolated in length_gen2/results/recovery_v2.
