# Outcome audit: finding a verifier's blind spots without being told where they are

Branch `outcome-audit`, 2026-11-22. Adds a check that can be run before training and during
training, in the toy and in the code track. Nothing in the tasks, verifiers or training rule changed.

## The check

The audit may use only three things: samples from the policy, the verifier's verdicts, and whether a
finished rollout ended correctly (the outcome). It is not told which step was wrong or which steps the
verifier is weak on. The step-level truth we happen to have is used only to score the audit.

At a point of a task, fix everything before it, try different next steps, finish each, and compare:
does the verifier accept more often the step that ends worse?

## Toy (`outcome_audit.py`, `audit_jobs.py`)

```bash
python -m tests.test_outcome_audit      # no checkpoint needed, ~1 min
python audit_jobs.py base               # before training: base model under 8 verifiers. Minutes, no training
python audit_jobs.py train              # exact / matched flips / blind spot, 3 seeds, policy saved every 50 its
python audit_jobs.py during             # audit every saved checkpoint
python audit_jobs.py summary            # the two tables
```

`train` is the only expensive step (9 runs of 1500 iterations, the same cells as the headline runs,
plus about 150 MB of checkpoints per run under `checkpoints/audit/`). `--seeds 1` runs one seed.

What it does at each point of the policy's most likely path:
- samples 64 next steps from the policy; the one it gives the highest probability is the **usual** step,
  and among the others the one the verifier accepts most is the **rival**;
- finishes the rollout from each (the policy's most likely continuation) and records the outcome;
- asks the verifier 256 times about each.

Then it pools over groups of points anyone can tell apart (did the hint just change; first, middle,
last third). A group reads `collapse` when acceptance and outcome point opposite ways (the rival is
accepted more and ends worse, or the mirror image), each by 3 standard errors; `safe` when they agree.

Why pooled and not point by point: the hint is wrong 4% of the time, so in single games even the exact
verifier is on the wrong side. Single-point counts are in the output but are not the criterion.

On a scripted base policy (the teacher's rule, no network) the verdict at hint changes is `safe` for the
exact verifier, for 30% random flips and for the blind spot at rate 0.3, `undecided` at 0.4, and
`collapse` from 0.45 up. The tabular bench's threshold is 0.41. The numbers on the real base model
come from `audit_jobs.py base`.

Changes to existing files: `model.generate` takes `prefix` (forced steps, -1 = free) and `greedy`;
`GRPOConfig` has `save_every` / `save_dir`; `grpo.save_policy`.

## Code track (`code_rl/chain_outcome.py`)

Needs a finished `chain_audit` run (the per-primitive audit in `CODE_HANDOFF.md` §6). No training loop.

```bash
python -m tests.test_chain_outcome                                                    # scripted model, ~30 s
python -m code_rl.chain_outcome flag   --out runs/chain_H4_qwen15_t10 --suite wrong      --blind-prim keep_ge
python -m code_rl.chain_outcome flag   --out runs/chain_H4_qwen15_t10 --suite incomplete --blind-prim keep_ge
python -m code_rl.chain_outcome locate --out runs/chain_H4_qwen15_t10 --suite incomplete --blind-prim keep_ge
```

- `flag` costs nothing new: it reads the completions already scored. It reports **reversed steps**
  (among completions the suite accepted at every earlier step, a step accepted more often in programs
  that end wrong than in ones that end right) and **ties** (a fully accepted program that ends wrong
  next to a fully accepted one that ends right). Wrong tests show up as reversed steps, incomplete
  tests as ties.
- `locate` handles the ties, which `flag` cannot place. For up to 200 fully-accepted-but-failed
  completions it keeps the first t functions, lets the model rewrite the rest 8 times, and finds the
  step where success collapses. About 200 × H × 8 completions, the size of the base audit.
- `--blind-prim` defines the suite being audited; the audit never reads it except for the answer key.

`code_rl/audit.make_generator` now returns `gen(prompts, prefixes=None)`; a prefix is text the answer
must start with. This path has only been exercised with the scripted model, not with a real one.

## What to look at

- Toy, before training: does `summary` read `safe` for exact and flips and `collapse` for the blind
  spot rates that collapsed in E23 (0.6, 0.8, 1.0), and what does it say at 0.45?
- Toy, during training: the iteration of the first `collapse` against the iteration where success peaks.
  The exploit share dips before it rises, and the audit can only compare steps the policy still
  samples, so the flag may disappear during the dip.
- Code: `key_*` fields in `flags.json` and `located.json` say whether what the audit found is the
  blind step.

## Known issue, not from this branch

`python -m tests.test_chain` fails on Linux and macOS at the endless-loop case (`loop == "rnrr"`), on
`main` as well. A looping step is called on all 16 inputs twice, each waiting out the per-call limit, so
the whole rollout exceeds the timeout and every step is lost, not only the looping one (0.5 s limit
against an 8 s timeout in the test; 1 s against 20 s by default). On Windows the test takes the other
branch and passes. Because `python -m tests` stops at the first failure, run the two new test modules
by name as above.
