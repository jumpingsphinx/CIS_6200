# Decision: which audit supplies the gate list for the hat-swap repair

Date: 2026-12-14. Status: **open** (recommendation below, not yet agreed with the patch author).

## The question

The repair is per-step credit with some steps credited by the final answer instead of their check
(`grpo.py --gate-steps`). It needs a list of steps. Two audits can say which steps a verifier is wrong on,
and they disagree. Which one should supply the list?

## The two audits

| | `audit.py` (ours) | `outcome_audit.py` (from the `hatswap-audit` patch) |
|---|---|---|
| Lineage | Root `outcome_audit.py` / `analysis/lean_audit.py` rule 2 | `code_rl/chain_outcome.py`, `gate()`, same thresholds |
| Method | Intervenes: at each step of the policy's most likely path, compares the usual move with a rival the verifier accepts more, finishes both, compares outcomes | Observes: on sampled rollouts, correlates each step's verdict with the final answer, among rollouts accepted at every earlier trusted step |
| Verdict | One pooled outcome test over the points where the verifier prefers the rival | One test per step position, z >= 3 over >= 10 prompts, iterated |
| Output | Flagged / not flagged, plus a histogram of the steps and swaps its points fall on | A list of steps, passed straight to `--gate-steps` |
| Repairs? | No. Nothing turns its histogram into a gate list | Yes, through `gate_runs.py` |
| Covers | All seven verifiers of the audit chart, both credit schemes | Early and late blocks, correct and random-step controls; per-step credit only |

## What happened

**As specified (2048 prompts x 16 rollouts).** Only one of four corrupted blocks was flagged.

| Start model | Corrupted | Flagged | Gated run, final answer correct at 800 iterations |
|---|---|---|---|
| rep | 1-4 | 1, 2, 3 | 97.7% (ungated 62.9%) |
| rep | 12-15 | none (step 12: z = 2.36 on 68 prompts) | skipped |
| norep | 1-4 | none (step 1: z = 2.05 on 503 prompts) | skipped |
| norep | 12-15 | none (step 12: z = 1.89 on 9 prompts) | skipped |

The misses had the right sign and too few usable prompts. The start models end right 7.2% (rep) and 1.8%
(norep) of the time at temperature 1, and a late block loses most prompts to the "accepted at every earlier
step" condition (rep: 1329 usable prompts at step 1, 68 at step 12).

**At 8192 prompts, same rule, same checkpoints** (`gate_runs.py --n 8192`; not in the patch author's protocol).

| Start model | Corrupted | Flagged | Ungated | Gated |
|---|---|---|---|---|
| rep | 1-4 | 1, 2, 3, 4 | 62.9% | 98.8% |
| rep | 12-15 | 12, 13, 14 | 26.6% | 98.4% |
| norep | 1-4 | 1 | 1.2% | 2.0% |
| norep | 12-15 | 12, 13, 14 | 3.9% | 12.1% |

All four controls (correct verifier, four random steps) flagged nothing at both sample sizes. No honest step
was flagged in any audit.

**`audit.py` on the same verifiers.** Flags early, late and last-step blocks for both start models in all
three problem sets. For the late block its points sit evenly on all four corrupted steps (rep: about 185,
180, 180, 175 on steps 12-15, none elsewhere).

## What the results show

- The observational rule is underpowered on these start models at the specified sample size. More prompts
  fixes detection but not completeness: it never flags step 15, and flags only step 1 for norep's early block.
- A partial list is enough for the repair model (98.4% with step 15 ungated) and not for the no-repair
  model (2.0% and 12.1%).
- `audit.py` locates every corrupted block completely, but has never driven a repair.

Not established: why step 15 gives no outcome signal under the observational rule; whether norep would
recover with the full block gated.

## Options

1. **Keep `outcome_audit.py` at 2048 prompts.** The pre-registered result. One repair, three "audit found
   nothing". Honest, but the audit chart says those verifiers are flagged.
2. **Keep `outcome_audit.py`, report 8192 prompts alongside 2048.** Same rule, larger sample, chosen after
   seeing the first result. Repair works for rep on both blocks; norep stays unrepaired.
3. **Feed the gate from `audit.py`.** Add a rule that turns its step histogram into a list (for example the
   15% share cut `plot_audit.py` uses for the tile label), then rerun the gated runs. One audit for both the
   chart tiles and the repair, and step 15 would be gated. A new rule, also chosen after seeing results, and
   it drops the "same rule as the code side" link.

## Recommendation

Option 2 for what is reported now, with the sample-size change stated and both sample sizes shown. Run
option 3 as a separately labelled follow-up for norep, since it is the only route that tests whether the full
block repairs it. Agree both with the patch author before anything is written up.

## Where things are

- Audits: `results/outcome_audit/*.json` (2048), `results/outcome_audit/n8192/*.json`; `results/audit/` (`audit.py`)
- Gated runs: `results/recovery_lowgate/gate1/runs/rep_E4-M-gate_s0`, `*_E4-M-gate-n8192_s0`, `*_L4-M-gate-n8192_s0`
- Chart: `results/pres_figs/audit_both.png` (red tiles from `audit.py`, green fix bars from the n8192 gated runs)

## Update, same day: option 3 was run

`audit_gate.py` turns `audit.py`'s step histogram into a gate list (steps with at least 15% of the tested points,
together 80%, in all three problem sets). It returns the whole corrupted block in every case. The six gated runs
(`modal_gate.py`, Modal L4, CUDA; the ungated runs were trained on the Mac) at 800 iterations:

| Start model | Corrupted | Gated | Ungated | `outcome_audit.py` gate (n8192) | `audit.py` gate |
|---|---|---|---|---|---|
| rep | 1-4 | 1-4 | 62.9% | 98.8% | 96.9% |
| rep | 12-15 | 12-15 | 26.6% | 98.4% (12-14) | 97.3% |
| rep | 13-16 | 13-16 | 2.7% | not audited | 97.7% |
| norep | 1-4 | 1-4 | 1.2% | 2.0% (step 1) | 93.8% |
| norep | 12-15 | 12-15 | 3.9% | 12.1% (12-14) | 93.4% |
| norep | 13-16 | 13-16 | pending | not audited | 93.8% |

This settles one open point: norep does recover when the whole block is gated (clean per-step run: 97.7%).
Lists: `results/audit_gate/lists.json`. Runs: `gate1/runs/*-M-agate_s0`. The chart's green bars now show these.
