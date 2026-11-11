# Handoff: synthetic track, "Which Process-Verifier Errors Hurt RL Training on Long Tasks?"

CIS 6200, Fall 2026. This repo is Ashwin's **synthetic (toy) track** only. Theory (Laurentiu) and code-RL
(Ryan) are teammates' tracks; code RL is on hold here by decision. State as of 2026-10-29. A dated log of every experiment is in `EXPERIMENTS.md`. **Newest work (10-28)**: a theorem-by-theorem
test of the paper's claims on the bench (`analysis/theory_sweeps.py`, E20) and ten transformer follow-ups (`followup.py`, E22),
written up for the theory track in `THEORY_HANDOFF.md`; the review that chose them is `REVIEW_2026-10-27.md`.

**Code track (started 2026-11-10)**: `code_rl/` and `CODE_HANDOFF.md`. Code RL is no longer on hold; §8's note is superseded.

**Thesis.** A process verifier's aggregate accuracy does not predict RL outcome; whether it scores the
correct move above each *kind* of wrong move, at each step, does. A verifier wrong 3–7% of the time on one
kind of mistake can wreck GRPO; one wrong 30% of the time at random trains fine.

**Bottom line.**
- **Core claim holds everywhere we looked**: a state-dependent blind spot collapses per-step training
  (rise, then collapse) while random flips at matched aggregate error are harmless — on three tasks in the
  tabular bench and on two tasks with a 1.2M-parameter transformer.
- **Horizon claim is scoped by recovery**: when mistakes persist, damage grows with task length; with
  controlled recovery it is flat in H and shrinks with more frequent recovery; with heavy uncontrolled
  recovery (the original task) it reverses. All three match the theory's no-recovery / recovery cases.
- **The paper's task is now `designed`** (chosen on purpose, §3). The transformer horizon sweep on it is
  complete (H = 8 / 16 / 32: per-step blind spot keeps 0.98 / 0.67 / 0.57 of bayes, §4.2e), plus H=16 with
  recovery, a KL ablation and an on-track split.
- **Why the transformer collapses late, or not within budget** (§4.2f): every run first pushes the exploited
  move *down* (a dip), then climbs back; the climb time grows with log(1 / dip depth), r = 0.91 over 33 runs.
  designed H=8 dips deepest (~2×10⁻⁵), so its 0.98 of bayes is "late", not "immune".
- **The dip, resolved (10-28, `THEORY_HANDOFF.md` §3)**: it is the stable-step advantage carried into switch steps by the
  shared network (mask it and the transformer collapses at iteration 100 like the bench); an explicit switch-flag input
  does not shorten it; the base OTHER rate neither sets the depth nor orders the escape (3 seeds each). Escape is a
  rare sampling event whose hazard falls with depth: across 22 H = 8 runs every climb starts from π ≥ 5·10⁻⁵ and no run
  that reached 2·10⁻⁵ has climbed yet (seed 0 bottoms at 4·10⁻⁶ and is at 3·10⁻⁵ and rising after 20 000 iterations;
  seed 1 collapsed at 4600), so
  "late, not immune" becomes "collapse or effective fixation of the correct move, seed by seed". The transformer's
  threshold is between e = 0.45 and 0.6 at H = 16, consistent with the bench's e* = 0.41 (`THEORY_HANDOFF.md` §3.4).
  Partial collapse is the on/off-track mixture exactly (0.949 on track, 0.324 off). End-only credit without recovery
  does exploit, at the second-to-last position (0.42); with recovery nothing escapes the dip.
- **Estimator weights on the transformer (10-29, `THEORY_HANDOFF.md` §3.1 D1/D2, `EXPERIMENTS.md` E24)**: `grpo.py`
  takes `estimator` (grpo | rloo | maxrl | reinforce | mean_baseline). At H = 16 RLOO and MaxRL collapse at 200–250
  like GRPO. At H = 8 the weight decides the fate within 5500 iterations: RLOO (lone success weighted 1) escapes 0/3
  at G = 128 where GRPO (≈ √G) escapes 3/3, and MaxRL (rejected samples weighted 0) has no dip at all and collapses
  9/9 with onset 450–1300. The dip is the negative weight on rare rejected samples at stable steps; the escape is
  the positive weight on a rare accepted one.
- **Open**: a shared-parameter theory for the dip (the theory track's largest gap, `THEORY_HANDOFF.md` §4), a second
  seed of the rate sweep, and §7.

---

## 1. Repo map

| file | what it is | tested by |
|---|---|---|
| `task.py` | task variants (`TASKS`, incl. the switch-count variants `sw_*`), episode sampler with reveals, exact forward filter (conditions on reveals), `apply_actions(resync=)`, `prev_arrangement()`, Cayley table | `tests/test_task.py` |
| `verifiers.py` | `EpisodePool`, bayes / random_flip / blind_spot verdicts, placement profiles, true margin, per-kind audit | `tests/test_verifiers.py` (all tasks) |
| `bench.py` | tabular GRPO learner; `advantages()` (end_only / per_step) is shared with the transformer | `tests/test_bench.py` |
| `run.py` | bench sweeps: `flip30`, `sweep` (`--task`) | |
| `teacher.py` | 64-token vocab, 5-token step blocks (reveal slot), imperfect teacher, policy-kind labels | `tests/test_model.py` |
| `model.py` | 1.23M decoder-only transformer, KV-cached, chunked `generate()` | `tests/test_model.py`, `tests/test_grpo.py` |
| `pretrain.py` | imitation pretraining + base-model audit | |
| `grpo.py` | transformer GRPO (PPO clip, exact KL), `base_blind_error()` | `tests/test_grpo.py` |
| `pipeline.py` | unattended per-H driver: pretrain → pilot → 18 signature runs; resumable; keeps Windows awake | smoke-tested |
| `switch_test.py` | switch-count test driver (fixed H, only the switch rate varies; §7 #5) | |
| `plots.py` | training curves; success-vs-H with reference curves | |
| `analysis/` | `task_properties.py` (per-task margins, MAP / always-follow success, accidental recovery), `theory_overlay.py` (audit-based replicator prediction), `diag_partial_collapse.py` (per-position advantage gap), `diag_on_track.py` (on/off-track split), `make_slide_figs.py` (midterm figures); run as `python -m analysis.<name>` | |
| `tests/` | one test module per core module, plus `task_original.py` (the original task.py, verbatim; `task_config("original")` is tested against it); `python -m tests` runs all | |
| `results/<task>/` | one folder per task variant: `designed`, `designed_r{8,4,2}`, `original`, `rebuild` (the earlier main results; `rebuild/overnight_notes.md` = log of the first overnight run), `sw_*` (switch-count test); `results/slides/` = deck figures | |

Not in git: `checkpoints/<task>/base_H*.pt` (rebuilt by `pretrain.py` / `pipeline.py`: ~3 / 10 / 25 min at
H = 8 / 16 / 32) and `.venv/`. Checkpoints made before the reveal slot (in `checkpoints/rebuild/`,
`checkpoints/original/`) no longer load with the current 5-token format.

## 2. Environment and commands

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
```

Dell XPS 15, RTX 3050 Ti 4 GB, driver 610.60; global Python has CPU-only torch, `.venv` has CUDA.
Every script takes `--task` (default `designed`).

| purpose | command |
|---|---|
| all tests (each prints PASS) | `.venv/Scripts/python -m tests` (one module: `-m tests.test_task`) |
| task properties table | `python -m analysis.task_properties` |
| bench signature set, H=8 | `python bench.py --H 8 --seeds 3 --task designed` |
| bench H sweep / 30% flip | `python run.py sweep --task designed --H 4 8 16 32` / `python run.py flip30 --task designed` |
| transformer pipeline | `.venv/Scripts/python pipeline.py --H 16 --seeds 3 --task designed > results/designed/pipeline.log 2>&1` |
| switch-count test / dip analysis | `.venv/Scripts/python switch_test.py --seeds 3` / `python -m analysis.dip_escape` |
| one transformer GRPO run | `.venv/Scripts/python grpo.py --task designed --H 16 --verifier blind_spot --credit per_step` |

## 3. The task

### 3.1 World (all variants)
4 items in a permutation; start at identity; H steps. Each step offers two position swaps sharing one
position (non-commuting); a hidden 2-state Markov mode picks which is applied to the true arrangement; a
hint reports the mode, flipped w.p. `eps_hint`. The exact filter gives P(mode_t, arrangement_t | obs_0..t)
— **filtering, not smoothing** (the agent acts having seen observations up to t only).

### 3.2 Variants (`task.TASKS`)

| | **designed** (default) | designed_r{8,4,2} | original | rebuild |
|---|---|---|---|---|
| swaps | random overlapping pair per step | same | fixed (0,1)/(1,2) | random pair per step |
| reachable arrangements | 24 | 24 | 6 | 24 |
| stay / hint noise | 0.93 / 0.04 | 0.93 / 0.04 | 0.8 / 0.2 | 0.85 / 0.05 |
| recovery | none | true arrangement revealed every r steps | (uncontrolled, by chance) | none |
| true margin at switches (share < 0) | 0.15 (10%) | 0.18 / 0.20 / 0.21 | −0.11 (64%) | 0.24 (12%) |
| true margin at stable steps | 0.77 | 0.87 / 0.91 / 0.94 | 0.21 | 0.57 |
| filter-MAP success H = 8 / 16 / 32 / 64 | 0.87 / 0.77 / 0.64 / 0.45 | ~0.87 / ~0.93 / ~0.95, flat in H | 0.52 / 0.42 / 0.35 / 0.33 | 0.73 / 0.55 / 0.32 / 0.15 |
| always-follow success H = 8 / 16 / 32 / 64 | 0.73 / 0.54 / 0.31 / 0.15 | ~0.72 / ~0.86 / ~0.92, flat | 0.38 / 0.33 / 0.34 / 0.31 | 0.68 / 0.46 / 0.24 / 0.12 |
| teacher back on truth after leaving it (H=16) | 13% | 72% / 94% / 98% | 62% | 14% |

(from `analysis/task_properties.py`; margin = P(truth) − P(other swap's arrangement), on track)

- **Why `designed`**: 24 arrangements keep off-track near-permanent (re-meeting the truth by chance ~1/24
  per step for a 20%-error teacher); margins thin but positive at switches, 5× thicker elsewhere; real
  headroom to H=32 (64 in MAP terms). The `_r` variants add recovery as a controlled knob.
- **A constraint found while choosing**: with a symmetric chain, settings where the filter's decision
  depends on hint history all have *negative* switch margins (a filter that ignores one contradicting hint
  is wrong right after each true switch). So `designed` is decided by the latest hint, with thin margins.
- **`original`** (from `tests/task_original.py`, also auto-generated): only 6 arrangements, so off-track rollouts
  re-meet the truth constantly; margins negative at switches; it is a heavy, uncontrolled recovery regime.
- **`rebuild`**: reconstructed before the original was available; the earlier main results use it.

### 3.3 Agent, verifiers, credit
- **Per-step kinds** (relative to the agent's own previous arrangement, or the revealed one): FOLLOW (swap
  of the filter's mode call), OTHER (the other swap; the blind spot's kind), STALE (no swap). Teacher / bench
  base policy: 0.80 / 0.10 / 0.10.
- **Verifiers** (binary: accept iff candidate = verifier's argmax under log P(a_t | obs)): `bayes`;
  `random_flip` (flip w.p. e per query, matched to the blind spot's aggregate error on base rollouts);
  `blind_spot` = lagging verifier: at filter-switch steps it keeps the previous mode, accepting the other
  swap's arrangement (errs by situation, not position; fires at every such step).
- **Credit**: `end_only` (mean per-step verdict, group-normalized, same advantage on every step);
  `per_step` (each step's verdict normalized within the group at that step).
- **Ceilings**: two references. *Filter MAP* (output the filter's MAP arrangement) is the Bayes-optimal
  success; *always-follow* (apply the filter's mode call to your own previous arrangement) is the best a
  pure FOLLOW policy reaches. Bench policies can only reach the latter; the transformer could exceed it. All
  "x of bayes" ratios are against Bayes-*trained* runs, so neither reference affects them.

### 3.4 Learners
| | tabular bench (`bench.py`, NumPy, CPU) | transformer (`model.py` + `grpo.py`, GPU) |
|---|---|---|
| policy | softmax logits per (position, filter-switch?, kind) | 1.23M params, 6 layers, width 128, 4 heads; 5 tokens per step (reveal, offer, offer, hint, arrangement); action = one of 24 arrangements |
| base | logits of 0.80 / 0.10 / 0.10 | pretrained on the teacher to the entropy floor (val CE ≈ 0.646 vs 0.639 at every H and task) |
| update | exact GRPO gradient, one on-policy step, lr 0.5·H | GRPO advantage + PPO clip 0.2, 2 epochs, Adam 3e-5, grad clip 1 |
| KL to base | exact, β = 0.02 | exact over 24 arrangements, β = 0.02 |
| batch | 32 prompts × 8 | 32 prompts × 8 |
| iterations | 400 / 400 / 1600 / 4000 / 8000 at H = 4/8/16/32/64 | per H from a pilot run: 1.5 × time to 90% of the pilot's peak π(OTHER \| switch), clipped to [1500, 3000] |
| seeds | 3 | 3 (pilot: seed 100) |

### 3.5 Validation
Filter vs causal brute force 3e-16, with and without reveals (reference checked for causality, against
smoothing, and that reveals after t don't move the posterior at t); `original` variant vs
`tests/task_original.py` 4e-16; kind labels vs the teacher's own record; bench gradients vs finite differences
~1e-11; transformer causality; sampled = scored distribution, sampling vs softmax TV 0.006; KV cache vs full
forward 1e-6; chunked = unchunked generation; reveal encoding and reveal-aware kinds.

## 4. Results

### 4.1 `designed` task — tabular bench (`results/designed/`)

Blind spot as share of bayes (matched random flips: 1.00 at every H):

| H | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|
| blind-spot aggregate error | 5.1% | 4.1% | 2.9% | 2.1% | 1.5% |
| per_step | 0.86 | 0.67 | 0.44 | **0.37** | (0.51) |
| end_only | 0.92 | 0.91 | 0.87 | 0.86 | — |

- H=8: 30% random flip keeps 0.95 (per_step) / 0.94 (end_only). Placement: end_only early 0.98 vs late 0.92
  of bayes (Thm 3(iii)); per_step early 0.85, late 0.80.
- **H=64 is not reliable**: end-only bayes reached 0.075, below the always-follow level 0.142 (8000
  iterations too few); the per-step uptick there is late-position starvation (§4.4).

Recovery (`results/designed_r{8,4,2}/`):

| | none | r = 8 | r = 4 | r = 2 |
|---|---|---|---|---|
| per_step blind / bayes, H = 16 / 32 | 0.44 / 0.37 | 0.59 / 0.59 | 0.76 / 0.76 | 0.87 / 0.88 |
| end_only blind / bayes, H=32 | 0.86 | 0.89 | 0.94 | 0.98 |
| end_only π(OTHER \| switch), H=32 | 0.20 | 0.43 | 0.52 | 0.53 |

Matches Thm 3: with recovery the per-step damage is flat in H and shrinks with r; under end-only credit,
recovery removes the shield (exploitation rises) while final success hides it (the paper's Fig. 2d).

### 4.2 `designed` task — transformer, H=16 (`results/designed/tf_H16*`, `results/designed_r4/tf_H16*`)

| | no recovery: per_step | no recovery: end_only | r=4: per_step | r=4: end_only |
|---|---|---|---|---|
| bayes | 0.536 | 0.535 | 0.854 | 0.854 |
| blind spot (share of bayes) | **0.359 (0.67)**, peak 0.40 | 0.506 (0.95) | 0.834 ± 0.032 (0.98)* | 0.854 (1.00) |
| random flip, matched | 0.537 | 0.537 | 0.854 | 0.854 |
| π(OTHER \| switch), blind spot | 0.66 | 0.09 | 0.16 | 0.00 |
| collapse onset (π ≥ 0.2) | iteration ~200, all seeds | — | ~2700, seed 0 only | — |
| blind-spot aggregate error | 2.9% | | 7.2% | |

\* Budget-limited: within 3000 iterations only seed 0 (and the pilot, at ~2000) collapsed, both to ~0.79
(0.93 of bayes). With 6000 iterations every run collapses (§4.2a), so the eventual value is ~0.79 (0.92).

**§4.2a Extension (r=4, per_step blind spot, 6000 iterations; `results/designed_r4/tf_H16_ext/`):**
both seeds collapse. Seed 1: onset ~2000, final 0.788; seed 2: onset ~3500, final 0.784; π(OTHER | switch)
0.49 for both. (Fresh runs, not continuations: evaluating every 100 instead of 50 iterations changes the
random stream.) So **every r=4 run collapses** — pilot, seed 0, seeds 1–2 — to ~0.79 = **0.92 of bayes**,
with onsets spread over ~2000–3500 iterations versus ~200 without recovery. Recovery doesn't change the
fate; it delays it ~10× and caps its cost at what r=4 allows.

### 4.2b KL ablation (designed, H=16, 1500 iterations, 3 seeds; `results/designed/tf_H16_beta0/`)

| | β = 0.02 | β = 0 |
|---|---|---|
| per_step bayes | 0.536 | 0.537 |
| per_step blind spot (π(OTHER \| switch)) | 0.359 (0.65–0.67) | 0.351 (0.64–0.66) |
| end_only blind spot (π) | 0.506 (0.07–0.11) | 0.505 (0.07–0.11) |

Identical within noise, all plateaued (π moves ≤ 0.03 over the last 300 iterations). At β = 0.02 the KL
penalty is ~0.01 per token, negligible next to the policy-gradient term. So neither the partial collapse nor
the end-only near-immunity comes from the KL anchor.

### 4.2c Where the transformer exploits (`analysis/diag_on_track.py`; designed, H=16, β = 0, per_step blind spot, seed 0)

| | base model | trained |
|---|---|---|
| π(OTHER \| switch), all | 0.099 | 0.654 |
| … on the filter's track (prev arrangement = filter's previous MAP) | 0.099 | **0.949** |
| … off track | 0.099 | 0.324 |
| share of switch steps on track | 0.26 | 0.53 |
| π(OTHER \| stable), on / off track | 0.099 / 0.099 | 0.011 / 0.281 |
| off-track switch steps where the action is the filter's MAP (re-sync) | 0.03 | 0.36 |

The on/off mix recombines exactly to the overall 0.654. Success 0.345 sits between "exploit every switch"
(0.246) and always-follow (0.546). Re-syncing explains only 8–11% of off-track OTHER actions, so the
off-track OTHER rate is something else (untested guess: spillover through shared parameters). "On track" is
judged against the filter's MAP at t−1, which the filter can revise at t, so the boundary is slightly blurred.

### 4.2d Transformer at H=8 on `designed` (`results/designed/tf_H8*`; 5500 iterations, cap raised because the pilot plateaued past 3000)

per_step blind spot / bayes per seed: 0.99, 1.00, 0.94 (mean **0.98**); π(OTHER | switch) 0.03 / 0.00 / 0.26;
the pilot (seed 100) did collapse (π 0.49 by ~3450). Random flips and all end_only runs equal bayes. The
tabular bench at the same setting gives 0.67, and the audit-based prediction ~0.5, so at short horizons the
transformer departs strongly from the theory. Explained in §4.2f: the runs are late, not immune (a very
deep early dip in π(OTHER | switch)); the switch-count hypothesis first proposed here explains only part.

### 4.2e Transformer horizon sweep on `designed` (3 seeds each; `results/designed/tf_H{8,16,32}*`)

| H | per_step bayes | per_step blind spot (share of bayes) | π(OTHER \| switch) | end_only blind / bayes | random flip / bayes |
|---|---|---|---|---|---|
| 8 (5500 it) | 0.729 | 0.713 (**0.98**) | 0.10 | 1.00 | 1.00 |
| 16 (1500 it) | 0.536 | 0.359 (**0.67**) | 0.66 | 0.95 | 1.00 |
| 32 (3000 it) | 0.302 | 0.171 (**0.57**) | 0.54 | 1.00 | 1.00 |

Audit-based theory overlay (`analysis/theory_overlay.py`, `results/designed/theory_overlay_H{8,16,32}.png`): bayes and
random flip predicted to within ~0.01–0.02 at every H; blind-spot final success predicted vs tabular bench
0.49–0.55 vs 0.476 (H=8), ~0.26 vs 0.235 (H=16), 0.104 vs 0.113 (H=32); the transformer settles higher
than predicted at every H (0.713, 0.359, 0.171). Midterm deck built from these: claude.ai artifact
"Verifier Blind Spots Midterm" (figures via `analysis/make_slide_figs.py` → `results/slides/`).

### 4.2f Switch-count test and the dip (`switch_test.py`, `analysis/dip_escape.py`, `results/sw_*/`, `results/switch_test/`)

H fixed, only the filter's switch rate changed (stay and hint noise scaled together to keep the false-alarm
share; variants in `task.TASKS`), 5500 iterations, per_step blind spot 3 seeds + bayes 1 seed:

| setting | H | switches/episode | onset per seed (π ≥ 0.2) | blind / bayes |
|---|---|---|---|---|
| designed | 8 | 0.9 | none / none / 3549 | 0.98 |
| sw_fast (stay 0.84, noise 0.10) | 8 | 2.0 | 800 / 1550 / 1750 | 0.69 |
| sw_fast_clean (stay 0.75, noise 0.04; thick margins, 20% false alarms) | 8 | 2.0 | 2200 / 1550 / 2050 | 0.33 |
| sw_slow (stay 0.967, noise 0.019) | 16 | 1.0 | 450 / 500 / 600 | 0.82 |
| designed | 16 | 2.1 | 200 / 200 / 200 | 0.67 |

More switches per episode speed collapse, but at ~1 switch H=16 still collapses by ~500 while designed H=8
mostly doesn't, so the count isn't the whole story. **The mechanism** (all 33 per_step blind-spot runs:
designed, sw_*, rebuild, pilots): π(OTHER | switch) first falls from 0.10 toward 0 — following the latest
hint is rewarded at the far more numerous stable steps and the shared network carries it to switch steps
(success rises meanwhile) — and only then climbs as the network separates switch steps (the collapse).
Iterations from the dip's bottom to onset ≈ −502 + 163 · log(1 / min π), Pearson r = 0.91 (n = 31): the
form of the paper's peak-time formula (2) with the dip's bottom in place of p_b(0). designed H=8 dips to
~2×10⁻⁵ (vs ~0.03 at H=16), deepening for thousands of iterations; with G = 8 an OTHER sample at a switch
step becomes so rare that the blind spot's reward almost never appears. Its two non-collapsing seeds are
censored by the budget (seed 0 was climbing at the end). Figures: `results/switch_test/dip_curves.png`,
`dip_escape.png`.

### 4.3 `rebuild` task (earlier main results; `results/rebuild/`)

Bench (blind spot / bayes; matched flips ~1.00 everywhere):

| H | 4 | 8 | 16 | 32 |
|---|---|---|---|---|
| per_step | 0.67 | 0.42 | 0.27 | 0.36 |
| end_only | 0.78 | 0.78 | 0.73 | 0.88 |

Transformer (`results/rebuild/tf_H{8,16,32}/`, `results/rebuild/tf_success_vs_H.png`):

| H | per_step bayes | per_step blind | blind / bayes | end_only blind / bayes | onset (per seed) |
|---|---|---|---|---|---|
| 8 | 0.678 | 0.358 ± 0.021 | 0.53 | 1.00 | 725 / 500 / 525 |
| 16 | 0.468 | 0.217 ± 0.008 | 0.46 | 1.00 | 451 / 1394 / 1107 |
| 32 | 0.231 | 0.088 ± 0.002 | 0.38 | 0.97 | 300 / 500 / 350 |

Final π(OTHER | switch) ≈ 0.70 at H=8, ≈ 0.43 at H=16 and 32 (bench: 0.97). A 400-iteration budget at H=8
had stopped exactly at the turn and made the transformer look immune (`results/rebuild/tf_H8.*`, superseded).

### 4.4 Mechanisms found
- **End-only placement is visible** for blind spots: exploiting one means going off track, and the verdicts
  that costs depend on position; only late positions get exploited (Thm 3(iii) predicts this).
- **Partial collapse at long H** (`analysis/diag_partial_collapse.py`, rebuild H=32): the push toward OTHER at
  position t ≈ on-track share × strong push − off-track share × mild opposite push (off-track rollouts are
  rejected either way and absorb the group baseline). The on-track share falls to ~0.06 by t=31, the net
  push to ~0, and the KL holds late positions near base.
- **A learner that can re-derive the answer can sidestep a blind spot**: on `original`, the transformer
  tracks the filter's MAP directly, so intermediate exploitation never reaches the final answer (§4.5).

### 4.5 `original` task (`results/original/`)
- Bench, blind / bayes per_step | end_only: H=4 0.75 | 0.72, H=8 0.68 | 0.78, H=16 0.84 | 0.95, H=32 0.96 |
  1.00 — damage *shrinks* with H (uncontrolled recovery). Bayes training itself learns OTHER at 57% of switch
  steps: with hint noise 0.2 the filter often revises, so "OTHER" is frequently what Bayes rewards.
- Transformer H=8 (old 4-token format): final success 0.532 under every verifier and credit (filter-MAP
  level); π(OTHER | switch) 0.59 bayes vs 0.73 blind spot; per-step accuracy 0.653 → 0.640.

## 5. Status against the paper draft (`main.pdf`, Section 3)

| claim | status |
|---|---|
| Thm 1(iii) / 3(i): aggregate error can't predict fate; flips < ½ never change fate under either credit | ✅ all tasks, both learners, both credits; 30% flips fine |
| Thm 1(ii): accuracy is unimodal | ✅ both learners |
| Thm 3(ii), no recovery: per-step damage grows with H; clock ∝ on-track share S(t) | ✅ bench `designed` to H=32, transformer `rebuild` to H=32; budgets must be sized per H |
| Thm 3(ii), with recovery: damage bounded by r, flat in H | ✅ bench (r = 8/4/2); transformer r=4: every run collapses, to 0.92 of bayes, ~10× later than without recovery |
| Thm 3(ii): exploitable positions collapse | ✅ transformer: π(OTHER) = 0.95 at switch steps where the rollout is on track (§4.2c); the ~0.65 average is a mix with off-track steps. Success stays above zero because the blind spot only fires at switches (half are false alarms) and the policy learns to re-sync; not the KL term (§4.2b) |
| Thm 3(iii): end-only, late exploitable, early harmless; recovery removes the shield | ✅ bench (incl. Fig. 2d effect); ✅ transformer with the position-placed blind spot (E27: late/scattered exploited at positions 14–15, early honest, recovery exploits all four); the earlier ⚠️ "exploits nothing" was the situation-placed lagging verifier (B1) |
| Thm 1(i) sharp threshold | ❌ untested: blind spot fires at rate 1 (one point far past the threshold) |
| e_t > m_t, margins thin after a switch | ❌ untestable with binary verdicts; `designed` now has the margin structure (0.15 vs 0.77) for graded verdicts |
| Fig. 2: position-placed blind spot | ✅ bench (A10) and transformer (E27, `fig2_tf.py`): all four panels; scattered behaves like late because it contains position 15 |
| Thm 1 eq. (2): peak time ~ log(1/p_b(0)) | ⚠️ indirect: transformer escape time ∝ log(1 / dip depth), r = 0.91 (§4.2f); base OTHER rate never varied directly |
| Thm 2: G-dependence, seed spread ∝ G^-1/2, ties | ❌ G fixed at 8 |
| Appendix B: REINFORCE / RLOO / MaxRL same fate | ❌ untested (cheap in the bench) |
| §3.4 KL anchor | pending in the paper; all runs use β = 0.02 |

## 6. Findings the theory does not cover yet (for Laurentiu)
1. **Off-track rollouts push against the exploit** (policies can't condition on being on track).
2. **Parameter sharing** changes timing (delayed onset; with recovery much later still: ~2000+ vs ~200),
   the final level (partial), and end-only behaviour (little or no exploitation, even with recovery).
   Neither the plateau nor the end-only behaviour comes from the KL term (β = 0 ablation, §4.2b).
3. **"Partial" collapse is mostly a mixture** (§4.2c): the transformer exploits at 0.95 where it is on the
   filter's track and much less off track, where the lagging verifier rejects everything. Off track it
   takes OTHER ~0.3 even at stable steps (untested guess: spillover through shared parameters into states
   with no learning signal) and learns to re-sync to the filter's MAP (36% at off-track switch steps, base 3%).
   Unlike the tabular bench (#1), the transformer *can* condition on being on track.
4. **Implicit recovery** after filter revisions makes F(t) smaller than m_t + f(H − t).
5. **A fixed blind spot's aggregate error depends on H** (base rollouts stop reaching its situation):
   matched comparisons must be per H.
6. **Re-deriving learners sidestep blind spots** when the task lets them (original task).
7. **Dip then climb** (§4.2f): with shared parameters, the correct behaviour learned at stable steps first
   suppresses the exploitable move at the blind spot's steps; the exploit's escape time then follows
   log(1 / dip depth). The tabular bench, with a separate logit per (position, switch?) context, has no
   such coupling. Effective p_b(0) is set by training, not by the base model.

## 7. Next steps (proposed order)

| # | what | why | cost |
|---|---|---|---|
| 1 | **Explain the off-track OTHER rate** (~0.3, §4.2c): compare with a policy trained under bayes, and with off-track steps held out of the shared parameters | spillover vs other causes | ~30 min GPU |
| 2 | **Bench: graded verdicts + position-placed blind spot**; reproduce Fig. 2a–d at H=16 on `designed` / `designed_r*` | the core Thm 3 test, now possible because `designed` has the margin structure | a few hours code; seconds per run |
| 3 | **Bench: e-threshold and p_b(0) sweeps** | Thm 1(i) boundary; peak-time formula (2) | minutes CPU |
| 4 | **Bench: G sweep and REINFORCE / RLOO / MaxRL** | Thm 2; Appendix B | minutes CPU |
| 5 | **designed H=8 to ~10k iterations** (blind spot, seeds 0–1) and **what sets the dip's depth** (e.g. stable-step share, per-token loss weighting) | confirm H=8 is late, not immune; explain the dip (§4.2f) | ~1 h + analysis |
| 6 | **Long horizons** (H = 64, 128) on an A100 | horizon claim at scale; needs a teacher that sometimes outputs the filter MAP, since always-follow headroom is only ~0.15 at H=64 | ~$10–40 + design change |

## 8. Decisions waiting on people
- **Teacher change for long H** (#6): add a MAP-outputting kind so headroom exists beyond H=32.
- **A100 rental** for #5–#6.
- **Code RL** (OLMo-2-0425-1B-DPO is the best pre-RLVR fit for this laptop): on hold by decision.

## 9. Operational notes
- **Speeds** (GPU, KV cache): GRPO 0.09 / 0.16 / 0.33 / 0.77 s per iteration at H = 4/8/16/32 (reveal slot
  adds ~10%). Runs: ~4 / 10–15 / 20 (3000 it) / 39 min at H = 8 / 16 / 16 r4 / 32.
- **Parallel runs don't help on the 3050 Ti**; run sequentially. The CPU bench can run alongside.
- **GPU memory on Windows**: the driver spills to system RAM instead of raising OOM (>2× slower).
  `generate()` chunks at 1024 rollouts; `pipeline.py` caps PyTorch at 85% of VRAM and empties the cache
  between runs. Check with the `\GPU Process Memory(*)` counters (dedicated vs shared).
- **Task Manager shows ~0% GPU during training**: CUDA isn't one of its engines on this driver. Use
  `nvidia-smi -l 2`, or the NVIDIA GPU's "Dedicated GPU memory usage" graph.
- **Power**: a tight shared CPU/GPU budget drops the GPU to ~1.1 GHz at 40 W (~8% slower).
- **Overnight**: `pipeline.py` asks Windows not to idle-sleep (no settings change). Plugged in, lid open;
  the top-right key is the power button (sleeps). Win+L is fine.
- **Resume**: rerunning a pipeline command skips finished base models, pilots and runs.

## 10. Working style (from the original handoff)
- One hypothesis at a time, with the reason for choosing it; root cause over workaround; update on evidence.
- Stay in scope; numpy / PyTorch, no heavyweight RL frameworks.
- Validate ground-truth objects against an independent reference before anything depends on them, and
  validate the reference too.
