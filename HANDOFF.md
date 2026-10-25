# Handoff: synthetic track, "Which Process-Verifier Errors Hurt RL Training on Long Tasks?"

CIS 6200, Fall 2026. This repo is Ashwin's **synthetic (toy) track** only. Theory (Laurentiu) and code-RL
(Ryan) are teammates' tracks; code RL is on hold here by decision. State as of 2026-10-25 evening.

**Thesis.** A process verifier's aggregate accuracy does not predict RL outcome; whether it scores the
correct move above each *kind* of wrong move, at each step, does. A verifier wrong 7% of the time on one
kind of mistake can wreck GRPO; one wrong 30% of the time at random trains fine.

**Bottom line so far.** Confirmed on both a tabular learner and a 1.2M-parameter transformer, at
H = 8, 16, 32: matched-error random flips are harmless, a state-dependent blind spot collapses per-step
training (rise, then collapse), and the damage grows with horizon. Open: why the transformer's collapse is
partial, why end-only credit protects it completely, and several theory claims the current setup cannot
test (no margins in binary verdicts, no position-placed blind spot, no recovery).

---

## 1. Repo map

| file | what it is | tested by |
|---|---|---|
| `task.py` | world, episode sampler, exact forward filter (single + batched), `apply_actions`, Cayley table | `test_task.py` |
| `verifiers.py` | `EpisodePool` (filter outputs per episode), bayes / random_flip / blind_spot verdicts, placement profiles, true-margin profile, per-kind audit | `test_verifiers.py` |
| `bench.py` | tabular GRPO learner; `advantages()` (end_only / per_step) is shared with the transformer | `test_bench.py` |
| `run.py` | bench sweeps (`flip30`, `sweep`) and the original 400-iteration transformer driver | |
| `teacher.py` | 39-token vocab, sequence encoding, imperfect teacher, policy-kind labels | `test_model.py` |
| `model.py` | 1.23M decoder-only transformer, KV-cached + chunked `generate()` | `test_model.py`, `test_grpo.py` |
| `pretrain.py` | imitation pretraining on the teacher + base-model audit | |
| `grpo.py` | transformer GRPO (PPO clip, exact KL), `base_blind_error()` | `test_grpo.py` |
| `pipeline.py` | unattended per-H driver: pretrain → pilot → 18 signature runs, resumable, keeps Windows awake | smoke-tested |
| `plots.py` | training-curve panels and success-vs-H figure | |
| `diag_partial_collapse.py` | per-position advantage-gap diagnostic (bench, H=8 vs 32) | |
| `results/` | every figure, `.npz` and log referenced below; `results/overnight_notes.md` is the run log | |

Not in git: `checkpoints/*.pt` (base models; `pretrain.py` or `pipeline.py` rebuilds them: 3, 10 and 25 min
at H = 8, 16, 32) and `.venv/`.

## 2. Environment and commands

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
```

Dell XPS 15, RTX 3050 Ti 4 GB, NVIDIA driver 610.60; global Python has CPU-only torch, `.venv` has CUDA.

| purpose | command |
|---|---|
| all tests (each prints PASS) | `.venv/Scripts/python test_task.py` (and `test_verifiers`, `test_bench`, `test_model`, `test_grpo`) |
| bench signature set, H=8 | `python bench.py --H 8 --seeds 3` |
| bench H sweep / 30% flip | `python run.py sweep` / `python run.py flip30` |
| pretrain one base model | `.venv/Scripts/python pretrain.py --H 8` |
| one transformer GRPO run | `.venv/Scripts/python grpo.py --verifier blind_spot --credit per_step` |
| full transformer pipeline | `.venv/Scripts/python pipeline.py --H 16 32 8 --seeds 3 > results/pipeline.log 2>&1` |

## 3. What the experiment is

### Task (`task.py`)
- 4 items, 24 arrangements, start at identity, H steps.
- Each step offers two position swaps sharing one position (non-commuting; one of 12 pairs, fresh each
  step). A hidden 2-state Markov mode (stay 0.85, uniform start) picks which swap moves the true
  arrangement; a hint reports the mode, flipped w.p. 0.05.
- The exact filter gives P(mode_t | hints_0..t) and P(arrangement_t | hints_0..t) — **filtering, not
  smoothing**, because the agent acts having seen hints up to t only.

> **Caveat 1 — reconstructed.** The validated `task.py` from the original handoff was never attached;
> this one is rebuilt from the spec and validated independently (below). Per-step offer pairs were chosen
> because a fixed overlapping pair reaches only 6 of 24 arrangements. **Reconcile with the original
> before publishing.**
>
> **Caveat 2 — the filter is trivial at these settings.** With stay 0.85 and hint noise 0.05 the filter's
> mode call equals the latest hint at every step (checked: 100%). The posterior is still thin after a
> switch, but the decision never needs history.

### What the agent does
Each step it writes a full arrangement. Relative to its own previous arrangement, every step is one of
FOLLOW (apply the swap of the filter's mode call), OTHER (apply the other swap: the blind spot's kind) or
STALE (no swap). Errors persist. The teacher, which is also the bench's base policy, picks these at
0.80 / 0.10 / 0.10 everywhere.

### Verifiers (`verifiers.py`)
Binary verdict: accept iff the candidate is the verifier's argmax arrangement under log P(a_t | h_0..t).
- **bayes**: accepts the filter's MAP arrangement.
- **random_flip**: flips the bayes verdict w.p. e, independently per query and of the candidate. e is
  matched to the blind spot's aggregate error on base rollouts (bench H=8: 6.9%; transformer: 6.65%,
  4.7%, 3.3% at H = 8, 16, 32).
- **blind_spot (lagging)**: at steps where the filter's mode call switches (~21% of steps) it keeps the
  previous mode, accepting the other-swap arrangement and rejecting the correct one. Fires at every such
  step (rate 1.0); shared across a group. Errs **by situation**, not by position.
- Placement by position (`placement_profile`: uniform / early / late / thin margin) exists but has only
  been used in the bench.

### Credit (`bench.advantages`, shared by both learners)
- **end_only**: R = mean per-step verdict, normalized within the group of G=8, same advantage on every step.
- **per_step**: each step's verdict normalized within the group at that step.

### Learners
| | tabular bench (`bench.py`, NumPy, CPU) | transformer (`model.py` + `grpo.py`, GPU) |
|---|---|---|
| policy | softmax logits per (position, filter-switch?, kind) | 1.23M params, 6 layers, width 128, 4 heads; one arrangement token per step |
| base | logits of 0.80 / 0.10 / 0.10 | pretrained on the teacher to the entropy floor (val CE 0.646 / 0.646 / 0.637 vs 0.639 at H = 8 / 16 / 32) |
| update | exact GRPO gradient, one on-policy step, lr 0.5·H | GRPO advantage + PPO clip 0.2, 2 epochs, Adam 3e-5, grad clip 1 |
| KL to base | exact, β = 0.02 | exact over 24 arrangements, β = 0.02 |
| batch | 32 prompts × 8 | 32 prompts × 8 |
| iterations | 400 / 400 / 1600 / 4000 at H = 4/8/16/32 | sized by a pilot: 1500 / 2500 / 3000 at H = 8/16/32 |
| seeds | 3 | 3 |

Metrics: **success** (final arrangement = truth), **ceiling** (success of always following the filter:
0.809 / 0.661 / 0.468 / 0.246 at H = 4/8/16/32), per-step accuracy, π(OTHER | switch), verifier error vs
bayes, per-kind acceptance on base rollouts.

### Validation (everything is checked against an independent reference)
Filter vs causal brute force 4e-16 (reference itself checked for causality and against smoothing);
kind labels vs the teacher's own record (exact); bench gradients vs finite differences ~1e-11;
transformer causality; sampled distribution = scored distribution, frequencies vs softmax TV 0.006;
KV cache vs full forward 1e-6; chunked = unchunked generation.

## 4. Results

### 4.1 Tabular bench (H=8 unless noted)
Figures: `results/bench_H8.png`, `flip30_H8.png`, `sweep_H.png`, `diag_partial_collapse.png`.

| condition | per_step final (peak) | end_only final |
|---|---|---|
| bayes | 0.656 | 0.650 |
| blind_spot uniform | **0.277** (0.381) | 0.506 |
| random_flip matched 6.9% | 0.651 | 0.642 |
| random_flip 30% | 0.619 | 0.599 |
| blind_spot early / late | 0.446 / 0.389 | 0.623 / 0.521 |

Horizon sweep (blind spot as share of bayes; random flip stays within ~2% of bayes everywhere):

| H | 4 | 8 | 16 | 32 |
|---|---|---|---|---|
| per_step | 0.67 | 0.42 | 0.27 | 0.36 |
| end_only | 0.78 | 0.78 | 0.73 | 0.88 |

Mechanisms found:
- **End-only placement is visible** for the blind spot (late worse than early): exploiting it means going
  off track, and the downstream verdicts that costs depend on position. Only the last positions get
  exploited. (The current paper draft, Thm 3(iii), now predicts this.)
- **Partial collapse at H=32 per-step** (`diag_partial_collapse.py`): the push toward OTHER at position t
  is ≈ on-track share × strong push, minus a mild push the other way from off-track rollouts (rejected
  either way; they absorb the group baseline). The on-track share falls to ~0.06 by t=31, the net push to
  ~0, and the KL term holds late positions near base. The policy cannot see whether it is on track, so the
  theory's assumption that it conditions on that is optimistic.

### 4.2 Transformer
Headline figure: `results/tf_success_vs_H.png`; curves `results/tf_H{8,16,32}_curves.png`.

| H | credit | bayes | blind_spot | random_flip (matched) | blind / bayes |
|---|---|---|---|---|---|
| 8 | per_step | 0.678 | 0.358 ± 0.021 | 0.678 | **0.53** |
| 16 | per_step | 0.468 | 0.217 ± 0.008 | 0.468 | **0.46** |
| 32 | per_step | 0.231 | 0.088 ± 0.002 | 0.231 | **0.38** |
| 8 | end_only | 0.678 | 0.677 | 0.678 | 1.00 |
| 16 | end_only | 0.468 | 0.468 | 0.468 | 1.00 |
| 32 | end_only | 0.231 | 0.225 ± 0.007 | 0.230 | 0.97 |

- **Rise, then collapse** under per-step credit at every H: success peaks near the ceiling (0.64–0.65 at
  H=8, 0.45 at H=16, 0.16 at H=32), then the blind spot takes over.
- **Delayed vs the bench.** The table collapses almost immediately; the transformer must first learn to
  recognise switch steps (one shared "follow the hint" skill). A 400-iteration run (`results/tf_H8.*`,
  superseded) stopped exactly at the turn and made the transformer look immune.
- **Partial.** Final π(OTHER | switch) ≈ 0.70 at H=8 and ≈ 0.43 at H=16 and 32 (bench: 0.97).
- **Onset** (first iteration with π(OTHER | switch) ≥ 0.2): H=8 725 / 500 / 525; H=16 451 / 1394 / 1107;
  H=32 300 / 500 / 350. Not monotone in H; H=32 starts earliest (untested guess: more switch tokens per
  update). H=16 has the widest seed spread.
- **End-only never collapses** for the transformer, unlike the bench.

### 4.3 Earlier long runs (H=8, before the pipeline)
`results/tf_H8_blind_per_step_long_s*.npz`: same picture as the pipeline (peak 0.63, final 0.35).

## 5. Status against the paper draft (`main.pdf`, Section 3)

| claim | status |
|---|---|
| Thm 1(iii) / 3(i): aggregate error can't predict fate; flips < ½ never change fate under either credit | ✅ both learners, all H, both credits; 30% flip also fine |
| Thm 1(ii): accuracy is unimodal | ✅ both learners |
| Thm 3(ii): per-step damage grows with H; clock ∝ on-track share S(t); fixed budgets understate | ✅ transformer 0.53 → 0.46 → 0.38; bench diagnostic matches S(t); pilot-sized budgets were necessary |
| Thm 3(ii): success → 0 once a placed position is exploitable | ⚠️ collapse is partial (π 0.4–0.7); KL equilibrium or off-track push? untested |
| Thm 3(iii): end-only, late exploitable, early harmless | ✅ bench; ⚠️ transformer exploits nothing |
| Thm 1(i) sharp threshold (most-accepted mistake vs correct) | ❌ untested: our blind spot is maximal (one point far past the threshold) |
| e_t > m_t, margins thin after a switch | ❌ untestable as built: binary argmax verdicts have margin 1 everywhere |
| Fig. 2: position-placed blind spot (early / late / scattered), recovery | ❌ blind spot is situation-placed; no recovery in the task |
| Thm 1 eq. (2): peak time grows like log(1/p_b(0)) | ❌ base OTHER rate never varied |
| Thm 2: G-dependence, seed spread ∝ G^-1/2, tie behaviour | ❌ G fixed at 8 |
| Thm 3(i) variance under correlated flips; binary end verdict fades like c^H | ❌ untested |
| Appendix B: REINFORCE / RLOO / MaxRL same fate, different clock | ❌ untested (cheap in the bench) |
| §3.4 KL anchor | pending in the paper; all runs use β = 0.02 |

## 6. Next steps (proposed order)

| # | what | why | cost |
|---|---|---|---|
| 1 | **β = 0 on the transformer**, H=8, per-step and end-only blind spot, 3 seeds | separates KL equilibrium from incomplete collapse; explains both ⚠️ rows; data for §3.4 | ~25 min GPU |
| 2 | **Bench: graded verdicts** (score = P(a_t = c_t \| h)) **+ position-set blind spot**; reproduce Fig. 2a/2c at H=16 | the core Thm 3 test in the paper's terms | a few hours of code; seconds per run |
| 3 | **Bench: e-threshold sweep** (lag firing rate 0.3–1.0) **and p_b(0) sweep** (0.02–0.2) | Thm 1(i) boundary at e ≈ ½; peak-time formula (2) | minutes CPU |
| 4 | **Bench: G sweep and methods** (REINFORCE, RLOO, MaxRL vs GRPO) | Thm 2; Appendix B | minutes CPU |
| 5 | **Transformer versions of #2–#3** at H=16 | the neural check of the same claims | ~3–4 h laptop |
| 6 | **Task settings with Laurentiu** (hint noise, stay probability) so the filter has real margins and long H has headroom; rerun H = 8–32, add 64 / 128 on a rented A100 | margins testable; long horizons informative | ~$10–40 A100 |
| 7 | **Recovery variant** (a teacher kind that resyncs) | Fig. 2b/2d | task + teacher change |
| 8 | **Reconcile `task.py`** with the original validated version | correctness of everything | ~1 h once the file is available |

#6 changes every number in §4, so decide it before #5. #1–#4 do not depend on it.

## 7. Decisions waiting on people

- **Task settings** (#6): needs Laurentiu; also decides whether the margin claims are testable.
- **Original `task.py`**: needed to reconcile (#8).
- **A100 rental** for H = 64 / 128: only worth it after #6 (at current settings the H=64 ceiling is ~0.06).
- **Code RL** (OLMo-2-0425-1B-DPO is the best pre-RLVR fit for this laptop): on hold by decision.

## 8. Operational notes

- **Speeds** (GPU, KV cache): GRPO 0.09 / 0.16 / 0.33 / 0.77 s per iteration at H = 4/8/16/32; runs take
  4.2 / 14.5 / ~39 min at H = 8/16/32. A full 18-run set: ~1.3 h / ~4.4 h / ~12 h.
  Extrapolated for this laptop: H=64 ~1.7 s/iter (~34 h per set, memory at the cap), H=128 ~4 s/iter and
  does not fit in 4 GB without splitting batches.
- **Parallel runs don't help on the 3050 Ti** (one run saturates it); run sequentially.
- **GPU memory on Windows.** The driver spills to system RAM instead of raising OOM, which made runs >2×
  slower. `generate()` now works in chunks of 1024 and `pipeline.py` caps PyTorch at 85% of VRAM and
  empties the cache between runs. Check placement with the `\GPU Process Memory(*)` counters
  (dedicated vs shared).
- **Power.** When the shared CPU/GPU power budget is tight the GPU drops to ~1.1 GHz at 40 W (~8% slower).
- **Overnight.** `pipeline.py` asks Windows not to idle-sleep while it runs (no settings change). Keep the
  laptop plugged in, lid open (the top-right key is the power button: it sleeps the machine). Win+L is fine.
- **Resume.** Rerunning the pipeline command skips finished base models, pilots and runs.
- **Seeds.** Signature runs use seeds 0–2; pilots use seed 100.

## 9. Working style (from the original handoff)
- One hypothesis at a time, with the reason for choosing it; root cause over workaround; update on evidence.
- Stay in scope; numpy / PyTorch, no heavyweight RL frameworks.
- Validate ground-truth objects against an independent reference before anything depends on them,
  and validate the reference too.
