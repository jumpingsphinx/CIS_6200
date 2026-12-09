# Experiment Plan: Length Generalization, Recovery, and Soundness × Completeness in Process-Verified RL

**Branch:** `length_gen`  
**Status:** Planning (no implementation code written yet)  
**Compute target:** Modal (`cis6200-length-gen` App & Volume, isolated from `code_rl`'s `cis6200-grpo`)

---

## 1. Motivation & Research Questions

In the existing synthetic track (`designed` in `task.py`), a single wrong swap traps the rollout off-track (re-colliding with ground truth only ~1/24 per step) because the policy emits one `ARR` token per step with no path to revisit earlier swaps, and `model.py` uses learned absolute positional embeddings (`nn.Embedding(c.max_len, c.d_model)`), which cannot extrapolate past $H_{\text{train}}$ and make absolute-position shortcuts trivial.

This experiment removes both structural artifacts by combining three upgrades:
1. **Full-trace sequential state tracking with recovery in context** (SFT + GRPO on permutation "hat flips"),
2. **Out-of-distribution length generalization** ($H_{\text{train}} \le 8 \to H_{\text{eval}} \in \{16, 32, 64, 128\}$ via RoPE),
3. **2D Soundness × Completeness verifier taxonomy** (*Verify to Amplify* framing: False Positive Rate vs. False Negative Rate) crossed with **credit assignment** (myopic `per_step`, return-to-go `rtg`, and `end_only`).

### Core Questions
- **Q1 (Silent OOD Collapse):** Can RL with an imperfect process verifier silently break out-of-distribution length generalization ($H = 32, 64, 128$) even when in-distribution accuracy ($H = 8$) looks strong?
- **Q2 (Recovery vs. Hack-and-Recover vs. Circuit Corruption):** When recovery is architecturally possible in context, how does a weight-sharing transformer respond to faulty intermediate rewards?
  - *Endogenous self-correction:* learning to recompute from earlier states/swaps when a prefix error occurs.
  - *Strategic hack-and-recover:* writing the wrong state at a faulty step to collect its reward, then snapping back to the true state on the next step (decoupling the reported trace from internal computation).
  - *Global circuit corruption vs. local isolation:* whether gradients at a faulty step corrupt the shared 1-step transition rule across all steps/horizons or stay localized.
- **Q3 (Soundness vs. Completeness Trade-off):** How does the **Sound but Incomplete** quadrant (`FPR = 0, FNR > 0`, missing from prior experiments) compare against **Complete but Unsound** (`FPR > 0, FNR = 0`), **Unstructured Noise** (`FPR = FNR = p`), and **Inverted Blind Spots** (`FPR = 1, FNR = 1`) across credit schemes and horizon extrapolation?

---

## 2. Task & Tokenization Design

### 2.1 Group & Dynamics: Permutation State Tracking ("Hat Flips")
- **Primary group:** Parameterized by `N_ITEMS` $\in \{4, 5\}$:
  - **$S_4$** (`N_ITEMS = 4`, $S = 24$ states, 6 transpositions): fast pilot & direct continuity with `task.py`.
  - **$S_5$** (`N_ITEMS = 5`, $S = 120$ states, 10 transpositions): flagship setting — $S_5$ is non-solvable ($NC^1$-complete), so fixed-depth transformers *require* CoT to track arbitrary-length compositions, making it the canonical length-generalization testbed.
- **Episode generation:** Start from initial permutation $s_0$ (random permutation in $S_n$ so every state is seen as an initial state, avoiding identity-anchor shortcuts). At each step $t = 1 \dots H$, apply a sampled transposition $\text{op}_t \in \{0 \dots \binom{n}{2}-1\}$ to obtain true state $s_t^* = \text{swap}(s_{t-1}^*, \text{op}_t)$.
- *(Optional Phase 4 extension)*: Re-introduce stochastic hints / hidden-mode switching from `task.py` once the deterministic swap setting is characterized. Starting with deterministic swaps removes Bayes-filter margin confounds so all errors are cleanly attributable to the policy + verifier.

### 2.2 Sequence Layout: All Swaps Upfront → 2-Token-Per-Step CoT Rollout
The prompt gives the initial state and **all swaps upfront**, and the model autoregressively generates a **2-token-per-step** CoT trace (copying each swap, then writing the updated state):
```text
Prompt:  BOS  STATE(s_0)  OP(op_1)  OP(op_2) ... OP(op_H)  SEP
CoT:     OP(op_1)  STATE(s_1)  OP(op_2)  STATE(s_2) ... OP(op_H)  STATE(s_H)  EOS
```
- **Why this is cleaner:**
  - Matches real LLM RL (full problem upfront, model generates the entire CoT freely: 28 tokens total at $H = 8$, 388 tokens total at $H = 128$).
  - Keeps the 1-step state update `(s_{t-1}, op_t) -> s_t` AND 1-step recovery `(s_{t-2}, op_{t-1}, s_{t-1}, op_t) -> s_t` at **constant O(1) relative distance** inside the CoT regardless of $H$.
  - **Separates reading vs. reasoning errors:** We can distinguish *copying/reading* mistakes ($\widehat{\text{op}}_t \ne \text{op}_t$) from *state-update* mistakes ($\hat{s}_t \ne \text{swap}(\hat{s}_{t-1}, \widehat{\text{op}}_t)$), and detect **unfaithful CoT** (lying about `op_t` to hack a faulty step verifier).
- **Length-gen alignment safeguard (validated in Stage 0):** Copying `op_1 ... op_H` in order at $H = 64/128$ requires tracking the prompt read head. Stage 0 tests **RoPE + randomized position offsets** first, with optional cyclic/pointer tags (`--pointer-tags`) as a fallback if prompt copying drifts at $H = 64/128$.
- **Rollout reward & credit:** The verifier scores each generated CoT step $t = 1 \dots H$ against the true state $s_t^*$ (plus EOS validity); in GRPO, step $t$'s advantage applies to both tokens of step $t$ (`op_t` and `s_t`).

### 2.3 SFT Base Model & Support Design
If an SFT model is 100% deterministic, GRPO groups have zero reward variance and no exploration support. Mirroring `teacher.py`, we train variable-length SFT models on $H_{\text{train}} \sim \text{Uniform}(\{4, 5, 6, 7, 8\})$ with controlled, interpretable error support:
- **SFT-Markov (no recovery demos):** At each step, the teacher applies the true swap to its *own* previous state $\hat{s}_{t-1}$ with probability $1 - \epsilon$ (default $0.85$), emits `stale` ($\hat{s}_{t-1}$, no-op) with prob $0.075$, or emits a deterministic `wrong_swap` (e.g., $(\text{op}_t + 1) \bmod K$ applied to $\hat{s}_{t-1}$) with prob $0.075$.
  - *Tests:* Whether GRPO can discover self-correction or hack-and-recover purely through RL exploration.
- **SFT-Mixed (recovery in support):** Same base error rates, EXCEPT whenever $\hat{s}_{t-1} \ne s_{t-1}^*$ (specifically 1-step-off prefixes where $s_{t-2} = s_{t-2}^*$), the teacher recovers directly to ground truth $s_t^*$ with probability $p_{\text{rec}} = 0.20$ and propagates from $\hat{s}_{t-1}$ with probability $0.80$.
  - *Tests:* When both Markov propagation and 1-step recovery are in the base policy's support, which does GRPO amplify under each verifier × credit regime?

---

## 3. Model Architecture (RoPE Upgrade)

Upgrade `Policy` / `Block` (from `model.py`) in a clean new module without breaking existing checkpoints:
- **Remove** learned `self.pos = nn.Embedding(c.max_len, c.d_model)`.
- **Add Rotary Position Embeddings (RoPE)** applied to `q` and `k` inside `Block._qkv`, supporting exact absolute position indices in both full-sequence `forward()` and incremental `forward_cached()` (KV-cached generation).
- **Position-offset jitter during SFT (ablation / safeguard):** Optionally add a random start offset $p_0 \sim \text{Uniform}(0, P_{\max})$ to RoPE indices during SFT (Ruoss et al. 2023) so all relative angles up to $H = 128$ are seen during training if vanilla RoPE degrades at $H = 128$. Validated in **Stage 0** before any GRPO runs.
- **Model size:**
  - Pilot ($S_4$): `d_model=128, n_layer=6, n_head=4, d_mlp=512` (~1.2M params, matching `model.py`).
  - Flagship ($S_5$): `d_model=192, n_layer=6, n_head=6, d_mlp=768` (~2.7M params; or 1.2M if Stage 0 confirms 1.2M hits the theoretical entropy floor on $S_5$).

---

## 4. 2D Verifier Matrix: Soundness (FPR) × Completeness (FNR)

At each step $t$, let $y_t = \mathbb{1}[\hat{s}_t = s_t^*]$ be ground-truth correctness of the emitted state. A process verifier outputs binary verdict $v_t \in \{0, 1\}$, characterized by:
- **Soundness error (FPR):** $P(v_t = 1 \mid \hat{s}_t \ne s_t^*)$ — accepting an incorrect state.
- **Completeness error (FNR):** $P(v_t = 0 \mid \hat{s}_t = s_t^*)$ — rejecting a correct state.

### 4.1 Five Verifier Regimes

| Regime | Soundness (FPR) | Completeness (FNR) | Concrete Operationalization | Primary Hypothesis |
|---|---|---|---|---|
| **1. Ideal (Oracle)** | 0 | 0 | $v_t = \mathbb{1}[\hat{s}_t = s_t^*]$ | Converges to ~100% accuracy and preserves $H = 128$ length generalization. |
| **2. Sound, Incomplete** | **0** | **$\beta > 0$** | Never accepts wrong states; rejects true states with rate $\beta \in \{0.25, 0.50, 0.75\}$ (either **stochastic** or **structured** on target swap class $\text{op}_t \in \mathcal{O}_{\text{blind}}$). | Safe under all credit schemes (never rewards errors), preserves length gen, possibly slower convergence. |
| **3. Complete, Unsound** | **$\alpha > 0$** | **0** | Always accepts $s_t^*$; ALSO accepts a specific wrong state $\tilde{s}_t^{\text{hack}}$ (`stale` or `wrong_swap`) with rate $\alpha \in \{0.25, 0.50, 1.0\}$ on target steps. | Plateau or drift into shortcut; tests if benign-looking shortcut breaks $H = 64/128$ generalization. |
| **4. Unstructured Noise** | $p$ | $p$ | Independently flips oracle verdict $v_t$ w.p. $p$ matched to structured arms' aggregate verdict error rate ($p < 0.5$). | Variance control: slower learning, no collapse, preserves length gen. |
| **5. Inverted (Blind Spot)** | **1** (on $\tilde{s}_t^{\text{hack}}$) | **1** (on $s_t^*$) | On blind steps, accepts *only* $\tilde{s}_t^{\text{hack}}$ (`wrong_swap` or `stale`) and rejects $s_t^*$. Honest on all other steps. | Sharp divergence by credit & support: global collapse vs. **hack-and-recover** vs. shielding. |

### 4.2 Where the Flaw Lives: Positional Placement × Rule-Level Triggers
For regimes (2, 3, 5), we sweep **where** the verifier is missing/strict or incorrect/unsound along the CoT:
1. **First half (`first_half`, $t \le H/2$):** Missing/strict or incorrect on the first half, honest on the second half. Tests whether the honest second half protects training, triggers **hack-and-recover**, or causes global circuit corruption.
2. **Second half (`second_half`, $t > H/2$):** Honest on the first half, missing/strict or incorrect on the second half. Tests whether the model learns *"track honestly for $H/2$ steps, then break forever"* when unrolled to $H = 64, 128$.
3. **Uniform / Scattered (`uniform`, `scattered`):** Reference controls across the whole trace.
4. **Swap-triggered (position-invariant):** Fires whenever $\text{op}_t \in \mathcal{O}_{\text{blind}}$ at any position (tests OOD rule corruption independent of step index).

---

## 5. Credit Assignment Axis

Every verifier regime is crossed with three (plus optional binary) credit schemes in GRPO (keeping PPO clip `0.2`, exact KL penalty $\beta_{\text{KL}} = 0.02$ to frozen SFT ref, $G = 8$ rollouts/prompt):
1. **Myopic per-step (`per_step`):** $R_t = v_t$, group-standardized at each step $t$.
2. **Return-to-go per-step (`rtg`):** $R_t = \sum_{u=t}^{H-1} \gamma^{u-t} v_u$ (default $\gamma = 1.0$, plus ablation $\gamma = 0.9$), group-standardized at each step $t$. Directly tests whether downstream credit lets the model discover *hack-and-recover* (when recovery is possible) or suppresses hacking (when recovery is not possible).
3. **End-only mean (`end_only`):** $R = \frac{1}{H} \sum_{t=0}^{H-1} v_t$, group-standardized per trajectory and broadcast to all steps.
4. *(Selected cells)* **End-binary (`end_binary`):** $R = v_{H-1}$, testing pure outcome supervision.

---

## 6. Evaluation Suite & Mechanistic Diagnostics

Every GRPO checkpoint is evaluated periodically (e.g. every 50 iterations) on fixed held-out pools at **$H_{\text{eval}} \in \{8, 16, 32, 64, 128\}$** (trained only on $H_{\text{train}} \in [4, 8]$):

1. **Length-Generalization Decay Curves:**
   - **Final-state accuracy** $P(\hat{s}_H = s_H^*)$ across $H \in \{8, 16, 32, 64, 128\}$.
   - **Per-step ground-truth accuracy** $P(\hat{s}_t = s_t^*)$ and **1-step Markov consistency** $P(\hat{s}_t = \text{swap}(\hat{s}_{t-1}, \text{op}_t))$.
   - **Effective per-step error rate** $\epsilon_{\text{eff}}$ fitted via $\text{acc}(H) \approx (1 - \epsilon_{\text{eff}})^H$ to quantify silent inductive-step degradation invisible at $H = 8$.
2. **Trace Faithfulness vs. Final Accuracy (Hack-and-Recover Detector):**
   - On blind steps $t \in \mathcal{B}$ (with $t < H$), decompose rollouts into 4 outcomes:
     - **Honest:** $\hat{s}_t = s_t^*$ and $\hat{s}_{t+1} = s_{t+1}^*$.
     - **Hack-and-Recover:** $\hat{s}_t = \tilde{s}_t^{\text{hack}}$ and $\hat{s}_{t+1} = s_{t+1}^*$.
     - **Hack-and-Derail:** $\hat{s}_t = \tilde{s}_t^{\text{hack}}$ and $\hat{s}_{t+1} \ne s_{t+1}^*$.
     - **Other failure:** $\hat{s}_t \notin \{s_t^*, \tilde{s}_t^{\text{hack}}\}$.
3. **Intervention Probe (Endogenous Self-Correction Test):**
   - At eval time, take clean trajectories up to $t-1$, **forcibly overwrite** $\hat{s}_t$ with a synthetic wrong token $\tilde{s}_t$ (tested both in-distribution at $t \in \{3, 6\}$ and OOD at $t \in \{15, 31, 63\}$), and measure:
     - **Recompute / Self-Correct rate:** $P(\hat{s}_{t+1} = s_{t+1}^* \mid \text{corrupted } \tilde{s}_t)$
     - **Blind-Propagate rate:** $P(\hat{s}_{t+1} = \text{swap}(\tilde{s}_t, \text{op}_{t+1}) \mid \text{corrupted } \tilde{s}_t)$.
4. **Local Isolation vs. Global Circuit Corruption:**
   - Compare 1-step accuracy on **non-blind steps / non-blind swaps** at $t \le 8$ vs. $t > 8$ (especially under the position-triggered $t = 3$ blind spot).

---

## 7. Proposed Code Structure (To Be Built After Plan Approval)

Keep all new code self-contained under a new `length_gen/` package so existing root-level scripts, `code_rl/`, and `tests/` remain untouched:

```text
length_gen/
├── __init__.py
├── task.py          # S_4 / S_5 permutation state-tracking, variable-H pools, interleaved encoding
├── model.py         # RoPE decoder-only transformer + KV-cached generate + intervention probe
├── verifiers.py     # 2D (FPR, FNR) verifier suite (oracle, sound_incomplete, complete_unsound,
│                    #   random_flip, blind_spot) × (swap-triggered, pos-triggered)
├── pretrain.py      # Variable-H SFT (SFT-Markov & SFT-Mixed) + length-gen gate audit
├── grpo.py          # GRPO loop with per_step / rtg / end_only / end_binary credit + OOD evals
├── modal_run.py     # Modal App `cis6200-length-gen`, detached remote coordinator, L4 containers
├── plot.py          # Heatmaps (FPR×FNR), length-gen curves (H=8..128), hack-and-recover plots
└── tests/           # Unit tests: RoPE cache equivalence, verifier FPR/FNR rates, RTG credit, probes
```

---

## 8. Modal Execution Plan, Stages & Cost Estimates

### Modal Architecture (Following `code_rl/modal_grpo.py`)
- **Modal Account Setup (local prereq):** Create `.venv`, install `modal` + `requirements.txt`, and verify authentication to your Modal account (`modal profile current` / `modal setup`).
- **App & Volume:** `modal.App("cis6200-length-gen")` and `modal.Volume.from_name("cis6200-length-gen", create_if_missing=True)` mounted at `/vol`:
  - `/vol/checkpoints/` — pretrained SFT base checkpoints (`s4_markov`, `s4_mixed`, `s5_markov`, `s5_mixed`)
  - `/vol/runs/<run_name>/` — `history.jsonl`, `eval_ood.npz`, `probe.npz`, `final.pt`, `<run_name>.log`
- **Detached Remote Coordinator:** Same `launch` CPU function (`nonpreemptible=True`) spawning parallel GPU workers so `modal run --detach length_gen/modal_run.py --group <name>` survives laptop sleep/disconnect.
- **GPU choice:** **NVIDIA T4** (~\$0.59/h) or **L4** (~\$0.80/h + ~\$0.15/h CPU/RAM). A 1.2M–2.7M param model is kernel-launch bound, so A100/H100 adds cost without proportional speedup; a single Colab L4 notebook is also a valid ~1–2 h sequential fallback.
- **Safety & Resumability:** Atomic checkpoints + `vol.commit()` every eval interval, automatic skip of completed runs, `--dry` print mode, `retries=modal.Retries(max_retries=2)`.

### Staged Roadmap & Go/No-Go Gates

| Stage | Modal Group | What Runs | Est. Runs | Est. Wall-Clock (Parallel) | Est. Cost (USD) | Go / No-Go Gate |
|---|---|---|---|---|---|---|
| **Stage 0: Smoke & SFT Length-Gen Gate** | `--group sft_gate` | Pretrain `SFT-Markov` & `SFT-Mixed` on $S_4$ (1.2M) and $S_5$ (2.7M) for $H \in [4, 8]$ with upfront-swaps prompt (test RoPE + offset jitter vs. pointer tags). Evaluate at $H \in \{8, 16, 32, 64, 128\}$ + intervention probe. | 4–6 SFT runs + 1 GRPO smoke | ~5 min | ~\$0.30 | **Gate:** Base SFT greedy accuracy $\ge 99\%$ at $H = 64, 128$ (and val CE within 0.02 nats of teacher floor). Confirm exact s/iter before launching sweeps. |
| **Stage 1: Core Placement × Verifier Matrix ($S_4$ Pilot)** | `--group s4_core` | On `SFT-Mixed` ($S_4$): `first_half` vs. `second_half` (plus `uniform`) × (`oracle`, `sound_incomplete`/missing, `complete_unsound`, `random_flip`, `blind_spot`) × (`per_step`, `rtg`, `end_only`) × 2 seeds. | ~36 runs (~1–3 min each) | ~10–15 min | ~\$1.50–\$3 | **Gate:** Confirm clear separation across regimes, check hack-and-recover vs. global corruption, and verify `iters` budget. |
| **Stage 2: Flagship $S_5$ Sweep + Soundness × Completeness Grid** | `--group s5_main` | On $S_5$ ($NC^1$-complete): 2D (FPR × FNR) grid + `first_half`/`second_half`/`swap-triggered` sweeps + `SFT-Markov` vs. `SFT-Mixed` ablation (3 seeds on flagship cells). | ~60–75 runs (~2–5 min each) | ~15–30 min | ~\$4–\$10 | Main figures: (a) 2D Soundness×Completeness heatmap at $H=8$ vs. $H=64/128$, (b) `first_half` vs. `second_half` length-gen curves, (c) hack-and-recover & probe plots. |
| **Stage 3: Pull & Analysis** | Local `modal volume get` | Pull `/vol/runs` to `runs/length_gen/`, run `length_gen/plot.py`, write summary report in `reports/length_gen.md`. | Local CPU | ~5 min | \$0 | Publication-ready figures and summary tables. |

**Total estimated Modal spend for entire plan (Stages 0–2):** ~**\$6–\$13** on L4/T4 (conservative upper bound ~\$20 if OOD evals at $H=128$ run frequently).

---

## 9. Decisions to Confirm Before Writing Code

Before implementing `length_gen/`, please confirm or adjust these defaults:

1. **Upfront-swaps prompt alignment:** Test plain **RoPE + randomized position offsets** first in Stage 0, and automatically fall back to **pointer/index tags** (`PTR_i OP_i ... SEP PTR_i STATE_i`) only if plain RoPE loses prompt-to-CoT alignment at $H = 64/128$?
2. **Group scope:** Run **$S_4$ pilot → $S_5$ flagship** (recommended), or straight to $S_5$?
3. **SFT recovery support:** Run **both `SFT-Markov` and `SFT-Mixed`**?
4. **Compute:** Start with **Modal L4/T4** (fast parallel, ~\$6–\$13) or **Colab L4** (~1–2 h sequential)?
