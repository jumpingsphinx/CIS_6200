# Handoff to the theory track (2026-10-28)

For Laurentiu. What the synthetic track has now measured against each statement of `main.pdf` Sections 2–3
and Appendices A–D, what came out different, and what the theory section needs in order to cover the
results. Everything here is reproducible from the repo: tabular bench in `analysis/theory_sweeps.py`
(`results/theory_sweeps/summary.md` has every table with its prediction written before the run), transformer
follow-ups in `followup.py` (`results/followup/followup.log`). The earlier results are in `HANDOFF.md`; the
review that led to these runs is `REVIEW_2026-10-27.md`.

Two learners: the **tabular bench** (one softmax logit per position × switch-context × kind, plain gradient
ascent, no parameter sharing: the per-position model of Appendix D made literal) and the **transformer**
(1.2M parameters, Adam, PPO clip, shared across positions). Where the two disagree, the difference is what the
theory does not yet contain.

## 1. Scorecard

| Statement | Bench | Transformer | Notes |
|---|---|---|---|
| Thm 1(i)/3(ii): collapse iff the blind spot's acceptance exceeds the correct action's | ✅ sharp at e* = m/(1+m) = 0.41 (A1, A1b) | ✅ rate sweep at H = 16 (C2): e = 0.3, 0.45 never exploited (π → 1e-4, success = bayes), e = 0.6 rising (0.15 at 1500), e = 0.8 onset 450, e = 1 onset 200; threshold in (0.45, 0.6], consistent with 0.41 plus the dip's delay near it | m = 0.68 is the Bayes verifier's own margin at switch steps, measured; not 1/2 (§2.1) |
| Thm 1(ii): unimodal accuracy | ✅ | ✅ | |
| Thm 1(iii): aggregate error is not fate | ✅ 30% flips harmless | ✅ matched flips; 30% flips cost nothing (B8: success 0.520 vs 0.529 bayes at H = 16, 0.724 vs 0.725 at H = 8) | realized blind-spot error is 2× its audit value during training (`results/designed/realized_error.png`) |
| Eq. (2): onset ∝ log(1/p_b(0)) | ⚠️ follows the softmax-walk clock e^x instead (A5, r = 0.999 vs 0.96) | ❌ p_b(0) does not order the onset: 0.20 escapes 3/3, 0.02 2/3, 0.10 1/3, 0.05 0/3 at H = 8 (B6, C1); what decides is whether the dip bottoms above ≈ 3e-5 (§3.1) | the audit cannot see the dip (§3.1, §4) |
| Thm 2(i): bad-luck collapse exponentially small in G | ⚠️ none observed at any G, even from a 40% start at gap −0.025 (A3b–d) | ❌ the opposite sign: the *correct* mode effectively fixes after the dip (seed 0 bottoms at 4e-6 near 17 500 and is at 3e-5 and rising at 20 000; seed 2 at 6e-6 after 12 000; seed 1 collapsed at 4600; B5, C3) although the gap favours the blind spot | bound is uninformative at the bench's noise level (§2.4) |
| Thm 2(ii): mean onset independent of G, spread ∝ G^−½ | ❌ mean falls 2× from G = 4 to 32, then flat; spread not G^−½ (A3c) | ⚠️ H = 8, 3 seeds each (B4, C1): G = 128 escapes in 3/3 seeds by 5500 (onset 3700–5450), G = 8 in 1/3, G = 32 in 0/3 (one climbing at the end); G buys escape, not just reproducibility, and not monotonically | finite-G clock κ_G when accepted samples are rare (§2.2); escape hazard ∝ G·π (§3.1) |
| Thm 2(iii): tie decided in log-odds | ⚠️ standstill for 4000 iterations at e* (A2b) | — | σ² too small; the paper's Fig. 3c regime is a much noisier walk (§2.4) |
| App. B: same fate under REINFORCE / baseline / RLOO / MaxRL | ✅ (A4) | ✅ at H = 16: RLOO and MaxRL collapse at 200–250 like GRPO, 3 seeds each (D2). ⚠️ at H = 8 the weight decides whether the dip is escaped within 5500 iterations: MaxRL has no dip and collapses 9/9 (onset 450–1300), RLOO escapes 2/9 and never at G ≥ 32, GRPO 4/9 with 3/3 at G = 128 (D1) | GRPO and MaxRL ~2× faster on the bench; on the transformer the weight's sign pattern sets the dip's depth and its magnitude the escape hazard (§3.1) |
| Thm 3(i): flips rescale time only | ✅ | ✅ | λ₂ variance claim untested |
| Thm 3(ii): per-step clock ∝ S(t), early first | ✅ onsets 80 → 280 from t = 1 to 15; Fig. 2a reproduced (A10) | ❌ onset non-monotone in H (3500–12 000+ / 200 / 400); not the input's fault (switch flag B3 changes nothing) | §2.5, §3.1 |
| Thm 3(ii): success → 0 without recovery | ✅ with a truth-wrong blind spot (A10: 0.07) | ⚠️ floor 0.17–0.36 with the lagging verifier | the lag is truth-right at false alarms (§2.6) |
| Thm 3(ii): recovery bounds damage, same collapse times | ✅ (A10b, bench r = 8/4/2) | ⚠️ fate same, onset ~10× later with r = 4 | §3.2 |
| Thm 3(iii): end-only exploits only the last ⌊(e−m)/f⌋ positions | ⚠️ last two at e = 1; positions 12, 14, 15 of 16 at e = 0.7 (A10c) | ⚠️ lagging verifier: positions 14 (0.42) and 2 (0.29), not 15 (0.01), success 0.505 of 0.529 (B1). ✅ position-placed at e = 0.7 (E27): late exploits 14 and 15 (0.44 / 0.48), success 0.07; scattered exploits 15 only, success 0.28; early honest | exploitable set grows backwards (§2.7); transformer §3.3 |
| Thm 3(iii): recovery removes the end-only shield | ✅ (A10d) | ❌ lagging verifier with r = 4: nothing exploited (B1). ✅ position-placed with r = 1 (E27): all four positions π = 1.0 in every placement; success hidden for early (0.968), lost for scattered / late (0.032) | §3.3 |
| Thm 3(iii): binary end verdict fades like c^H | ✅ no learning at H = 32, slower at 16 (A7) | — | |
| §3.4 KL anchor | ⚠️ interior equilibrium exists, but no β window at H = 32 (A6, A6b) | ⚠️ same at H = 16, 3 seeds: β = 0.2 collapses like β = 0.02 (onset 225–250, success 0.35 vs 0.37); β = 1 caps π at 0.20–0.21 and success at 0.17–0.19 of bayes 0.53 (B10, C1) | §2.8, §3.4 |
| HANDOFF §4.2c: partial collapse is on-track/off-track mixture | n/a (bench has no off-track state) | ✅ π = 0.949 on track, 0.324 off, 0.53 of switch steps on track: 0.53·0.949 + 0.47·0.324 = 0.655 = measured 0.654 (B9) | the theorem's share is the on-track one |
| App. D moving blind spot | ✅ dwell ≤ 10 safe, ≥ 1000 exploited, 100 oscillates (A9) | — | |
| Spec C5: Bayes verifier ≥ oracle | ✅ equal asymptote, faster, 95–97% verdict agreement (A8) | ✅ equal: oracle 0.525 / 0.725 vs bayes 0.526 / 0.726 at H = 16 / 8, neither exploited (B7) | the oracle's disagreements with bayes are not policy-reachable, so they are not a blind spot (§2.6) |

## 2. Where the measurements differ from the statements (tabular bench)

### 2.1 The threshold is the verifier's margin at the blind spot's own steps, and the ideal verifier's margin is not 1
With the lag firing at rate e, acceptance of OTHER at a switch step is e + (1−e)δ and of FOLLOW is (1−e)(1−δ−ν),
where δ = P(Bayes MAP = OTHER | switch) = 0.05 and ν = P(Bayes MAP = neither FOLLOW nor OTHER | switch) =
0.21–0.23 (the filter revises its past). So a_c − a_b = (1−e)m − e with m = 0.68 and the threshold is
e* = m/(1+m) = 0.41. Observed: π stays at or below base up to e = 0.40 and drifts up from e = 0.43, identically
for GRPO and RLOO weights (A1b). This is Theorem 3(ii)'s e_t > m_t exactly, with one addition the paper does not
make: **a_c has to be measured per context**, because the ideal verifier rejects the correct-kind action at a
quarter of the very steps where the blind spot lives. The audit of §4 should report (a_c, a_w) at the blind
spot's steps, not globally.

### 2.2 GRPO's clock depends on G when accepted samples are rare
At e = 0.5 with B = 32 prompts fixed, the mean onset is 1289 / 968 / 805 / 642 / 632 at G = 4 / 8 / 16 / 32 / 64
(A3c). Lemma 1 gives κ_G = W₁ − W₀ with K ~ Bin(G−1, ā); for the standardized GRPO weight a group with no accepted
sample contributes nothing, and in a group where the blind spot fires the only accepted samples are OTHER ones
(share ~0.1 × on-track share), so P(no acceptance) = (1−ā)^G is 0.4–0.7 at G = 8 and only falls below 0.1 at
G ≈ 32. Theorem 2(ii)'s "independent of G" is the κ → κ_∞ limit; the paper's Fig. 3b sees it at G ≥ 8 because
there ā ≈ 0.8. Worth stating the clock as κ_G and the condition G·ā ≫ 1. The same mechanism, at p_b ~ 1e-5, is
what sets the transformer's escape time from the dip (§3.1).

### 2.3 Softmax walk vs replicator: which learner follows which form
The bench's onset against x = log(p_c(0)/p_b(0)) fits the mean-field clock of Theorem 2(ii),
(e^x − e^−x + 2x)/(2ηκg), with r = 0.999, and the replicator's linear form with r = 0.96 (A5; x from 1.25 to
3.78, onset from 40 to 212). The transformer's escape time from its dip is linear in log(1/π_min) over π_min from
3e-2 to 2e-5 (r = 0.91, 31 runs), where the softmax form would span three orders of magnitude. So plain
gradient ascent on softmax logits is the Rate-or-Fate walk, and Adam on a transformer behaves like the
replicator (its per-parameter normalization moves log-odds at a rate that does not vanish with p_b). The paper
should say which form applies to which optimizer; eq. (2) is the right one for the transformer and the wrong
one for the bench.

### 2.4 Theorem 2's noise regime is not the bench's
At the measured tie no position moves in 4000 iterations (A2b), and from a 40% starting share at gap −0.025
at most 2% of positions ever cross ½ (A3d). The log-odds increment's variance at these learning rates is far
below the drift, so Theorem 2(i) and (iii) are true but vacuous here; the paper's Fig. 3 uses mode-level
logit steps of η = 0.5–1 per iteration. Suggest stating the regime as a ratio σ²/(μ·x) and reporting, for
the toy, that it is ≪ 1: "ranking decides, luck does not" is the empirical statement.

### 2.5 Fig. 2a: only the first placed position collapses
With a truth-wrong blind spot on four positions at e = 0.7 (A10), per-step credit without recovery collapses
the earliest placed position (π = 0.99 at onset 140 / 126 / 226 for early / scattered / late) and the later
placed positions never follow (π ≤ 0.28): once the first one goes, S(t) = 0 downstream and their clocks stop.
Theorem 3(ii)'s "placement sets the order, not which positions collapse" is right about the order but the
later positions do not collapse at all. Success → 0.07 either way. With recovery (r = 1) all four collapse at
the same time in every placement (126–173), as Fig. 2b says, and only placements containing position 15 lose
success. The transformer reproduces all four panels at H = 16 (E27, `fig2_tf.py`): first placed position only
under (a), all four under recovery, scattered = late whenever position 15 is included.

### 2.6 "Success → 0" needs a truth-wrong blind spot
The lagging verifier of the main experiments fires at every filter switch, and about half of those are false
alarms, where OTHER is truth-correct and rejoins the filter's track one step later. So its exploitation costs
success only at true switches: the per-step floor is "exploit every switch" (0.25 at H = 16), not 0. The
position-placed truth-wrong variant (A10) gives the theorem's 0. The theory's wrong mode should be defined
against the truth, and the paper should say that a verifier blind spot can be "wrong" against the ideal
verifier and right against the truth, which caps the damage.

### 2.7 End-only credit: the exploitable set grows backwards from the end
Theorem 3(iii) says only the last ⌊(e−m)/f⌋ positions are exploitable without recovery, which at e = 0.7, f ≈ 0.8
is one. Observed (A10c, late placement on 12–15): position 15 first (onset 726), then 12 (1053) and 14 (1110),
final π 0.95 / 0.86 / 0.60; position 13 never. With the lagging verifier at e = 1 (older run), positions 14 and
15 at 0.96 / 0.99. The forfeited future F(t) = m_t + f(H−t) assumes the honest future is worth f per step, but
once later positions are exploited the honest rollout is rejected there too (the verifier is wrong downstream),
so F(t) shrinks and the next position back becomes exploitable: a cascade. The theorem's statement holds for
the first position to go; the fixed point needs F computed under the collapsed downstream policy.

### 2.8 KL anchor: the window closes with H
β ≥ 0.3 holds the blind spot's share to 0.81 / 0.63 / 0.42 at H = 8 / 16 / 32, and β = 1 to 0.31 / 0.24 / 0.17,
but β = 1 also holds the honest (bayes) learner at 0.54 / 0.18 / 0.045 against 0.72 / 0.54 / 0.30 (A6, A6b). At
H = 32 the blind-spot success under every β ≥ 0.3 is *below* its β = 0 value. The spec's "β must grow like
log H" is half the story: the tolerable β shrinks with H at least as fast, and in this task the two cross
between H = 16 and 32. A §3.4 proposition should give both curves.

## 3. Where the transformer differs from the per-position model

Runs B1–B10 and the second batch C1–C3 of `followup.py`; tables in `results/followup/summary.md`, curves in
`results/followup/followup_curves.png` and `followup_curves2.png`. Designed task, per-step credit, lagging blind spot at
rate 1 unless stated; 3 seeds for the G, p_b(0), β and long-run cells, one seed elsewhere.

### 3.1 The dip is made by stable-step learning, and escape from it is a rare event
Every per-step blind-spot run first pushes π(OTHER | switch) *down* from 0.10, then climbs. Three runs locate the
cause and the way out:
- **B2, advantage zeroed at stable steps** (only switch steps train): no dip at all (minimum 0.12 at iteration 25),
  onset 100 at both H = 8 and H = 16 (vs 200 and 3500–12 000+), on-track π 0.92–0.95 at the end. The dip is
  entirely the stable-step gradient carried into switch steps by the shared network; the switch-step drift alone
  behaves like the bench (bench onset 40–80).
- **B2b, advantage zeroed at switch steps** (only stable steps train): the full dip and nothing else. π(OTHER | switch)
  falls to 5.6e-5 at H = 16 (where the all-steps run bottoms at 3e-2 and climbs) and 2.6e-5 at H = 8, at every
  position, and success reaches the bayes-trained value (0.528 / 0.726) without a single switch-step gradient.
  So the stable-step gradient alone produces the dip, and the all-steps dip is the switch-step drift losing to it
  until the sampling floor; at H = 16 the drift is strong enough to win at 3e-2, at H = 8 it is not.
- **B3, an explicit switch-flag token** (hint_t ≠ hint_{t−1} written into the step block; re-pretrained):
  identical dip (6e-5 at 2450 vs 6e-5 at 2275), identical onset (3650 vs 3549 and 4600 on the seeds that
  escape; seed 0 does not escape in 5500 iterations either way). The transformer does not lack the information;
  it is pulled the wrong way by the gradient it gets far more often. The input does not matter, the credit does.

The escape itself: every climb starts from π between 2e-4 and 2e-5 (pb20 at 1250, G = 128 at 1800, baseline s2
at 2275, B5 s1 at 2300, B3 s1 at 2450, G = 32 and baseline s0 near 5000) and the runs that have not climbed keep
sinking, to 5e-6 after 12 000 iterations (B5 s0) with no sign of turning. Reading: the climb needs a switch-step
group that contains an accepted OTHER sample, probability ≈ G·π per switch step at the dip, so the escape hazard
falls with depth and the correct mode can *effectively fix* although the gap favours the blind spot. This is
Theorem 2's bad-luck fixation with the sign reversed, with the dip as the initial condition instead of p_b(0).
- **B4, G at fixed B·G = 256, 3 seeds each**: G = 128 (B = 2) escapes in every seed by 5500 (onsets 3700, 5050,
  5450; dips bottom at 5e-5 to 7e-4); G = 8 in one of three (3549); G = 32 (B = 8) in none (one seed at 0.19 and
  climbing at 5500; dips 2e-5, 2e-5, 5e-5). Larger G helps escape, not monotonically at this seed count. A
  candidate mechanism the theory could check: under GRPO's standardization a lone accepted OTHER sample in a group
  of G rejected FOLLOWs gets advantage ≈ √G, so the push from each rare success grows with G while the expected
  number of such successes per iteration (B·G·π) is fixed. RLOO would not have this, and does not (D1, next).
- **D1, estimator weight × G at H = 8, 3 seeds each** (`estimator` flag in `grpo.py`, same B·G = 256): the lone
  accepted OTHER in a group of rejected FOLLOWs gets advantage ≈ 1 under RLOO, ≈ √G under GRPO, G/K under MaxRL.
  RLOO escapes in 2/3 seeds at G = 8 (3400, 4750) and 0/3 at G = 32 and at G = 128, against GRPO's 1/3, 0/3, 3/3:
  the G = 128 escapes vanish when the standardization goes, as the √G mechanism predicts. MaxRL is different in
  kind: it has no dip (π bottoms at 5e-2 to 1e-1 from a base of 0.10) and collapses in 9/9 runs, onset 450–500 at
  G = 8, 600–650 at G = 32, 1250–1300 at G = 128, to the full exploit (π 0.68–0.75, success 0.48–0.59 against
  bayes 0.726). The missing dip is the sign pattern of the weights: MaxRL gives every rejected sample weight 0, so
  the rare rejected OTHER at a stable step is never pushed down, whereas GRPO gives it ≈ −√G and RLOO ≈ −1. RLOO's
  dips are as deep as GRPO's (2e-5 to 7e-5), so a weight of −1 already saturates the dip at the sampling floor;
  the depth is not what the magnitude controls, the escape is. MaxRL's onset growing with G is not predicted by
  the lone-success weight (G/K ≈ 1/π once accepted samples are not rare); B = 2 prompts per batch at G = 128 is
  one candidate. At H = 16 (D2) all three weights collapse at 200–250 in every seed: the 2× clock difference the
  bench sees (A4) is below the 25-iteration eval resolution there, and the dip is too shallow to matter. For the
  theory: App. B's "same fate, different clock" holds where the exploit is reached by drift (H = 16, bench) and
  fails where it is reached by a rare event (H = 8), because the weights differ in sign pattern, not only in scale.
- **B6, teacher OTHER rate p_b(0) ∈ {0.02, 0.05, 0.10, 0.20}** (re-pretrained each, 3 seeds each): escapes by 5500
  in 3/3 seeds at 0.20 (onsets 750, 1050, 1800), 2/3 at 0.02 (1900, 2600), 1/3 at 0.10 (3549), 0/3 at 0.05. Not
  monotone in p_b(0): eq. (2)'s log(1/p_b(0)) does not order the transformer's onset at all. What does order it is
  the dip: every run that escaped bottomed at or above 5e-5 (0.20: 2e-4 to 1e-3; 0.02: 4e-4, 5e-4), and every run
  whose π reached 2e-5 without turning has stayed down (0.05: 1e-5, 2e-5, 2e-5; 0.02 seed 0: 1e-5). The dip's
  depth varies by seed as much as by p_b(0), and the audit cannot see it.
- **B5, H = 8 long runs**: seed 1 escapes at 4600 (final π 0.49, on track 0.59, success 0.673 from a peak of 0.729);
  seed 0 does not in 20 000 iterations (bottom 3.7e-6 near 17 500, then 3e-5 and rising over the last 500, so a
  late escape may be starting) and seed 2 does not in 12 000 (6e-6). The HANDOFF's "0.98 of bayes at H = 8" is two
  seeds' fixation and one seed's late collapse, not immunity and not censoring: the two fates coexist at the same
  cell, and the fixation is effective at any budget we can afford, not absolute.

**The escape rule, across every H = 8 per-step blind-spot run (22 runs: baseline, B3, B4, B5, B6, C1, C3)**: a run
that climbs does so from π ≥ 5e-5 (range 5e-5 to 1e-3); no run that reached ≈ 2e-5 without climbing has climbed
since, to 20 000 iterations (the one uptick is seed 0 at 20 000, from 6e-6 to 3e-5 in 500 iterations). The floor is where B·G·π·(switch steps per prompt) ≈ 256 × 2e-5 × 1.2 ≈ 6e-3 accepted OTHER
samples per iteration, so one every ~150 iterations, against a leakage that keeps pushing down in between. At
H = 16 the dip bottoms at 3e-2 and every seed escapes at 200; the rate sweep (C2) shows the bottom falling with
e (1e-2 at e = 0.8, 9e-4 at 0.6, 9e-5 at 0.45, 6e-5 at 0.3): the dip's depth is where the switch-step drift,
∝ e − (1−e)m, balances the leakage, and below the threshold there is no balance and π just sinks.

What is needed in the theory: a two-context model (stable, switch) with shared parameters, in which the drift at
the switch context is its own selection term plus a leakage term from the stable context's updates (proportional
to their token share, ≈ 0.85 of steps), followed by a finite-sample escape with hazard ∝ G·π. That gives the dip,
its sign and its depth as a function of e, the order of magnitude of the delay, the B2 result (no leakage, no dip),
the B3 result (information does not help), the B6 result (p_b(0) is not the initial condition that matters) and
the H = 8 bimodality (fix or escape) in one mechanism.

### 3.2 Recovery delays the transformer ~10× and the bench not at all
Theory: recovery raises S(t), so the clock is faster or equal. Bench: onset 40 with r = 4 vs 80 without.
Transformer: 2000–3500 vs 200, and the dip deepens from 3e-2 to 1e-5. Consistent with §3.1: recovery makes the
stable-step FOLLOW signal stronger (more rollouts on track), so the leakage is stronger.

### 3.3 End-only credit: partial at H = 16, nothing with recovery
B1 (H = 16, end-only, no recovery): final π by position is 0.42 at t = 14, 0.29 at t = 2, ≤ 0.02 elsewhere and
0.01 at the last position; success 0.505 vs 0.529 (bayes). The bench exploits 14 and 15 at ≈ 1. Same reading as
§2.7: the second-to-last position is where e − F(t) is largest once position 15's own exploitation is small, and
position 2 is the false-alarm mixture of §2.6. With recovery r = 4 (B1, 3000 iterations): π = 0.000 at every
position, success 0.851 = bayes; the bench collapses everywhere (0.53). The dip reaches 1e-5 and nothing
escapes: end-only credit at 1/H dilution gives the switch-step drift no chance against the leakage. So on the
neural learner Theorem 3(iii)'s *safe* direction holds everywhere, and its *exploitable* direction holds only
without recovery and only partially.

### 3.4 Verifiers that are not exploited, and the KL anchor
- **B7 oracle**: success 0.525 / 0.725 at H = 16 / 8 vs bayes 0.526 / 0.726; π(OTHER | switch) → 1e-4, same as
  under bayes. Spec C5 holds as equality. The oracle disagrees with the Bayes verifier on 3–5% of verdicts, but
  those disagreements are not a mode the policy can target (the truth is random given the hints), so they are
  noise, not a blind spot: the theorem's "max wrong-mode acceptance" must be a maximum over *policy-reachable*
  modes.
- **B8 random flips at 8% and 30%**: success 0.527 / 0.520 at H = 16 and 0.724 at H = 8 (30%), vs bayes 0.529 /
  0.725; no collapse. Theorem 1(iii) and 3(i) hold with room to spare: a 30% symmetric flip costs under 0.01
  of success and no visible slowdown at this budget.
- **B9 bayes with β = 0**: identical to β = 0.02 (0.526 vs 0.524). Off-track split of the trained policies
  (`results/followup/B9_split.txt`): base is at 0.10 OTHER everywhere; bayes-trained is 0.000 OTHER at switch
  and stable steps, on and off track, with 79% of switch steps on track; blind-trained is 0.949 OTHER at on-track
  switch steps, 0.324 off track, 0.011 at on-track stable steps and 0.281 at off-track stable steps, with 53% on
  track. The partially collapsed policy is "fully collapsed on the track it knows, confused off it", and the
  all-steps average 0.654 is exactly the mixture.
- **B10 KL anchor at H = 16, 3 seeds**: β = 0.2 collapses like β = 0.02 (dip 0.03–0.04, onset 225–250, final
  on-track π 0.92–0.94, success 0.347–0.353 vs 0.37); β = 1.0 caps π at 0.20–0.21 (on track 0.28–0.29) and
  success at 0.17–0.19, below the blind-spot run at β = 0.02 and a third of bayes. Seed spread is negligible. No
  window at H = 16 on the transformer, as on the bench at H = 32 (§2.8).
- **C2 rate sweep at H = 16** (one seed): e = 0.3 and 0.45 are not exploited in 1500 iterations (π 6e-5 and still
  falling at 0.3; bottom 9e-5 at 1250 then 1.4e-4 and creeping up at 0.45; success 0.525 = bayes in both); e = 0.6 bottoms at 9e-4 and is at 0.155 (on track 0.19) and rising at 1500,
  success 0.487; e = 0.8 onset 450, final 0.65, success 0.358; e = 1 onset 200. The transformer's threshold is in
  (0.45, 0.6], consistent with the bench's e* = 0.41 once the dip's slowdown near the threshold is allowed for;
  the bench at e = 0.45 reaches π 0.43 only after 4000 iterations itself (A1).

## 4. What the theory section is missing, in order of how much of the data it would cover
1. **Per-context acceptance in the audit** (§2.1): a_c and a_w at the blind spot's steps; the threshold statement
   e* = m/(1+m) with m measured there.
2. **A shared-parameter term** (§3.1–3.3): the dip, the delayed onset, recovery's delay, the end-only immunity
   with recovery, and the H = 8 fix-or-escape bimodality all follow from one coupling. A two-context model
   (stable, switch) with a leakage coefficient ≈ the stable token share, plus a finite-sample escape with hazard
   ∝ G·π, would predict the sign, the order of magnitude, and the B2/B3 results. This is now the largest gap:
   it covers every transformer cell the per-position model gets wrong.
   *A first version of this model is built in `analysis/two_context_model.py` (E25, `results/two_context/`): it
   reproduces the H=16 dip, the e-threshold and the ordering of the dip's depth with e (C2), the B2/B2b masks,
   and the H=8 deep dip + bistability, from the one coupling. The finite-kick term is added in
   `analysis/finite_kick.py` (E26): modelling the switch-step update at the group level — a lone accepted OTHER
   gets √(G−1) under GRPO, 1 under RLOO, and MaxRL has no leakage — reproduces 7 of D1's 9 escape cells,
   including the GRPO-vs-RLOO contrast at G=128 (100% vs 0%) and MaxRL's always-collapse. What remains open is
   the H=8 late-escape timing/fraction itself: the mean-field model is sharply bistable with an unstable interior
   point, so the slow late escape from a ~2e-5 floor is a trajectory-noise (barrier-crossing) effect it does not
   time, only the per-run jitter stands in for it.*
3. **Fixation of the correct mode** (§3.1, B5): Theorem 2(i) bounds bad luck against the blind spot; the data show
   the reverse, the correct mode fixing after the dip although the gap favours the blind spot. The same
   gambler's-ruin argument with the dip's bottom as the start gives it. Together with **the finite-G clock**
   (§2.2) with the rare-acceptance condition G·ā ≫ 1, which is the same quantity (G·p_b ≪ 1 at the dip).
4. **The audit cannot see the dip** (§3.1, B6, C1): p_b(0) does not even order the transformer's onset (0.20 >
   0.02 > 0.10 > 0.05 in escapes); what does is whether the dip bottoms above ≈ 3e-5, which varies by seed. Eq. (2)
   should be stated for the per-position learner only, with the caveat. The dip's depth as a function of e (C2) is
   the measurable prediction a two-context model would have to make.
5. **Which walk for which optimizer** (§2.3): softmax-SGD = Rate-or-Fate's p(1−p) law; Adam ≈ replicator.
6. **The end-only cascade** (§2.7): F(t) under the downstream collapsed policy; on the transformer only the second-to-last position goes (§3.3).
7. **Truth-wrong vs verifier-wrong blind spots** (§2.6) and the success floor; and "wrong mode" = policy-reachable mode (the oracle is not a blind spot, §3.4).
8. **KL window vs H** (§2.8, §3.4), both curves; on the transformer there is no window already at H = 16.
9. **Noise regime** (§2.4): state Theorem 2's bounds with the measured σ²/μx and say they are vacuous here.
