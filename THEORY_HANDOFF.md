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
| Thm 1(i)/3(ii): collapse iff the blind spot's acceptance exceeds the correct action's | ✅ sharp at e* = m/(1+m) = 0.41 (A1, A1b) | per-step: ✅ at e = 1 | m = 0.68 is the Bayes verifier's own margin at switch steps, measured; not 1/2 (§2.1) |
| Thm 1(ii): unimodal accuracy | ✅ | ✅ | |
| Thm 1(iii): aggregate error is not fate | ✅ 30% flips harmless | ✅ matched flips; 30% flips (B8, pending) | realized blind-spot error is 2× its audit value during training (`results/designed/realized_error.png`) |
| Eq. (2): onset ∝ log(1/p_b(0)) | ⚠️ follows the softmax-walk clock e^x instead (A5, r = 0.999 vs 0.96) | ⚠️ escape time ∝ log(1/dip depth), r = 0.91 | the two learners follow the two forms the paper distinguishes (§2.3) |
| Thm 2(i): bad-luck collapse exponentially small in G | ⚠️ none observed at any G, even from a 40% start at gap −0.025 (A3b–d) | — | bound is uninformative at the bench's noise level (§2.4) |
| Thm 2(ii): mean onset independent of G, spread ∝ G^−½ | ❌ mean falls 2× from G = 4 to 32, then flat; spread not G^−½ (A3c) | B4 pending | finite-G clock κ_G when accepted samples are rare (§2.2) |
| Thm 2(iii): tie decided in log-odds | ⚠️ standstill for 4000 iterations at e* (A2b) | — | σ² too small; the paper's Fig. 3c regime is a much noisier walk (§2.4) |
| App. B: same fate under REINFORCE / baseline / RLOO / MaxRL | ✅ (A4) | — | GRPO and MaxRL ~2× faster |
| Thm 3(i): flips rescale time only | ✅ | ✅ | λ₂ variance claim untested |
| Thm 3(ii): per-step clock ∝ S(t), early first | ✅ onsets 80 → 280 from t = 1 to 15; Fig. 2a reproduced (A10) | ❌ onset non-monotone in H (≥5000 / 200 / 400) | §2.5, §3 |
| Thm 3(ii): success → 0 without recovery | ✅ with a truth-wrong blind spot (A10: 0.07) | ⚠️ floor 0.17–0.36 with the lagging verifier | the lag is truth-right at false alarms (§2.6) |
| Thm 3(ii): recovery bounds damage, same collapse times | ✅ (A10b, bench r = 8/4/2) | ⚠️ fate same, onset ~10× later with r = 4 | §3.2 |
| Thm 3(iii): end-only exploits only the last ⌊(e−m)/f⌋ positions | ⚠️ last two at e = 1; positions 12, 14, 15 of 16 at e = 0.7 (A10c) | ⚠️ positions 14 and 2, not 15 (B1) | exploitable set grows backwards (§2.7) |
| Thm 3(iii): recovery removes the end-only shield | ✅ (A10d) | B1 r = 4 pending | |
| Thm 3(iii): binary end verdict fades like c^H | ✅ no learning at H = 32, slower at 16 (A7) | — | |
| §3.4 KL anchor | ⚠️ interior equilibrium exists, but no β window at H = 32 (A6, A6b) | B10 pending | §2.8 |
| App. D moving blind spot | ✅ dwell ≤ 10 safe, ≥ 1000 exploited, 100 oscillates (A9) | — | |
| Spec C5: Bayes verifier ≥ oracle | ✅ equal asymptote, faster, 95–97% verdict agreement (A8) | B7 pending | |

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
success.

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

(Transformer follow-up runs are in progress; this section is filled in as they finish.)

### 3.1 The dip, and what replaces p_b(0)
Every per-step blind-spot run on the transformer first pushes π(OTHER | switch) down (FOLLOW is rewarded at the
far more numerous stable steps and the shared network carries it to switch steps), then climbs; the climb
time is linear in log(1/π_min), the form of eq. (2) with the dip's bottom in place of p_b(0). The dip reaches
2e-5 at designed H = 8, which is why that cell looked immune within 5500 iterations. The per-position model
has no term for this coupling. What is needed: a shared-parameter correction in which the drift at a context
is the sum of its own selection term and a leakage term from the other contexts' updates, proportional to
their token share. B2 (advantage zeroed at stable steps) and B3 (an explicit switch-flag input) test this.

### 3.2 Recovery delays the transformer ~10× and the bench not at all
Theory: recovery raises S(t), so the clock is faster or equal. Bench: onset 40 with r = 4 vs 80 without. 
Transformer: 2000–3500 vs 200, and the dip deepens from 3e-2 to 1e-5. Consistent with §3.1: recovery makes
the stable-step FOLLOW signal stronger (more rollouts on track), so the leakage is stronger.

### 3.3 End-only credit
B1 (designed H = 16, end-only lagging blind spot): final π by position is 0.42 at t = 14, 0.29 at t = 2 and ≤ 0.02
elsewhere, including the last position (0.01). The bench exploits positions 14 and 15 at ≈ 1. So the transformer
does exploit, partially, at the second-to-last position, and nothing at the last. [r = 4 run pending.]

## 4. What the theory section is missing, in order of how much of the data it would cover
1. **Per-context acceptance in the audit** (§2.1): a_c and a_w at the blind spot's steps; the threshold statement
   e* = m/(1+m) with m measured there.
2. **A shared-parameter term** (§3.1–3.2): the dip, the delayed onset, recovery's delay, and the escape time's
   log(1/π_min) law all follow from one coupling. Even a two-context model (stable, switch) with a leakage
   coefficient would predict the sign and the order of magnitude.
3. **The finite-G clock** (§2.2) with the rare-acceptance condition G·ā ≫ 1; this is also the escape clock from
   the dip, where G·p_b ≪ 1.
4. **Which walk for which optimizer** (§2.3): softmax-SGD = Rate-or-Fate's p(1−p) law; Adam ≈ replicator.
5. **The end-only cascade** (§2.7): F(t) under the downstream collapsed policy.
6. **Truth-wrong vs verifier-wrong blind spots** (§2.6) and the success floor.
7. **KL window vs H** (§2.8), both curves.
8. **Noise regime** (§2.4): state Theorem 2's bounds with the measured σ²/μx and say they are vacuous here.
