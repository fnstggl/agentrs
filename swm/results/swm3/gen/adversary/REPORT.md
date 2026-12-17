# Adversary: attacks on the THEORY.md syllogism, alternative architectures, free tests (2026-12-17)

Role: adversarial theorist. No model calls and no git. Every number comes from the logged frozen held-out runs
(`calltable.jsonl`, run traces) or the f200r stream trace and final state, re-run in the sandbox where needed.
Scripts: `swm/experiments/swm3/gen/adversary/a*.py`. Count-only outputs: `swm/results/swm3/gen/adversary/a*.json`.
The unit of inference is the family (24). Intervals are 95% family-clustered percentile bootstraps (4,000 draws).
"Pooled" means sum over calls / sum over calls with family resampling. **Everything here is exploratory.** None of it
was pre-registered.

Definitions. *Right* = the test output is right, whatever the program does on the examples. *Correct* = right and
consistent with the final examples. *Abstention* = a program of at most 3 lines that returns the input unchanged and
scores 0 on every example. The model's reply says so in words, e.g. "Unable to determine the rule with confidence; this
program is a placeholder."

## 0. Headline

1. **The generation-bottleneck premise survives every attack.** In every arm, solved ≈ any proposal right on the test:
   A 31.3% vs 33.3%, B 25.0% vs 25.0%, A_esc 87.5% vs 87.5%. The gap is at most 1 instance in 48. Selection,
   agreement and fallback lose essentially nothing.
2. **Step 6 of the syllogism ("Δ ≈ 0 because I ≈ 0") misdescribes the data.** The experienced memory is *harmful*, not
   inert:
   * B − A mean pair score per call: −5.3 points [−9.9, −1.1]. B is lower in 18 of 24 families.
   * The experienced context raises the proposer's **abstention rate** by +9.2 points [+3.7, +15.5] (12 families up,
     3 down).
   * Context with no experience in it at all (R_gen) also lowers P(correct) per call: −1.24 [−2.17, −0.42].

   So the prompt channel has a *content-independent cost* κ > 0. Transfer through it needs gain(I) > κ, not merely
   I > 0.
3. **C2 ("process-level overlap is guaranteed") is false for the statistics a learner would store.** The process is the
   same; its statistics are not.
   * P(correct | a non-fallback submission): stream first encounters 25/28 = 0.89, held-out A_esc 20/36 = 0.56,
     held-out A 13/33 = 0.39.
   * Unanimous solve after the first wave: 29% of stream first encounters vs 0% (A_esc) and 2% (A).

   Process statistics are functionals of (process × task distribution).
4. **The invariance–leverage dilemma.** What I measured either transfers but cannot discriminate, or discriminates but
   does not transfer:
   * Symmetry-equivariance rates are almost identical in stream and held-out families: rot90 0.44 vs 0.45, flips
     0.48–0.56 vs 0.50, colour permutation 0.28 vs 0.27. But they do not separate right from wrong programs
     (within-family AUC 0.58 [0.47, 0.69]).
   * Abstention persistence (P(abstain again | abstained) = 0.71) is a property of the proposer, but it only occurs
     where nothing is reachable.
   * The statistics that would steer selection (P(correct | consistent), agreement) shift by about 2× in odds.
5. **The pre-registered criteria are partly unreachable, and the test is under-powered.**
   * "≥ 25% less charge at equal solve" cannot be reached here. Unsolved instances cost the whole budget, and solved
     ones already cost ≈ 3.4 of 16 units (2.7 examples + 0.67 wrong answers). At A's solve rate the floor is ≈ 72%
     budget used vs the observed 75.4%, so at most about 4.5% less is possible.
   * With 24 families, the minimum detectable effect at 80% power is 23 solve points or 2.2 points of per-call
     P(correct), which roughly doubles the base rate. A real +10-point effect needs about 125 families.
6. **13 of 24 families have zero right outputs in about 194 Haiku calls each, across all 5 Haiku arms** (pooled
   p < ≈1.5%). No prompt-level or process-level change moved any of them. Opus (0% abstention) solves most of them. At
   the Haiku level the rule is outside the reachable support of the generator for more than half the families.
7. **Five radical architectures tested for free. Four are killed, one gives an untested lead:**
   * learned-invariance evidence: killed;
   * abstention-aware search (restart instead of repair, or forcing a guess): killed for solve rate;
   * wrong submissions as designed experiments: killed by its ceiling;
   * self-play curriculum: killed by the same distribution shift as point 3;
   * the one live lead is counterexample-guided restarts on the third example, "evidence-first": 14.7% right per call
     (5/34), the highest Haiku rate in the logs. It is confounded and untested as a policy.

## 1. Theory: what is and is not generalisable here

Notation as in THEORY.md:
* f is a family, D its examples (n = 2–3), x* the test input.
* q(h | D, C) is the proposer, and B ≈ 19 is the number of calls per instance.
* p_f(C) = P(h(x*) = f(x*)) per call.
* M is the memory. It acts only through the context C (the namespace and initial members were measured inert).

**A1 (measured, survives attack): selection is saturated.** Solved ≈ P(∃ call with a right output) in every arm (point
1 of the headline). Therefore

    Δsolve(M) ≈ E_f[(1 − (1 − p_f(C_M))^B) − (1 − (1 − p_f(C_0))^B)],

so only p_f matters for solve rate, and selection can only move charge.

**A2 (structural): charge at equal solve has a floor.** charge ≥ (1 − solve) · 16 + solve · (examples needed). At A's
operating point the floor is within about 4.5% of the observed charge. → No mechanism that leaves solve unchanged can
meet the "25% less charge" criterion on these families. In the escalation arms the floor is similarly about 25% below
A_esc's charge: that requires zero wrong answers and only two examples per solved instance.

**A3 (measured): the context channel has a negative intercept.** Write p_f(C_M) = p_f(C_0) + g_f(I_M) − κ_f(C_M), where
κ is the cost of the context itself. Measured per call, against A:

| arm | content | P(correct) vs A | abstention vs A | P(right \| attempt) vs A |
|---|---|---|---|---|
| R_gen | no experience | −1.24 [−2.17, −0.42] | | −1.95 [−3.54, −0.55] |
| R_exp | experience-derived readings | −1.34 [−2.64, −0.38] | | −1.84 [−3.46, −0.51] |
| B | full experienced memory | −0.94 [−2.59, +0.52] | +9.2 [+3.7, +15.5] | |
| B_noR3 | B without related programs | | +5.3 [+0.9, +10.7] | |

So κ > 0 for every context tried, and it acts through two routes:
* the proposer abstains more (B, B_noR3);
* prescribed readings mislead the attempts it does make (R arms).

Mediation by reply length explains about half of B's deficit. Within family, round-1 and length strata: B − A on
P(correct) shrinks from −0.94 to −0.46, and on mean pair score from −5.3 to −3.0. B's replies are 16% shorter (3,564 vs
4,255 completion tokens), and 32% vs 22% of B vs A replies are abstentions. This is exploratory and length may be a
mediator or a marker.

**A4 (measured): process statistics shift with the task distribution.** A stored process statistic ŝ = E_{T_train}[s(f)]
is a property of (proposer, verifier, protocol) *and* of T_train. Stream first encounters are easy:
* P(correct | consistent submission) is 0.89 on the stream vs 0.39–0.56 on the held-out families;
* the stream gives about 3 labelled wrong submissions in 28 first encounters.

A selection prior or search allocation calibrated on the stream is therefore miscalibrated on T_test, and almost
unlabelled for the negative class.

**Conclusion (the adversary's syllogism).**
1. Δ > 0 requires a statistic s learned from experience that is both
   * (i) invariant, s(T_train) ≈ s(T_test), and
   * (ii) leveraged: it changes p_f, or the order of submissions, on T_test families by more than the cost of the
     channel it acts through.
2. Measured candidates fail one of the two:
   * content statistics (programs, schemas, helpers) fail (i): coverage 0/24, 0/(22 × 24) cross-explanations;
   * calibrated process statistics fail (i): 2× shift in odds;
   * distribution statistics (symmetry rates) and conditional process facts (abstention persistence) pass (i) and fail
     (ii).
3. Everything acting through the prompt also pays κ > 0.
4. → On these families with Haiku, experience can be expected to transfer only through *ordinal, sign-invariant*
   process facts. "Policy X ≻ policy Y" is such a fact: it survives a magnitude shift. They must act *outside* the
   proposer's prompt (allocation, evidence acquisition, routing), and they are bounded by p_f ≈ 0 in 13/24 families.
5. The large lever, a different generator (Opus), is model capacity, not memory.

**What this changes in THEORY.md.**
* Premise 4 ("(b) and (d) are already in θ") is not shown by "helpers never called". The data show the proposer is
  *perturbed* by context, not that it ignores it.
* C2 must be weakened from "guaranteed overlap" to "overlap of the *ordinal* process structure". Calibrated process
  probabilities do not overlap.

## 2. Attacks on the syllogism: what was tested

| attack | test (script) | result | verdict |
|---|---|---|---|
| (a1) does the agreement rule, waiting on lone programs, or the fallback discard right programs? | any-right vs solved per arm (a1) | at most 1 instance of 48 per arm. Fallback already submits the near-miss right outputs: 2–4 solves per arm come from inconsistent programs. 30% of right outputs come from inconsistent programs: A p_right 3.25% vs p_correct 2.28% | premise **survives** |
| (a2) "useless" vs "harmful" | B − A continuous pair score (a4, a7) | −5.3 [−9.9, −1.1], 18/24 families lower; abstention +9.2 [+3.7, +15.5] | premise 6 **refuted as stated**: harmful, so the channel has leverage and a negative intercept |
| (a3) are B's wins and losses concentrated in specific families? | per-family (a7) | 2 wins (pair score +0.11, −0.04), 4 losses (−0.07 to −0.22). The harm is broad, not concentrated | broad perturbation, not family-specific misinformation |
| (a4) Phase-1 confounds: truncation, token limits, call ceiling | a1 | max_tokens finish A 2.4% vs B 1.6%; calls per instance 19.2 vs 19.6; no-program 1.8% vs 1.3%. **Reply length**: B 16% shorter. Within strata of length, round and family, B − A on P(correct) shrinks from −0.94 to −0.46 [−1.58, +0.55] | truncation and the call ceiling are not confounds. Length/abstention is a *mechanism* of the harm |
| (a5) is process overlap guaranteed (C2)? | stream first encounters vs held-out (a5) | P(correct \| non-fallback submit) 0.89 vs 0.56 vs 0.39; first submission correct 0.89 vs 0.38 vs 0.21; unanimous at wave 1 29% vs 0% vs 2% | C2 **refuted** for calibrated statistics |
| (a6) can the held-out test show transfer at all? | power (a7), ambiguity (a7) | see the power and ambiguity notes below the table | the test resolves only near-doubling of p. The pre-registered +10-point bar is about half the solve MDE |

Power, from (a6):
* Paired SD of the family-level solve difference is 0.40, so the MDE at 24 families is 23 points; +10 points needs about
  125 families.
* Per-call P(correct): SD 0.039, MDE 2.2 points on a base of 2.9%.
* The two A replicates disagree on solve in 3 of 24 families.

Ambiguity, from (a6): with 2 examples, 64% of instances that have a consistent program have more than one distinct
consistent output. The modal consistent output is right in 24% of them; with 3 examples, 42%.

## 3. Alternative architectures and their free kill tests

Each candidate is a subclass of `EnsembleCarcLearner` that acts only when no stored program of the task is live (the
recurring branch is untouched).

### R1. Learned-invariance evidence (augmented examples as synthetic counterexamples)

* **Mechanism.** From experience, learn which symmetries g (7 rotations/flips, colour permutations of 1–9) preserve
  rules. On a new family, check h(g x_i) = g y_i:
  * as extra verification, to reject consistent-but-wrong programs;
  * as repair evidence, which acts like a third example.
* **Free test (a6).** 461 distinct consistent programs over 23 families from all arms, re-run on the augmented
  examples.
* **Results.**
  * The prior transfers: stream vs D24 equivariance rates agree to within ±0.13 for every g.
  * It does not discriminate. Within-family AUC (correct vs consistent-wrong, 16 families with both):
    * stream-weighted: 0.577 [0.474, 0.688];
    * geometric only: 0.569 [0.466, 0.681];
    * 11 of 16 families tie exactly (correct and wrong readings share the same symmetries).
  * As a hard check on programs consistent with 2 examples:
    * all symmetries: rejects 0.98 of the wrong ones but 1.00 of the right ones;
    * only the symmetries with a stream rate ≥ 0.5: 0.90 vs 0.86.
  * For comparison, the real third example rejects 0.62 [0.36, 0.85] of wrong and 0.23 of right programs.
* **Verdict: killed.** A distribution statistic that transfers without leverage (the dilemma, side (ii)).

### R2. Abstention-aware search (a model of the proposer's systematic failure)

* **Finding (new).** 24% of all Haiku proposals are explicit abstentions (A 20.4% [8.7, 34.4], B 29.3%; Opus 0 of
  63).
  * Abstention persists: after an abstention, the next reply in the same conversation abstains 71% of the time and is
    right 0.30% of the time. After an attempt the figures are 7.9% and 2.94%; on a fresh round-1 call, 25% and 1.44%.
  * 1,001 calls (21% of Haiku calls) continue abstained conversations.
* **Mechanism.** Treat an abstained conversation as dead and restart it (or re-prompt it to write its best guess),
  learning the persistence statistic from experience.
* **Free test (a10, within-family counterfactual).** Replace each after-abstention call with the same family's
  round-1 rate. Result: −1.6 right outputs over 4,663 calls (−0.007 per instance).
  * Abstention is concentrated in families where round-1 P(right) = 0: instances with more than 50% abstentions are
    solved 4.1%, others 30.9%.
  * Replacing abstentions by attempts at the family's own attempt rate moves modelled solve from 0.297 to 0.303 (A).
* **Verdict: killed for solve rate.** It is a symptom of unreachability, not a waste of reachable calls.
* **What survives.** Abstention is a free, process-invariant *diagnostic*: P(solve) is 0.04 when more than half the
  calls abstain. Use it for routing (escalate as soon as the first wave abstains), and as a monitor of the harm an
  experienced context does (B +9.2 points). It is useful only with a stronger generator to route to.

### R3. Wrong submissions as designed experiments

* **Mechanism.** Choose which consistent output to submit so as to maximise information about the rule.
* **Free test (a1, a7).** Any-right − solved is at most 1 instance per arm. Wrong submissions before the first right
  one in solved instances: A 0.67, B 1.33 (of 16 units).
  * A submission whose probability of being right is p yields at most H(p) bits; that is 0.47 bits at p = 0.1.
  * The third real example rejects 62% of wrong readings.
* **Verdict: killed by its ceiling.** Saving ≤ 0.67 units per solved instance is ≈ 1.3% of budget at A's solve rate.

### R4. Self-play curriculum (practice on tasks generated from verified programs)

* **Kill argument (a5, and existing coverage).** Self-generated tasks inherit T_train's statistics: easy, with
  P(correct | consistent) 0.89. Their process statistics are therefore miscalibrated for T_test, as in A4.
  * Content coverage is 0/24, with 0/(22 × 24) cross-explanations among the stream families.
  * The only statistic I found that transfers (symmetry rates) has no leverage.
* **Not run:** a direct test of whether *compositions* of stored programs explain any D24 family. Protocol: 25 × 25
  compositions on D24 examples, pair score; about 15 sandbox minutes.
* **Verdict:** very unlikely (P ≈ 0.03).

### R5. Evidence-first counterexample loop (CEGIS on the third example): the only live lead

* **Finding (a11, a12, exploratory).** Fresh-conversation (round-1) replies:
  * with 2 examples available: right 1.0% (12/1,200);
  * with 3 examples, seeded with an earlier program that reproduced 2 examples and now fails the third (shown with
    its cell diff): right **14.7% (5/34)**, the highest Haiku per-call rate in the logs;
  * with 3 examples and the "answers judged WRONG" note: 7.7% (1/13);
  * within family (10 families), n = 3 vs n = 2: +13.4 points [+1.6, +27.2], 4 up / 1 down; abstention −13.0
    [−29.4, −0.4].
* **Confounds.** No plain fresh call ever had 3 examples. The n = 3 calls are selected: they arise only where Haiku
  already found a reading consistent with 2 examples, which marks an easier family.
* **Mechanism.** On the unfamiliar branch:
  * the moment any program is consistent with the available examples and another demonstration can be bought, buy it
    at once;
  * repair *all* slots against it, instead of waiting two lone waves (about 10 calls) for agreement that almost never
    comes (unanimous submissions are 4 of 48 instances in A).

  The learned element is ordinal: on its own stream the learner measures that a CEGIS restart beats waiting a lone
  wave, which survives magnitude shift. It is charge-neutral: the third example is bought in most instances anyway
  (2.71 per instance).
* **Verdict:** live but weak. It acts only where a consistent-on-2 program exists (67 of 240 Haiku instances); it
  cannot touch the 13 dead families.

### R6. Two-stage falsifiable description (natural-language reading checked before code)

* **Not testable for free.** The relevant evidence is that the proposer's failure is *perceptual*: in abstentions it
  says it cannot determine the rule. A two-stage format does not widen the support.
* P ≈ 0.04.

## 4. Ranking of all candidate directions

Probability that each yields a real transfer effect on these families: ≥ +10 points solve, or ≥ 25% less charge at
equal solve. Haiku-only unless stated.

| rank | direction | P(real effect) | why |
|---|---|---|---|
| 1 | evidence-first CEGIS + abstention triage (R5 + R2 diagnostic; overlaps the search/evidence self-model) | 0.08 | the only lever with a large measured per-call rate (14.7%), but confounded and restricted to the 11 reachable families. Modelled ceiling: doubling p in reachable families gives about +9 points |
| 2 | search/evidence self-model (restart vs repair, diversity) | 0.07 | abstention persistence says repairs of dead conversations are wasted, but the within-family counterfactual is ≈ 0. Mode collapse is real: 49% of proposals give the modal wrong output, and two independent round-1 replies coincide 37% of the time. Most of it is abstention, though (47% of modal wrong outputs are the unchanged input) |
| 3 | experience in the strong proposer's context, with escalation | 0.05 for ≥ +10 (the ceiling is 12.5 points above A_esc's 87.5%); about 0.15 for a real but smaller first-reply effect | Opus uses context and never abstains (+8.3 [−4.2, +22.9] first reply). The charge criterion is near its floor |
| 4 | learned selection (Occam) prior | 0.03 | selection is saturated (A1). The charge criterion is unreachable (A2). Stream labels are 89% positive and its calibration shifts (A4). It may cut wrong submissions by ≈ 0.5 units per solved instance |
| 5 | primitive/content library (DreamCoder-style) | 0.03 | coverage 0/24, cross-explanations 0/528, helpers never called. Any prompt route pays κ > 0 |
| 6 | self-play curriculum | 0.03 | inherits T_train's process statistics; no coverage |
| 7 | two-stage natural-language description | 0.04 | untested; the failure is perceptual |
| 8 | learned-invariance evidence | 0.02 | killed (AUC 0.58; 86–100% false rejection) |
| 9 | wrong submissions as designed experiments | 0.01 | killed by its ceiling (≤ 1.3% of budget) |

Any direction that puts memory into the Haiku prompt starts at a measured deficit: abstention +5 to +9 points, P(correct)
−1 point. It should be gated, shown only when it raises this family's consistency rate online.

## 5. The single most promising candidate and its minimal paid validation

**`EvidenceFirstLearner(EnsembleCarcLearner)`.** On a task with no live stored member, and with no memory text in the
Haiku prompt:
* (i) when ≥ 1 program is consistent with the examples and a demonstration is purchasable, buy it immediately (no lone
  waves);
* (ii) every non-live slot restarts with the best consistent-on-old-examples program and its cell diff on the new
  example (the a12 condition);
* (iii) an abstained conversation is restarted, not repaired;
* (iv) when escalation is available, escalate as soon as at least 3 of the 5 first-wave replies abstain.

Experience sets only ordinal switches, each on only if the learner's own stream shows the ordering.

* **Expected effect.**
  * Solve: +3 to +6 points (Haiku-only), not +10.
  * Per-call P(right): +0.5 to +1.0 points, i.e. 1.2–1.4× A, mostly through fewer wasted lone-wave and
    abstained-repair calls.
  * Calls to first right submission: 20–35% fewer.
  * Charge: within ±3% (it is at its floor).
  * With escalation: same solve, Haiku calls on escalated instances −30%.
* **Minimal validation.** Arms A and EF, Haiku only, D24 × 2 replicates = 96 instances ≈ 4.3 USD at 0.045 USD per
  instance. Primary: per-call P(right), with the family-clustered bootstrap.
  * D24 does not resolve less than ≈ 2.2 points. If D24 is positive in direction, follow with V24 (another 4.3 USD).
  * A solve-rate claim of +10 needs about 125 families (≈ 11 USD for two arms × 125 × 1 replicate).
* **Falsified if any of these holds:**
  * EF − A per-call P(right) ≤ 0 on D24 ∪ V24 with the interval excluding +0.5;
  * the CEGIS-seeded restarts in EF are right less than 5% of the time, against 14.7% observed under selection;
  * EF lowers P(right) in the 11 reachable families.

## 6. What would make me wrong

* **Selection bias in the R5 rate.** If the 14.7% CEGIS rate is entirely due to easier families, EF ≈ A. The
  falsifier above checks this directly.
* **A different context helps after all.** If some form of context (e.g. a short ordinal process hint, or knowledge
  shown only after an abstention) *lowers* abstention, then κ is not intrinsic to the prompt channel and A3
  over-generalises from five arms that were all additive. With the same model, a prompt-only arm with "always write
  your best guess" would test this for about 4 USD.
* **The calibration shift is driven by stream escalation.** The A5 comparison uses stream first encounters, which ran
  *with* escalation. If held-out families resembled stream families more under a matched Haiku-only stream, the 2×
  odds shift would shrink. The A_esc comparison, also with escalation, makes this unlikely but not impossible.
* **Larger or more diverse experience.** The dilemma is measured for 25 ARC-GEN families. A stream whose families
  include ARC-AGI-2-like hard families would populate the negative class and the abstention regime. Process
  statistics could then become invariant: the shift is between distributions, not intrinsic.
* **The abstention measure.** Classified by program shape (≤ 3 lines, returns the input, scores 0). Spot checks of
  replies confirm explicit abstentions, but some may be honest identity guesses. No family has an example whose output
  equals its input, so an identity output is never right here.
* **Composition coverage (R4) was not run.** A positive result would reopen content-level transfer.

Unresolved because of time: the R4 composition test.

**Added check (a13): B's extra abstentions are costly.**
* In the 11 *reachable* families (some Haiku arm produced a right output), B − A abstention is **+10.7 points
  [+4.0, +18.5]**: more than double A's 7.7% in those families.
* In the 13 dead families it is +7.9 [0.0, +17.5], on A's 30.1%.

So the experienced context makes the proposer give up on families it can solve. This is the strongest single piece of
evidence that memory acts on the generator as a harmful *process perturbation*, rather than as zero information. Two
further points follow:
* the obvious first fix for any memory-in-prompt design is a learned gate: show memory only where it does not raise
  abstention;
* attack (a2) is confirmed.

## Cross-examination (coordinator round 2; free, about 25 minutes)

New scripts: `a14_reach.py`, `a15_xexam.py`, `a16_early.py`, `a17_climb.py`. Their outputs are the matching `.json`
files. All results are exploratory.

### 1. Attacks on the other two reports

**search_selfmodel.**
* *"Repairs of programs that reproduced ≥ 1 example are good; zero-pass repairs are as bad as fresh."*
  * Attack: the effect could just be selection of easier families.
  * Test (a15): compare within family.
  * Result: **it survives.** Repair after a partial pass minus fresh is +6.5 points [+2.8, +10.1] (14 families; 9 up,
    2 down). Pooled rates: partial-pass repair 6.4% (56/870), fresh 1.5% (10/671), zero-pass repair 1.1% (34/3,053).
  * About half of the raw gap *is* family selection: fresh calls standardised to the family mix of the repairs are
    right 3.1%, not 1.5%. The causal part is about ×2, not ×8.
* *The simulator's "buy all before wave 1, +2.2 under an optimistic assumption".* This is the report's weakest point,
  and no free test can repair it.
  * The logs contain **0** plain fresh calls with 3 examples (a12). Every fresh n = 3 call was seeded with a refuted old
    program or a "judged WRONG" note.
  * So the effect of upfront evidence on fresh proposals is not identified from the logs. Any number for it is an
    assumption.
  * Its conclusion still stands, for the reason in section 2: the ceiling is set by reachability, not by allocation.

**hypothesis_prior.**
* *"Selection is not a lever."* Consistent with my A1: solved ≈ any-right.
* *EarlyVerdict's static +1 to +4.* Its weakest point is that it ignores dynamics: an early wrong verdict triggers a
  purchase and frees calls for counterexample-guided repair.
  * Test (a16). The first lone consistent program appears at call ≈ 10; the lone answer is submitted at call ≈ 18.
  * When that first lone answer is wrong, early submission frees 5.5 (A) to 8.5 (B) calls.
  * Valuing those freed calls at the partial-repair rate (6.4%, an optimistic bound) gives extra solves of **A +1.2
    points**, B +5.1, B_noR3 +2.6, R_exp +2.8, R_gen +3.7. Arm A has only 2 wrong first-lone answers in 48 instances.
  * So the dynamic effect does not rescue it: about +1 point for a fresh learner.
  * This also **lowers my own R5 estimate** from +3–6 to +1–3 points. EarlyVerdict and my evidence-first CEGIS are the
    same lever.
* Its "longer is right within an instance" finding is consistent with section 2 below: the hard rules need longer
  programs. I did not test it separately for confounding by round or example count.

### 2. Why experience does not transfer here: the strongest defensible statement

**R1 (all three reports agree): selection is saturated.** Solved ≈ P(some call is right). Only the per-call
probability p_f can move solve rate.

**R2: unreachability is a generator property, not an evidence property.**
* 13 of 24 families produced **0** right Haiku outputs in about 194 calls each, across 5 Haiku-only arms, all
  contexts, and repairs with cell diffs.
* Opus solves 11 of those 13, typically in 1–2 replies. In 4 of them it does so with only the 2 examples Haiku had.
* Haiku never gets one right even with Opus present in the escalation arms (0 right in those 13).
* So the evidence suffices and the stronger generator reaches the rule; Haiku does not.

**R3 (new, a14 and a15): what separates them is description length, not missing primitives.**
* In the dead families, Opus's right programs are **1.2–9.1× the median size of Haiku's attempts** (median 3.6×):
  * Opus: median 358–2,033 AST nodes per family; median of the family medians about 1,030;
  * Haiku attempts: median 67–562 nodes;
  * 0–3% of Haiku attempts are even as large as Opus's right program.
* This is not Opus verbosity. In reachable families, Opus's and Haiku's right programs are the same size: median-chars
  ratio 0.86, range 0.74–1.02, one outlier at 3.5.
* Haiku's own right programs (reachable families) have median 567 nodes and p90 960. The dead families' rules sit
  around and beyond Haiku's p90 one-shot length.
* Opus mostly calls operations Haiku also writes. Called names in Opus's right programs that appear in no Haiku program
  of any dead family: 0–5 per family, median 1. The deficit is *composition depth*: how much correct structure one
  reply must produce at once.

**R4: Haiku gets partway, but the partial signal is weak.**
* In the dead families, 45% of conversations raise their example score over the repair rounds.
* Best example scores per family range 0.23–1.0. Two families have consistent-but-wrong readings, and one has a test
  score of 0.97.
* None reaches a right output.
* In reachable families, an inconsistent reply scoring ≥ 0.5 on the examples predicts a later right reply in the same
  conversation only weakly: +7.3 points [−0.7, +14.8] within family.

**R5: memory reaches the generator only through the prompt.**
* What was stored either does not apply or does not shorten anything:
  * whole-family programs and schemas explain 0/24;
  * helpers are never called (0/926);
  * no stored item is a sub-program of the long compositions these families need.
* The prompt channel carries a measured cost κ > 0 (more abstention, shorter replies).
* Process statistics learned on the easy stream families are miscalibrated for the held-out families (A4).

**Conclusion.** Experience does not transfer because the binding constraint on unfamiliar families is the proposer's
*reachable description length*:
* for more than half the families the rule needs a program about 3–4× longer than anything Haiku writes;
* no stored item makes that program shorter (no applicable abstraction) or lets it be built in pieces (no decomposition
  in the protocol);
* process policies only redistribute calls inside the 11 reachable families.

Bounds on process policies:
* the headroom inside reachable families is about 15 points: A solves 15 of 22 reachable instances;
* calibrated simulators and my counterfactuals capture only +1 to +4 of it (re-allocation ceiling 29.2% vs 25.4%;
  EarlyVerdict with CEGIS +1.2 for A).

**What could make an experienced Haiku-level learner better on unfamiliar families.** Only something that lowers the
description length Haiku must produce in one reply. Two forms:
1. **Decomposition / incremental program growth.**
   * Keep a beam of partial programs ranked by example pair score. Ask Haiku for short verified extensions (one
     sub-goal per reply), not a whole program.
   * Free evidence:
     * repair after a partial pass is about 2× fresh within family;
     * 45% of dead-family conversations improve their example score;
     * the hill-climbing signal is weak (+7.3, n.s.).
   * Experience would supply two things:
     * (a) the ordinal process facts: which score gains predict success; extend rather than restart;
     * (b) verified sub-steps reusable as callable code, only if it is called. Helpers so far: 0 calls.
2. **A library whose abstractions shorten the long programs.** Here this means sub-programs of the *Opus* solutions,
   not of the stream's. The stream's 25 families explain 0 of these, so this needs a different or larger experience
   distribution.
   * Free test, not run: compress the 11 Opus right programs with the stream's helpers and with each other.

Everything else only moves calls inside the 11 reachable families.

### 3. Revised ranking

Same criterion as section 4: ≥ +10 solve points, or ≥ 25% less charge at equal solve, Haiku-only.

| rank | direction | P | change and reason |
|---|---|---|---|
| 1 | incremental program growth / decomposition (beam of partial programs, short verified extensions) | 0.10 | **new; the only direction aimed at the measured constraint.** Untested as a policy. The partial-repair ×2 effect is real; the score signal is weak; two dead families' partial readings are wrong readings |
| 2 | EarlyVerdict + evidence-first CEGIS (merges my R5 and hypothesis_prior's proposal) | 0.04 | down from 0.08. Dynamic value is +1.2 points for a fresh learner |
| 3 | experience in the strong proposer's context / escalation | 0.05 | unchanged. Capacity, not memory; ceiling 12.5 points |
| 4 | search/allocation self-model | 0.03 | down from 0.07. The calibrated simulator's ceiling is +3.8; fresh n = 3 is unidentified |
| 5 | library learning | 0.03 | unchanged, but conditional: about 0.10 if the experience contained the long compositions these families need. The stream does not |
| 6 | learned selection prior | 0.02 | down. Only 25 of 155 decision points are mixed; leave-family-out AUC 0.50–0.56 |
| 7 | self-play curriculum | 0.02 | |
| 8 | learned-invariance evidence | 0.01 | |
| 9 | wrong submissions as designed experiments | 0.01 | |

**Cheapest next free test.** Do the 11 Opus right programs share sub-trees with each other, or with the stream's
programs? If they share nothing, rank 5 drops to about 0.01, and a Haiku-level learner can be helped on these families
only by decomposition, not by memory.
