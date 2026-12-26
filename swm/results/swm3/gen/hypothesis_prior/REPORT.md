# hypothesis_prior: can a learned prior over hypotheses make SWM generalise? (swarm lens 2026-12-17)

Free, offline, experimenter-only analyses of the 48 frozen held-out runs (calltable + calls/trace logs) and the f200r
stream state. No model calls, no git. Code: `experiments/swm3/gen/hypothesis_prior/` (features.py, threads.py,
contexts.py, rank_lofo.py, decisions.py, sim.py, mixed_dp.py, lofo_logit.py, singles.py, stream_labels.py,
confound.py). Count-only outputs: the JSON files beside this report. Unit of inference: the family (ordinals).
Everything below is EXPLORATORY (no pre-registration).

## 0. Two measurement corrections that change the picture

1. **`conv` in calltable.jsonl is not a conversation id.** It hashes the first user message. `_first_message`
   rotates the examples by slot and then reverses them for odd slots. With 2 examples the two steps cancel, so
   **all 5 slots receive byte-identical first messages** (round-1 calls with 2 examples shown: 1,440 calls but only
   672 distinct first messages over 288 instances; within one wave they are identical). I rebuilt the real threads
   from calls.jsonl (`threads.py`: parent = the call whose messages + reply prefix this call). The result is consistent
   with the round counter on 5,386 of 5,386 calls (1,533 threads). Any agreement or "distinct conversation" statistic
   built on `conv` is wrong. Incidental process finding: with 2 examples, prompt-order diversity is zero, and only
   2 orders exist anyway.
2. **"Consistent program pools" are not decision problems.** Pairing right and wrong consistent programs of the same
   instance mixes in pairs where the wrong answer had already been refuted (submitted, judged WRONG) before the right
   program was written. I therefore rebuilt the logged learner's real decision points (`decisions.py`). Each is a
   non-fallback submission of the Haiku-only arms. Its live set is each thread's latest program before it, consistent
   with the examples bought by then, minus answers already judged wrong. This matches the trace's live/groups counts at
   148 of 155 submissions, and the reconstructed submitted answer matches the logged verdict 143 of 151 times.

## 1. Theory (formal)

* A1 (exact verifier): P(D | h) ∈ {0, 1}. Among consistent h, the posterior is the prior renormalised.
* A2 (sampled candidates): the learner chooses among SAMPLES from the generator q(h | D, C), not over a hypothesis
  space. The selection-relevant prior is therefore R(φ) = P(h(x*) = f(x*) | V(h, D) = 1, φ(h); q, T). It is a property
  of generator × task distribution, i.e. process knowledge (THEORY level c), and it is family-invariant if anything is.
  The Bayesian-Occam intuition ("prefer short / few literals") is only right if q has no simplicity bias of its own.
* A3 (where selection acts): re-ranking changes an outcome only at a MIXED decision point, where at least one right
  and one wrong consistent answer are live together. At all-right or all-wrong points every ranking submits the same
  verdict.
* A4 (charge): a wrong answer costs 1 only if the instance is eventually solved. An unsolved instance costs 16
  whatever was submitted, and its wrong answers are free and informative (negative constraint, a bought example, a
  "judged WRONG" repair note).
* **Conclusion (bound).** Gain(any selection prior) ≤ P(mixed point) × P(logged choice wrong | mixed) in first-correct,
  and ≤ (re-rankable wrong answers in eventually-solved instances) in charge. Abstention gains nothing in unsolved
  instances (A4) and removes information.
* **Measured (240 Haiku-only instances, 5 arms × 48).** There are 155 decision points: 25 mixed (in 6 families), 97
  all-wrong, 33 all-right. The logged plurality is right at 17 of the 25 mixed points. The **ceiling** is therefore
  +7 first-correct instances of 240 (+2.9 points) and −8 charged wrong answers of 240 (−0.03 units per instance, 0.2%
  of budget). 80 of the 105 wrong submissions were in instances that ended unsolved, where they cost nothing. The
  generator almost never produces a right and a wrong consistent answer at the same time; the selection problem is
  nearly degenerate.
* **What is generalisable in this lens.** Program properties carry no family-invariant information about correctness
  once you control for WHEN the program was written (the evidence it had). The only robust cross-family signal is an
  anti-Occam one: within an instance, longer consistent programs are more often right (AUC 0.69 [0.56, 0.87], 13 of
  15 families up, even within equal example counts). The same holds in the stream (stored programs that later broke
  vs survivors, within task 0.82 [0.69, 0.92], 12 up / 2 down). But this is a sequential artefact: right programs are
  later repairs written after more evidence, and repairs accumulate code. At real simultaneous decision points it
  vanishes (section 3, H-P1). What does transfer is a calibration constant, P(right | a lone consistent answer) ≈ 0.39
  (28 / 71 singles, 13 families), plus the value of the verdict oracle (H-P3). Both are process-level.

## 2. Features and part (a): what predicts "right" among consistent programs?

There are 512 consistent programs (consistent_avail), 126 of them right, in 23 families. They were re-run in the
sandbox on the call-time examples and the test input, plus 7 D4 images and 2 colour permutations of each, about
40 grids per program (38 s in total). Learner-visible features fall into four groups:

* static: length, literals, case splits on constants > 2, example-only dimension literals, grid literals;
* invariance: D4 / colour equivariance on the examples vs on the test input, and the breaks between them;
* test-output sanity: shape relation the examples obey, novel colours, palette relation, change-fraction deviation,
  identity / uniform output, size ratio;
* agreement: threads giving the same answer.

* **Sanity checks have no bite.** Novel colour, palette violation, shape-relation violation, uniform output and
  identity output are all ≈ 0 for consistent-but-wrong programs too. Wrong consistent answers look plausible in
  every simple sense.
* **Univariate pooled AUCs reflect family base rates.** Family 12 alone has 152 wrong consistent programs. Within-
  instance AUCs (`univariate.json`, family-clustered 95% CIs):

| feature | within-instance AUC | CI |
|---|---|---|
| program length | 0.70 | [0.61, 0.84] |
| big literals | 0.34 (fewer is better) | [0.25, 0.55] |
| constant comparisons / case splits | 0.38 | [0.28, 0.55] |
| D4-equivariant on examples | 0.58 | [0.51, 0.76] |
| 3 examples at writing time | 0.73 | [0.62, 0.77] |
| answers seen earlier (a time proxy) | 0.71 | [0.55, 0.79] |

* **Leave-family-out L2 logistic** (`lofo_logit.json`, 239 within-instance pairs):

| model | pooled AUC | CI | within-instance AUC | CI |
|---|---|---|---|---|
| static | 0.50 | [0.38, 0.65] | 0.62 | [0.41, 0.69] |
| + invariance / agreement | 0.54 | [0.42, 0.67] | 0.67 | [0.53, 0.78] |
| + time-of-writing | 0.56 | [0.46, 0.68] | 0.66 | [0.57, 0.78] |

  Across families the prior does not predict correctness. Within instances it partly does, but that is the sequential
  effect (section 1).
* **Length confound** (`length_confound.json`):

| pairs used | AUC | CI | pairs |
|---|---|---|---|
| all | 0.68 | [0.55, 0.83] | 176 |
| same examples at writing | 0.69 | [0.56, 0.87] | 134 |
| + same first-reply/repair status | 0.65 | [0.44, 0.88] | 86 |
| different threads only | 0.66 | [0.51, 0.81] | 153, but only 9 families |

## 3. Hypotheses (each a subclass of EnsembleCarcLearner; recurring branch untouched)

All three act only when no stored member of the task is live (`stored_at_open == 0`), so the known/unanimous path
of recurring tasks is byte-identical.

**H-P1 learned selection prior.** Override the pick in `act`: rank live answer groups by a prior P(right | φ) learned
from verdicts. Offline tests:
* Decision contexts G2/G3 (`rank_lofo.py`): a LOFO conditional logit beats "agreement, then earliest" (wrong answers
  ranked before the right one: 0.54 vs 0.93, diff −0.39 [−0.97, +0.03]; length alone −0.48 [−1.06, −0.05]). The
  baseline itself is worse than random (0.93 vs 0.75), because earliest answers are wrong more often.
* **At the 25 real mixed decision points** (`mixed_decisions.json`), right picks were:

| ranker | right picks of 25 |
|---|---|
| logged plurality | 17 |
| length | 17 |
| agreement | 15 |
| static + agreement | 15 |
| all features | 15 |
| oracle | 25 |

* First-order replay (`decision_replay.json`): no learned prior gains first-correct (−1 to +1 of 83 instances), and
  none reduces wrong answers (+2 to +3).
* Honest labels (only the 151 answers actually submitted: 50 right / 101 wrong) give the same result. The fitted
  weights flip sign versus full labels on length (−1.0 vs −0.3 pooled vs +0.6 conditional), i.e. they are unstable.

**Verdict: refuted.** The ceiling is +2.9 points first-correct and 0.2% of budget, and the learned prior realises
none of it.

**H-P2 abstain-and-derive.** Refuse to submit a lone consistent low-prior program while calls remain, and keep its
slot deriving. Offline (`singles.json`):
* The honest LOFO prior does not separate right from wrong singles: AUC 0.49 [0.31, 0.74], 71 singles, 13 families.
* Wrong singles are submitted with 1.7 calls left on average (18 of 43 with none).
* 80 of 105 wrong answers were free under A4.

**Verdict: refuted.** There is nothing to discriminate on, and abstention mostly forgoes free information.

**H-P3 early verdict (the inversion this lens points to).** P(right | lone consistent) ≈ 0.39 cannot be sharpened by
any learnable property, and a wrong answer is nearly free. So submit a lone consistent answer immediately: no
two-lone-wave wait, and the verdict and the bought counter-example arrive while calls remain. Experience sets the
rule's parameters: the learner's own P(right | lone) and post-verdict yield, which it logs from traces, act as a
level-c self-model. Offline (counterfactual generation not observable; correlational only):
* The lone answer waited 3.9 calls (mean) before submission, so wrong verdicts arrived with 1.7 calls left.
* Calls made AFTER a first wrong verdict are right 7.7% (222 calls), vs 1.0% before it in the same instances and
  1.3% elsewhere.
* That contrast is confounded: the third example is bought at the verdict, and these are later repairs.
* At family level it is 3 up / 2 down of 9 families, concentrated in a few families.
* 11 of the 18 solved-after-a-wrong-answer instances found the right answer only after the verdict.

**Verdict: plausible, unproven, small.**

**H-P4 log labels for a future prior (infrastructure, not a claim).** What a deployable prior would need is cheap
experience:
* Every consistent program at every decision point, with its verdict.
* Every stored member that later breaks on a newly bought example (a free negative). The stream threw these away.
* The stream's verdicts are almost all positive (195 right / 10 wrong non-fallback submits), so a prior learned from
  stream verdicts has about 10 negatives.
* Its ensemble churn gives 37 broken / 76 surviving programs over 25 tasks (`stream_labels.json`), the same
  sequential confound included.

**(d) Generative use.** It saves no calls:
* Verification is free, and a call is spent before its program exists.
* "Don't park a slot on a low-prior consistent program" needs discrimination that is absent (AUC 0.49).
* Telling the proposer "which properties generalise" has no content: sanity properties are never violated, and the
  length signal is an artefact. The earlier readings experiment showed prescriptive prompting hurts.
* Upper bound on calls saved if the oracle ranking ended 7 instances earlier: at most 140 of about 4,600 Haiku calls
  (≤ 3%); a learned prior realises 0.

## 4. Most promising candidate, effect size, minimal validation, falsifier

* **Candidate: H-P3, `EarlyVerdictLearner`.** In `act`, when `stored_at_open == 0`, `len(groups) == 1` and live ≥ 1,
  submit at once (kind "early_single") instead of waiting `lone_waves >= 2`. Everything else is unchanged, the wave
  rule included.
* **Expected effect.** About 18% of instances (43 wrong singles / 240) get roughly 4 calls moved from before to after
  the verdict. At (5% post-verdict − 1% pre-verdict) per call, that is ≈ +0.16 right programs per affected instance,
  or **+1 to +4 points solved** (central +3). The charge cost is ≤ +1 wrong answer in a few eventually-solved
  instances, and with fewer waiting calls USD should drop slightly. This is small: undetectable at 24 families × 2
  replicates on solve rate (replicate noise is 12.5 points).
* **Minimal paid validation.**
  * Arms: A (fresh) vs A + early verdict, Haiku-only, same frozen protocol.
  * Families: D24 + V24 (48 families) × 2 replicates × 2 arms = 192 instances ≈ **8.6 USD** (0.045 / instance).
  * Primary: per-instance P(a right program after the first wrong verdict) and per-call P(correct). Secondary: solve
    rate and charge.
  * The proposal is not experience-specific; to tie it to experience, set its parameter from the stream's own
    traces. Cost: 0 calls.
* **Falsified if:** the early-verdict arm's per-call P(correct) for calls after the first wrong verdict is not above
  the baseline arm's (difference ≤ 0, family-clustered), or solve rate is ≤ A with charge higher.

My overall recommendation for this lens is that a learned hypothesis prior is **not** a lever here. Spend money on
generation or search-allocation candidates instead, and treat H-P3 as a cheap add-on rather than a stand-alone bet.

## 5. What would make me wrong

* With a stronger generator (Opus) or more calls, mixed decision points become common, and a selection prior could
  matter there. I only analysed the Haiku-only arms' decision points.
* The 25 mixed points sit in 6 families (8 in family 16): a real but small prior effect could hide in that noise.
  The interval on "length at real points" is wide.
* The post-verdict 7.7% may be due entirely to the third example or to easy families. If so, H-P3's effect is ≈ 0.
* Features I did not build (a semantic "rule description vs program" agreement, LLM self-assessment, richer
  perturbation tests such as object-level or size changes) might carry invariant signal.
* The decision-point reconstruction is approximate in 7 of 155 points, and the tie-break of the logged plurality is
  modelled as "earliest".
