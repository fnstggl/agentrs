# Preregistration: does investigating the training of made-up networks make a better investigator of unfamiliar networks?

Written 2026-12-27 22:53 UTC. Known: development targets (stocks `x` and `q`; keys (0, k), (1, k)). Confirmatory: 12 youths (seeds 1001 to 1012) and an examination (seed 2000) of new targets; none has been generated. **Freeze: see the end.**

**Why.** The brief asks for experiments on real learning, not on simulated outcomes, for transfer to kinds of networks never met, and for the cost of it. Here every experiment is a real training from a fresh start, and every possible experiment was really carried out, so that any investigator can be judged on what it would have seen.

**Problem (`trials.py`).** A target: data, network, number of training rows (64 to 512), steps (100 to 400). An experiment trains one fresh network with one of 256 update rules (normalisation of the gradient, step size, momentum, look-ahead, decay, warm-up, final step, size of the start, averaging) and returns its loss on 256 validation rows. After 0, 1, 2, 4, 8 or 16 experiments the investigator names one rule. Its regret: mean loss of three further fresh networks trained with that rule, on 512 rows nobody used, minus that of the best rule for the target (log units of loss relative to a constant answer).

* Familiar kinds (youth): dense networks on four families of made-up data (a random network, sums of waves, clusters, logic of signs).
* Unfamiliar kinds (examination): dense networks on **real tables** (40 targets), **convolutional** networks on images of digits (24), **recurrent** networks on symbol sequences (24).

**Learner.** Youth: 144 targets, one after the other, 16 experiments on each (2304 trainings; 6% of what there is to know). It estimates how good every rule is and how sure it is of that (`effects`), draws one possible quality for every rule and tries the 16 that look best then (`collect`, Thompson's rule). At the end it fills its thin records and makes a list of rules that complement each other (`portfolio`); on a new target it goes through the list and names the best seen.

**Knowledge given by a person (Claude):** the language of rules, the two-effects model, Thompson's rule, the way to make a list. **Learned:** which rules are good, which complement each other, what to try next.

| Claim | Comparison on unfamiliar kinds, mean regret after 1, 2, 4, 8 experiments | Decision | Development (8 overlapping youths, 24 + 8 + 8 targets) | Expectation |
|---|---|---|---|---|
| experience with made-up problems makes investigations of unfamiliar networks cheaper | best of three without experience (random; a person's list of usual rules; Gaussian process with expected improvement of the choice, fitted to the target) minus `own` | at least 0.05 | 0.09 (tables 0.08, digits 0.24, sequences **-0.04**) | SUPPORTED on average, not for recurrent networks |
| choosing its own experiments teaches it more than random ones | same learner, same number of trainings, chosen at random, minus `own` | at least 0.05 | 0.07 | uncertain |
| the outcomes must be true | outcomes of every target dealt to other rules, minus `own` | at least 0.1 | 0.37 | SUPPORTED |
| it still improves after 48 targets | `own small` (768 trainings) minus `own` | at least 0.02 | 0.07 | uncertain |
| what it learns improves how it investigates | `frozen` (choices from target 49 on by what it knew after 48; learns from all) minus `own` | at least 0.02 | 0.01 | **uncertain, rather UNSUPPORTED** |
| as good as a person's plan for the same number of trainings | `own` minus `elimination` (all rules on three targets, then half dropped after every target down to 16) | equivalence: upper end below 0.05 | 0.04 | uncertain |
| adapting to the outcomes on the target beats its fixed list | `own` minus `own, adapting` (old targets that agree with what was seen count more) | at least 0.02 | 0.02 | uncertain |

**Units and decision.** The three kinds count the same. Both 95% t intervals must agree: over 12 youths, and over 88 targets averaged over youths. SUPPORTED: both above 0 and mean at least the margin. UNSUPPORTED: either below the margin. Else INCONCLUSIVE. Code: `evidence.claim_tryouts`. Refused: another number of trainings, one plan or one youth under two names, different examinations, missing arms, mixed code. The records are recomputed from the stored outcomes by an independent reader.

**Reported without a test:** every kind by itself, familiar kinds, regret after 0 and 16 experiments, `everything` (all 36864 outcomes: ceiling for a list), `elimination small`, cost: trainings per target with the youth spread over N targets.

**What failed in development and is not in the design.** (1) A learned joint Gaussian belief over the outcomes of all 256 rules (mean and covariance, 33 thousand numbers) choosing each experiment by its expected use: worse than a fixed list made from the same records (regret after four experiments 0.21 to 0.33 against 0.07 to 0.09 with all outcomes known). (2) The same belief from 16 random rules per target. (3) Learning which properties of a rule matter (one length per property, by likelihood): no better. (4) Investigators whose *lists* choose the next youth's experiments: too narrow, no better than random choices when judged by fresh trainings. A first look on the outcomes shown had suggested otherwise (0.18 and 0.13 against 0.29 and 0.31).

**What a positive result would mean, and what not.** An investigator with experience needs fewer trainings on networks of kinds it never trained, because good rules are good in many places. It would not be a new update rule (the language is a person's), nor show that it understands a target: a list ignores what is special about it. All networks are small.

## Freeze (2026-12-27 22:53 UTC, before any confirmatory target was generated)

Code: export `75e874b92832`, queue `queue_trials.txt`, worker 13. Order: examination, then youth and judgement one after the other. No scores are printed.
