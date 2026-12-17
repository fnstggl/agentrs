# swm3/transfer: does experience make SWM better at UNFAMILIAR task families? (2026-12-17)

Pre-registration and its three amendments: `PREREG.md` (each written before the runs it governs). Literature:
`LITERATURE.md`. All numbers below are recomputed from the run directories by `experiments/swm3/transfer/analyze.py`
and `proposals.py`; count-only outputs are the JSON files beside this report. Task content (ids, grids, prompts,
replies, programs, states) stays on the container disk.

## 1. Exact original version and configuration (verified)

* `f200_ours` (Continual-ARC `arc2` seed 0, `unifyai/continual-arc@1abf1eb`): code at `40ea97c7`, results commit
  `8ebd1c0d`. The learner, stores, sandbox, Anthropic client and driver are byte-identical between `40ea97c7` and
  `swm3/main` `c72fe4a0` (`git diff`: only the read-only `full_report.py` added). Settings from its `summary.json`:
  `EnsembleCarcLearner`, `claude-haiku-5-5`, K=5, min-agree 3, 20 calls / instance, 16,000 tokens / call, 5 purchased
  examples, 2 first demonstrations, 10 post-hoc calls, 5 parallel calls, default effort (none sent), no effort
  escalation, split rule `buy`, escalation to `claude-opus-5-5` after 2 dry waves, 3 strong calls, 12,000 strong
  tokens, `_fallbacks = False` for both models. This track also refuses any reply served by a model other than the
  one requested (`swm2.carc.budget.GuardedChat`, unit-tested); no substitution occurred.
* **The original `final-state.json` was not reachable**: it lives on the Colima VM of the user's Mac and no computer
  was attached to this cloud session. The same stream was therefore replayed here, same code and command
  (`f200r_ours`, 3.34 USD including post-hoc and consolidation calls: Opus 1.68). It **replicates the headline**: 3.47% budget used / 200 of 200
  solved (original 4.56% / 98.5%), 144 zero-cost re-uses (147), 25 stored ensembles (24) with 76 members (76), 24
  helpers (24), 24 concepts (23), 1,464 knowledge tokens (1,460); 22 Opus calls (18). By exposure (replay | original):
  first 18.5% | 17.3%, 2nd-3rd 2.9% | 2.3%, 4th-6th 0.7% | 2.8%, 7th+ 0.8% | 3.3%. All results below use the REPLAYED
  state; they are about the architecture and configuration, not about the original file.
* Authentic checkpoints were saved during the replay (state before the first action on each new family:
  `snapshots/f00..f24`), never manufactured by deletion.

## 2. Does the existing system generalise? (Phase 1, matched, frozen)

Benchmark held-out test at width 1, every instance from a restored frozen state, state hash checked before every
instance (0 isolation failures in all runs). The ONLY difference between arms is the loaded state. 24 pre-registered
unfamiliar families (ARC-AGI-2 evaluation tasks of the seed-0 held-out test, smoke-slice tasks excluded, hash order),
2 independent replicates per arm, Haiku only (no escalation).

| | A fresh (empty state) | B experienced (f200r final state) | B - A (95% bootstrap over families; sign test) |
|---|---|---|---|
| solved | 31.3% | 25.0% | **-6.3 points [-20.8, +8.3]**; 2 wins / 4 losses / 18 ties, p = 0.69 |
| budget used (feedback) | 75.4% | 81.9% | +1.04 units [-0.77, +2.94] of 16 |
| first submission correct | 20.8% | 14.6% | -6.3 points [-20.8, +6.3] |
| examples bought / wrong answers per instance | 2.71 / 3.67 | 2.81 / 4.33 | |
| Haiku calls per instance (ceiling 20) | 19.2 | 19.6 | +0.4 [-0.2, +1.1] |
| tokens per instance (prompt / completion) | 136k (55k / 82k) | 178k (108k / 70k) | +41k [+32k, +51k] |
| USD per instance | 0.045 | 0.040 | -0.005 |
| P(a proposal reproduces the examples) | 7.7% | 6.0% | -1.7 points [-4.8, +0.8] |
| **P(a proposal is right on the test)** | **2.83%** | **1.76%** | **-1.07 points [-2.87, +0.37]** |
| exact transfer hits / helper calls in replies | 0 / 0 | 0 / 0 of 926 replies | |

Replicate stability: A's two replicates solve 25.0% and 37.5% (same instances: sampling alone moves solve rate by 12.5
points over 24 families), while per-call P(correct) is 2.88% and 2.89% (difference 0.000 [-0.018, +0.016]). Per-call
correctness is therefore the far more sensitive instrument; solve rate stays the pre-registered primary measure.

**Answer: no.** With models, feedback and the 20-call ceiling held constant, the experienced SWM is not better on
unfamiliar families; every point estimate leans negative (none is significant). It uses the same feedback and calls
and about 30% more tokens. ESCALATION ARMS: section 2b.

## 2b. The original configuration (Haiku + Opus escalation), matched

Same 24 families, the f200_ours escalation settings (Opus after 2 dry waves, 3 strong calls, 12,000 tokens), one
replicate per arm; no run had escalation switched off by a cap (`strong_off` null in all 8 parts).

| | A-esc fresh | B-esc experienced | B - A |
|---|---|---|---|
| solved | 87.5% | 91.7% | **+4.2 points [0.0, +12.5]**: 1 win / 0 losses / 23 ties |
| budget used | 31.3% | 27.3% | -0.63 units [-2.0, +0.21] |
| first submission correct | 37.5% | 54.2% | +16.7 points [-8.3, +41.7], 7 wins / 3 losses, p = 0.34 |
| instances escalated | 75% | 88% | +12.5 points [0, +25] |
| Opus calls / USD per instance | 1.42 / 0.124 | 1.21 / 0.134 | |
| total USD per instance | 0.157 | 0.164 | +0.007 [-0.037, +0.053] |
| tokens per instance | 91k | 118k | +27k [+14k, +39k] |
| Haiku P(correct per call) | 2.6% | 1.2% | -1.5 points [-4.3, +0.9] |

**The 86% held-out figure of f200_ours is the strong deriver's, not the memory's:** the FRESH learner with the same
escalation solves 87.5% of these families. Experience adds at most a few points (1 family here). One post hoc signal:
on the 18 families escalated in both arms, Opus's first reply was right 13 of 18 times with the experienced state vs 9
of 18 fresh (per-call +16.7 points [-2.8, +36.1]); tested directly in amendment 4 (section 5).

## 3. Causal contribution of each memory component (Phase 2)

Routes by which experience reaches a new task (`swm2.carc.ablate`, each ablation proven route by route in
`tests/swm2/carc/test_ablate.py`): R1 helpers DEFINED in the program namespace (`_open`: present even under the old
`--no-knowledge`, which is therefore not a complete ablation), R2 concepts and helper signatures in the prompt, R3
related programs retrieved by grid statistics, R4 exact transfer, R5 the same R2/R3 for the escalated proposer.

| route | fired on the 24 families | used | effect |
|---|---|---|---|
| R4 exact transfer | 0 of 48 instances | - | none possible. Also found: even a hit would not skip derivation (one transferred program needs 2 more agreeing members; unit test) |
| R1/R2 helpers | shown in every instance | **0 of 926 replies call any helper** | inert |
| R2 concepts | shown in every instance | (text) | not separable at this sample size |
| R3 related programs | 24 of 24 families (similarity >= 0.5 almost always holds) | 445 of 926 replies copy >= 20% of their lines verbatim (chance level from A: 36 of 446) | copying replies: 0.7% consistent, 0.2% correct; others 10.5%, 2.8%. **But the pre-registered causal test (amendment 2) refutes that R3 causes the deficit:** B without R3: P(correct) 1.85% vs B 1.76% (+0.09 [-1.11, +1.06]), solved 25.0% vs 25.0%; vs A still -0.99 [-2.31, 0.00]. The copying is a symptom of families where nothing works, not a cause. |

Arms C, D, E, F, G, H were not run (amendment 2): B - A shows no positive effect to decompose, each costs about 1 USD
for differences below what 24 families resolve, and the trace measures above already show which routes fire and are
used. The B-noR3 arm was the one causal test the traces called for.

## 4. Bottleneck decomposition (traces of arms A and B)

1. **Hypothesis generation, not selection.** 48 fresh instances: 23 never produced a program consistent with their 2-3
   examples in 20 calls, 10 produced consistent-but-wrong programs, 15 were solved (first correct submission 20.8%).
   Every family where some proposal was correct was solved (any-correct 33% vs solved 31%): the verifier and ensemble
   select well; the proposer rarely proposes the rule (2.8% of calls).
2. **The search explores about 5 readings per instance.** 19 programs per instance come from ~5 independent
   conversations (later calls repair them); they give 7.3 distinct test outputs, the most common taking 48%.
3. **Under-determination.** ARC-AGI-2 evaluation tasks expose only their 2-3 training pairs (demo cap 3 for 20 of 24
   families): feedback cannot buy more evidence, so consistent-but-wrong readings cannot be refuted before submission.
4. **No shared structure reaches the new families.** Stored programs (fixed parameters) explain 0 of 24 families and
   ~3% of their changed cells; the 22 verified mechanism schemas with RE-INFERRED parameters explain 0 of 24 (best score
   1%) and none of them explains even another STREAM family (0 cross-explanations among 22 x 24 pairs). The 25 stream
   families do not contain the computational structures the 24 evaluation families need, at the granularity stored.
5. **Stored knowledge is ignored or harmful, not composed.** Helpers are never called; retrieved programs are copied
   verbatim when shown, with no gain when removed. Knowledge enters only as prompt text whose relevance is decided by
   grid statistics.

Supported from the list of candidate explanations: task-specific (not compositional) storage; attribute-based
retrieval; insufficiently diverse experience; the proposer not using available abstractions; under-determined
verification (2-3 examples). Not supported as the PRIMARY cause: context pollution by retrieved programs (refuted
causally). Escalation masking the small model's deficits: see 2b.

## 5. Interventions attempted (Phases 3-5)

| iteration | hypothesis | result |
|---|---|---|
| GML Exp. 1: mechanism schemas (`swm2.gml`) | experience should transfer as parameterised mechanisms, re-fitted to the new task (M_e = Instantiate(M, theta_e)) | 22 of 25 families yield a schema passing contract + leave-one-out (memorising code is rejected; unit test). Coverage on the 24 families: 0 full, 0 at >= 0.5 -> arms C and D would be request-for-request A and B (not run). **Negative.** |
| Readings (amendment 3, `swm2.gml.readings`) | experience should still move WHERE the proposer searches: a prior over 8 readings with executable detectors, induced from the 22 schemas | **Not retained.** Primary R-exp - R-gen per-call P(correct) -0.11 points [-0.81, +0.48] (no experience effect beyond diversification); solve +8.3 [0, +18.8] (3/0/21), below the +10 bar. Both reading arms are WORSE than A per call (R-exp -1.40 [-2.92, -0.36], p = 0.016; R-gen -1.28 [-2.35, -0.41]): prescribing the starting reading hurts the proposer. No V24 run (rule). |
| Strong-proposer knowledge test (amendment 4) | the experienced prompt knowledge helps Opus although Haiku ignores it | **Not supported.** 24 families, 69 Opus first replies (sample 1 complete, 21 of sample 2 before the 9 USD sub-cap's worst-case reservations stopped it; 7.10 USD): experienced prompt 70.8% right vs fresh 62.5%, +8.3 points [-4.2, +22.9], 4 wins / 2 losses, p = 0.69; consistent +10.4 [-4.2, +27.1]. Direction positive, interval includes 0; the post hoc +16.7 was not confirmed at the pre-registered standard. |
| GML Exp. 2 on Crucible hidden-mechanism worlds (`swm2.gml_cru`, subagent, verified) | verified role-based mechanism schemas from 12 training worlds should cut adaptation cost on val worlds | **Null**: fresh -> exp12 +0.006 [-0.056, +0.079] (48 paired worlds); vs a length-matched irrelevant library -0.019 [-0.071, +0.023]; no K-curve (K = 0/2/6/12: 1.040/1.005/1.021/1.034). The agent called a schema in 25 of 191 accepted models; a schema-only agent with no LLM did slightly better than the fresh LLM agent (+0.049 [+0.004, +0.114], exploratory). |
| BMRE stage 1 (`swm2.revision`, subagent, verified) | competing explanations of contradictions, evidence engine decides | see section 9 |

## 6. Experience scaling (Phase 6)

Not triggered by the pre-registered rule (no mechanism showed positive development transfer). The authentic
checkpoints exist (f00..f24 + final) for when one does. On Crucible the K-curve was measured and is flat (section 5).

## 7. Retention, cost and resources

* Retention of recurring tasks: the replayed stream itself (3.47% budget / 200 of 200; 144 zero-cost re-uses) is the
  protected baseline; nothing in this track changes the learner (GML and readings are subclasses that are
  request-for-request the baseline when empty; unit tests). The seen test was not re-run (it does not bear on transfer).
* Memory and context: the experienced state is 0.98 MB (25 ensembles, 287 example pairs, 24 helpers, 24 concepts,
  1,464 knowledge tokens); it adds 53k prompt tokens per held-out instance (Haiku) and 27k (with escalation).
* Sandbox: 8-10 runs per held-out instance; wall 115-145 s per instance (5 parallel calls).
* Spend of this track (session ledger, every call guarded by one hard cap of 36 USD): 

| part | calls | USD | of which Opus |
|---|---|---|---|
| replayed learning stream f200r | 586 | 3.34 | 1.68 |
| Phase 1, fresh / experienced, Haiku (2 x 2 x 24) | 923 / 941 | 2.16 / 1.93 | 0 |
| Phase 2, experienced without related programs | 931 | 1.93 | 0 |
| readings arms (2 x 2 x 24) and construction | 1,870 | 3.94 | 0 |
| escalation arms (2 x 24) | 723 | 7.69 | 6.19 |
| strong-proposer test | 69 | 7.10 | 7.10 |
| GML extraction (2 checkpoints) | 37 | 0.09 | 0 |
| GML on Crucible (subagent) | 1,249 | 3.42 | 0 |
| BMRE stage 1 (subagent) | 0 | 0 | 0 |
| **total** | **7,329** | **31.61** | **14.97** |

Anthropic ledger of the track before this session 157.22 USD; after it 188.83 of the 200 authorised. Per instance:
Haiku-only held-out 0.040-0.045 USD and 115-145 s; with escalation 0.16 USD. No call failed, was refused for a
model mismatch, or was silently re-routed; 0 transient retries; 44+ truncated replies continued by the existing
forced-continuation rule.

## 8. BMRE stage 1 (the revision engine; subagent-built, verified here)

Controlled diagnosis benchmark (19 conditions x 100 seeded streams, LLM-free, `results/swm3/revision`): the engine
that keeps competing executable explanations (unchanged, misspecified, exception, regime change, noise, hidden
variable, input shift, unknown) with an explicit feedback-reliability model and information-gain probes diagnoses the
cause correctly in 77.7% [75.9, 79.6] of streams vs 39.4% for the existing SWM `diagnose()` (called unchanged through
an adapter) and 31-33% for Bayesian change-point detection; regret 5.7 vs 15.8. **It is NOT declared better than SWM
under its own pre-registered rule**: it dismisses more real exceptions as noise (26.5% vs 12.5%), mostly on a
conjunctive-exception condition outside its hypothesis grammar; it never answers "uncertain" on unidentifiable streams
(1%); it confuses hidden-variable switching with regime change (49%). **Meta-learning its priors from its own
conclusions did not help** (K = 80 vs 0: -0.8 points same family, -2.9 [-5.4, -0.8] on a held-out family): feeding its
own diagnoses back reinforced its biases (the "unknown" prior collapsed 0.08 -> 0.01). Verification: its 30 tests pass
here, and 72 of its streams re-generated from scratch reproduce its records exactly. Not integrated into the learner.

## 9. Negative results and unresolved limitations

* No form of stored experience tried here transfers to unfamiliar ARC-AGI-2 families at the Haiku level: full memory,
  memory without retrieval, mechanism schemas (zero coverage), experience-derived readings (no better than generic
  ones, both below no prior). On Crucible worlds, mechanism schemas did not cut adaptation cost and showed no K-curve.
  BMRE's prior meta-learning was neutral to negative.
* The causal hypothesis suggested by the strongest trace pattern (anchoring on retrieved programs) was refuted by its
  own pre-registered test: correlation in traces is not causation.
* One seed (0), 24 development families, 1-2 replicates per arm; the solve-rate intervals are wide (+-15 points);
  sampling alone moves a 24-family solve rate by 12.5 points. Only per-call measures resolve ~1-point effects.
* The experienced state is a replay, not the original file (same code and command; headline replicated).
* The experience is narrow: 25 stream families, none of whose mechanisms explains another stream family; the 24
  evaluation families are ARC-AGI-2 evaluation tasks with 2-3 examples. A null transfer result here bounds what THIS
  amount and kind of experience can do; it does not show that no experience could transfer.
* Not done: the seen-test retention re-run, Phase-6 scaling (not triggered), V24 validation (nothing retained),
  ServeLearnBench / CL-Bench transfer.

## 10. The strongest claim the evidence supports

On recurring tasks the SWM architecture's gain is real and replicates (3.5% vs the published library's 14.3% budget
on the same 200 instances; 200 of 200 solved). **On unfamiliar task families, accumulated experience does not make the
same SWM better** when models, feedback and the call ceiling are held constant: Haiku-only -6.3 points [-20.8, +8.3],
per-call correctness 1.8% vs 2.8%; with the original Opus escalation +4.2 points [0, +12.5] on top of a fresh learner
that already solves 87.5%. The published 86% held-out score is the escalation's. Mechanism-level abstraction of the
same experience (verified, re-fittable schemas), relevance-gated, finds nothing to transfer in these families; an
experience-derived search prior is no better than a generic one. The one positive-leaning signal (the strong model's first reply with the experienced knowledge: +8.3 points [-4.2, +22.9]) is not established and would need about 4x the families to resolve.

## 11. Proposed final independent evaluation (not run; no sealed data opened)

* **Do not run it on the current architecture**: the development evidence gives no transfer effect to confirm. Run it
  only for a candidate that first passes a development criterion on D24 AND a fresh validation on V24.
* Design for such a candidate: seeds 1 and 2 (sealed, never opened by development), each with its own full 200-instance
  learning stream (authentic checkpoints at 0/5/10/25 families), and the official held-out test of each seed (100
  ARC-AGI-2 evaluation families), matched frozen width-1 evaluation as here; arms: fresh, experienced original SWM,
  experienced candidate, candidate with irrelevant length-matched memory, and the official program-library baseline
  on the same models; Haiku-only and with the original escalation; full lifecycle cost (stream + test).
* Size, from this development variance: the family-level paired SD of the solve difference (mean of 2 replicates) is
  0.39, so 80% power for +10 points needs about 120 families (2 seeds x 100 families = 200 instances at 2 replicates
  per arm suffices; +15 points needs 54); per-call P(correct) (replicate SD near 0) should be co-primary.
* Cost (from measured rates): Haiku-only 0.045 USD / instance; with escalation 0.16; a stream 3.2. Two seeds x
  (2 streams + 5 arms x 100 families x 2 replicates Haiku + 2 arms x 100 escalation) about 2 x (6.4 + 45 + 32) =
  about 170 USD, beyond the remaining authorisation: it needs a separate approval.
* Domain-general claims need the same protocol on Crucible-style controlled worlds (GML-CRU harness) and on
  ServeLearnBench / CL-Bench; none of these showed transfer in development.
