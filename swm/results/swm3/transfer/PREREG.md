# swm3/transfer: pre-registration (written 2026-12-17, before any transfer-test result of this track)

Question: does accumulated experience make the SAME SWM architecture better at entirely new task families, holding
the underlying models, test-time compute ceilings and available feedback constant? And (revised primary objective,
user, 2026-12-17) can a Generalizable Mechanism Learning (GML) layer, added on top of the unchanged SWM, make
experience transfer at the level of mechanisms rather than solutions?

## 0. Provenance and the experienced state

* Original result: `f200_ours`, Continual-ARC `arc2` seed 0 (`unifyai/continual-arc@1abf1eb`), code at `40ea97c7`;
  results commit `8ebd1c0d`. The CARC learner, stores, sandbox, Anthropic client and driver are byte-identical
  between `40ea97c7` and `swm3/main` `c72fe4a0` (only the read-only `full_report.py` was added): checked with
  `git diff 40ea97c7 c72fe4a0 -- swm/src/swm2/carc swm/experiments/swm3/carc swm/src/swm2/llm_anthropic.py
  swm/src/swm2/sandbox swm/src/swm/llm.py`.
* Settings of `f200_ours`, from its `summary.json` (`settings`): ensemble learner, `claude-haiku-5-5`, K=5,
  min-agree 3, 20 calls per instance, 16,000 tokens per call, 5 purchased examples at most, 2 first
  demonstrations, 10 post-hoc calls, 5 parallel calls per wave, default effort (none sent), no effort escalation,
  split rule `buy`, escalation to `claude-opus-5-5` after 2 dry waves, 3 strong calls, 12,000 strong tokens,
  per-run caps 5.00 / 6.00 USD. Server-side model fallback is off for both models (`run.py: llm._fallbacks =
  False`); this track additionally refuses any reply served by a model other than the one requested.
* The original `final-state.json` (24 helpers, 23 concepts, 24 ensembles per its summary) lives on the Colima VM of
  the user's Mac, which this session cannot reach (no computer attached). It is NOT used. Instead the same stream is
  replayed here, unchanged code and command (`experiments/swm3/transfer/stream_snap.py`, run `f200r_ours`), at a
  cost of about 3 USD. It is a REPLICATION, reported as such, not the original state. Its side benefit: authentic
  intermediate checkpoints (the learner's state before its first action on each newly met family,
  `snapshots/f<families>_i<instances>.json`), needed for the experience-scaling test.

## 1. Budget

Anthropic: cap 200 USD; repository ledger through 2026-12-15: 157.22 USD; nominal headroom 42.78 USD. This track's
single hard cap: **36.00 USD** for every process together (`swm2.carc.budget.SessionBudget`: a worst-case
reservation per call under a file lock; refused when ledger + open reservations + this call would pass the cap).
6.78 USD is kept back for spend the repository ledger may not show.

## 2. Matched frozen evaluation (Phase 1)

The benchmark's own held-out test, `test_schedule("arc2", 0, "held-out", width=1)`: every slot `reset_before`,
one user, the learner restoring its frozen state before every instance (`restore_on_reset=True`,
`learn=False`). This is the benchmark's documented equivalent of the one-round test ("the test is the same at any
width"), and it gives BOTH arms the same code path. The existing `--arm reset` / `--arm ours` comparison is not used:
it differs in width, user index, alias salt handling and restore semantics.

* **Arm A (fresh):** initial state = empty stores. **Arm B (experienced):** initial state = `f200r_ours`
  final state. Everything else identical: models, K, agreement, call and token ceilings, escalation rules, feedback
  and demonstration limits, instances (task id, instance seed), order, alias salt (copied from the stream run into
  both run directories), sandbox.
* Isolation: the SHA-256 of the stores is computed at start and after every reset, and checked before the first
  action on every instance; a mismatch stops the run.
* Every model request and reply is logged (on the container disk only) for the trace analysis.

### Task selection (fixed before any result)
From the 100 held-out tasks of `arc2` seed 0, remove the 8 tasks of the `arc2-smoke` held-out test (used in earlier
design work). Order the remaining 92 by `sha256("swm3-transfer/v1/" + task_id)`. **D** = the first 24 (D12 = its
first 12, the diagnostic batch); **V** = the next 24 (validation; not run until a mechanism is retained on D);
the other 44 are not used by this track. Task ids are never written to the repository (only the hash of each list).

### Samples, models, order of runs
* Haiku-only arms first (no strong model): A and B, R = 2 independent replicates per family (separate runs, same
  instances). D12 first, then the rest of D to 24 (minimum 12 families, maximum 24), unless stopped by an
  infrastructure failure or the cap. No stop on a favourable or unfavourable interim score.
* Then, if affordable, A and B with the original Opus escalation (R = 1) on D.

### Measures (per instance, aggregated per family, then paired over families)
Solved; feedback charge (budget used = charge / 16); first submission correct; examples bought; wrong submissions;
model calls and tokens by purpose; escalations and their cost; sandbox runs; USD; wall time; consistent programs
found; uses of prior knowledge (transfer hits, retrieved programs shown, helpers called by consistent programs).
Primary: paired difference B - A in solve rate (family mean over replicates), with a bootstrap 95% interval over
families and an exact sign test over families with a difference. Secondary: budget used, model calls per instance,
P(a proposal is suite-consistent) per call. Inference budget and feedback budget are reported separately.

## 3. Knowledge-route ablations and the GML layer (Phases 2-4)
Pre-registered in amendments to this file BEFORE each run, after the Phase-1 numbers, each with: hypothesis,
evidence motivating it, arms, and the decision rule. Planned first: (i) a COMPLETE no-knowledge ablation of B (no
rendered knowledge, no related programs, no transfer, AND no helper library in the sandbox namespace), with unit
tests proving every route is closed; (ii) GML Experiment 1: arms A, B, C (mechanism schemas only), D (B + mechanism
schemas), Haiku-only, matched.

## 4. Hygiene
Nothing of the benchmark's task content (grids, programs written for its tasks, prompts, replies, task ids, schedules)
is written to the repository; run directories stay under `/home/user/carc/runs`. Seeds 1 and 2 stay sealed (the
driver refuses any seed but 0). Only count-only summaries, code, tests and this text are committed.

## Amendment 1 (2026-12-17, before any arm-B, C or D result; arm A replicate 1 partly run): GML Experiment 1

Revised primary objective (user, 2026-12-17): learn MECHANISMS, not only solutions. Implementation
(`src/swm2/gml/`, tests `tests/swm2/gml/`): a mechanism schema is an executable, parameterised claim
`infer(pairs) -> params | None`, `apply(grid, params) -> grid`, stated in roles and relations, extracted from each
verified ensemble of the experienced state by Haiku 5.5 (`experiments/swm3/transfer/gml_extract.py`; at most 3 replies
per task, the later ones shown the sandbox failures) and ADMITTED only if, on the origin task's stored suite, the
contract holds and leave-one-out predicts at least 3 of every 4 held-out pairs (memorising code fails this; unit
test). Specificity (how many other stream tasks each schema fully explains) is recorded. On a new task the layer
re-infers each schema's parameters from the new examples (sandbox only), scores how much of the transformation it
explains (`pair_score`: share of changed cells right minus unchanged cells spoiled), ranks by log score + log prior,
adds full explanations as ensemble members, and shows the top 3 with score >= 0.5 to every new conversation (Haiku and
Opus) as callable functions. Everything else of the baseline is unchanged (`GMLCarcLearner` subclasses it; with an
empty schema store it is request-for-request the baseline: unit test).

Arms (all matched as in section 2, Haiku only, D24, R = 2): **A** fresh; **B** experienced SWM (f200r final
state); **C** mechanism schemas only (empty SWM stores + GML); **D** B + GML. Fixed settings: gml_top 3, gml_min 0.5,
members on. Primary contrasts: D - B (does the mechanism layer add to experience?), C - A (do mechanisms alone
transfer?), B - A (does the existing SWM transfer?). Development criterion for retaining GML: D - B solve rate >= +10
points, or >= 25% less charge at no lower solve rate, AND no more model calls; each with its bootstrap interval
reported. With solve rates near the floor, the secondary measure P(a Haiku proposal reproduces every example) is
reported too. Before the paid arms: a free offline COVERAGE analysis on D24's own example pairs (the pairs the
learner itself buys): how many families any schema explains fully / at >= 0.5, and how often B's routes (exact
transfer, related programs) fire. No GML setting is changed after seeing it; if a change is wanted it is a new
pre-registered iteration evaluated on V24.

## Amendment 2 (2026-12-17, after the Phase-1 Haiku result B - A, before any ablation run): causal test of anchoring

Evidence (Phase 1 traces, free analysis): in arm B, 445 of 926 replies copy >= 20% of their non-trivial program lines
verbatim from the "related" programs that `related()` retrieved by grid statistics; such replies are consistent 0.7%
and correct 0.2% of the time, against 10.5% and 2.8% for B's other replies and 2.8% correct for arm A. Retrieval fired
for nearly every held-out family (the similarity threshold is almost always met). Hypothesis H-anchor: surface-feature
retrieval of whole programs causes the proposer to anchor on irrelevant solutions, wasting about half of its calls.

Arm **B-noR3**: B with route R3 (related-program retrieval) closed and everything else of B unchanged
(`ablate.py: no_related`; unit-tested route by route), Haiku only, D24, R = 2, matched as in section 2.
Prediction if H-anchor holds: per-call P(correct) of B-noR3 above B's (and not below A's), share of copied replies
near A's chance level. Decision: H-anchor is supported if P(correct) B-noR3 - B > 0 with a bootstrap interval over
families excluding 0, or, failing that, if the direction holds and the copy share falls to chance. Solve rate is
reported but is not expected to resolve a difference of this size with 24 families.
The rest of the ablation set (C, D, E, F, G, H) is NOT run for now: B - A shows no positive transfer to decompose,
and each of those arms costs about 1 USD for a difference below what 24 families resolve; the trace evidence above is
the cheaper decomposition. Helpers (R1/R2) were shown in every B instance and called by 0 of 926 replies.

## Amendment 3 (2026-12-17, after Phase 1 and the GML coverage analysis, before any reading-arm run): READINGS

Evidence: (1) GML coverage on D24 (`coverage_D24.json`): the 22 admitted mechanism schemas explain 0 of 24 families
fully and 0 at >= 0.5 (mean best score 0.011); stored programs explain 0 fully (mean best 0.029). So GML arms C and D
are, by construction, request-for-request arms A and B (nothing reaches gml_min; unit-tested) and are NOT run: the
mechanism layer at the granularity of one schema per family does not reach unfamiliar ARC-AGI-2 families. (2) Arm A
traces: the proposer explores about 5 independent readings per instance (later calls repair them); 2.8% of calls are
right. Hypothesis H-read: experience can still shape WHERE the proposer searches, one level more abstract than a
mechanism: a READING (what to segment, which relation to test) with an executable detector (`swm2.gml.readings`).

Construction (one Haiku call each, no task of D24 or V24 involved): **experience readings**: K = 8 readings induced
from the 22 mechanism schemas of the f200r final state, each detector checked on the 25 stream tasks' suites (support
and false alarms -> prior). **Generic readings (control)**: K = 8 readings written zero-shot by the same model with no
experience, same format, uniform prior. Use: detectors run on the new task's examples; readings ranked by (fires,
prior); slot i of the first wave starts from reading i; nothing else of the baseline changes (unit tests).

Arms (Haiku only, D24, R = 2, matched as in section 2, EMPTY SWM stores so that the reading layer is the only prior
knowledge): **R-exp** (experience readings), **R-gen** (generic readings); A is the no-reading reference.
Primary contrast: R-exp - R-gen on per-call P(correct) (the experience effect beyond mere diversification of starting
readings); secondary: R-exp - A, solve rate, charge, calls, tokens. Retention rule: R-exp - R-gen > 0 with a bootstrap
interval over families excluding 0 on P(correct), or >= +10 points solve rate; only then is it validated on V24
(families never run by this track) against A and R-gen, with no change to the readings or settings.

## Amendment 4 (2026-12-17, after the escalation arms and the readings arms, before any run of this test)

Readings outcome (amendment 3 rule): R-exp - R-gen on per-call P(correct) -0.11 points [-0.81, +0.48]: not retained;
both reading arms are below A (R-exp - A -1.40 [-2.92, -0.36], sign p 0.016). No V24 run.

Observation motivating this test (post hoc, one replicate): in the escalation arms, on the 18 families escalated in both,
the first Opus reply was right 13 of 18 times with the experienced state vs 9 of 18 fresh (per-call difference +16.7
points [-2.8, +36.1]). Haiku showed no such effect. Hypothesis H-strong: the experienced state's prompt knowledge (R2
concepts and helper signatures, R3 related programs) raises the STRONG proposer's first-reply correctness on
unfamiliar families, although the small proposer does not use it.

Test (`experiments/swm3/transfer/strong_probe.py`): for each of the 24 D24 families, the instance's available example
pairs (as the learner buys them, at most 5) and its test input; the escalation first message built by the unchanged
`_first_message` of a frozen learner with (E) the f200r final state and (F) the empty state, so the two prompts
differ only by the knowledge sections; one `claude-opus-5-5` reply per prompt at 12,000 tokens; 2 samples per
condition per family (all families' sample 1 first, then sample 2); hard group cap 9.00 USD. Outcome per reply:
consistent with the pairs and right on the test input (sandbox; the experienced arm's helpers defined for E, as in the
learner). Primary: paired difference E - F in per-family P(correct first reply), bootstrap 95% over families and sign
test. H-strong is supported only if the interval excludes 0. Secondary: P(consistent), reply tokens.

## Amendment 5 (2026-12-17, after the generalisation swarm's offline analyses, before any run of this test): ORACLE DECOMPOSITION

Purpose: decide WHICH kind of knowledge could raise the generator's reachable support on unfamiliar families. Swarm
facts: selection is saturated; re-allocation is capped near +4 points; 12 of the 22 families with a known correct
program are reached only by Opus, never by Haiku in about 194 calls each; any prompt context so far costs about 1 point
of per-call correctness and raises abstention. This is a DIAGNOSTIC with oracle information, not a learner.

For each of the 22 D24 families with a correct program in the logs: its example pairs (at most 5) and test input;
the baseline first message (empty state) preceded by a hint section, one wave of 5 independent Haiku 5.5 replies
(16,000 tokens) per condition:
* NONE: no hint (matched re-run of the baseline first message);
* RULE: "A HINT about the rule (it may be imperfect; check it against every example):" + the RULE line of a correct
  program of this family (an Opus program when one exists);
* ROLES: the same wording + a rewrite of that rule naming only WHICH entities and structures matter, not what happens
  to them (one Haiku rewrite call per family, instructed not to state the transformation);
* MISMATCH: the same wording + the RULE line of a different family (the next family in the ordinal order).
Outcomes per reply (sandbox, experimenter only): consistent with the pairs, right on the test, abstention.
Reading, fixed now: on the 12 Haiku-unreachable families, P(correct | RULE) >= 20% -> the bottleneck is INDUCTION
(identifying the rule): knowledge that conveys insight is the lever, and its transferability is a question of insight
overlap between families; P(correct | RULE) < 5% -> the bottleneck is IMPLEMENTATION / perception-in-code: no memory of
insights can help, only implementation capacity. ROLES - NONE measures the value of perceptual focus alone; MISMATCH -
NONE the cost of a plausible but wrong hint. Hard group cap 1.50 USD.

## Amendment 6 (2026-12-17, after the oracle decomposition, before any run of this test): SELF-FOCUS

Oracle result (amendment 5; 457 of 462 replies, the last 5 MISMATCH replies refused at the 1.50 USD sub-cap): per-call
P(correct) on the 11 Haiku-reachable families NONE 7.3% -> RULE 61.8% (+54.5 [+38.2, +72.7]) -> ROLES 34.6% (+27.3
[+9.1, +49.1]); MISMATCH 2.0%. On the 11 Haiku-dead families NONE 0% -> RULE 10.9% (2 of 11 families) -> ROLES 10.9%.
By the pre-registered reading the dead families are mostly IMPLEMENTATION-bound (9 of 11 stay at 0 even told the rule);
the reachable ones are INDUCTION-bound, and correct task-specific focus alone carries half the gain.

Question: can the generator produce useful focus FOR ITSELF inside the family's own search (no oracle, no cross-family
content), i.e. does factorising induction into "what to look at" then "the program" raise per-call correctness?
Test, same 22 families and pairs as amendment 5: stage 1, one Haiku call asks for 5 DISTINCT focus hypotheses (which
entities / structures matter, not what happens to them), JSON list; stage 2, one program call per focus hypothesis with
the same hint wording as ROLES. Primary: per-call P(correct) of stage-2 calls vs the matched NONE calls of amendment 5
(family-level paired difference, bootstrap), separately for reachable and dead families; token cost reported (stage 1
included). Supported if the reachable-family difference is > 0 with the interval excluding 0. Hard sub-cap 0.70 USD.

## Amendment 7 (2026-12-17, before any test of the facts mechanism): COMPOUNDING through usable information
Rationale: `COMPOUNDING.md`. Mechanism `swm2.gml.facts`: analyzers (perception functions) -> relations holding in
EVERY example pair, filtered against a background corpus (the stream tasks' stored examples; the SAME background for
every arm) -> "FACTS" shown to the generator with their predictions for the test output.
Libraries (built before any test; size-matched to 43 analyzers by seeded subsampling; all include the 4 base
analyzers): **exp** (70 analyzers extracted by Haiku from the 25 verified programs of the f200r ARC-GEN stream, which
shares no family with ARC-AGI-2 evaluation, q ~ 0), **gen** (43 written zero-shot by Haiku with no task and no
experience: the control), **base** (4 generic analyzers), **none**.
1. Offline (free) on D24: number of facts, and VALIDITY = share of point predictions for the test output that are
   right (the facts generalise beyond the examples); families whose TRUE output violates a fact (false facts).
2. Online (paid, Haiku, first-wave condition: 2 examples, 5 independent replies per family per arm, group cap 8 USD):
   D24 and the never-used V24 families. Primary: per-call P(correct), exp - none and exp - gen, family-paired
   bootstrap. COMPOUNDING is supported only if exp - none > 0 AND exp - gen > 0 with intervals excluding 0 on the
   pooled 48 families. If gen - none > 0 but exp - gen ~ 0, the gain is the mechanism (usable information) without an
   experience effect: a positive result for the mechanism, not for compounding.

## Amendment 7b (2026-12-17, after the free offline gate of amendment 7, before any paid facts call)
Offline gate (D24, `facts_offline_D24.json`): point predictions of mined facts for the test output are right only
25% (2 examples; exp 55/220, gen 53/211) to 50% (3-5 examples); a reliability prior learned on the ARC-GEN stream does
not improve this on ARC-AGI-2 (exp 21-43%): the prior shifts with the task distribution (law L7). Change, fixed now:
facts are shown WITHOUT the "so for the further input ..." predictions (they would mislead 50-75% of the time);
everything else as amendment 7. Online D24 test as pre-registered (arms none / base / exp / gen).

## Amendment 8 (2026-12-17, same time): COMPOUNDING WITH SAME-DISTRIBUTION, CONTENT-DISJOINT EXPERIENCE
Theory (COMPOUNDING.md, added section): what can transfer without shared content is a PRIOR over which inferences
are right, and that prior is a statistic of the task distribution; so experience must come from the test's
distribution while sharing no content with it. Design: experience = the 22 D24 families (ARC-AGI-2 evaluation) for
which a verified correct program exists in the logs (as a continual learner would have after solving them, including
their confirmed test pairs); test = the 24 V24 families (ARC-AGI-2 evaluation, never run by this track; cross-family
content overlap within ARC-AGI-2 evaluation measured at 0 of 989). Analyzer library **exp-same**: extracted by Haiku
from those 22 correct programs (same prompt as amendment 7), size-matched to gen; background corpus and reliability
prior from the 22 D24 tasks' examples + confirmed test pairs. Offline: fact validity on V24 (free). Online (paid, V24,
first wave, 5 replies per family): arms none / gen / exp-same; COMPOUNDING is supported if exp-same - none > 0 and
exp-same - gen > 0, intervals over the 24 families excluding 0.

### Outcome of amendments 7 / 7b / 8 (recorded 2026-12-17)
Online D24: none 0.8%, base 1.7%, gen 0.0%, exp 0.0% per call (consistency none 3.3%, gen and exp 0%). Online V24
(same-distribution experience): none 6.7%, gen 1.7%, exp 1.7%; exp - none -5.0 [-14.2, 0.0]; exp - gen 0.0.
Compounding through mined facts: NOT supported (harmful). Analysis: COMPOUNDING.md sections 6-7.
