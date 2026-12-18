# What generalisation is here, why SWM does not generalise, and what could (2026-12-17)

First-principles frame: `THEORY.md`. Evidence: four independent researcher agents (a "swarm"), each with one lens and a
duty to test its own claims on free data, then a cross-examination round in which they attacked each other's
estimates; every headline number below was re-derived or spot-checked by the coordinator. All analyses are offline on
5,386 logged proposals of the 48 frozen held-out runs (re-run in the sandbox; the true test output read only by the
experimenter) unless marked "paid". Reports: `results/swm3/gen/{search_selfmodel,hypothesis_prior,content_info,
adversary}/REPORT.md`. Everything is exploratory unless a PREREG amendment is cited.

## 1. The question, formally

The learner is a generate-verify-select loop: a frozen generator q_theta(h | D, C) (Haiku), an exact verifier on the
2-3 examples, agreement-based selection, B = 20 calls. Experience M acts only through the context C, the program
namespace, and initial members. For family f, with per-call success p_f(C):

    P_succ(f; M) ~ 1 - (1 - p_f(C_M))^B          (once selection is saturated -- law L1)
    Delta(M) = E_{f ~ T_test}[ P_succ(f; M) - P_succ(f; empty) ]

Generalisation = Delta > 0 for families never met. It can come from exactly three places: (i) CONTENT -- M tells the
generator something about f's solution it does not already know; (ii) PROCESS -- M changes how the B calls are spent or
which answer is submitted; (iii) CAPACITY -- a different generator (not memory).

## 2. Empirical laws (each measured; who measured it; coordinator check)

| | law | number | source / check |
|---|---|---|---|
| L1 | **Selection is saturated**: solved ~ some call right | A 31.3% vs 33.3%; B 25.0 vs 25.0; A_esc 87.5 vs 87.5; only 25 of 155 decision points ever hold a right AND a wrong consistent answer (6 families) | adversary, hypothesis_prior |
| L2 | **Reachability**: Haiku's p_f is 0 for 13 of 24 families under every context tried (~194 calls each, 5 arms); Opus solves 11 of those 13 | 13/24 | adversary; coordinator recount (11 families have any right Haiku output) |
| L3 | **Description-length gap**: on the dead families, Opus's correct programs are a median 3.65x longer than Haiku's (non-abstaining) attempts, and in the median dead family NO Haiku attempt is that long; on families both solve, their correct programs are the same size (0.87x); Opus uses almost no operation Haiku never writes | 3.65x (AST: 3.6x) | adversary; coordinator re-check by characters |
| L4 | **No cross-family content**: 0 of 989 correct-program x other-family runs explain a family, even re-fitting colours; 0 of 1,106 family pairs (upper bound 0.27% per pair); a library of OTHER families' correct programs (same distribution) carries +0.1 [-1.3, +1.3] points of description length beyond the generator's own WRONG programs; the needed idioms are ones Haiku already writes | q <= 0.27% | content_info; coordinator re-ran the cross-explanation summary |
| L5 | **Within-family content exists**: a family's own wrong proposals carry +5.1 [+1.9, +8.2] points of information about its solution; visible partial credit ranks it (rho 0.44) | | content_info |
| L6 | **The prompt channel has a cost**: experienced context raises explicit abstention ("unable to determine the rule") from 20.4% to 29.3% (+9.2 [+3.5, +15.5], 12 families up / 3 down; +10.7 on the families Haiku CAN solve); context with no experience in it also lowers per-call correctness (-1.2 points) | kappa > 0 | adversary; coordinator recomputed exactly |
| L7 | **Process statistics are not invariant in value**: P(right given a non-fallback submission) is 0.89 on the stream's first encounters vs 0.39 on held-out (Haiku); the stream escalates before Haiku ever holds 3 examples, so the cells that matter are unobserved there | ~2x in odds | adversary, search_selfmodel |
| L8 | **Process policies have a low ceiling**: a policy simulator calibrated to the logs (25.4% / 12.90 charge reproduced exactly) finds every acquisition / allocation / restart policy within about +-2 points; the ceiling of ANY re-allocation is 29.2% vs 25.4%; EvidenceFirst +0.4 to +2.5; learned selection prior AUC 0.50-0.56 leave-family-out | <= +4 points | search_selfmodel, hypothesis_prior; resolved in cross-examination |

## 3. The theory these laws force

**Proposition 1 (content).** Content memory can raise p_f only if it carries information about f's solution beyond
theta and D_f. On a distribution built for novelty (ARC-AGI-2 evaluation), L4 measures that information as zero at
every granularity -- whole solution, re-fitted mechanism, sub-tree idiom, identifier -- and even a library drawn from
the SAME distribution adds nothing over the generator's own outputs. The pretraining corpus is already the library.
Hence no store of solutions, mechanisms, helpers or abstractions built from tens or hundreds of such families can make
the same generator better on new ones. (Extrapolating L4's slope, matching ONE same-family sibling's information would
take more families than exist; read as "not at this granularity".)

**Proposition 2 (process).** Process memory is family-invariant in its ORDINAL structure (which of two policies is
better) but not in its calibrated values (L7). Its effect is bounded by redistributing calls among families the
generator can reach (L8): a few points at most, invisible at fewer than ~1,000 families.

**Proposition 3 (reachability).** On more than half the families the binding constraint is that the generator cannot
emit a program long enough in one reply (L2, L3), and the prompt channel lowers the generator's willingness to try (L6).
Neither content nor process memory changes the length of program the generator can produce in one reply.

**Conclusion.** For a fixed generator on families built for novelty, external memory of past solutions cannot produce
large forward transfer; this is a property of the task distribution and the generator, not of SWM's engineering. The
only information about a new family that exists is IN THAT FAMILY'S OWN SEARCH (L5). So the one architecture that can
make experience compound here is one in which cross-family experience improves the WITHIN-FAMILY SEARCH ALGORITHM --
how partial hypotheses are kept, recombined and extended -- rather than the prior over content. Experience then lives
at the level of operators and their learned values (process, ordinal, family-invariant), and content is only ever used
from the current family's own partial programs.

## 4. Candidate architectures, ranked (after cross-examination)

| rank | candidate | mechanism | evidence | expected effect (Haiku) |
|---|---|---|---|---|
| 1 | **Compositional within-family search** ("programs in pieces") | keep a beam of the family's partial programs ranked by visible partial credit; ask for short, checked extensions / sub-goals instead of whole programs; experience learns the operators' values (which partial-credit levels predict completion, extend vs restart) | aimed at L3, the only lever on the dead families; partial credit is a weak progress signal (+7.3 [-0.7, +14.8]); untested | unknown; the only direction that could exceed +10 (P ~ 0.10, adversary) |
| 2 | **Best-partial recombination** (content_info H4) | one slot repairs the instance's best-partial-credit program instead of its own | the best program is not the one repaired in 72% of repairs and carries +3.1 points more solution information; its repairs are right 2.2% vs 1.5% (+1.7 [+0.3, +3.9], 8/1/15 families); observational | +2 to +4 points (upper) |
| 3 | EvidenceFirst / EarlyVerdict | buy the next example or submit as soon as one program is consistent | simulator: +0.4 to +2.5; seeded restarts no better than the existing repair (cross-exam) | +1 to +2 |
| 4 | memory in the STRONG model's context | Opus reads the experienced knowledge | +8.3 [-4.2, +22.9] first-reply (paid, amendment 4): not established | ceiling 12.5 points above A_esc |
| 5 | learned selection prior | rank consistent programs by learned program properties | AUC 0.50-0.56 leave-family-out; selection saturated (L1) | ~0 |
| 6 | library learning / analogy / re-fitted mechanisms | DreamCoder-style abstraction, structure mapping | L4: no cross-family information at any granularity | ~0 at this scale |
| 7 | self-play curriculum, learned invariances, designed wrong submissions | | killed by L7 (stream statistics shift), AUC 0.58, ceiling <= 1.3% of budget | ~0 |

## 5. Oracle decomposition (paid, amendment 5)

Pre-registered (amendment 5), 22 families with a known correct program, 5 independent Haiku replies per condition,
same examples; hints prepended with identical wording; 457 of 462 replies (the last 5 MISMATCH replies refused at the
1.50 USD sub-cap); 1.44 USD. Per-call P(correct), family means:

| families | NONE | MISMATCH (another family's rule) | ROLES (what to look at, not what happens) | RULE (the rule in words) |
|---|---|---|---|---|
| 11 Haiku-reachable | 7.3% | 2.0% | **34.6%** (+27.3 [+9.1, +49.1]) | **61.8%** (+54.5 [+38.2, +72.7]); all 11 families solved |
| 11 Haiku-dead | 0% | 1.8% | 10.9% (2 families) | 10.9% (2 families; 9 of 11 still 0) |
| abstention, all 22 | 22.7% | 38.1% | 6.4% | 2.7% |

Follow-up (amendment 6, 0.36 USD): can the generator supply that focus ITSELF? One call writes 5 distinct focus
hypotheses for the family, then one program call per hypothesis with the ROLES wording: reachable families 5.45% vs
7.27% matched NONE (-1.8 [-16.4, +9.1]); dead families 0 vs 0. **No.**

L9 (new law). **On reachable families the bottleneck is INDUCTION, not implementation**: told the rule, Haiku writes a
right program 62% of the time (8x); told only where to look, 35% (5x). **On most dead families it is IMPLEMENTATION
LENGTH**: told the rule, 9 of 11 stay at 0 (consistent with L3). **The missing information is family-specific and
cannot be produced by the generator itself** (self-focus -1.8), and wrong or generic focus costs (MISMATCH -5.3;
readings -1.3 per call).

## 6. What this means for the research program

**What generalisation needs, stated as a theorem-shaped claim.** Let I_f be the information that turns the generator's
failure on family f into success (here: the focus or the rule, L9). An experienced learner can do better than a fresh one
on f only if I_f can be obtained from (a) other families' experience, (b) the family's own evidence through the
learner's own search, or (c) a different generator. Measured here: (a) is zero (L4, q <= 0.27% per family pair, no
excess information even from the same distribution); (b) is bounded: the generator cannot produce I_f for itself (self-
focus), and search re-allocation is worth <= +4 points (L8); (c) is capacity, not memory. Hence, on families built for
novelty and with a fixed generator, no mechanism that learns from the system's own experience can produce large
forward transfer. This is not a failure of SWM's engineering; it is a measurable property of the domain (q, I) and of
the generator.

**What that implies for the program.**
1. **Measure transfer potential before building for it.** Three free/cheap instruments developed here decide in
   advance whether a domain admits experience-driven transfer: the cross-explanation rate q between families, the
   conditional information E(L) a library carries beyond the generator's own outputs, and the oracle decomposition
   (insight vs implementation). The mechanism-learning thesis (GML) predicts transfer exactly where q > 0 and E(L) > 0:
   environments whose mechanisms recur across instances (stock-and-flow systems, authorisation thresholds, business
   processes with shared policies). ARC-AGI-2 evaluation families are built so that q ~ 0: the right next domain for
   GML is one where q is measured > 0 first (Crucible worlds with shared motifs, ServeLearnBench environments sharing
   APIs and policies), and where the GML-CRU null should be re-read with q in hand.
2. **Compounding requires a source of I_f outside the fixed generator.** On this benchmark the only one that works is
   a stronger generator; the efficient architecture is a division of labour in which the strong model supplies
   INSIGHT (the rule or the focus: short, cheap replies) and the small model implements and verifies (62% per call
   given the rule on reachable families), with the strong model writing whole programs only where the small one cannot
   implement (dead families). Experience then adds what it can: which families need which (routing, learned from the
   abstention signal), and the recurring-task programs the existing SWM already stores.
3. **Within the fixed-generator regime, the only experience-shaped levers left are process-level and small** (best-
   partial recombination +2 to +4 upper; EvidenceFirst +0.4 to +2.5); each needs about 1,000 families to be resolved on
   solve rate, so they should be tested on per-call correctness with a matched-state design (e.g. the 1 USD replay test
   specified in `gen/search_selfmodel/REPORT.md`), not with full arms.
4. **The experience the current stream provides is the wrong kind for transfer**: 25 easy families, no per-call logs,
   escalation before Haiku ever holds 3 examples, no families resembling the test. A stream meant to teach transfer
   must (i) log every proposal and verdict, (ii) contain families from the test's difficulty regime, and (iii) be drawn
   from a family distribution with measured q > 0 to the test.

## 7. Verification and spend

Every swarm headline was re-derived or spot-checked by the coordinator: abstention +9.2 (exact), cross-explanation
0 / 989 (re-run), length gap 3.65x (re-measured by characters, excluding abstentions), simulator calibration (25.4% /
12.90 reproduced in the agent's own run). Paid in this phase: oracle 1.44 USD, self-focus 0.36 USD. Session total 33.41
of the 36 USD cap; the track's Anthropic ledger 190.63 of the 200 authorised. No paid call was made by any swarm agent.

## 8. Three domains, one law (added after the controlled-domain and ServeLearnBench tests, 2026-12-17)

The theory above predicted that transfer requires shared structure between experience and new tasks, at the
granularity the learner stores. Two further domains tested it, each pre-registered and adversarially reviewed:

| domain | measured shared structure | result (fresh vs experienced, same model and budget) |
|---|---|---|
| Continual-ARC held-out (ARC-AGI-2 evaluation) | q ~ 0 (0 of 1,106 family pairs) | no transfer; slightly harmful through the prompt (sections 2-6) |
| **Compositional grid worlds** (`results/swm3/cgw`), crossover of two primitive sets, 2 worlds, 48 test families | q > 0 by construction (shared primitives), 0 exact reproductions (gated) | **existing SWM: matched - unmatched +20.8 points solved [+6.3, +35.4], +28.4 per-call correctness [+18.9, +38.3]**, replicated per world on per-call; unmatched - fresh ~0. **Learned-primitive composition search: 89.6% vs 62.5% fresh at a third of the model calls; learned library 30/48 vs a zero-shot generic library 4/48**; coverage grows with families met (1-2 -> 14-16 of 24) |
| **ServeLearnBench** (`results/swm3/slbx`, subagent, verified), banking_l1 <-> banking_l2, -> retail_l1 | q+ (shared rules) and q- (rules the target REVISED), counted for free before any run | task-level: shared-rule tasks 0% -> 87-100%; revised-rule tasks 96-100% -> 0-6% (strong NEGATIVE transfer); no overlap (retail) no effect; irrelevant notes +0.7. Aggregate follows the mix: reverse pair +8.4 [+1.4, +15.7]; forward pair not significant, one window -12.6 |

**The law (fitted, not independently forecast):** Delta ~ a (q+ - q-) + (1 - q) delta_0 - kappa: forward transfer is
the rate a at which shared, still-valid structure is applied, minus the rate at which shared-but-revised structure is
misapplied, minus small context costs on unrelated tasks. ARC (q+ = q- = 0), CGW (q+ > 0, q- = 0) and SLB (both) are
three points on it.

**What a generalising learner therefore needs** (each now measured, not assumed):
1. Shared structure in the domain -- measurable in advance (cross-explanation rate, library information beyond the
   generator's own outputs, overlap counts).
2. Knowledge stored at the granularity of the shared structure: whole programs do not transfer to new compositions;
   learned primitives + composition search do (CGW: +27 points over fresh at a third of the inference), and learned
   primitives beat generic ones because experience fixes the domain's exact conventions.
3. Revision: transferred structure must be treated as a hypothesis in the new environment and confirmed or demoted
   by its evidence (SLB: revised rules turn transfer negative; a learner cannot tell shared from revised rules without
   the target's own feedback). This is the Bayesian Mechanism Revision Engine's job; the next experiment is to put it
   between memory and the agent in SLB, where the negative-transfer cases are known in advance.

### 8.1 Revision-gated transfer on ServeLearnBench (pre-registered amendment 3; subagent; re-run and verified)
Each transferred rule becomes a hypothesis with a discounted Beta status updated, after every serving block, from the
TARGET's own graded outcomes (the target's documents cannot be the gate: every hidden rule deviates from them by
construction). Forward pair (banking_l1 -> banking_l2, 151 tasks, 3 streams): the gate removes the negative transfer
(revised-rule tasks 5.6% with plain notes -> 100%) while keeping most of the gain (shared-rule tasks 69% vs 87% plain),
and is the only transfer arm with a positive whole-set effect: **+4.6 points vs fresh [+0.2, +9.1], +7.5 vs plain
notes [+2.2, +13.1]**; the revised rule was demoted within 1-2 blocks in every stream. Reverse pair: the pre-registered
gate FAILED (-2.2 vs fresh): a rule false in the first window and true from the second stayed hidden, because the
evidence model ignored the failures of the alternative decision. A post-hoc fix (amendment 4, exploratory, one stream)
counts those failures and restores the gain (+10.1 [+3.9, +16.6]) without harming the forward pair (+5.3). Learning on
the target itself dominates once a window of its feedback exists (+23.7 forward, +43.5 reverse); transfer is worth
most early and as a prior (gate + target learner +10.8 over target-only in the first window), and the gate must cover
locally learned rules too (a free-text target learner kept its own stale rule and lost 23 points in W1).

### 8.2 Form-level transfer and acquisition speed (pre-registered amendment 5; subagent; re-run and verified)
Rule forms are carried with their free parameters re-estimated from the target's graded outcomes. The source's
values are never shown.

**What it does:**
- It finds the target's values: electronics $642-670 (truth $650), cap $4,975-5,035 (truth $5,000).
- It fixes the revised-value tasks the gate cannot: 0 -> 80% forward, 25 -> 100% reverse. Reverse whole set:
  +22.8 [+16.3, +29.5] over fresh.

**What it does not do:**
- It does not acquire the target faster than learning on the target alone: serving -12.0 [-17.5, -6.5]. Compounding
  as pre-registered is not supported.
- The counts say why: the source's forms span 17 of the target's 67 hidden-practice serving tasks.
- Forms combined with a local learner gain +7.6 [+2.0, +13.6] on the test over the local learner alone (one stream,
  exploratory).

Synthesis across domains: `COMPOUNDING.md` section 8 (speed-up ≈ coverage x per-element gain - carrying cost).

### 8.3 ConceptARC (pre-registered; `results/swm3/conceptarc/RESULTS.md`)
**Positive:**
- The agent's own solved tasks, used as retrieved worked examples alongside a gated executable library, raise
  accuracy on new tasks.
  - VAL: +7.8 [+3.1, +13.0] on familiar concept groups, +7.3 [+0.5, +15.1] on unfamiliar ones (fragile). The gain is
    not concept-specific, and it is flat in experience.
  - Sealed FINAL: +4.2 [−2.6, +10.4], n.s.
- There is no negative transfer.

**Not achieved:**
- The cost of acquiring a new task does not fall.
- The gain does not grow with experience.

Transfer here is domain-level: it does not depend on concept-group overlap.
