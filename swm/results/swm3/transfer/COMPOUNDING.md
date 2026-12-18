# Compounding from first principles: what it requires of SWM, and the mechanism it implies (2026-12-17)

## 1. Two kinds of transfer, stated formally

Notation as in `THEORY.md`: generator q_theta (frozen LLM), task examples D, rule h*, memory M from experience.

* **Content transfer**: M carries information about the new rule: I(h*; M | D, theta) > 0. Every positive result so
  far is this (grid worlds: the new families reuse learned operations; ServeLearnBench: the new environment shares
  rules). It requires overlap q > 0 between experience and test, and it is bounded by q.
* **Compounding** (the goal): experience makes acquisition better on tasks whose rules share NOTHING with it:
  I(h*; M | D, theta) = 0, yet P_succ(f; M) > P_succ(f; empty).

These look contradictory: how can M help find h* if it carries no information about h*? The resolution is that the
generator is COMPUTATIONALLY BOUNDED. Shannon information ignores computation; what matters for a bounded learner is
**usable information** (Xu, Zhao, Song, Stewart, Ermon, ICLR 2020, "A Theory of Usable Information under Computational
Constraints"): for a predictive family V, the V-information I_V(D -> h*) can INCREASE under deterministic processing
of D, unlike Shannon information. Hence:

> **Compounding = experience increases the usable information the generator extracts from a new task's OWN data.**
> M need carry nothing about h*; it must carry a better way of LOOKING at any D.

## 2. The evidence that this channel exists and is large (measured, ARC-AGI-2 held-out)

* The information needed is already in D: the 2-3 examples determine the rule (the oracle's RULE and ROLES hints are
  functions of D, written by a model that saw D).
* The generator does not extract it: per-call correctness 7.3% on its reachable families.
* When the relevant structure is pointed out (ROLES: which entities and properties matter, not what happens),
  correctness rises to **34.6%** (oracle, amendment 5); the full rule to 61.8%.
* The generator cannot point it out to itself (self-focus: 5.5%, amendment 6), and unchecked or wrong focus HURTS
  (generic readings -1.3 points; a mismatched rule -5.3).

So the headroom is a factor of ~5 on reachable families, and the missing ingredient is **correct, task-specific,
VERIFIED focus**, computed from D by something other than the generator.

## 3. Why the current SWM cannot compound (implementation level)

Every route by which `EnsembleCarcLearner` uses experience on a new task (`ablate.py` R1-R5) delivers CONTENT:
programs of other tasks (`related`, `_try_transfer`), helpers offered as callables (`lib_source`, `render_knowledge`),
concepts as text. None of them computes anything about the NEW task's data. Helpers are perception code, but they are
OFFERED, not RUN: the generator must decide to call them and know what they return (on ARC it called them 0 times in
926 replies). Syllogism:

1. Compounding requires raising the generator's usable information from D (section 1).
2. A memory route raises it only if it transforms D into a form the generator uses better.
3. No SWM route transforms D: each adds text about OTHER tasks to the prompt.
4. Therefore no SWM route can compound, whatever is stored. (Observed: no transfer on ARC-AGI-2.)

## 4. The mechanism this implies: experience-grown analyzers that compute verified facts about each new task

* **Analyzers** (the memory that compounds): functions `feat(grid) -> value` that compute PROPERTIES of a grid
  (number of objects, bounding box of the largest object, symmetry, colours of singletons, ...). They are extracted
  from the stream's VERIFIED programs (the perception those programs' decisions rested on), deduplicated by behaviour.
  They carry no rule: a feature like "size of the largest object" says nothing about what a task does with it.
* **Invariant mining** (infrastructure, task-agnostic, like the verifier): every analyzer runs (sandbox) on every
  example input and output of the new task; relations that hold in EVERY pair are found (output property = input
  property; = constant; = k x; = +c; colour-set inclusion), and relations that hold for most tasks of a background
  corpus are discarded as trivial. The survivors are **facts about this task, checked on all its examples**.
* **Presentation**: the facts (and what they predict for the test input's output, e.g. its size) are shown to the
  generator as observations. They cannot be wrong about the examples (unlike readings), and they are specific to the
  task (unlike generic advice).
* **Why it compounds**: each new family experienced adds analyzers; more analyzers -> more of any new task's
  structure is turned into explicit facts -> higher usable information -> higher per-call correctness, on families
  that share no content with the experience. The second-order loop (not built yet): credit each analyzer by whether
  its facts appeared in tasks that were then solved, and rank by that learned prior.

## 5. Tests (pre-registered in `PREREG.md` amendment 7)

Free first (sandbox only): on the 24 D24 families, the validity of mined facts (do they hold on the held-out test
pair?), and their verification power (do they reject the logged consistent-but-WRONG programs while keeping the right
ones?), for four analyzer sets: experience-grown (from the ARC-GEN stream, which shares no family with ARC-AGI-2
evaluation), a minimal base set, a set written zero-shot by the same model with no experience (the control that
separates experience from "any analyzers"), and none. Then a cheap paid test of per-call correctness with the facts in
the prompt, on D24 and on the 24 never-used V24 families.

## 6. Results of the usable-information mechanism (amendments 7, 7b, 8): negative, and why

| test | none | base (4 generic) | generic (43, zero-shot) | experience-extracted (43) |
|---|---|---|---|---|
| offline: mined facts right on the test output, D24, 2 / 3-5 examples | | 33% / 61% | 25% / 53% | 25% / 50% |
| offline: same, V24, experience from the SAME distribution | | **65% / 86%** | 45% / 75% | 35% / 60% |
| online D24 (ARC-GEN experience), per-call P(correct), first wave | 0.8% (consistent 3.3%) | 1.7% | 0.0% (consistent 0%) | 0.0% (consistent 0%) |
| online V24 (same-distribution experience) | **6.7%** | | 1.7% | 1.7% (exp - none -5.0 [-14.2, 0.0]; exp - gen 0.0) |

Compounding through this mechanism is NOT supported; the facts HARM the generator. Why, formally:

1. **Multiple comparisons under few examples.** ~100 derived features give ~10^4 candidate relations; with 2-3
   examples many hold by coincidence. The background filter removes relations common to all tasks, not coincidences
   specific to this one. Most surviving "facts" are false about the rule (validity 25-60%), and the generator, told
   they hold, writes programs that satisfy them: consistency fell from 3.3% to 0% (D24).
2. **Perception learned from solutions is content one level down.** Analyzers extracted from solved families encode
   THOSE families' perception (tile sizes, separator colours, markers); on content-disjoint families they produce more
   coincidences than generic perception (V24 validity: experience 35%, generic 45%, minimal base 65%). The 4-analyzer
   base set is the most reliable precisely because it encodes the least.
3. **A learned reliability prior needs many same-environment tasks.** 25 stream tasks (other distribution) or 22 D24
   tasks (same distribution) were too few to estimate reliability per fact type: on ARC-GEN experience it did not
   transfer (law L7), on D24 experience no fact type cleared the threshold.

## 7. What compounding can mean, formally, and what SWM must store to do it

* **The strict reading is impossible.** If experience shares NO regularity of any kind with the test, no learner can
  improve on it (no-free-lunch). Something must be shared; the question is what level.
* **The achievable reading is inductive-bias learning** (Baxter, "A Model of Inductive Bias Learning", JAIR 2000): from
  n tasks drawn from the same ENVIRONMENT, a learner can learn a hypothesis space (a bias) under which NEW tasks of that
  environment need fewer examples / less search, although no new task's rule was ever seen. Conditions: (i) test tasks
  from the same environment as the experience; (ii) a learnable shared bias exists; (iii) n large relative to the
  complexity of the bias class.
* **Measured against these conditions:**
  - Compositional grid worlds: the environment's bias is its operation basis; n = 10 families suffices; acquisition of
    NEW families (new rules) falls from 14 model calls to 3-5 and solved rises from 62.5% to 89.6%; the learned basis
    improves with tasks experienced (1-2 -> 14-16 of 24). **This is learning-to-learn in Baxter's sense**: the test
    rules are new, the environment's bias is shared.
  - ARC-AGI-2 evaluation: no learnable shared bias was found at n <= 100 beyond what the generator already holds (no
    sub-tree reuse beyond the generator's own idioms; experience-derived perception less reliable than generic; facts
    harmful). Condition (ii) appears to fail at this scale; the benchmark is built so that every task needs a new
    insight.
  - ServeLearnBench: environments share rule FORMS with different parameters; the revised rules that turned transfer
    negative are "same form, new value". Condition (ii) holds at the form level, but only for the part of the target
    the source's forms span (section 8).
* **Implementation consequence.** SWM stores CONTENT (programs, helpers, concepts, notes). To compound it must store
  the BIAS explicitly, as objects that are re-instantiated on each new task: (a) a basis of verified operations with
  exact semantics + composition search (`swm2.gml.compose`: works); (b) rule FORMS with parameters re-estimated from
  the new environment (tested, section 8: works on what it spans); (c) a prior over hypothesis types, which needs many same-environment tasks before
  it can be trusted. Every stored bias element must also pass the revision gate, because a shared form with a changed
  value is the main source of negative transfer.

## 8. Form-level transfer on ServeLearnBench (pre-registered `results/swm3/slbx/PREREG.md` amendment 5; subagent; re-run and verified)

**Mechanism** (`experiments/swm3/slbx/forms.py`):
- One Haiku call per source memory turns its notes into rule FORMS: threshold, set and fixed rules. The source's
  values are dropped.
- Each free parameter is re-estimated online from the TARGET's graded serving outcomes, discounted by 0.8 per block.
- Before any evidence, a form is shown as "not yet estimated here: follow the documents".

The pair is banking_l1 -> banking_l2 (real benchmark, development scenarios only). Every arm serves the same 200
tasks in the same order. Measures:
- acquisition: per-block serving accuracy, and blocks to criterion (the first block at which the mean of 3 blocks
  reaches 0.80);
- test accuracy (151 tasks).

| arm | serving W0 / W1 | blocks to criterion W0 / W1 | test: revised-value class R+ (5) | test: all |
|---|---|---|---|---|
| fresh | 0.64 / 0.69 | never / never | 0 | 56.7 |
| revision gate (amendment 4) | 0.68 / 0.68 | never / never | 0 | 62.0 |
| **forms, parameters from the target (3 streams)** | 0.66 / 0.67 | never / never | **80** | 64.0 |
| target learning only (notes) | 0.71 / 0.86 | 6 / 2 | 100 | 80.5 |
| forms + target notes (1 stream) | 0.71 / 0.83 | 6 / **1** | 40 | **88.1** |

**Pre-registered verdict: compounding NOT supported.**
- (i) Faster acquisition than target-only learning fails: on serving, forms minus target-only is -12.0 [-17.5, -6.5].
- (ii) Keeping the shared-rule gain fails narrowly: 76.9 against a bar of 77.2.
- (iii) Revised rules recovered better than the gate holds: +26.2 [+2.4, +50.0].
- What the mechanism does, it does correctly:
  - Re-estimated parameters land on the target's true values: electronics threshold $642-670 (truth $650; the source
    notes said $545); limit cap $4,975-5,035 (truth $5,000).
  - Revised-value tasks go from 0% to 80% (forward pair). In the reverse pair they go from 25% to 100%, and the whole
    set is +22.8 [+16.3, +29.5] over fresh.

**Why there is no net speed-up, from the counts** (free, from the task definitions):
- Of the 200 serving tasks, the documents already decide 133.
- Of the 67 hidden-practice tasks, the source's forms span **17**.
- The other **50** follow rules that no source form names (same-day cap, travel limit, new-payee threshold).
- On the 17 spanned tasks, forms do acquire faster: 0.83 vs 0.00 for target-only in W0 blocks 3-5 (exploratory, tiny
  n). That is diluted by the 50 tasks where forms cannot help and a parameter estimator cannot propose a new form.

### 8.1 One law across the three domains

**Acquisition speed-up ≈ c · g − κ**, where:
- c = the share of what the target must acquire that the transferred bias spans;
- g = the per-element gain on spanned items;
- κ = the cost of carrying it (context, misleading stale values).

| domain | coverage c | observed |
|---|---|---|
| compositional grid worlds | high (shared operation basis, by construction) | 3-5 calls instead of 14; 89.6% vs 62.5% solved |
| ServeLearnBench banking_l1 -> l2 | 17/67 ≈ 0.25 | g large on spanned tasks, net ≈ 0 alone; forms + local learning +7.6 [+2.0, +13.6] test vs local learning alone |
| ARC-AGI-2 evaluation | ≈ 0 (0 of 1,106 family pairs share content; no learnable shared perception found) | ≈ 0 to negative; κ dominates |

### 8.2 What it would take, at the implementation level

1. **Bias objects, not content.** Store bases, forms with free parameters, and hypothesis-type priors, each
   re-instantiated from the new environment's evidence. Built and verified: `swm2.gml.compose`, `forms.py`.
2. **Proposal and estimation in one learner.**
   - Transferred forms are re-estimated; the local learner may add NEW forms; conflicts are resolved by evidence, not
     by whichever text the executor reads last.
   - The forms + notes run showed both the gain (+7.6) and the failure: free-text notes overrode a correctly
     re-estimated threshold, so R+ fell from 80% to 40%.
3. **Interaction-aware evidence.** A failure informs a parameter only if no other rule explains it. The W0
   electronics estimate drifted to about $710 (truth $650) because daily-cap failures were credited to it.
4. **Measure where c is high, on real data.** Real-benchmark sequences where later tasks re-use earlier forms with new
   values or compositions are candidates: Continual-ARC's other tracks, and ConceptARC (concept groups). The
   prediction to test is speed-up ∝ c.

## 9. ConceptARC: a real benchmark with shared concept structure (`results/swm3/conceptarc/`)

**What was built** (`swm2.cl`): an agent whose experience enters the COMPUTATION, not only the prompt.
- executable library: stages, plus typed object predicates and actions that recombine;
- composition search with learned trust;
- a recognition prior;
- episodic programs;
- worked-example retrieval.

All of it is learned label-free from the agent's own verified programs.

**Pre-registered findings.**
- **Accuracy, VAL:** **+7.8 [+3.1, +13.0]** on familiar concept groups and +7.3 [+0.5, +15.1] on unfamiliar ones. The
  gain is NOT concept-specific (B ≈ C, audit), and it is already present at 8 tasks.
- **Accuracy, sealed FINAL:** +4.2 [−2.6, +10.4] and +3.6 [−4.7, +12.5], not significant.
- **Cost:** model calls fall about 0.3 per task, but dollars per task do not fall (VAL +16%).
- **No growth** of the gain from 8 to 32 experienced tasks.

**Formal reading, in the terms of section 8.1** (speed-up ≈ c · g − κ):
- **Domain-level coverage is high and saturates quickly.** Every ConceptARC task shares "how such puzzles are
  solved", so a few worked examples carry it, and the gain is the same for familiar and unfamiliar groups.
- **Concept-level coverage is real but unexploited.** With perfect, label-assisted retrieval, same-group experience
  helps per-call success somewhat more than other-group experience. Label-free retrieval reaches only 0.21
  precision@3.
- **Zero-call coverage at 32–64 tasks is too low to be trusted.** Leave-one-task-out agreement is 1/26.
- **κ (prompt tokens and extra thinking) is about as large as the calls saved.** So the cost curve stays flat.

**What it would take.**
- Concept-level retrieval or abstraction that is accurate WITHOUT labels.
- A library dense enough in small typed pieces that trusted zero-call coverage grows.
- Context that pays for itself in thinking saved.
- Section 8.2's learner that both proposes and re-estimates.

The north-star curve (cost falling with experience) was not achieved on this benchmark.
