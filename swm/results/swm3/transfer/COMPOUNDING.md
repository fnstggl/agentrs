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
    negative are "same form, new value". Condition (ii) holds at the form level. Test running (form-level transfer
    with parameters re-estimated from the new environment's feedback; acquisition speed as the compounding measure).
* **Implementation consequence.** SWM stores CONTENT (programs, helpers, concepts, notes). To compound it must store
  the BIAS explicitly, as objects that are re-instantiated on each new task: (a) a basis of verified operations with
  exact semantics + composition search (`swm2.gml.compose`: works); (b) rule FORMS with parameters re-estimated from
  the new environment (being tested); (c) a prior over hypothesis types, which needs many same-environment tasks before
  it can be trusted. Every stored bias element must also pass the revision gate, because a shared form with a changed
  value is the main source of negative transfer.
