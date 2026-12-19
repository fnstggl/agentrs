# ConceptARC: does experience make acquiring NEW tasks cheaper? Pre-registration (2026-12-18)

Written before any model call of group `p4ca`. Amendments are appended below, each written before the runs it
governs.

## North star
The marginal cost of acquiring a genuinely new task, as a function of accumulated experience, with a frozen base
model and retained earlier abilities. Memoryless agent = flat line; continual learner = falling line.
**Primary measure:** model calls (and tokens / USD) until the first demonstration-verified program, on tasks never
experienced, capped at the per-task budget; unsolved tasks are charged the cap.

## Data (`experiments/swm3/conceptarc/data.py`)
- ConceptARC corpus @ 0e67da6: 16 concept groups x 10 tasks, 3 test inputs each. The 16 Minimal tasks are not used.
- Groups are split by a fixed seed into halves GA and GB (8 groups each).
- Each group's 10 tasks are split into:
  - EXP 4: the experience stream;
  - DEV 2: development test, used freely, so exploratory only;
  - VAL 2: confirmatory test, run once under criteria written before it runs;
  - FINAL 2: sealed. The loader refuses these without an explicit unseal, which only the final run may set.
- Split digest: sha256 `e9767ae5bc222bf0...` (printed by `data.py`).
- The agent never sees concept-group names: tasks are given under opaque keys. Labels are used only in analysis.

## Levels of generalisation (reported separately)
- **A. New instances of an experienced task:** EXP tasks' test inputs 1-2, after the stream experienced test input 0.
- **B. Unfamiliar tasks of an experienced concept group:** DEV/VAL tasks of the stream's own half.
- **C. Unfamiliar concept groups:** DEV/VAL tasks of the other half.
- **D. Learning new concepts faster:** after experience on one half, the agent learns ONLINE through the other half's
  EXP tasks group by group. Measure: the within-group cost curve (task 1..4 of each new group), against a fresh agent
  learning online on the same sequence.

## Learning is label-free
The agent learns only from demonstration pairs and its own demo-verified programs. It never sees test outputs, so it
could run under the official protocol, which gives no feedback. Test outputs are used only for scoring.

## Agent under test: continual library learner (`swm2.cl`)
**Per task:**
1. Composition search over library stages (no model call).
2. Claude Haiku 5.5 writes `transform` programs, with the recognition prior's top 12 library entries defined in its
   namespace and listed in its prompt. Rounds of 2 samples, repairing the best near-miss, up to 10 calls; stop at
   the first round that yields a demo-verified program.
3. Up to 3 predictions per test input.

**After each task:**
- Credit assignment updates library statistics and the recognition prior.
- The verified program is refactored into library calls plus new general functions. A function is admitted only if
  the refactored program reproduces every demo output and the original program's test outputs.
- The program is stored as an episode.

With an empty library it is exactly the memoryless agent (same prompt, same budget).

## Arms (same model, same per-task budget, same test inputs)
| arm | state |
|---|---|
| fresh | empty, frozen |
| cl@n | snapshot after n stream tasks (n = 0, 8, 16, 32), frozen |
| cl-other@n | snapshot from the OTHER half's stream: the irrelevant-memory control at group level (it is level C for those tasks) |
| generic | size-matched zero-shot library written by the model without seeing any task, frozen |
| local | empty start, learning online on the test tasks themselves |
| swm | the existing SWM learner (EnsembleCarcLearner), its own stream then frozen |
| new arms | amendments, before they run |

## Measures
- **Acquisition cost:** model calls, tokens, USD and wall time until the first verified program.
- **Accuracy per test input:** top-1 ("first attempt") and any-of-3 (official allowance).
- **Cost curves:**
  - cost on a fixed probe set against the snapshot's experience n;
  - the prequential online curve (cost of each new stream task against its position);
  - learning-curve area.
- **Retention:** level A, and re-solving earlier stream tasks from the final state.
- **Negative transfer:** per-task paired differences; any task that is worse with experience is listed.

## Analysis
- Paired over tasks; bootstrap 95% intervals over tasks, clustered by concept group.
- DEV results are exploratory. Confirmatory claims come only from VAL, under criteria appended here before the VAL
  run, and from the sealed FINAL split once.

## Budget
- Group `p4ca`, cap 20 USD, inside the session's hard cap (96 USD; 61.18 spent before this program).
- Any raise is recorded here before it is used.

## Amendment 1 (2026-12-18; written before any call of the v2 streams): typed object rules + relevance gate

**DEV results of v1 (exploratory).** Snapshots after 8 and 16 tasks change accuracy by −2.8 to −6.8 points against
the memoryless agent and reduce calls only on familiar groups (GA16: −0.67). Only 1 of 32 DEV tasks has a
behaviourally relevant library stage.

**Diagnosis.** v1's library stages weld a property and an action into one task-specific grid operation, so they
cannot recombine. Showing 12 entries in the prompt with no relevance evidence costs accuracy (κ).

**Change (v2; `swm2.cl.objrule`, cfg `base=True`, `api_gate="ground"`):**
- A shared typed interface: objects, predicate, action. Two generic combinators, `apply_rule` and `select_crop`.
- Three generic segmenters are architecture, present at zero experience.
- The abstraction step factors object rules into SEPARATE predicates and actions.
- A model-free search over segmenter × predicate (× negation) × action, and over crops, runs before the model.
- The prompt shows only entries with evidence for THIS task:
  - stages that make constructive progress on every demo;
  - typed entries or helpers used by at least 2 tasks and scoring above the median prior.

  When nothing qualifies, the prompt is the memoryless one.

**Prediction.** Zero-call coverage of new tasks grows with experience, faster than the library grows (pieces
recombine), first at level B, then at C.

**Falsifier.** After the full 32-task stream, the zero-call share on DEV is no larger than v1's (≈ 0.03), or accuracy
stays below the memoryless agent.

## Amendment 2 (2026-12-18): v3 (worked-example retrieval + trust-gated library)

Written while the first v3 DEV runs were starting. DEV is exploratory, so no confirmatory claim rests on them.

**Exploratory DEV findings that motivate v3**
1. **v1 library at 32 tasks:** 10% of tasks solved with zero calls (19% at level B). Those solutions are mostly wrong,
   and accuracy changes by −8.1 [−17.8, 0.0]. Each added entry is another chance for a composition to fit 2–3
   demonstrations by accident.
2. **v2 typed library at 32 tasks:** reuse rises (9 entries used by ≥2 tasks), and a recombined predicate + action
   fires on an unfamiliar-group task. But in a leave-one-task-out replay only 1 of 26 experienced tasks gets a
   zero-call solution that agrees with its verified program.
3. **ASSISTED context** (the experimenter's labels pick 3 same-group experienced tasks: one example + verified
   program each):

   | arm | share of calls producing a verified program | calls per task |
   |---|---|---|
   | memoryless (2 repeats) | 0.55 / 0.60 | 2.78 |
   | other-group context (format control) | 0.64 | — |
   | same-group context | 0.77 | 2.26 |

   Accuracy with same-group context: +2.7 [−7.0, +10.9].
   So the right experience makes acquisition cheaper, and the bottleneck is finding it.
4. **Label-free retrieval of same-group experience:** structural similarity gives precision@3 of 0.21 (chance 0.06).

**v3 (cfg `examples=3`, `trust="calibrated"`, `base`, `api_gate="ground"`)**
- The agent keeps a bank of its own solved tasks: one demonstration + the verified program each.
- Before the model's first call it retrieves the 3 structurally nearest (z-scored cosine over generic change
  descriptors) and shows them as worked examples.
- Zero-call library solutions are accepted only for entries with ≥2 agreements in a consolidation replay; otherwise
  the solution becomes one candidate next to the model's.

**Primary measure added (more sensitive than calls in rounds of 2):** the per-call verified rate p, the share of
model calls that produce a demonstration-verified program. Expected calls for one-at-a-time sampling are 1/p.
Reported per task, paired, bootstrapped.

**Prediction.** p rises with bank size n (8 → 16 → 32) at level B, and less at level C. Accuracy is not lower than
the memoryless agent.

## Amendment 3 (2026-12-18; written before ANY call on VAL tasks): confirmatory test of v3 on VAL

**Frozen configuration** (no further change to code or prompts before the VAL runs):
- cfg `{"base": true, "api_gate": "ground", "examples": 3, "trust": "calibrated"}`, medium effort (client default);
- k = 2, ≤ 10 calls;
- states `stream2_GA/snapshots/s32bc.json` and `stream2_GB/snapshots/s32bc.json`, built from the v2 streams on the
  EXP tasks: library + prior + episodes + bank of 29 own solved tasks each + trust calibration.

The code hashes are recorded in each run's meta.json.

**Runs on the 32 VAL tasks (all 3 test inputs):**
- fresh × 2 repeats;
- v3@GA32 × 2 and v3@GB32 × 2 (crossover: each VAL task is level B for its own half's state and level C for the
  other's);
- secondary: v3@GA08 and v3@GA16 × 1, for the experience curve. Their snapshots get banks and calibration exactly as
  s32 did.

**Hypotheses and decision rules.** Bootstrap over tasks clustered by concept group; repeats averaged per task first.
- **H1 (familiar concepts, accuracy).** Per-input any-of-3 accuracy, v3 (own-half state) − fresh. Supported if the
  95% CI excludes 0 from below.
- **H2 (north star, cost).** USD per task, v3 (own-half state) − fresh. Supported if the 95% CI is below 0.
  Prediction from DEV: NOT supported. On DEV, v3 costs $0.008–0.009 against $0.007, because worked examples add
  input and output tokens.
- **H3 (unfamiliar concepts, no negative transfer).** Per-input accuracy, v3 (other-half state) − fresh. Negative
  transfer is declared if the 95% CI lies below 0.
- **Also reported:** calls, per-call verified rate, top-1, tokens, and paths. Experience curve: n = 8, 16, 32 (GA,
  levels B and C).

FINAL (sealed) and the official-protocol run are specified in a later amendment, before they run.

## VAL result (amendment 3, as pre-registered; `val_confirmatory.json`)
| hypothesis | estimate | verdict |
|---|---|---|
| H1, familiar-concept accuracy | **+7.8 points [+3.1, +13.0]** (84.9% vs 77.1%) | supported |
| H2, cost | +$0.0013 [+0.0001, +0.0026] per task | not supported, as predicted |
| H3, unfamiliar concepts | +7.3 [+0.5, +15.1] | no negative transfer; the effect is positive |

Calls fall in both conditions: −0.31 [−0.56, −0.06] and −0.38 [−0.78, −0.03].
The GA experience curve (n = 8, 16, 32) is flat within noise.

## Amendment 4 (2026-12-18; written before any call on FINAL tasks and before the official-protocol run)
**Configuration.** Frozen as in amendment 3. One addition: `learn_batch` (parallel abstraction calls, sequential
merge) for the online run, tested in `tests/swm2/cl`. Group sub-cap `p4ca` raised from 20 to 26 USD, inside the
unchanged 96 USD session cap.

**(A) FINAL split, frozen crossover** (the sealed 32 tasks; unsealed only for this run and the official run).
- Arms: fresh × 2, v3@GA32 × 2, v3@GB32 × 2.
- Hypotheses, as on VAL:
  - **H4:** familiar-concept accuracy gain > 0 (CI excludes 0);
  - **H5:** negative transfer on unfamiliar concepts is declared if the CI lies below 0;
  - **H6:** cost lower (predicted not supported).

**(B) Official protocol.**
- All 160 corpus tasks (480 test inputs), in one seeded order (`official-order`).
- Scoring: per test input, correct if any of up to 3 predictions matches; top-1 also reported.
- No feedback of any kind.
- Arms:
  - **fresh:** memoryless, every task from the empty state;
  - **v3-online:** starts EMPTY and learns ONLINE through the 160 tasks, label-free. It is prequential: each task
    is scored before anything is learned from it. Batches of 8 run in parallel from the same state.

  The online arm uses only information any zero-shot solver also has (demonstrations and its own programs). It does
  not use the earlier streams.
- **Reported:** overall per-input accuracy for both arms, paired difference, prequential curves (accuracy and cost by
  position), the FINAL-split subset, cost per input. Published systems are compared with their attempt counts and
  base models stated; any SOTA statement must be like-for-like.
- **Caveat stated in advance.** DEV, VAL and EXP tasks were used in development, so only the FINAL subset of the
  official run is untouched.

## FINAL result (amendment 4A, as pre-registered; `final_confirmatory.json`)
| hypothesis | estimate | verdict |
|---|---|---|
| H4, familiar concepts | +4.2 points [−2.6, +10.4] (90.6% vs 86.5%) | **NOT supported** |
| H5, unfamiliar concepts | +3.6 [−4.7, +12.5] | no negative transfer declared |
| H6, cost | −$0.0001 [−0.0022, +0.0021] per task | not supported |

The direction matches VAL: on familiar concepts 8 tasks are better and 4 worse. But the confirmatory gain does not
replicate at significance on the sealed split, where the memoryless agent is stronger (86.5% vs 77.1% on VAL).

## Amendment 5 (2026-12-18; written right after launching the runs, before seeing any of their results): levels A and D
- **Level A** (`levelA_GA32`): the frozen v3@GA32 state on its own 32 EXP tasks, all 3 test inputs. These are new
  instances of experienced tasks (inputs 1-2 were never scored in the stream; input 0 was). It also measures
  retention.
- **Level D** (`run_d.py`):
  - Two agents learn online through GB's 32 EXP tasks, one concept group at a time (4 tasks per group, groups in a
    seeded order), with the v3 configuration. Both see the same sequence.
  - One starts from v3@GA32 (experienced on the other half); one starts empty.
  - Measure: calls, USD and accuracy on the k-th task of each new group, k = 1..4.
  - Learning new concepts faster means a steeper within-group decline for the experienced agent.
  - Exploratory: one sequence per arm.

## Independent audit and corrections (2026-12-18; `AUDIT.md`)
A separate agent recomputed everything with its own code. It found:
- **Numbers:** all reproduced; 448/448 task-runs re-scored correctly.
- **Leakage:** none. The states contain only their own half's EXP tasks, and no test output appears in any prompt.
- **Sealing and code:** sealing held, as far as local evidence can show; VAL and FINAL ran behaviourally identical
  code.

**Corrections to the result sections above.** The amendments themselves are unchanged.
1. **H1 is supported, but not as concept-specific transfer.** B ≈ C (B − C +0.5 [−4.7, +5.2] on VAL). The curve is
   flat from n = 8. VAL has no arm with a FIXED, non-accumulated set of worked examples, so a generic few-shot effect
   cannot be separated from accumulated experience.
2. **Amendment 2's prediction failed.** It said the per-call verified rate at B would rise with n. It fell:
   +0.101 (n = 8), +0.054 (16), +0.014 (32). That rate, B − fresh, is +4.2 [−1.3, +11.0], n.s. Top-1 at B is +5.2
   [−1.6, +12.5], n.s.
3. **H3 was a test for negative transfer, not for a positive effect.** "The effect is positive" was not
   pre-registered and is fragile: cluster t-interval [−0.8, +15.4], p ≈ 0.07.
4. **Fewer calls is not a cost win.** The call reduction is fragile (B: p ≈ 0.06; C: p ≈ 0.13). The pre-registered
   cost measure (USD) moved the wrong way on VAL: +16%.
5. **FINAL duplicate.** FINAL task MoveToBoundary10 has demonstrations byte-identical to EXP task MoveToBoundary9.
   - The v3@GA32 agent reused the stored program (0 calls) and scored 0/3 on it in both repeats.
   - Excluding it, H4 = +5.4 [−1.0, +11.8], still not supported.
   - Partial demonstration overlaps: SameDifferent2 (FINAL) / SameDifferent3 (EXP), and TopBottom3D3 (VAL) /
     TopBottom3D1 (DEV, different outputs).
6. **Exploratory pooled VAL + FINAL (not pre-registered):** B − fresh +6.0 [+1.3, +11.5]; C − fresh +5.5
   [−0.3, +11.7].
7. **Labels.** `final_confirmatory.json` now labels its verdicts H4–H6.

## Amendment 6 (2026-12-18; post-hoc exploratory, written before running it): fixed vs retrieved worked examples
**Question.** Is the VAL gain an accumulated-experience effect or a generic few-shot effect?

**Arm.** Identical to v3@GA32 and v3@GB32 on VAL, except that every task is shown the SAME 3 worked examples: the
first 3 entries of the state's bank, i.e. the first 3 tasks the stream solved. Nothing is retrieved
(`run_fixed.py`). One repeat each.

**Reading.**
- If fixed ≈ retrieved (difference within ±3 points), the VAL gain is a generic few-shot effect.
- If retrieved beats fixed, retrieval from accumulated experience adds to it.

**Status.** Exploratory, because VAL has already been used once.

## Amendment 6 result (post-hoc, exploratory; `val_fixed_control.json`)
Fixed set of the first 3 solved tasks vs retrieval from 29, on VAL:

| contrast | B | C | pooled |
|---|---|---|---|
| fixed − fresh, accuracy | +6.3 [+1.0, +12.0] | +5.2 [−0.5, +12.5] | **+5.7 [+1.0, +10.4]** |
| retrieved − fixed, accuracy | +1.6 [−3.1, +6.3] | +2.1 [−2.6, +7.3] | **+1.8 [−1.8, +5.7]** |

Cost: fixed − fresh +$0.0016 (B); retrieved vs fixed ≈ 0.

**Reading, as pre-registered:** retrieved ≈ fixed (within ±3 points). MOST of the VAL gain is a generic few-shot
effect, available after the agent's first 3 solved tasks. Accumulating and retrieving more experience adds at most
about 2 points, not significantly.

## Amendment 4B and 5 results
**Official protocol** (`official.json`): memoryless 83.1% (399/480) vs online continual 87.3% (419/480).

| measure | difference [95% CI] |
|---|---|
| accuracy, any of 3 | +4.2 [+0.2, +9.2] |
| first attempt | −1.3 [−5.2, +3.1] |
| USD per task | +0.0017 [+0.0003, +0.0033], +24% |
| FINAL subset | −1.0 [−9.4, +8.3] |

The gain comes from more distinct verified candidates (attempts 2–3), not from a better first choice. Cost does not
fall along the prequential curve.

**Level A** (`levelA_GA32`): 26/32 experienced tasks answered from episodes with no call; calls 0.56 vs 2.50;
accuracy 81.2% vs 86.5%. A stored program keeps the original attempt's quality, and there is no forgetting.

**Level D** (`levelD.json`): no faster learning of new concepts: accuracy −1.0 [−10.4, +9.4], calls −0.19.

## Amendment 7 (2026-12-18; written before any call on ConceptARC-100): FITTED shared factors vs APPENDED abstractions
**Data.** ConceptARC-100 (mainlp, generated; 3 examples and 10 test queries per task), kept on the container only.
- Excluded: 9 tasks that reuse an input grid of an original ConceptARC task.
- Concepts: the 4 with the most (selector, action) overlap between a seeded 12/12 split of their tasks: CleanUp,
  CompleteShape, FilledNotFilled, Order. The rule was fixed before any run, and the generator specs are used only to
  choose concepts and in analysis.
- EXP: 48 tasks. HELD_B: 48 tasks of the same concepts. HELD_C: 16 tasks of the other 12 concepts.

**$0 finding that motivates it** (`ca100_factor_coverage.json`). After 64–128 tasks:
- 48% of new tasks have every part (layout, selector, action) seen before;
- 13% have their whole rule seen before.

Generalisation that makes later tasks easier lives in the parts. Appending instances cannot reach it.

**Arms (all $0 except building).** The same 48 verified memoryless programs for the EXP tasks feed:
- (a) per-task abstraction (`learn.abstract`, today);
- (b) JOINT compression (`learn.compress`): batches of 8 programs refactored together into shared objects,
  predicates, actions and stages, written in terms of the library built so far; every refactored program must
  reproduce its task's examples and original test outputs;
- (c) templates (instances with lifted colours).

**Measures.** Zero-call coverage on HELD_B and HELD_C (stage search, object-rule search, templates); precision over
the 10 test queries; library size; entries reused by ≥ 2 EXP tasks. Memoryless costs of EXP and HELD tasks are
recorded as the reference.

**Hypotheses.**
- **F1:** coverage(b) > coverage(a) on HELD_B, with precision(b) ≥ precision(a).
  Falsified if coverage(b) ≤ coverage(a), or precision drops by > 10 points.
- **F2:** in (b), the share of entries reused by ≥ 2 EXP tasks exceeds (a)'s.

**Budget.** ≤ $2.5 (group `p4ca`).

## Amendment 8 (2026-12-18; before the runs): contraction test, fitted vocabulary + learned recognition
**Debugging so far** (all $0 except the builds).
- Joint fitting: first attempt lost 16/35 programs to JSON escaping, and random batches shared nothing.
- Fixed by similarity-grouped fitting with robust parsing.
- Two implementation bugs fixed: `used_names`/`deps_of` ignored functions passed as values (`apply_rule(grid, seg,
  pred, act)`), and typed entries were never checked against the object interface.
- Zero-call coverage on HELD_B: append library 7/48 (86% precise), fitted library 2/48, structural templates over
  fitted programs 1/48.
- Ceiling from the generator's own programs (params abstracted): only 9/48 HELD_B tasks have a whole program
  structure seen in EXP, though 78% of their op-subtrees are seen. Programs average ~10 nested ops.
- So at 48 tasks the zero-call channel is near its ceiling. The realistic payoff of a fitted vocabulary is
  CONTRACTION: the model composes known parts instead of writing from scratch.

**Test.** The first 24 HELD_B tasks, solved twice:
- (a) memoryless;
- (b) with the fitted library (`lib_fit_grouped2.json`) defined, its recogniser's top-12 active entries listed in
  the prompt, and zero-call search first.

Measures: output tokens per call, USD per task, calls, accuracy over 10 queries.

**C-hypothesis:** (b) lowers USD per task by ≥ 20% at ≥ equal accuracy.
**Falsified if** USD is not lower, or accuracy drops by > 5 points.

## Amendment 8 result and amendment 9 (2026-12-18; written before the decomposition runs)
**Amendment 8 result** (`ca100_contraction.json`, 24 HELD_B tasks): the fitted DSL + recogniser changes
- USD per task by −15% [−41%, +5%]: C-hypothesis not supported (bar: −20%);
- accuracy by +7.9 [−10.4, +26.3];
- output tokens per call by only −4%.

The library was used in 11/24 programs, but only generic helpers (cells, components, bounding boxes). The
concept-level parts were retired because only 14/35 whole-program rewrites verified.

**Debug finding** ($0, `selection_probe.py`). Verified at the level of ONE factor against the data, an existing
learned (segmenter, predicate) reproduces exactly which objects change on every demonstration:
- EXP: 37/48;
- HELD_B: 28/48;
- HELD_C: 9/16.

Whole-program reuse is 1–7/48. Diagnosis: the bottleneck is all-or-nothing whole-program verification, not missing
shared structure.

**Amendment 9: decomposed acquisition.** For each of the first 24 HELD_B tasks whose selection is matched:
- the model is told the verified fact "on every example, the objects that change are exactly those selected by SEG
  / PRED(params)";
- both functions are defined in its namespace;
- it must work out only what happens to them.

Compared with the memoryless arm on the same tasks.

**D-hypothesis:** USD per task lower by ≥ 20% at ≥ equal accuracy. Falsified otherwise.

## Amendment 9 result and amendment 10 (2026-12-18; before the low-effort runs)
**Amendment 9 result** (`ca100_decomp.json`, 20 HELD_B tasks with a verified selection):
- USD per task −16% [−42%, +8%] (D not supported);
- accuracy −2.5 [−19.5, +15];
- output tokens per call −3%.

**Debug finding.** Output per call is 5.5–5.9k tokens in EVERY arm (memoryless, fitted DSL, verified decomposition).
Thinking length is set by the effort level and question type, not by how much of the problem is already solved. The
two contractions seen so far are low effort (−30%) and the narrow check question (2.3k tokens).

**Amendment 10.** The same 20 tasks; memoryless and decomposed at LOW effort.

**E-hypothesis:** decomposed + low effort reaches the accuracy of memoryless + medium effort (within 5 points) at
≥ 30% lower USD; and decomposition protects accuracy at low effort (decomposed-low > memoryless-low).

## Amendment 10 result (`ca100_effort.json`, 20 HELD_B tasks with a verified selection)
| arm | accuracy | USD/task | calls | output tokens/call |
|---|---|---|---|---|
| memoryless, medium | 72.0% | 0.0140 | 4.8 | 5,684 |
| decomposed, medium | 69.5% | 0.0119 | 4.1 | 5,497 |
| memoryless, low | 64.5% | 0.0093 | 5.8 | 3,074 |
| decomposed, low | 67.0% | 0.0076 | 4.7 | 3,011 |

**Decomposed-low vs memoryless-medium:** USD −0.0064 [−0.0105, −0.0028], i.e. **−46%** (cost part of E met);
accuracy −5.0 [−20.5, +9.0] (accuracy parity inconclusive).
**Decomposed-low vs memoryless-low:** accuracy +2.5 [−12, +18.5], n.s. (protection part of E not supported); USD −17%.

**Mechanism.** Effort sets thinking per call. Decomposition does not change it but reduces calls by 15–19%.

## Amendment 11 (2026-12-18; written before any call of the part engine): part-based acquisition
**Why the earlier fixes are not enough.** Telling the model more did not change how much it thinks (amendments
8–10). Experience must change how the SYSTEM solves.

**The engine** (`swm2.cl.decompose.PartEngine`). Each task is decomposed against its demonstrations, part by part,
each part verified on its own:
1. a known (segmenter, predicate) reproducing exactly which objects change + a known action reproducing every output
   → zero model calls;
2. known selection, missing action → ONE narrow low-effort question for the action only, verified as that part;
3. no known selection → a narrow low-effort question for the predicate (objects labelled changing/unchanged), then
   the action;
4. otherwise full generation (the memoryless procedure).

Every verified part is admitted and composes with every earlier part.

**Experience.** The engine runs once through the 48 EXP tasks, starting from the base segmenters. Tasks that fall
back to step 4 reuse the cached memoryless run of the same task.

**Evaluation** (frozen; each held-out task gets its own copy of the library). Arms on HELD_B (48) and HELD_C (16):
- engine + EXP parts;
- engine + empty library;
- memoryless (cached HELD_B runs; a new HELD_C run).

**G-hypotheses.**
- **G1:** engine + EXP parts costs less per task than engine + empty AND less than memoryless on HELD_B, at accuracy
  within 5 points.
- **G2:** the same on HELD_C (unfamiliar concepts).
- **G3:** the share of tasks solved with 0 or 1 narrow call is higher with EXP parts than with an empty library.

Falsified, each, by the opposite sign or by an accuracy drop greater than 5 points.

## Amendment 11 result and amendment 12 (2026-12-18; before the gated runs)
**Amendment 11 result** (`ca100_partengine.json`). G1 and G2 are falsified. Engine + EXP parts vs engine + empty
library:
- HELD_B: accuracy −9.2 [−17.5, −1.0], cost ≈ equal;
- HELD_C: accuracy −10.6 [−23.8, −1.9].

Both engine arms cost more than the memoryless agent: failed narrow attempts add overhead. Cheap-path tasks with EXP
parts were 79% accurate (HELD_B) and 36% (HELD_C).

**Debug.** Reused library predicates that fit 3 demonstrations by chance pick the wrong selection, and the more parts
the library has, the more such fits exist. The same under-determination failure, now at the part level.

**Amendment 12.**
1. **Label-free part reliability** (`part_reliability`). Every part that fits an EXP task's main demonstrations is
   re-checked on that task's 7 ALTERNATIVE demonstration sets (ConceptARC-100-8; demonstrations only). 448 checks:
   22 parts have a record, 15 are reliable (rate ≥ 0.7). The engine reuses only reliable parts, ranked by record.
2. **Agreement gate.** A narrow answer is accepted only if two independent narrow answers verify and agree on the
   test inputs.

Arms on HELD_B and HELD_C: engine + calibrated EXP parts (gated), and engine + empty library (gated).
**H-hypothesis:** with calibration, EXP parts no longer cost accuracy relative to the empty library (difference ≥ −2
points), and cost per task is lower than with the empty library.

## Amendment 12 result (`ca100_pe2.json`)
| arm | HELD_B accuracy | HELD_B USD/task | HELD_C accuracy | HELD_C USD/task |
|---|---|---|---|---|
| engine + calibrated EXP parts (gated) | 72.5% | 0.0167 | 71.3% | 0.0138 |
| engine + empty library (gated) | 66.2% | 0.0175 | 73.8% | 0.0154 |
| memoryless | 65.4% | 0.0159 | 68.8% | 0.0099 |

**EXP − empty:**
- HELD_B: accuracy +6.3 [−1.7, +13.8], USD −0.0007 [−0.0026, +0.0011];
- HELD_C: accuracy −2.5 [−6.9, 0.0], USD −0.0016 [−0.0035, +0.0001].

**H:** accuracy is no longer hurt on HELD_B. On HELD_C, −2.5 misses the −2 bar narrowly. Cost is lower than the empty
engine in direction, not significantly.

**What calibration fixed.** Cheap-path tasks are now 94% accurate (HELD_B, 10 tasks, $0.0037 each), against 79% and
36% before.

**What remains.** Neither engine is cheaper than the memoryless agent. Fallback tasks pay +$0.0026 to +$0.0053 for
failed narrow attempts. A known-reliable-part-only policy (estimated from these runs) equals memoryless cost and
accuracy, because only 4/48 HELD_B tasks have a reliable known part at 48 experienced tasks.

## Amendment 13 (2026-12-18; written before any call of the online stream): does cost per new task fall with experience?
**Stream.** 150 NEW ConceptARC-100 tasks of the same 4 concepts: not EXP, HELD_B or HELD_C, and none of the 9
excluded. Seeded order.

**Learner.** The amendment-12 engine: calibrated part reuse, agreement-gated narrow answers, full-generation fallback.
- Starts from the calibrated EXP library (48 tasks of experience).
- Runs ONLINE and prequentially, in batches of 10: each task is attempted (on its own library copy) and scored before
  anything is learned from it.
- After each batch:
  - newly verified parts are merged into the library;
  - the batch's tasks join the calibration set (their 7 alternative DEMONSTRATION sets re-check every part).

**Reference.** The memoryless agent on a seeded random 50 of the same 150 tasks. It cannot learn, so its expected cost
per task is flat; the subsample estimates that line.

**Measures:** cost (USD, calls), accuracy over 10 queries, and the share of tasks solved through parts, per 25-task
block of the stream.

**Hypotheses.**
- **N1 (the north star).** The engine's mean USD per task in the LAST 50 stream tasks is below the memoryless mean,
  at accuracy within 5 points. Falsified otherwise.
- **N2.** The cheap-path share and the reliable-part count rise from the first to the last 50 tasks.

**Budget.** Group `p4ca` sub-cap raised 26 → 33 USD, inside the unchanged 96 USD session cap (84.08 spent before the
stream). Estimated cost ≈ 3.5 USD.

## Amendment 13 result (`ca100_online.json`, 150-task online stream)
| tasks into the stream | engine USD/task | engine accuracy | share solved through parts |
|---|---|---|---|
| 0–24 | 0.0156 | 78% | 16% |
| 25–49 | 0.0143 | 66% | 28% |
| 50–74 | 0.0096 | 84% | 20% |
| 75–99 | 0.0097 | 70% | 40% |
| 100–124 | 0.0137 | 78% | 24% |
| 125–149 | 0.0214 | 47% | 4% |

Memoryless reference (50 of the same tasks): $0.0130, 60.8%.

**Verdicts.**
- **N1:** last 50 tasks USD +0.0045 [−0.0001, +0.0092] vs memoryless, accuracy +1.8 [−15.6, +19.2] → **falsified**.
- **N2:** the cheap share fell from 22% (first 50) to 14% (last 50), while reliable parts rose from 15 to 43 →
  **falsified**.

**Debug.**
1. Per-block cost is dominated by task difficulty: memoryless on the same reference tasks ranges $0.009–0.021 per
   block. Engine vs memoryless on the same tasks per block: −13%, +13%, +9%, +2%, −9%, +27%. No trend.
2. **The cheap path works but covers too little.** 33/150 tasks, $0.0017 each, 89% accurate. Fallbacks cost $0.0175
   vs $0.0130 memoryless (+35% overhead from failed attempts). Break-even needs ~28% coverage; 22% was reached.
3. **Even with a reliable selection, the action is found only 36% of the time.**
4. **Reliable ≠ reusable.**
   - 47 predicates (30 reliable), of which only 3 were used on ≥ 2 tasks.
   - 20 actions (13 reliable), of which 4 were used on ≥ 2 tasks.

   The parts the model writes are task-specific code. Reuse is concentrated in a handful of generic parts, so the
   library grows without coverage growing.
