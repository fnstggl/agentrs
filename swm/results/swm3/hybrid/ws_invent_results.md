# Amendment I1 results: learned growth of the representation (DEV)

**Runs.** Invention v3 (`INVENTION.md` §9): seed-first execution feedback and probation checks against all failures.
Two runs, compared with their no-invention controls:

| invention run | control | order |
|---|---|---|
| `inv_main` | `L1_main` | main |
| `inv_shuf` | `L1_shuf` | the same fixed shuffle |

Each run and its control share the same code (the L1 learner), order and schedule:
- 1,071 EXPERIENCE tasks; wake 20k; sleep every 16; invention every 32 (33 rounds).
- R = 4 clusters, S = 1, 2 repair turns.
- Checkpoints at 0, 128, 512, 1071.

**Sources.** Numbers are from `ws_invent_results.json` (`ws_invent_analyze.py`). The auto-generated tables are in
`ws_invent_results_tables.md`. Counts, signatures and the model's one-line docs only; no sources, grids or programs.
Generator metadata (concept, family) is used in this analysis only.

**Definition.** A task is **attributable** when its verified corpus program calls an invented primitive.

## Verdicts (decision rules of amendment I1)

| hypothesis | verdict | evidence |
|---|---|---|
| **INV1** experience grows the representation | **supported**; "reach extended": **yes** | adopted: 23 (main) and 20 (shuf). Verified experience tasks: **335 vs 259** (main), **306 vs 246** (shuf). Attributable verified tasks: **117** (main) and **82** (shuf); ≥ 10 needed |
| **INV2** familiar transfer (EVAL_B correct at E1071 ≥ control, both orders and budgets) | **supported** | main: 19 vs 11 (5k), 21 vs 12 (20k). shuf: 13 vs 11 (5k), 16 vs 11 (20k). Correct through an invented primitive: 8 (main), 5 (shuf), at both budgets |
| **INV3** unfamiliar concepts (EVAL_C correct at E1071 not below control by more than 1, every cell) | **not supported** | main: **7 vs 11** (5k), **9 vs 11** (20k). shuf: 10 vs 9 (5k), 11 vs 10 (20k). "Transfer beyond the experienced concepts" (≥ 1 EVAL_C task correct through an invented primitive in both orders): **yes**, 1 in each order, both TopBottom3D |
| **INV4** cost of acquisition falls | **supported** | second half of the stream: **75%** (main) and **71%** (shuf) of attributable tasks solved at wake by already-adopted primitives. Router LLM $ per EVAL task at E1071 is lower than the control's in all 4 cells, by 1–7% (table below) |

**What "verified" counts in INV1.** For the invention runs it is the learner's corpus: tasks verified at wake, plus
failed tasks that the gate or a probation adoption later re-solved and verified. At wake alone the counts are 281 vs
259 (main) and 260 vs 246 (shuf); these still exceed the controls.

## 1. Stream

| | main: invention | main: control | shuf: invention | shuf: control |
|---|---|---|---|---|
| identical to the control up to position | 35 | | 114 | |
| first adoption (E) | 32 | | 96 | |
| solved at wake | 336 | 309 | 309 | 291 |
| verified at wake | 281 | 259 | 260 | 246 |
| verified, including gate and probation re-solves | **335** | 259 | **306** | 246 |
| selected program test-correct at wake | 270 | 246 | 245 | 231 |
| attributable verified tasks | **117** (113 test-correct) | | **82** (78 test-correct) | |
| … also verified by the control (an invented primitive replaced a base program) | 23 | | 6 | |

**Concepts that were 0 in the original main run (`ws_results.md` §9).** Copy: 9 verified (main) and 5 (shuf), against 0
in both controls. Order: 5 (main) and 0 (shuf), against 0. Count: 0 in all four streams.

**Attributable tasks: how they were solved, by stream half** (first half = positions 1–535):

| | wake (adopted primitive, no model call for the task) | gate (that round's proposal) | probation adoption |
|---|---|---|---|
| main, 1st / 2nd half | 23 / **40** | 29 / 11 | 12 / 2 |
| shuf, 1st / 2nd half | 9 / **27** | 27 / 7 | 8 / 4 |

**Family concentration.** The attributable tasks are spread out, not concentrated.
- **Families:** 117 tasks in 85 generator families (main), the largest family 3.4%; 82 tasks in 54 families (shuf),
  the largest 4.9%.
- **Concepts (main):** InsideOutside 24, TopBottom2D 22, Center 16, AboveBelow 12, Copy 8, ExtendToBoundary 8,
  ExtractObjects 7, CompleteShape 7, CleanUp 6, Order 5, MoveToBoundary 2.
- **Concepts (shuf):** InsideOutside 20, TopBottom2D 17, AboveBelow 12, Center 11, CompleteShape 8, Copy 5,
  ExtractObjects 4, MoveToBoundary 4, CleanUp 1.
- **Concentration by primitive is stronger.**
  - Most primitives carry 2–8 tasks. The top primitive carries 17 tasks in main (`n4`) and 11 in shuf (`n0`).
  - Most primitives' tasks fall in one concept: 7 of 23 (main) and 5 of 20 (shuf) span two or three concepts.
  - Almost no task combines two invented primitives: 2 of 117 (main), 1 of 82 (shuf).

**Flips not attributable to invention** (changed learner state: prior, recognizer vocabulary, library):

| | main | shuf |
|---|---|---|
| verified gained, not attributable | 9 | 9 |
| verified **lost**, i.e. verified by the control, not by the invention run | **27** | **25** |
| selected test-correct gained, not attributable | 14 | 15 |
| selected test-correct **lost** | **36** | **31** |

The verified losses are spread over concepts:
- main: CompleteShape 6, ExtendToBoundary 5, TopBottom2D 4, InsideOutside 4, …;
- shuf: InsideOutside 6, MoveToBoundary 6, Center 5, ….

The net gain in verified tasks is therefore +76 (main) and +60 (shuf), on top of about 26 losses each.

## 2. Adoptions

| | main | shuf |
|---|---|---|
| adopted primitives | 23 (16 via the gate, 7 via probation) | 20 (14 via the gate, 6 via probation) |
| conversations / model calls | 132 / 279 | 132 / 285 |
| seed fully matched under the stated parameters | 34 at turn 0; 61 at any turn | 25 at turn 0; 49 at any turn |
| teacher failures | 10 truncated at 8,000 output tokens; 2 bad signatures; 0 refusals | 16 truncated; 0 refusals |
| model $ | **$0.721** | **$0.769** |
| … per adopted primitive | $0.031 | $0.038 |
| … per attributable task | $0.0062 | $0.0094 |
| probation entries / adopted from probation | 25 / 7 | 19 / 6 |
| probation wait (proposal → adoption, in tasks) | 32, 32, 64, 96, 128, 544, 576 (median 96) | 32, 96, 384, 416, 416, 544 (median 400) |
| probation checks | 323 checks over 14,667 (entry, task) pairs; 7 hits; 74 s CPU | 299 checks over 12,094 pairs; 9 hits; 84 s CPU |
| probation pool at the end | 18 | 13 |

**Adopted primitives** (name, signature, E at adoption, route, attributable tasks; the model's doc, shortened).

*main*

| name | signature | adopted at E | route | tasks | what it does |
|---|---|---|---|---|---|
| n0 | (G, D) → G | 32 | gate | 5 | sort multicolour objects by width, restack them keeping the gaps |
| n1 | (G, D, I) → G | 96 | gate | 4 | translate objects lying inside another object's bbox by k along d |
| n2 | (G, I, I) → G | 160 | gate | 2 | clear interiors of solid rectangles inside / not inside another object |
| n3 | (G, D) → G | 192 | probation | 7 | crop the largest non-enclosing interior object, place it on a blank canvas at d |
| n4 | (G) → G | 224 | probation | 17 | keep objects nested inside another's bbox (else objects with a hole) |
| n5 | (G, C) → G | 224 | gate | 10 | paint the grid's centre cell(s) with c |
| n6 | (G, I) → G | 256 | gate | 5 | paint the k-times scaled bbox of the topmost object |
| n7 | (G, D, I) → G | 256 | gate | 14 | erode the object furthest in d by k cells |
| n8 | (G, I) → G | 288 | gate | 3 | erase thin same-colour objects (min bbox side ≤ k) |
| n9 | (G, D) → G | 288 | gate | 5 | from each object's centre line shoot a ray along d to the border |
| n10 | (G, I) → G | 320 | gate | 6 | erode each object above the largest object by k |
| n11 | (G, D, I) → G | 384 | probation | 8 | paint a copy of each object shifted along d by its extent plus k |
| n12 | (G, I, I) → G | 480 | probation | 7 | shrink solid rectangles by k per side (inside / not inside another object) |
| n13 | (G, C) → G | 480 | probation | 3 | fill the bbox of the largest c-object with c |
| n14 | (G, C, D) → G | 576 | gate | 2 | recolour alternating cells of objects on the side opposite to d |
| n15 | (G, C) → G | 608 | gate | 2 | recolour odd columns of the lowest object with c |
| n16 | (G, D) → G | 640 | probation | 2 | slide cells inside a nested hollow object along d |
| n17 | (G, D) → G | 768 | gate | 3 | the largest object shoots a ray along d from its centre line |
| n18 | (G, C, I) → G | 800 | gate | 2 | paint odd rows of solid rectangles inside another object with c |
| n19 | (G, C, I) → G | 832 | gate | 2 | erase c-objects with exactly k cells |
| n20 | (G, I) → G | 928 | probation | 2 | pack objects of size ≥ k into the bottom-left corner |
| n21 | (G, C, D) → G | 992 | gate | 6 | checkerboard the solid rectangles furthest in d |
| n22 | (G, C, C) → G | 1024 | gate | 2 | checkerboard one side of a line defined by seed cells |

*shuf*

| name | signature | adopted at E | route | tasks | what it does |
|---|---|---|---|---|---|
| n0 | (G) → G | 96 | gate | 11 | erase the bbox corner cells of the lowest object(s) |
| n1 | (G, I, D) → G | 128 | gate | 6 | scale the object most extreme in d by k about its centre |
| n2 | (G) → G | 160 | gate | 8 | keep cells lying in an object's hole (else hollow objects) |
| n3 | (G, C) → G | 256 | gate | 7 | paint the grid's centre cell(s) with c |
| n4 | (G, D, D) → G | 352 | gate | 4 | slide each object to the border along its longer axis |
| n5 | (G, C) → G | 384 | gate | 2 | paint every other row of solid rectangles inside another object with c |
| n6 | (G) → G | 416 | gate | 3 | keep only the fullest straight line (row, column, diagonal) |
| n7 | (G) → G | 448 | gate | 3 | fill the holes of the smallest hollow object, blank elsewhere |
| n8 | (G, D) → G | 480 | probation | 5 | keep the largest object and move it to the edge/corner d |
| n9 | (G, C) → G | 512 | probation | 2 | paint a plus of c on the middle cell of each straight line |
| n10 | (G, C, C) → G | 544 | probation | 3 | blank grid with colour b at the bbox corners of each a-object |
| n11 | (G, C, D) → G | 576 | gate | 3 | checkerboard the object most extreme in d with colour c |
| n12 | (G, D, D) → G | 640 | probation | 2 | copy the smallest extreme object and slide the copy to the border |
| n13 | (G, I) → G | 640 | gate | 3 | remove the corners of solid rectangles inside another object |
| n14 | (G, C, C) → G | 672 | probation | 2 | checkerboard the half-plane beyond an object's line |
| n15 | (G, D, I) → G | 704 | gate | 3 | copy the object most extreme opposite d, placed beyond it with a gap k |
| n16 | (G, C, D) → G | 800 | gate | 5 | recolour alternating cells of objects beyond the fullest separator line |
| n17 | (G, D) → G | 832 | probation | 6 | translate each object that neither lies inside nor contains another by one step d |
| n18 | (G, C, D) → G | 928 | gate | 2 | checkerboard the solid rectangles most extreme in d |
| n19 | (G, I) → G | 992 | gate | 3 | erase bbox corners of solid rectangles not inside another object |

**Reading.**
- **Specificity.** Many adoptions are close to whole-task transformations for a family ("paint the grid's centre
  cells with c", "erase the bbox corners of the lowest object"), typed and parameterised, rather than small building
  blocks. The ≥ 2-verified-task bar admits these when two tasks of the same family fail.
- **Convergence.** Both orders independently adopted near-identical primitives:
  - grid centre: main `n5`, shuf `n3`;
  - checkerboard of extreme rectangles: main `n21`, shuf `n18`;
  - corner removal of nested rectangles: main `n2` / `n12`, shuf `n13` / `n19`.

## 3. Frozen evaluation (CPU only, sandboxed, scored from digests)

Solved / correct (all 10 queries). "via inv." is the number correct with an invented primitive in the selected
program.

| | main: invention (via inv.) | main: control | shuf: invention (via inv.) | shuf: control |
|---|---|---|---|---|
| E128 EVAL_B 5k | 8 / 5 (0) | 7 / 5 | 9 / 7 (1) | 8 / 6 |
| E128 EVAL_B 20k | 11 / 7 (1) | 11 / 8 | 11 / 8 (1) | 11 / 7 |
| E128 EVAL_C 5k | 10 / 6 (0) | 12 / 8 | 11 / 8 (1) | 9 / 5 |
| E128 EVAL_C 20k | 14 / 9 (0) | 14 / 10 | 13 / 10 (1) | 11 / 7 |
| E512 EVAL_B 5k | 17 / 14 (6) | 11 / 9 | 14 / 13 (2) | 12 / 11 |
| E512 EVAL_B 20k | 21 / 17 (6) | 14 / 10 | 19 / 14 (3) | 13 / 10 |
| E512 EVAL_C 5k | 14 / 10 (1) | 14 / 10 | 14 / 10 (1) | 13 / 9 |
| E512 EVAL_C 20k | 15 / 11 (1) | 15 / 10 | 14 / 10 (1) | 14 / 10 |
| **E1071 EVAL_B 5k** | **21 / 19 (8)** | 14 / 11 | **14 / 13 (5)** | 12 / 11 |
| **E1071 EVAL_B 20k** | **24 / 21 (8)** | 16 / 12 | **18 / 16 (5)** | 14 / 11 |
| **E1071 EVAL_C 5k** | **12 / 7 (1)** | 15 / 11 | 14 / 10 (1) | 13 / 9 |
| **E1071 EVAL_C 20k** | **15 / 9 (1)** | 15 / 11 | 15 / 11 (1) | 14 / 10 |

- `L1_shuf` E512 was missing from the control pipeline; it was evaluated afterwards with the same `ws_run.py eval`
  command and settings (verification step, §7).
- **EVAL_B correct through invented primitives at E1071:**
  - main: Center 2, CleanUp 2, InsideOutside 2, ExtendToBoundary 1, TopBottom2D 1;
  - shuf: Center 2, CleanUp 1, InsideOutside 1, TopBottom2D 1.
- **EVAL_C correct through invented primitives:** one TopBottom3D task in each order, using `n6` (main) and `n1`
  (shuf), both "scale an extreme object" primitives.

**The INV3 failure (main order).** All EVAL_C losses at E1071 are tasks whose selected program uses **no** invented
primitive:
- **5k:** no longer solved: 2 HorizontalVertical and 2 SameDifferent tasks (the control had one of these wrong).
  Still solved but now selecting a wrong program: 1 SameDifferent and 1 TopBottom3D task. Newly correct via `n6`:
  1 TopBottom3D task.
- **20k:** 1 HorizontalVertical task is lost; 1 SameDifferent and 1 TopBottom3D task select a wrong program.
- **Mechanism (tested afterwards, §8):** about half is the added productions themselves (search mass and ranking).
  The rest is the learner state, which grew on a different corpus. Masking the invented productions recovers 3 of
  the 5 control-correct tasks lost at 5k and 1 of the 3 lost at 20k.
- **The shuffled order shows no such loss.** At 128 tasks per order this is within the order variance seen before; but
  the decision rule is per order, and main fails it.

**The two evaluation paths agree.** My sandboxed path (forked, digest-scored) re-evaluated the controls' checkpoints.
It equals `ws_run.py`'s non-sandboxed evaluation in **every field of every task**: `L1_main` and `L1_shuf` at E1071
5k, and `L1_main` at E128 5k, on both EVAL_B and EVAL_C.

## 4. Router view (memoryless LLM answers the tasks the learner does not claim; pooled EVAL_B + EVAL_C, 112 tasks)

The memoryless LLM alone gets **69 / 112** correct at **$0.01128** per task.

| E1071 | claimed by the learner | router correct | LLM $ per task |
|---|---|---|---|
| main, invention, 5k | 33 | 70 | **0.00844** |
| main, control, 5k | 29 | 70 | 0.00865 |
| main, invention, 20k | 39 | 70 | **0.00796** |
| main, control, 20k | 31 | 69 | 0.00853 |
| shuf, invention, 5k | 28 | 71 | **0.00902** |
| shuf, control, 5k | 25 | 69 | 0.00927 |
| shuf, invention, 20k | 33 | 70 | **0.00875** |
| shuf, control, 20k | 28 | 69 | 0.00883 |

The router's spend at E1071 is 1–7% below the control's at equal or better router accuracy. Against the memoryless
LLM, the invention router spends 20–29% less for 1–2 more correct answers.

## 5. CPU and wall time

| | main | shuf |
|---|---|---|
| wake CPU | 3,296 s | 2,920 s |
| sleeps CPU (dreams + recognition) | 279 s | 259 s |
| consolidation CPU | 11 s | 7 s |
| gate + probation CPU | 3,808 s | 2,767 s |
| stream wall | 6,809 s (sandbox segments 4,111 s; teacher rounds 2,698 s) | 6,292 s (3,424 s; 2,867 s) |

- Gate CPU roughly equals wake CPU.
- **Evaluation:** 12 cells per run plus the control checks took 27 min wall in total.
- **Workers.** Each stream used 2 workers until about E = 450–510; from the next segment on, 3 workers, after the
  control pipeline had finished. `run.json` was edited between segments. Worker count does not change results: forked
  tasks are independent and the order is preserved.
- **LLM spend.** The `p5inv` group total is **$1.69**: v1 $0.06, v2 $0.10, sanity $0.04, main $0.72, shuf $0.77. This
  is the same as the session ledger. The session cap was not touched.

## 6. What did not work, and caveats

- **INV3 fails in the main order.** It costs 4 EVAL_C tasks at 5k and 2 at 20k.
  - Invention also loses about 26 verified experience tasks per order to changed learner state.
  - Growth of the representation is not free for what the base DSL already did.
- **Adopted primitives are often family-specific whole-task transformations.** 43 adopted primitives across the two
  orders yield 199 attributable tasks (about 4.6 per primitive), and they rarely combine.
- **Teacher failures:** 26 of 264 conversations ended with a reply truncated at the 8,000-token output floor; 0
  refusals.
- **Count stays at 0.** No adopted primitive produced a verified Count task in either order.
- **Single seed per order.** These are DEV runs: one seed and two orders. The EVAL differences of 1–4 tasks per
  cell are within the order variance seen before. The EVAL_B gains (+8/+9 in main, +2/+5 in shuf) and the stream gains
  are larger.

## 7. Independent verification (after the agent's report)

Done by the coordinating session from the raw logs, without loading any checkpoint written inside the sandbox (JSON only):

- **Stream counts recomputed.**
  - Control verified 259 / 246; invention verified at wake 281 / 260.
  - Gate and probation re-solves 54 / 46, none overlapping wake.
  - Total 335 / 306; identical to the control up to positions 35 / 114.
  - Verified losses against the control 27 / 25; adoptions 16 + 7 and 14 + 6.
  - All equal the reported numbers. The experience order of each invention run equals its control's at all 1,071 positions.
- **Attributable tasks.** 117 (main) and 82 (shuf) by this file's definition: the *corpus* program text calls an
  invented primitive. A variant that uses the *selected* program's `invented_used` field gives 118 and 82; two tasks
  per order differ by which of the two programs carries the call. The verdicts do not change.
- **Every evaluation cell rescored.**
  - All 24 invention cells and both control re-evaluations were rescored from the sandbox's raw rows against freshly
    computed answer digests. Solved, correct and via-invented counts equal the tables above and the trusted scored files.
- **Determinism.** `inv_main` E1071 EVAL_C 5k was re-run in a fresh sandbox directory from the same checkpoint and
  code snapshot. Every field of every task is identical except CPU times.
- **Missing control cell filled.** `L1_shuf` E512 at 5k / 20k: EVAL_B 12 / 11 and 13 / 10, EVAL_C 13 / 9 and 14 / 10
  (solved / correct). The invention run is at or above it in all four cells. No verdict depends on this cell.
- **Spend.** The ledger total for the `p5inv` group is $1.6924: smoke 0.0603, v2 0.0989, sanity 0.0434, main 0.7206,
  shuf 0.7692.
- **Tests and code review.** 96 tests in `tests/swm2/ws` pass. The diff of the invention code touches no scoring,
  budget, sandbox-limit or reserved-split code.
- **Leak scan.** The committed result files contain no task ids, grids, digests, program text or primitive source.

## 8. Diagnosis of the INV3 failure: masking the invented productions (analysis only)

**Question.** Are the lost EVAL_C tasks caused by the new productions taking search mass from base-DSL programs, or by
the rest of the learner state? Library, prior and recognizer all grew from a corpus that now includes invented-primitive
programs.

**Method.**
- `ws_invent.py eval --mask-invented` evaluates the same E1071 checkpoint, in the sandbox, with every invented
  primitive weighted 0. Every library abstraction that calls one, directly or transitively, is weighted 0 too.
- Technically each such production gets log-weight −10⁹. After normalisation it has probability 0, and the other
  productions keep their relative weights. Nothing else changes: library, prior, recognizer, ranker and budget.
- Run on the control checkpoint, which has no inventions, the mask reproduces the control exactly: 11, 12, 11 and 11
  correct.
- Files: `ws_invent_eval_diag_{inv_main,inv_shuf,ctl_L1_main}.json`. Regression test:
  `test_mask_invented_zeroes_invented_and_dependent_abstractions`.

**Correct at E1071** (solved / correct):

| | control | invention | invention, inventions masked |
|---|---|---|---|
| main EVAL_B 5k | 14 / 11 | 21 / 19 | 14 / 12 |
| main EVAL_B 20k | 16 / 12 | 24 / 21 | 16 / 13 |
| main EVAL_C 5k | 15 / 11 | 12 / 7 | 13 / 9 |
| main EVAL_C 20k | 15 / 11 | 15 / 9 | 14 / 9 |
| shuf EVAL_B 5k | 12 / 11 | 14 / 13 | 12 / 9 |
| shuf EVAL_B 20k | 14 / 11 | 18 / 16 | 15 / 11 |
| shuf EVAL_C 5k | 13 / 9 | 14 / 10 | 14 / 10 |
| shuf EVAL_C 20k | 14 / 10 | 15 / 11 | 14 / 10 |

**Main order, EVAL_C, per task.**
- **At 5k** the invention run loses 5 control-correct tasks. Masking recovers 3:
  - one HorizontalVertical and one SameDifferent task that were no longer found;
  - one TopBottom3D task where a wrong program had been selected.
  - It does not recover a second HorizontalVertical task (not found) or a second SameDifferent task (wrong selection).
- **At 20k** the invention run loses 3. Masking recovers 1, the TopBottom3D wrong selection.
- Masking also removes the run's one EVAL_C gain, the TopBottom3D task solved through `n6`.

**Reading.**
- **The EVAL_B gain is the invented primitives themselves.** Masked, the invention learner is at the control's
  level on EVAL_B: 12 vs 11 and 13 vs 12 (main), 9 vs 11 and 11 vs 11 (shuf). The re-grown library, prior and
  recognizer add nothing measurable on their own.
- **The EVAL_C loss has two parts.**
  - **Part one: the new productions.** At the fixed 5k budget they cost about 3 base-DSL tasks, by search mass and by
    which program is found and ranked first.
  - **Part two: the changed learner state.** It costs about 2 tasks at each budget.
- **The state part is not consistent in sign.** In the shuffled order the masked invention learner is 1 task
  *above* the control on EVAL_C. A state-driven swing of ±2 tasks on 40 is within the order-to-order variance seen
  throughout this track.
- **The production part is a real cost.** It is a known effect of a growing grammar: every new production takes prior
  mass from every existing program.
- **A design that would remove it** (not implemented, not tested):
  - gate the prior weight of an invented primitive on the recognizer's evidence for the task (conditioned phase only);
  - or keep a base-DSL-only share of the portfolio budget, as L1 did for recognition.
