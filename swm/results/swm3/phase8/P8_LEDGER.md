# Phase 8 ledger: can experience teach SWM to extract, revise and reuse structure?

Start: commit `64d28a80`. DEV data only. VAL_B, VAL_C, amendment V and every guard are untouched. Zero API spend unless
an entry says otherwise. L1 (`swm2.ws`) and Phase 7 (`swm2.ng`) stay as reproducible baselines.

Each entry is written in two steps: prediction, falsifier and controls BEFORE the comparison is inspected; outcome and
decision after. "Source" means the EXPERIENCE stream. "Target" means EVAL_C queries and the TARGET_STREAM.

Terms that are kept apart throughout:
- **initial accuracy**: score with no new practice;
- **retrieval**: reading stored solutions of other tasks;
- **knowledge acquisition**: new stored structure that solves tasks it was not built from;
- **better acquisition**: the same new evidence becoming more useful because the learner's update process improved.

---

## Cycle 1. What did Phase 7 actually measure? (criteria written before the runs)

**Defects found by reading the code**
1. The 127 (main) and 132 (shuffled) later queries are exactly the tasks L1 verified at 20k. L1 wins ties by selection.
2. `ng_search_validate` and `ng_surrogate` scale E0's kernel with the standard deviation over ALL verified tasks,
   including later ones.
3. `fast_recent` uses positions >= 512. Position 512 was already consolidated by the E512 learner.
4. Phase allocation differs by experience: at E0 the fast posterior steers 100% of the budget, at E128 and E512 only the
   conditioned half. V(E) in Phase 7 therefore mixes experience with allocation.
5. "Innate prior + retrieval" is not an inexperienced system. It reads programs that L1 found with 512+ tasks of
   experience.

**1a. Reconciliation (`p8.py later`)**
- Queries: every position 513-1071 (559 tasks), and the L1-verified subset reported separately.
- Arms at 1k and 5k: E0; E512; exact L1 states replayed to the last 16-task boundary before the query ("rolling
  training"); innate + frozen prefix memory (positions <= 512); E512 + the same frozen memory; innate + rolling memory
  (positions <= the same boundary); rolling training + rolling memory; uniform reading; mismatched pairing; the learned
  read rule refitted with prefix-only scaling.
- Scale: standard deviation of the features of all observed tasks at positions <= 512, or identity with no data.
- *Prediction:* on all 559 positions training and reading the same prefix differ by less than 3% of queries at 1k; the
  learned rule's advantage over the default shrinks once scaling is prefix-only.
- *Falsifier:* a paired difference above 3% with a family-clustered 95% interval excluding zero.

**1b. Isolation of allocation (V(E) with everything else matched)**
- All checkpoints get one phase, the full budget, the same scale, tau 0.25 and a = 2. Memory: positions 513 to the query.
- *Prediction:* V(E) still falls with E, but less steeply than +42 / +16 / +3.
- *Falsifier:* V(512) >= V(128) or V(128) >= V(0) at 1k.

**1c. Calibration artifact (synthetic, identical episodes)**
- Cross {old scale 1/recognizer sd, prefix-calibrated scale} x {uniform, fixed kernel, learned kernel} at E0 and E1071
  on the Phase 7 families.
- *Prediction:* the 6 vs 22 gap on composition families at E1071 is mostly calibration: a scale fitted on the support
  itself or on a broad prefix recovers at least 12 of the 16 missing queries.
- *Falsifier:* less than half of the gap is recovered.

**1d. The 300-episode read experiment with support the learner acquired itself (`p8_synth.py episodes`)**
- Same episodes and seeds as Phase 7. Support programs now come from the learner's own search on the support
  demonstrations (innate grammar, 5k evaluations, stop at the first program that passes the alternative supports). The
  old version, which read generator programs, is kept and labelled "generator support (privileged)".
- Arms: query only; uniform; fixed kernel; Phase 7 meta-trained rule; known boundary (privileged relevance);
  unrelated supports only; permuted outputs; equal-compute search (query budget + every support evaluation spent).
- *Prediction:* the meta-trained rule still beats uniform but by about half as much as with generator support, and
  equal-compute search beats or matches every arm, because half of the supports are unsolved and still paid for.
- *Falsifier:* the meta rule's paired gain over uniform is <= 0, or practice beats equal-compute search.

**1e. Old slow pathway: what does practice teach it? (`p8_slow.py`)**
- True, permuted and input-only practice with the identical K schedule 0 / 4 / 8 / 16, sleep count, seeds and practice
  compute, with and without synthetic replay (dreams), at E0 and E1071 on the Level D protocol.
- *Prediction:* with replay on, true and permuted practice at E0 stay within 1 query; with replay off, only true
  practice improves.
- *Falsifier:* true minus permuted >= 3 queries at K = 16 with replay on.

**1f. The learned read rule under the locked target protocol (exploratory, separate from the locked verdict)**
- *Prediction:* no arm moves E128-E1071 by more than 1 query.

---

## Cycle 2. Which failures need new structure? (diagnosis, source stream only)

- The two programs `(rot90 (gravity x d_down))` and `(gravity (rot90 x) d_down)` give different grids and identical
  operation counts (`tests/swm2/sl/test_templates.py`).
- *Prediction (written before the count):* order ambiguity is rare in real programs; re-binding constants of a seen
  ordered template matters more.
- *Falsifier:* more than 10% of later verified programs share the counts of a seen program but not its structure.

**Cycle 2 outcome (diagnosis).**

| later verified programs (positions 513+) | main (127) | shuffled (132) |
|---|---|---|
| exact program already seen in positions 1-512 | 25 | 26 |
| ordered template seen, constants re-bound (includes exact) | **48** | **49** |
| same operation counts as a seen program but different structure | **0** | **1** |
| new template, but a composition of seen ordered fragments | 15 | 11 |
| new template containing an operation never seen | 10 | 13 |
| count signatures covering more than one real structure | 1 of 166 | 1 of 155 |

- Falsifier not met (0-1%, threshold 10%): **order blindness is real but almost never decisive in this stream.** The
  headroom on real data is re-binding constants of a seen ordered program.
- Executing the 97 prefix templates directly, nearest first, on every later task (main): 73 / 559 correct, 69 of them
  among the 127 L1-verified, at a **median of 4 evaluations**; 64 within 100. A full unsuccessful scan costs about 720
  evaluations. Only 4 correct answers fall outside what L1 verified at 20k, so this is cheaper reuse, not new reach.
- **Recurring transformations with zero solved source tasks:** counting (90), reordering objects (80), all Copy tasks
  (90), packing object patches (29), pattern recolouring (46), corner removal (21), erosion (16).

---

## Cycle 3A. Ordered, slot-bound programs as the unit of memory (`swm2/sl/store.py`, `solver.py`, `learner.py`)

**Mechanism.** A verified program is stored as an ordered tree whose constants are typed slots. A slot remembers which
role its values played (for example "the colour the output adds"), so later bindings are tried in that order.
Fragments (grid to grid parts with at least two operations) enter a macro language. One budget covers stored
templates, macros and the unchanged base search; macro bodies are charged per operation.

**End-to-end test (`p8_stream.py`).** Each arm starts empty and lives on its own victories and failures over all 1,071
source tasks, budget 1k or 5k per task, stopping at the first program that passes the alternative supports.
- Arms: no learning; exact programs; templates; templates + fragments; operation counts (Phase 7 reading over the arm's
  own memory); templates + counts; L1 itself run end to end at the same budget.
- Primary outcome: tasks verified per evaluation spent, and verified tasks at the fixed per-task budget. Secondary:
  selected-output test correctness.
- *Prediction:* templates beat exact storage and no learning; templates beat counts at 1k; fragments add little on real
  data (cycle 2: 11-15 of ~130 possible), and may cost some.
- *Falsifier:* templates do not beat counts at 1k in both orders (paired, over all 1,071 tasks).
- *Keep rule:* fragments stay only if templates + fragments verify more tasks than templates at the same budget in both
  orders.

---

## Cycle 3B. Can the learner acquire operations the base language cannot express? (criteria before the runs)

**Hand-added substrate** (`swm2/sl/substrate.py`): cell masks, object lists, sort keys, sequence layout; 31 general
building blocks chosen after looking at unsolved SOURCE tasks. It is language, not learned knowledge. The untrained
learner always gets the same language and the same total compute.

**3B-0. Reach (`p8_reach.py`).** Random sample of source tasks at positions 1-512 that L1 failed at 20k. Search from
scratch, no learning, base vs rich language, 20k evaluations.
- *Prediction:* the rich language solves at least 5% of them, the base language at most 2%.
- *Falsifier (stop rule):* fewer than 3% solved with the rich language: then the substrate, not learning, is the
  problem, and it must change before any learning claim.

**3B-1. Acquisition (after 3B-0).** Same end-to-end stream with the rich language: untrained, counts, exact, templates
with typed holes. Investment in deep searches is charged to the same total.
- Primary: later source tasks (positions 513+) verified at a fixed total cost, structure learner minus the strongest
  of {untrained rich, counts rich}.
- *Falsifier:* no advantage in both orders, or the advantage consists only of exact program repeats.

---

## Cycle 4. Learning the update function (design and criteria before the runs)

`S_next = U_theta(S, task, attempt, permitted feedback)`. The writer chooses, per event, which hypothesis survives.

**Menu.** After a verified success: ignore, store exact, open constant slots (template), open a typed structural hole
(generalize). After a refutation: keep, specialize, retire. The reader chooses the order of stored hypotheses and when to
stop reading and return to the base search.

**Step 1, headroom.** On source positions 1-512 only: hindsight-best action per event against the best fixed action, by
marginal utility on DIFFERENT later source tasks (verified solutions first, then evaluations saved).
- *Stop rule:* if the hindsight writer beats the best fixed writer by less than 2% of later tasks and saves less than
  10% of evaluations on the real stream, no learned writer can matter there. Report it and use the controlled streams,
  where the right action varies by construction.

**Step 2, learning.** Fork the same pre-update state, apply competing actions, score each on disjoint later source tasks
reserved for reward (never used to propose or search). Fit a ridge action-value model on features available at update
time. Controls: no update, best fixed writer, shuffled rewards, ordinary retrieval, equal-compute search.

**Step 3, factorial.** {fixed, learned} writer x {fixed, learned} reader, same engine, same start, same compute.

**Step 4, does the update rule itself improve with experience?** Rules trained on 1/4, 1/2 and all training episodes are
swapped into the SAME initial store and given the SAME new evidence.
- *Claim allowed only if* the learned writer beats the strongest fixed writer on independent tasks (paired, clustered by
  family, 95% interval above zero) AND later gains rise with the amount of update training under matched starts.

**3B-0b. Privileged probe (hand-written shapes, positions 1-512, not used by any learner).** Seven simple substrate
shapes, executed on 150 random unsolved source tasks, fit about 9% of them; `arrange(sort(objects, key), direction)`
recurs with different keys and directions. Each such program costs about 24 bits under innate weights, beyond a 20k
search. So the gap is discovery cost, not expressivity, for these tasks.

**3B-1 (revised before any run): discovery by investment (`p8_rich.py`).**
- Per task: 5k evaluations. Every 64 tasks the learner invests in 2 deep searches (100k evaluations each) on its OWN
  unsolved tasks, chosen where failures recur (highest density of similar unsolved tasks). A discovery is executed on
  the 40 most similar earlier failures; it is promoted only if it verifies on one that did not propose it. Every
  evaluation is charged.
- Arms, same language and same investment rule: untrained (discoveries are not stored), exact, template, generalize.
  Plus equal-compute untrained: the whole investment is spread over all tasks as extra per-task budget.
- Primary: verified source tasks at positions 513-1071, paired; exact repeats of a stored program reported separately.
- *Prediction:* generalize > template > exact ~ untrained on later tasks, and the difference is concentrated in tasks
  whose solution uses the substrate.
- *Falsifier:* generalize does not beat both untrained arms in both orders.

---

## Outcomes recorded so far (runs still computing are marked)

**1a, main order, all 559 later positions, 1k evaluations (`later_L1_main.json`; remaining arms computing).**

| arm | correct of 559 | of the 127 L1-verified | of the other 432 |
|---|---|---|---|
| E0, no memory | 14 | 12 | 2 |
| E512 (trained on positions 1-512) | 84 | 79 | 5 |
| innate prior + the same frozen 512-prefix read as counts | 84 | 78 | 6 |
| exact L1 state rolled forward to the query | 91 | 86 | 5 |

- E512 vs frozen-prefix reading: 84 vs 84, +11 / -11, 95% CI [-1.6, +1.8] pp clustered by family. **Prediction met:**
  training on a prefix and reading the same prefix are equivalent at 1k, now on every later task, with prefix-only
  scaling and equal access.
- All arms get almost nothing outside the L1-verified subset (5-6 of 432): the subset is where the DSL reaches.

**Selection among stored hypotheses (`conflicts.json`, prefix store, 559 later tasks).** A stored template fits the
demonstrations of 84 tasks. The first one tried is right in 73. In the other 11 no stored alternative is right.
- **Re-ranking stored candidates has zero headroom. It is dropped.**
- 9 of the 11 wrong ones would be refuted by the permitted practice feedback (alternative supports), so revision by
  counterexample is possible in practice but can only prevent wrong answers here, not create right ones.

**Support acquisition in the Phase 7 synthetic read test.** With 5k evaluations the learner acquires 172 of the 480
support programs (36%); 36 more fit the demonstrations but fail verification. With permuted outputs it acquires 0.
Phase 7 used all 480 generator programs.

**Defects of my own, fixed before their results were used**
- A chained launch (`;` instead of `&&`) ran one comparison twice; 0 disagreements between duplicate rows.
- Bit-equality was required of replayed network weights; they differ by 3e-14 (another CPU model). Tolerance 1e-9.
- An empty store is falsy, so `store or Store()` detached it from the solver; all rows of the affected arms were deleted
  and are being recomputed. Regression test added.

**3A outcome, stored structure end to end (5k evaluations per task, own experience only, `stream_structure_B1000_5000.json`).**

| verified of 1,071 | none | exact | template | generalize (typed holes) | hindsight writer (privileged) |
|---|---|---|---|---|---|
| main | 112 | 115 | 119 | 126 | 121 |
| shuffled | 112 | 116 | 127 | 125 | 128 |

- Templates beat no learning by +7 (p = 0.09) and +15 (p = 0.0003); typed holes by +14 and +13. At 1k nothing helps
  (35 vs 36-37): the learner's own discoveries at 1k are too few and too easy to be worth reusing.
- **Writer headroom on the real stream: a privileged hindsight writer adds +2 / +1 tasks (0.1-0.2%) and saves under
  0.1% of evaluations. The pre-registered stop rule (2% / 10%) fires: no learned writer is trained on this stream.**
- Comparison with counts and with L1 end to end at 5k: computing.

**3B-0 outcome: the reach gate FAILED as configured.** 0 of 54 unsolved tasks at 20k with the rich language in one
queue (stopped early). Per the stop rule the substrate setup changed before any learning claim: substrate programs are
now searched in their own queue, interleaved evaluation for evaluation with the base queue under ONE budget. The
untrained learner has the same queues. In a first check on 14 source tasks chosen by generator action (diagnostic) the
substrate queue finds `arrange(sort(objects, key), direction)` from scratch after about 1,500 evaluations in 4 of them.
**This reach comes from hand-added language and engineering, not from learning.**

**3B-1 as revised (before the run).** Budget 5k per task over both queues; investments are 100k-evaluation searches in
the substrate queue. Arms, primary outcome and falsifier are unchanged.

**Untrained reach of the substrate queue (from scratch, all 1,071 source tasks, 10k evaluations in that queue).** 106
verified, 78 of them not reached by the base language at 5k, and **62 never verified by L1 in either order at 20k** (23
reordering, 22 corner removal or erosion). Median 3,797 evaluations to the first verified program. With both queues under
one budget: 34 / 95 / 156 verified at 1k / 5k / 10k in total. This is hand-added language plus engineering, and it is the
baseline every learning arm must beat.

**Defect of my own (found by reading failures, all affected rows deleted).** "Compose" and "change" worlds shared the
task-id prefix `c`, and the search cache is keyed by task id, so their cached searches overwrote each other. Every
interim number for compose and change worlds before this entry is INVALID, including "fragments solve 6-7 of 66 unseen
compositions". Ids are now unique per world, and the solver refuses a cached program that does not fit the task
(regression tests for both). Real-data caches are keyed by a 48-bit hash of the benchmark id and are not affected.

**Diagnosis on training worlds after the fix (privileged, functional).** For 66 unseen compositions: the family was never
solved in practice for 32; the learner's own solution, re-bound and composed with the true extra step, fits 26; it does
not compose for 8. Ceiling for exploiting acquired operations: 26 of 66.

**3B-1 controls, written after an interim look at untrained vs generalize (101 vs 80 and 105 vs 77 with the run at
~900 of 1,071 tasks) and BEFORE any of the runs below.**
- *Equal compute.* Investments cost about 3,000 evaluations per task and rarely find anything (1-4 of 28). The same
  comparison without investments, at 2.5k / 5k / 8k / 10k evaluations per task, so untrained and learning arms spend the
  same per-task budget. The learning claim must hold against untrained at the learning arm's TOTAL cost.
- *Counts.* A learner that stores only operation counts from its own successes and re-weights both languages with them
  (the L1 / Phase 7 kind of learning, in the richer language).
- *Prediction:* generalize beats untrained at every budget; counts are the strongest competitor; generalize + counts is
  the best arm.
- *Falsifier for "structure matters beyond counts":* generalize + counts does not beat counts in both orders at 5k.

**3B-1 outcome, with investments (`rich_acquisition.json`).** Verified of 1,071 (later 559 in brackets):

| | untrained | generalize | paired, later tasks |
|---|---|---|---|
| main | 95 (48) | 118 (58) | +13 / -3, 95% CI [+0.2, +3.6] pp |
| shuffled | 95 (52) | 135 (83) | +34 / -3, 95% CI [+3.0, +8.3] pp |

- Self-acquired operations that solved tasks other than those that proposed them include
  `arrange(sort(objects(?S, all), ?key), ?direction)`, `erase(few(boxes(?which), ?n))`, `apply(?which, move ?direction)`.
- Without exact repeats of earlier programs the later-task gain is 32 vs 31 (main) and 53 vs 35 (shuffled): in the main
  order it is mostly repeated programs. The exact arm and the two registered controls decide what may be claimed.
- Investments found something in 1-3 of 32 cases; they are not a good use of compute here.

---

## Cycle 4R. Learning how far to generalise from ONE example (real source data; criteria before any run)

**Why here.** Whether to store has no headroom (hindsight +1-2 tasks). What to leave open does: opening a slot that never
varies wastes evaluations on every later task, keeping a slot closed that varies loses the reuse.

**Update rule.** For one verified program, choose which typed leaves become slots: constants (C, D, I), segmentation (S),
sort key (K), selection predicate (P), action (A). Fixed rules: exact; constants only (template); constants + S + K;
everything; pairwise merging (generalize, needs a second example). Learned rule U_theta: choose per program by predicted
downstream utility, from features available at update time, including how often leaves of that type under that parent
differed between earlier solutions.

**Reward.** Same evidence, same state: each opened variant of program i is executed on OTHER source tasks (capped at 300
evaluations), verified with permitted feedback. Utility = new solutions minus evaluations / 5,000, where a solution
counts 1 if the base search fails at 5k and 0.1 otherwise.

**Protocol.** Chronological: rules are fitted on programs and reward tasks from positions 1-E only and tested on programs
from positions 513-1071 against tasks from 513-1071 (never the proposing task). Test families seen in training are
reported separately. Controls: best fixed rule chosen on the same training data, shuffled rewards, hindsight rule.
E in {128, 256, 512}: the SAME new evidence and starting state with rules trained on more or less experience.

- *Prediction:* there is headroom (hindsight at least 1.3x the best fixed rule); the learned rule beats the best fixed
  rule by less than half of it; more training helps from 128 to 512.
- *Falsifier:* the learned rule does not beat the best fixed rule on held-out programs (paired bootstrap over programs,
  95% interval above zero) in both orders. Then it is reported as not supported.

**Source failure classes (`failure_classes.json`, existing searches only).** Of 1,071 source tasks: 112 solved by the base
language within 5k, 78 more by the substrate queue within 10k, 159 only with experience or a 20k-100k search (finite
search), 35 have programs that fit the demonstrations but none that passes feedback (ambiguity), and 687 (64%) have no
fitting program at any budget tried. Of 60 deep 100k searches on recurring failures 54 fitted nothing. Reranking and
better storing cannot help those tasks; the language or much deeper search is the bottleneck. 15 of 43 generator actions
(labels used for analysis only) have never been solved by any means.

**Screen on training worlds (6 worlds, 5k queries, unseen compositions, ceiling 26 of 66).** No storage 5, templates 5,
templates + fragments as macros 9 (macro share 0.4) and 11 (macro share 0.8, one fewer re-binding query). Macro share
0.8 at weight 4.0 is still running. Acquired fragments are used for unseen compositions, at a low level.

---

## Cycle 5R. Learning how to REVISE (criteria before any run)

**Why a new setting.** ConceptARC tasks and the worlds carry enough examples to identify the rule, so stored knowledge can
be unhelpful but never wrong, and revision has no headroom (cycle 3A conflicts: 0). Revision matters when the new task is
ambiguous and only experience can settle it. Construction: a recurring operation with one latent choice (which object it
acts on). Practice tasks have full supports and are solved by the learner's own search. Queries have ONE demonstration that
at least two choices explain with different test outputs.

**Worlds** (kinds are never told to the learner): *steady* (one choice 80% of the time, otherwise random), *switch* (the
choice changes at an unknown time and later changes back), *context* (the choice depends on one visible input feature).
24 practice tasks; after each practice task from the 4th on, 2 queries under the then-current rule, never fed back.
Training worlds: grow / move / delete. Test worlds: crop / ray / keep (operations never seen in training) with
context features not used in training. (Changed before any result: recolour and outline were replaced because the
learner's own 10k search does not acquire them; inputs have at least 3 objects, the supports of practice tasks identify
the choice, and a query leaves at least 2 wrong choices open, because a first look showed many one-object tasks in which
the choice did not matter.) Histories are identical for every rule (matched states).

**Rules** order the candidate choices of the stored operation; the first one consistent with the demonstration is used.
Fixed: cumulative counts; decay 0.5; last wins; similarity-weighted counts; split on the best single feature (narrowing the
hypothesis). Strong fixed baseline: an untrained adaptive mixture weighing these five by their past predictive score in
the same world. Learned U_theta: mixture weights computed from each rule's recent and overall predictive success and the
amount of evidence, trained to predict the next verified choice on training worlds.
Controls: uninformed order, weights trained on shuffled targets, and an oracle that knows the generator's rule.

- *Primary:* query accuracy on test worlds, learned minus the strongest fixed rule on the test worlds (untrained mixture
  included), clustered by world. *Secondary:* accuracy by number of practice tasks for rules trained on 3 / 12 / 48
  worlds with the same histories; accuracy after the switch and after the switch back.
- *Prediction:* the best single rule differs by kind; the untrained mixture takes most of the headroom; training adds up
  to 5 pp; more training worlds make the same practice more useful.
- *Falsifier:* the 95% interval of learned minus strongest fixed includes zero, or the K-curves do not improve from 3 to
  48 training worlds. Then "learned revision" is reported as not supported.

**Screen finished.** Macro share 0.8 at weight 4.0: 9 of 66. Kept: share 0.8, weight 2.5 (11 of 66 against 5 without
fragments, 6 against 7 on re-binding). These are training worlds; held-out worlds are run once with this setting.

**Change of plan for cycle 4 (before running it).** On the training worlds storing fragments as well as templates is best or
within one query of best everywhere screened, so a writer choosing between them has little to gain. The costly forks run
only if, on the held-out worlds, choosing the best fixed writer per world beats the best single fixed writer by at least
5 pp. The learned update functions with headroom are tested in cycles 4R (how far to generalise) and 5R (how to revise).

**4R outcome: NOT supported (`generalise_one_example.json`).** Rules trained on positions 1-512, 53 / 59 new programs from
513-1071, utility of the learned choice minus the best fixed rule (storing the exact program): +4.4 [-4.5, +16.4] in the
main order and -2.5 [-8.4, +4.1] in the shuffled order. Training on more experience did not help (shuffled order: +45.8,
+12.5, -2.5 at E = 128, 256, 512, the first against a worse baseline). Shuffled rewards are far worse (-320 to -550), so
the rule learns that opening is expensive, but not where it pays.
- *What the failure shows.* The choice was all or nothing per leaf type, and each stored program paid its full search on
  every later task. Coverage is there: earlier second-half programs reach 9-12 later unsolved tasks as stored, 22-24 with
  open constants, 56-63 with every leaf open. The bottleneck is the order in which variations are tried, not which to allow.

## Cycle 4R-2. Learned graded generalisation (criteria before any run)

**Mechanism.** One new program spreads probability over its variations: every leaf keeps its value with probability 1 - r
and changes with probability r, to values drawn from q. All variations of all stored programs are tried best first in one
queue, so opening a slot costs only as much as its probability. The learned part is how evidence spreads: r per leaf type
and parent operation, and q, both estimated from pairs of earlier solutions with the same shape. No generator labels.

**Matched test.** Tasks 513-1071, both orders. Stored evidence: only programs verified at positions 513 up to the task, the
same for every arm. Read cap 2,000 of 5,000 evaluations, then the same base search. Arms: none; exact (r = 0); fixed r in
{0.1, 0.3, 0.6} with uniform q; learned r; learned q; both; each learned from positions 1-E, E in {128, 256, 512};
control: r and q learned after permuting leaf values within type across programs.
- *Primary:* verified tasks, learned r and q at E = 512 minus the best fixed arm on the same test tasks.
- *Secondary:* E = 128 / 256 / 512 with the same new evidence (does earlier experience improve what the SAME new example
  teaches?); evaluations per solved task; then the end-to-end stream against `generalize` and counts.
- *Prediction:* learned beats the best fixed arm by at least 5 tasks in both orders and grows with E.
- *Falsifier:* not better than the best fixed arm in both orders, or no growth from 128 to 512.

**5R outcome (`revise.json`; 60 held-out worlds, 2,487 ambiguous queries, 1,424 of 1,440 practice tasks solved by the
learner's own search). Learned revision is NOT supported.**

| accuracy % | all | steady | switch | context | new rule, 1-3 seen | new rule, 4+ seen |
|---|---|---|---|---|---|---|
| no use of experience | 32.2 | 29.2 | 31.9 | 35.4 | 42.4 | 45.1 |
| cumulative counts | 71.7 | 69.9 | 71.2 | 74.0 | 45.8 | 63.2 |
| decay (best single rule) | 73.3 | 66.1 | 78.0 | 75.8 | 58.5 | 80.3 |
| untrained adaptive mixture | 75.8 | 68.1 | 74.4 | 84.6 | 55.1 | 79.3 |
| learned, 3 / 12 / 48 worlds | 74.9 / 75.4 / 75.4 | 67.2 | 74.5 | 84.2 | 55.1 | 78.8 |
| knows the generator's rule | 84.8 | 80.8 | 83.5 | 89.9 | 86.4 | 81.9 |

- Learned minus the strongest fixed rule: -0.4 pp, 95% CI [-0.9, +0.1]. The falsifier fires.
- What holds: self-acquired operations more than double accuracy on tasks that one example leaves open (32% to 72-76%),
  and rules that can revise recover after a change (79-80% against 63% for pure accumulation once 4 examples were seen).
  Both come from fixed, hand-written rules. Weighing them by past success beats the best single rule by +2.4 pp
  [+0.2, +4.8]; that is engineering, not learned updating.
- About 9 pp to the generator's rule remain; no weighing of these five rules has captured it.

**3A completed: L1 end to end is far stronger than every store on the base language.** At 5k evaluations per task, own
experience only, main order: L1 verifies **204** of 1,071 (5.36M evaluations), against 112 without learning, 119 templates
and 126 typed holes. L1 alone solves 81 tasks the best store misses; the store alone solves 3 that L1 misses. Only 9 of
L1's 204 use an abstraction: its gain comes from re-weighted operation statistics and recognition. Same verification, same
stream, same budget (L1's sleep computation is extra and not charged here). The shuffled order is running.
- *Consequence.* Structure stores must be judged on top of learned operation statistics, not instead of them. The registered
  counts control in the richer language is therefore the decisive comparison, and arms combining counts with stored
  structure are added to the graded-generalisation stream before their results are seen.

**Second defect of my own (found because "refuted fits" was 0 in every row). The 4R outcome above is INVALID and withdrawn;
4R-2 had not been reported.** `p8_general.py` and `p8_soft.py` loaded tasks without their alternative supports, so a
program that fitted the demonstrations counted as verified. Both are rerun with a guard that refuses an empty
verification. The streams, investments, worlds, conflicts and L1 runs load the supports and are not affected. The raw
rows are kept in the container for comparison. Designs, arms, primaries and falsifiers are unchanged.

**3A replicated in the shuffled order.** L1 end to end at 5k: 204 (main) and 202 (shuffled) of 1,071, against 126 / 125 for
typed holes, 119 / 127 templates and 112 without learning. L1 alone solves 81-84 tasks typed holes miss; typed holes alone 3-7.

**3B-1 equal compute, complete (richer language, verified of 1,071, main / shuffled).**

| evaluations per task | no learning | exact | templates | typed holes |
|---|---|---|---|---|
| 2,500 | 58 / 58 | 56 / 57 | 56 / 57 | 59 / 58 |
| 5,000 | 95 / 95 | 95 / 94 | 101 / 99 | 116 / 127 |
| 8,000 | 117 / 117 | 121 / 125 | 121 / 124 | 150 / 154 |
| 10,000 | 156 / 156 | 163 / 158 | 176 / 171 | 169 / 165 |

- Typed holes beat no learning at 5k and 8k in both orders (all p <= 0.0001). At 2.5k there is nothing to learn from and at
  10k the advantage shrinks (+19/-6, p = 0.015; +19/-10, p = 0.14), so the prediction "at every budget" is refuted.
- With investments the learner spends 7.96M evaluations for 118 / 135; without them it solves 150 / 154 at 7.5M.
  Investments are dropped.

**4R-2 outcome, matched test with real verification (`soft_matched.json`; 559 later tasks per order, evidence only from
positions after 512).**

| verified | none | exact | best fixed spread | learned, E=128 | E=256 | E=512 | values permuted |
|---|---|---|---|---|---|---|---|
| main | 48 | 59 | 86 | 88 | 90 | 91 | 90 |
| shuffled | 52 | 64 | 95 | 97 | 97 | 104 | 101 |

- **Graded generalisation is the strongest use of stored structure so far**: +38 and +43 tasks over no learning and about +30
  over exact programs, with the same evidence. This is a hand-written rule.
- Learned minus best fixed: main +8/-3, CI [-0.2, +2.0] pp; shuffled +9/-0, CI [+0.5, +2.9] pp. The pre-registered rule
  asked for both orders: **not met in the main order**. Pooled (exploratory): +16/-2, CI [+0.5, +2.1] pp. More earlier
  experience with the same new evidence, E 128 to 512: +3/-0 and +7/-0.
- Learned minus permuted: +2/-1 and +3/-0. Most of the gain is learning which values are common, not how solutions of the
  same shape differ.

**4R-2 replication (criteria before the run).** Same code, other half of the data: tasks 1-512, evidence from earlier
positions in that half only, spread learned from positions 513-1071. Training and test tasks are disjoint and no test task was
used in the comparison above. Arms: none, exact, fixed 0.1 / 0.3 / 0.6, learned r, learned q, learned r and q, permuted, and
learned r and q without any program from the test task's own concept (concept labels used only to build this split).
- *Primary:* learned r and q minus fixed 0.3, both orders pooled, clustered by family: 95% interval above zero.
- *Secondary:* minus permuted; the version without the task's own concept minus fixed 0.3.
- *If the primary fails*, learned generalisation is reported as not established.

## Cycle 6. Does stored structure add to L1 itself? (criteria before any run)

**System.** L1 unchanged (statistics, recognition, library, sleep). Before its own search on a task it may spend up to 40% of
the same 5k budget on graded variations of programs it verified itself before the current block. Tasks solved by reading
also teach L1. Base language only.
- *Arms:* L1 (done: 204 / 202 of 1,071); L1 + graded reading with fixed change rate 0.3; L1 + graded reading with the spread
  learned online from its own solutions.
- *Primary:* verified tasks, L1 + graded (fixed) minus L1, each order, clustered by family. Kept if the 95% interval is above
  zero in both orders. *Secondary:* learned minus fixed spread; tasks 513-1071; evaluations and CPU.
- *Prediction:* +10 to +25 tasks and about 15% fewer evaluations; learned spread within 5 tasks of fixed.
- *Falsifier:* no gain in both orders. Then stored structure adds no accuracy beyond L1's learned statistics in this language,
  and only the richer language is left as a source of new reach.

**4R-2 replication outcome (`soft_replication.json`, `soft_strongest_fixed.json`; tasks 1-512, spread learned from 513-1071).**

| verified of 512 | none | exact | fixed 0.1 | fixed 0.3 | fixed 0.6 | learned | permuted | learned, own concept left out |
|---|---|---|---|---|---|---|---|---|
| main | 47 | 60 | 96 | 100 | 105 | 106 | 105 | 102 |
| shuffled | 43 | 57 | 83 | 85 | 92 | 94 | 94 | 93 |

- **Graded generalisation with a fixed rule replicates**: +54/-1 and +44/-2 over no learning, +41/-1 and +30/-2 over exact.
- The registered primary passes: learned minus fixed 0.3 is +17/-2 pooled, CI [+0.6, +2.4] pp; without the task's own
  concept +14/-4, CI [+0.1, +1.9] pp.
- **The stricter rule of the directive (beat the STRONGEST fixed rule on independent tasks) is not met**: on this half a
  fixed rate of 0.6 does as well as the learned rule (197 against 200 of 1,024). Permuted experience does as well too
  (199 against 200). What experience teaches here is an overall change rate and which values are common; there is no
  evidence that it learned how a particular kind of example generalises. No claim of a learned update function is made.

## Cycle 5R-2. Evidence filed under the wrong hypothesis (criteria before any run)

**Failure found in the trace (`revision_trace.json`, first held-out switch world).** After the rule change the learner solved
every new task, yet its belief did not move for six tasks: the successes were credited to a near-duplicate operation (the same
program with another segmentation). 47 of 60 held-out worlds hold two such operations; 44 of 155 successes under the new rule
(28%) were not credited to the operation learned before it. No update rule can revise a belief whose evidence is filed
elsewhere, which may also be why learned and fixed rules looked alike in 5R.

**Fix.** A verified task is evidence for EVERY stored operation that explains it, not only for the one that solved it.
- *As before:* credit only the program that solved the task.
- *Shared:* also execute the other stored operations on the task's verified examples; credit a choice if it is the only one
  that explains them.
- *Shared + replay:* a newly learned operation is also checked against the learner's own earlier practice tasks.
- All extra executions are charged. Search, queries, update rules and tie-breaking are unchanged.

**Protocol.** Worlds 0-59 (already seen) are development. **Confirmation: 60 fresh worlds (60-119)**, generated by the same
code and not inspected before scoring. Learned rule trained on the 48 training worlds under the same filing.
- *Primary:* untrained mixture, shared + replay minus as before, fresh worlds, clustered by world: 95% interval above zero.
- *Secondary A:* the same difference on queries after a rule change with 4 or more examples of the new rule.
- *Secondary B:* learned rule minus the strongest fixed rule, both with shared + replay; "strongest" is chosen on worlds 0-59.
- *Prediction:* primary +3 pp, secondary A +6 pp, secondary B still within 1 pp.
- *Falsifier:* interval includes zero. Then split evidence is real but does not limit revision.

**5R-2 outcome (`revise_filing.json`; 60 fresh worlds, 2,503 ambiguous one-example queries; % right, all / after a rule change
with 4+ new examples).**

| evidence filing | cumulative | decay | untrained mixture | learned mixture | true choice known |
|---|---|---|---|---|---|
| as before | 78.5 / 66.7 | 78.3 / 85.6 | 79.9 / 85.0 | 80.1 / 83.3 | 88.7 / 85.6 |
| shared | 80.3 / 73.3 | 79.6 / 88.3 | 81.8 / 88.3 | 81.9 / 87.8 | 90.5 / 88.3 |
| shared + replay | 82.9 / 74.4 | 82.5 / 94.4 | 84.9 / 94.4 | 85.1 / 92.8 | 93.6 / 95.0 |

- **Primary confirmed**: +142/-16, +5.0 pp, CI [+2.9, +7.5] (development worlds +10.3 pp). *Secondary A confirmed*: +18/-1,
  +9.4 pp, CI [+2.9, +17.5]. Extra cost at most 130 evaluations per practice task on top of 402 for the search.
- *Secondary B, learned update rule: no gain again*: +12/-9, +0.1 pp, CI [-0.3, +0.6].
- **My stated reason was wrong** (`revise_filing_why.json`). Of 74 successes that did not reach the older operation, it could
  not explain 65 at all and explained 8 several ways; only 1 was a contradiction it had missed. Updating the old operation's
  belief is worth +0.1 pp. The gain needs both parts: consulting the operation that explains more of the learner's tasks, and
  informing it with the earlier tasks (operation choice alone +0.5 pp, belief alone +0.1 pp, together +5.0 pp). So the useful
  revision is REPLACING a hypothesis by a rival that explains more past experience, by replaying that experience.
- In the traced world the fix alone answers 34 of 42 queries against 32: the old operation keeps being consulted first.
  Counting failures to explain against an operation (explained share instead of count) adds +1.2 pp on the fresh worlds,
  CI [-0.4, +2.9]: exploratory, not adopted.
- This is an engineering change to the learner's bookkeeping, not something it learned.

**4R-2 end to end: the matched gain does not survive own experience (first arms, 5k per task, richer language, verified of
1,071).** Graded 0.1: 95 / 94; graded 0.3: 97 (main); no learning 95 / 95; typed holes 116 / 127. In the matched test the
stored programs came from the untrained search at 10,000 evaluations per task, twice the budget of the learner being tested,
and that cost was not charged. **The statement that graded variations "nearly double" later solves holds only for a learner
that is given such a memory.**

**4R-2b. Why? (criteria before the run.)** Later 559 tasks, same code, fixed rate 0.3, no learning in the test.
- *Memory:* programs the learner could find itself at 5k ("affordable"), or all programs found at 10k. *Test budget:* 5k, 10k.
- *Prediction:* at 5k, affordable memory gains fewer than 5 tasks over no memory while the 10k memory gains about 40.
- At equal budget for finding and using (10k / 10k) a gain above 5 pp of tasks would mean real new reach; a small gain
  would mean variations mostly save search that a bigger budget would have done.

**3B-1 decisive control, main order (shuffled still running): counting beats stored structure.** Richer language, 5k per task,
own experience: operation counts verify **222** of 1,071 (shuffled 220) against 95 / 95 without learning, 116 / 127 typed
holes and 204 / 202 for L1 on the base language. 217 / 216 of them are also right on the hidden test outputs. Typed holes plus
counts: 203, i.e. +11/-30 against counts alone, CI [-3.1, -0.5] pp. **"Structure matters beyond counts" is refuted for stored
programs**: replaying them costs budget that counting uses better.

## Cycle 7. Structure as learned probabilities: which operation goes inside which (criteria before any search run)

**Diagnosis (offline, solutions already found, `bits`).** Bits needed to name each later solution given all earlier ones: innate
20.2, counts 12.1 / 11.6, parent-child counts 9.1 / 8.5 (median, main / shuffled); shorter on 90% of tasks. If bits translate
into search, that is about six times less search per solution.

**Mechanism** (`swm2/sl/context.py`). Each verified program contributes its edges (parent operation, argument position, child
operation), weighted by task similarity exactly as counts are. An edge's probability backs off to the operation count:
(C + a * p_count) / (C_total + a), a = 1 (the best of 1, 2, 5 in the diagnosis). A search that charges costs per edge replaces
the per-operation one. No stored program is executed or replayed. Everything learned comes from the learner's own successes.

**Test.** Source stream, both orders, richer language, 5k evaluations, own experience from an empty start.
- *Arms:* counts (done); parent-child counts; control with the edges broken (children reassigned at random among edges of the
  same type in each program set, so operation counts are kept).
- *Primary:* parent-child minus counts, verified tasks, clustered by family, each order: 95% interval above zero in both.
- *Prediction:* +20 to +40 tasks; the broken-edge control within 10 tasks of counts.
- *Falsifier:* no gain in either order, or the control does as well. Then relations between operations do not help search here.
- *If it passes:* repeat at 1k and 20k, then the frozen EVAL_B / EVAL_C comparison at E = 0, 128, 512, 1,071.

**4R-2b outcome (`soft_evidence.json`; later 559 tasks, fixed rate 0.3, main / shuffled).**

| test budget | no memory | memory the learner could afford (5k) | memory found at 10k |
|---|---|---|---|
| 5k | 48 / 52 | 50 / 69 | 86 / 95 |
| 10k | 70 / 80 | 64 / 79 | 92 / 105 |

- Prediction "fewer than 5 tasks with an affordable memory" holds in the main order (+5/-3) and fails in the shuffled one
  (+22/-5, +3.0 pp, CI [+1.0, +5.1]). Most of the matched gain (38 and 43 tasks) needs the more expensive memory.
- With equal budgets for finding and using (10k / 10k) the gain is +3.9 and +4.5 pp, below my 5 pp mark for real new reach.

**Cycle 6 outcome (`l1_graded.json`): not kept.** L1 plus graded variations verifies 198 of 1,071 against 204 for L1, +23/-29,
CI [-2.0, +1.0] pp in the main order. The rule needed a gain in both orders, so the remaining runs (shuffled order, learned
spread) were stopped. The interrupted shuffled run is not used.

**3B-1 decisive control, both orders.** Typed holes plus counts against counts alone: 203 against 222 (+11/-30) and 211 against
220 (+16/-25, CI [-2.6, +0.8] pp). Stored programs add nothing to counts in either order: the hypothesis is refuted.

**Cycle 7b (written while the cycle 7 streams run, before reading them). Frozen states on held-out tasks; does practice help
more as experience grows?** `p8_frozen.py`. Learner states are taken from its own stream at E = 0, 128, 512, 1,071.
- *Transfer (no practice):* EVAL_B (72, familiar concepts), EVAL_C (40) and TARGET_STREAM (340), the last two from four
  concepts that share no task family with EXPERIENCE. Demonstrations only, first fitting program is the answer, 5k
  evaluations; EVAL_B and EVAL_C also at 20k. Score: hidden test outputs.
  *Primary:* unfamiliar concepts (EVAL_C and TARGET, 380 tasks), edges minus counts at E = 1,071, both orders pooled,
  clustered by family: interval above zero. *Also:* every arm at each E against E = 0.
- *Practice:* the winning arm of cycle 7, K = 0, 4, 8, 16 tasks of one unfamiliar concept, 5k evaluations each, against the same
  number from another unfamiliar concept. Queries: 179 tasks of the concept whose family does NOT occur in its practice.
  *Primary for compounding:* (same concept minus another concept at K = 16) at E = 1,071 minus the same at E = 0, clustered by
  family. Compounding is claimed only if this interval is above zero.
- *Prediction:* transfer +3 to +6 pp for edges over counts; practice helps by a few points at every E; the gain from practice
  does NOT grow with E (earlier phases: it shrinks as easy tasks are already solved).
- These are development sets that were used in earlier phases; results are development evidence, not a benchmark claim.

**Cycle 7 outcome, primary (control still running).** Verified of 1,071 at 5k per task, own experience from an empty start:
edges **252 / 250** against counts 222 / 220. Edges minus counts: +40/-10, +2.8 pp, CI [+1.2, +4.5], p < 0.0001 (main);
+42/-12, +2.8 pp, CI [+1.2, +4.5], p = 0.0001 (shuffled). Evaluations 4.26M against 4.40M, CPU 692 s against 777 s. Prediction
(+20 to +40) met in both orders. On the later 559 tasks: +21/-5 (main) and +11/-6 (shuffled, interval includes zero).

## Cycle 8. Learning the update rule itself, on a dense signal (criteria before any search run)

**Why now.** Learned rules tied the best fixed ones in 4R-2 and 5R, where the signal was solved / not solved. With edge
probabilities every solution scores the rule: how many bits did it need, given earlier experience?

**Rule** S_next = U_theta(S, solution): each verified program is stored as weighted edges; theta sets how much it counts for the
next task (relevance of each of 51 visible features, kernel width, forgetting) and how strongly edges and counts are trusted
against the innate prior. 55 numbers, fitted by gradient descent on the learner's own earlier solutions, each predicted from
what preceded it, regularised towards the hand-set rule (l2 = 0.02, 250 steps; not tuned).

**Offline (`p8_rule.py`, solutions of positions 513-1071, evidence only from positions after 512, bits per solution against the
best of 140 fixed rules chosen on positions 1-512).** Learned on 128 / 256 / 512 tasks: +0.21 / -0.30 / -0.38 (main), -0.06 /
-0.17 / -0.20 (shuffled). Learning only the three scalars ties the best fixed rule, so the gain is in feature relevance and
forgetting. The hand-set rule used so far is 0.8 / 0.6 bits worse than the best fixed one. These later source tasks are
therefore spent for this question.

**Search test on independent tasks.** 452 held-out tasks (EVAL_B 72, EVAL_C 40, TARGET_STREAM 340; the last two from concepts
that share no family with experience). Every arm has the SAME memory (the edge learner after 1,071 tasks) and the same 5k
evaluations; only theta differs: hand-set, best fixed (chosen on 1-512), learned on E = 128, 512, 1,071, and learned on 1,071
with features shuffled among solutions. Both orders.
- *Outcome:* log2 evaluations until the first program that passes the task's alternative supports, 5k if none (denser than
  solved / not solved); solved tasks and hidden-test correctness are reported too.
- *Primary:* learned (1,071) minus best fixed, both orders, clustered by family: interval below zero.
- *Learning to learn:* learned (1,071) minus learned (128), same memory: interval below zero.
- *Control:* learned minus shuffled below zero. *Prediction:* -0.05 to -0.15 on average over all tasks (most are never solved
  and count as zero), about +5 solved tasks per order.
- *Falsifier:* primary interval includes zero. Then no learned update rule has beaten a fixed one anywhere in this phase.

**Cycle 7 control: relations are NOT what beats counting at 5k.** Broken edges (each operation keeps its count but gets a random
place) verify 245 / 251 against 252 / 250 for true edges: +22/-15 and +15/-16. By the registered falsifier the claim "relations
between operations help" fails at this budget. What the control still has: more trust in the evidence. Offline, counts alone need
12.5 / 12.1 bits per later solution with the prior weight used so far (a = 2) and 11.1 / 10.8 with a = 0.25; broken edges 12.1 /
11.6; true edges 9.4 / 8.9. **The counting baseline was too weak.**

At smaller budgets true edges are ahead of broken ones (tasks after position 128 solved within 100 / 500 / 1,000 evaluations: 121
/ 172 / 192 against 107 / 153 / 174 main, 126 / 173 / 189 against 97 / 157 / 181 shuffled; read after the fact, not registered).
On tasks both solve, true edges need 0.4-0.6 bits less search, far from the 2.7 bits of the offline measure.

**Suspected loss in the search (check before the held-out test of cycle 8).** The search keeps one program per distinct result, the
first one found. With edge costs an equivalent program with another top operation can be much cheaper in its place, and is lost.
Fix: keep equivalent programs per argument place where they are cheaper, without evaluating the same combination twice.
*Check:* source positions 513-1071, edge learner state at 512, same memory: fix minus current, log2 evaluations to the first
verified program. Adopted for all arms of cycle 8 if the interval is below zero. An arm "best counts only" (grid over prior
weight and kernel width, edges off) is added to cycle 8 before it has run on any held-out task.

**7b amendment (before any practice result).** The practice and compounding test is held until cycle 8 has chosen the rule, and
then runs once with that rule instead of the hand-set edge rule, which the control showed to be badly tuned. Design, queries and
criteria are unchanged. The transfer runs (counts and hand-set edges) continue as registered.

**Search check outcome (`alias_check.json`): not adopted.** Keeping cheaper equivalents changes 3 of 560 searches (log2 evaluations
-0.002, CI [-0.007, +0.000]; 123 solved either way). My explanation for the small saving was wrong. The offline bits are measured on
solutions that the edge learner itself found, which favours its own rule; they are a training signal, not evidence of a gain.

**7b transfer outcome (`frozen_transfer.json`; frozen learners, no practice, demonstrations only, right on hidden test outputs,
both orders pooled; intervals clustered by family).** Unfamiliar concepts, 380 tasks x 2 orders:

| evaluations | learner | E = 0 | 128 | 512 | 1,071 | 1,071 minus 0 |
|---|---|---|---|---|---|---|
| 1,000 | counts | 48 | 79 | 107 | 118 | +70/-0, +9.2 pp, CI [+5.6, +13.8] |
| 1,000 | edges | 48 | 98 | 134 | 150 | +102/-0, +13.4 pp, CI [+8.4, +19.9] |
| 5,000 | counts | 76 | 105 | 146 | 175 | +99/-0, +13.0 pp, CI [+6.9, +20.8] |
| 5,000 | edges | 76 | 125 | 153 | 182 | +106/-0, +13.9 pp, CI [+8.1, +21.1] |

- **Registered primary NOT met**: edges minus counts at E = 1,071, 5k: +15/-8, +0.9 pp, CI [-0.9, +2.7]. At 1k the difference is
  +39/-7, +4.2 pp, CI [+0.5, +8.8]; both use the hand-set rule, which cycle 7 showed to be too weak for counts.
- **Own experience transfers to concepts whose task families it never saw, and more experience transfers more**, with either way
  of remembering. The experienced learner at 1,000 evaluations (150) solves twice as many as the untrained one at 5,000 (76).
- EVAL_B, familiar concepts, 72 x 2: 8 to 25 (counts) and 34 (edges) at 5k. At 20k (EVAL_B and EVAL_C only) experience still adds
  +9 to +11 pp.
- Limits: the concepts are new, but 22 of their 39 underlying actions also occur in experience and all tasks come from one
  benchmark. This is rapid transfer of learned search preferences, not new reach and not compounding.

**Cycle 8 outcome (`rule_search.json`, `rule_search_more.json`): no learned update rule beats the strongest fixed one.**
Only TARGET_STREAM tasks have alternative supports, so EVAL_B and EVAL_C can never count as verified (a flaw of my design; they
enter the registered means as ties). On the 340 verifiable tasks x 2 orders, same memory, 5k evaluations:

| rule | within 250 | 1,000 | 5,000 |
|---|---|---|---|
| tuned counts (prior weight 0.25 / 0.125, edges off) | 70 | 141 | 174 |
| hand-set edges | 70 | 147 | 173 |
| "best fixed" edges (chosen offline by bits) | 59 | 132 | 173 |
| learned on 128 | 69 | 143 | 179 |
| learned on 512 | 66 | 149 | 181 |
| learned on 1,071 | 73 | 145 | 178 |
| learned on 1,071, features shuffled | 29 | 88 | 147 |

- *Registered primary* (learned 1,071 minus the offline choice): log2 evaluations -0.046, CI [-0.079, -0.017], met. **It does not
  carry the claim**: the offline choice was itself worse than the hand-set rule (+0.043, CI [+0.014, +0.075]). Against the
  strongest fixed rules the learned one ties: -0.004, CI [-0.062, +0.052] (hand-set) and -0.019, CI [-0.117, +0.065] (tuned counts).
- *Learning to learn* (1,071 minus 128, same memory): +0.002, CI [-0.024, +0.026]. **Not met.** The offline trend in bits did not
  become less search.
- The large gap to shuffled features shows that relevance matters, not that learning it beats the hand-set kernel.
- Relations add nothing to counts once counts are tuned: solved within 1,000: 132-147 against 141.

**Consequence for 7b.** The practice and compounding test uses the simplest of the tied rules: tuned counts.

**Fair counting baseline end to end (richer language, 5k, own experience from an empty start, verified of 1,071).** Counts with the
prior weight chosen offline on positions 1-512 (0.25 instead of 2): **272 / 281** (positions 513-1,071: 144 / 154) against 222 / 220
for the old weight, 252 / 250 true edges, 245 / 251 broken edges, 204 / 202 L1 (base language), 95 / 95 no learning. Tuned counts
minus true edges: +39/-19, +1.9 pp, CI [+0.3, +3.5] and +46/-15, +2.9 pp, CI [+1.3, +4.6]. **The strongest learner of this phase is a
plain count model over a richer hand-built language.**

**7b practice outcome (`frozen_practice.json`): compounding refuted.** 179 queries x 2 orders from four unfamiliar concepts, families
not in practice; right answers with K practice tasks of the same / another concept, 5k evaluations:

| experience | K = 0 | K = 4 | K = 8 | K = 16 | benefit of relevant practice at K = 16 |
|---|---|---|---|---|---|
| 0 | 56 | 56 / 56 | 62 / 56 | 70 / 56 | +3.9 pp, CI [+1.2, +7.2] |
| 128 | 76 | 84 / 76 | 84 / 78 | 89 / 80 | +2.5 pp, CI [+0.8, +4.6] |
| 512 | 90 | 91 / 91 | 92 / 92 | 95 / 95 | +0.0 pp, CI [-2.1, +2.1] |
| 1,071 | 101 | 103 / 103 | 103 / 103 | 102 / 103 | -0.3 pp, CI [-2.4, +1.7] |

- *Registered primary*, benefit at E = 1,071 minus benefit at E = 0: **-4.2 pp, CI [-8.2, -0.9]**. Practice becomes LESS useful with
  experience, as predicted. At 500 evaluations per query the benefit stays about constant (+3.4 against +3.9 pp).
- Experience and practice are substitutes here: 128 earlier tasks of other concepts (76) are worth more than 16 practice tasks of
  the concept itself (70), and after 1,071 tasks (101) relevant practice has nothing left to add.
- *Rapid adaptation: yes* (E = 0 and 128). *Compounding: no.*

**Cycle 5, controlled worlds: counts against stored structure (criteria before these arms run).** The 32 held-out worlds have a
recurring structure (new constants, unseen compositions, a rule change) or none (negative). If stored programs have an advantage
anywhere it is here, where whole structures recur. Two arms are added to the fixed-writer runs: tuned counts, and typed holes on top
of tuned counts (prior weight 0.25 from the source stream, not tuned on worlds).
- *Prediction:* counts match or beat every stored-program arm on compose and change; stored programs win on rebind at 1,000
  evaluations, where the exact skeleton recurs.
- *Reading:* right answers at K = 24, exact repeats excluded, per kind; paired by query, clustered by world.
**Attribution run.** Tuned counts on the base language, source stream, both orders: separates what the hand-built language adds
from what counting adds.

**Runs dropped after a container restart (no results read from them).** Both would restart from the first task.
- Counts and typed holes + counts with the OLD prior weight on the base language (task 208-228 of 1,071): superseded by the
  registered tuned-counts run on the same language.
- The remaining end-to-end graded-variation arms (fixed 0.6 at 942 / 915 of 1,071; learned, +/- counts not started): graded
  variations at 0.1 and 0.3 already tie no learning end to end, and matched tests found no gain from a learned rule. The arms are
  reported as not finished, not as failures. The corrected 4R rerun (`p8_general.py`) is dropped for the same reason.
Everything else continues: controlled worlds, base-language tuned counts, and the Phase 7 re-checks (shuffled order, slow pathway,
learned read rule on the locked protocol, synthetic episodes with acquired supports, calibration cross).

**Clarifications to the tuned-counts result.** (1) The weight 0.25 is the offline choice on positions 1-512 of the MAIN order (the
shuffled order chose 0.125) and was used for both orders, so positions 513-1,071 are the clean part: tuned counts 144 / 154, true
edges 132 / 138, broken edges 130 / 137, old counts 116 / 133. (2) True edges ran end to end with the hand-set rule only; the
comparison with tuned edges is the held-out search test of cycle 8 (a tie). (3) Gain over the same learner without memory by
quarter of the stream: 38, 45, 52, 42 (main) and 32, 55, 43, 56 (shuffled): it rises after the first quarter, then levels off.
**Independent recount registered** (`p8_recount.py`): the best learner is replayed from an empty start, its programs are kept in
the container and rescored from the raw task files by separate code. Passes if all claimed solutions fit all alternative supports,
no task exceeds 5,000 evaluations, and outcomes and costs match the original run on every task.

**Cycle 5 outcome, controlled worlds (`worlds_fixed_test.json`, `worlds_counts.json`; 32 held-out worlds, K = 24, exact repeats
excluded).** Right answers:

| kind (queries) | evaluations | no memory | exact | templates | typed holes | fragments | tuned counts | holes + tuned counts |
|---|---|---|---|---|---|---|---|---|
| rebind (57) | 1,000 | 1 | 2 | 8 | 8 | 7 | 7 | 8 |
| compose (92) | 1,000 | 0 | 2 | 3 | 3 | 9 | 16 | 16 |
| change (31) | 1,000 | 3 | 5 | 7 | 6 | 7 | 9 | 11 |
| compose (92) | 5,000 | 15 | 16 | 16 | 16 | 18 | 24 | 25 |
| change (31) | 5,000 | 7 | 7 | 7 | 7 | 7 | 9 | 11 |
| negative (123) | 5,000 | 50 | 50 | 49 | 49 | 37 | 50 | 50 |

- *Prediction half right.* Counts beat stored programs on unseen compositions (+14/-1, +14.1 pp, CI [+5.6, +23.3] at 1k; +8/-0 at 5k).
  Stored programs win on rebind by ONE query of 57, which is no evidence.
- Over the three structured kinds: tuned counts minus typed holes +17/-2, +8.3 pp, CI [+3.1, +14.3] at 1k; +10/-1, +5.0 pp, CI
  [+0.7, +9.6] at 5k. Holes on top of counts: +5/-2 and +4/-0, intervals reach zero: not established.
- Fragments (sub-programs promoted to operations) help on compose and cost 13 of 50 right answers on negatives: they take budget
  without evidence that the next task needs them.
- Counts do no measurable harm where nothing recurs (+2/-2 at 5k).

**Attribution outcome (source stream, 5k, verified, main / shuffled).**

| | no learning | tuned counts | gain from learning |
|---|---|---|---|
| base language | 112 / 112 | 210 / 219 | +98 / +107 |
| richer hand-built language | 95 / 95 | 272 / 281 | +177 / +186 |

- The hand-built operations alone make the untrained learner slightly WORSE (-1.6 pp, CI [-4.0, +1.0]); they pay off only once
  experience says when to use them (+5.8 pp in both orders, CI [+3.0, +8.8] and [+3.2, +8.6] over counts in the base language).
- In the same language as L1, one tuned number ties its neural search guide, library and dreams (210 against 204, CI [-1.0, +2.1];
  219 against 202, CI [+0.3, +2.9]).

**Last stored-program check (registered now).** Typed holes on top of TUNED counts, richer language, source stream, both orders.
Stored programs are kept only if they add verified tasks in both orders with an interval above zero. Prediction: they do not.

**Last stored-program check, outcome: stored programs do not help; dropped.** Typed holes on top of tuned counts minus tuned counts,
verified: 263 against 272 (+14/-23, -0.8 pp, CI [-2.3, +0.4]) and 263 against 281 (+12/-30, -1.7 pp, CI [-3.1, -0.4]). Their share
of the budget costs more than they return once the counts are tuned.

**Retention (WS5) and hidden related experience, for the best learner (criteria before any run; `p8_retain.py`).**
- *Retention.* Every task solved on the stream is solved again from the frozen states at 512 and 1,071. Goal unchanged: 98% again
  within the evaluations first needed (WS5), and 98% of the right selected outputs still right without alternative supports.
  Prediction: within 5k above 98%; within the evaluations first needed below 98%, because later evidence reorders the search.
- *Hidden experience.* Positions 513-1,071 solved again without the learner's programs from the same concept, or from the same
  family, or (control) without as many random programs of other concepts. Reading: "hidden concept minus no memory" is the gain that
  crosses concepts; "hidden concept minus random" is what relatedness adds. Falsifier for transfer across concepts: the interval of
  the first contrast includes zero.

**Retention outcome (`retention.json`; tuned counts, both orders).**

| state | solved before | again within 5k | again within the evaluations first needed | right selected output kept | median evaluations, first / now |
|---|---|---|---|---|---|
| 512 | 128 / 127 | 128 / 127 | 126 / 125 (98.4 / 98.4%) | 126 of 126 / 122 of 125 | 167 to 7 / 384 to 12 |
| 1,071 | 272 / 281 | 272 / 281 (100%) | 263 / 271 (96.7 / 96.4%) | 263 of 267 / 268 of 275 (98.5 / 97.5%) | 110 to 14 / 122 to 16 |

- WS5 (98% within the evaluations first needed) is met at 512 and **narrowly missed at 1,071** (L1: 89.0%). Nothing is lost at
  the full budget, including every first-quarter task (63 / 63, 58 / 58). Selected outputs: 98% met in one order, missed in the other.

**Hidden related experience, outcome (verified, 559 later tasks, main / shuffled).** All experience 144 / 154; own concept hidden
107 / 122; as many random other programs hidden 143 / 154; own family hidden 139 / 154; no memory 48 / 52.
- **Gain across concepts confirmed**: own concept hidden minus no memory +66/-7, +10.6 pp, CI [+6.9, +14.1] and +76/-6, +12.5 pp,
  CI [+9.0, +16.5]. That is 61% and 69% of the whole gain.
- **Relatedness matters**: own concept hidden minus random hidden +0/-36, -6.4 pp, CI [-9.0, -4.1] and +1/-33, -5.7 pp, CI [-8.0, -3.7]. The own
  concept is 8% of the memory and carries 31 to 39% of the gain.
- The family version hides only 0.4 programs on average (families rarely repeat among solved tasks), so it says little.

**1a / 1b, shuffled order (`later_L1_shuf.json`, 1k, right of 559).** E0 16; E512 88; innate + the same prefix read as counts 89
(+8/-9, CI [-1.8, +1.5] pp): the equivalence of training and reading replicates. Rolling training 94, rolling memory 96. Learned read
rule 100 against 89 (+13/-2, CI [+0.4, +3.7] pp). Stored programs on top of E512: 88 to 91, no gain. Isolation: later evidence adds
+64 at E0, +20 at E128, +1 at E512: the falling V(E) of Phase 7 is not an artefact of phase allocation.

**Cycle 9. Is relevant evidence worth more to a learner with more experience? (criteria before any run; `p8_interact.py`)**
- *Why again.* In 7b, 16 practice tasks gave only 4 solved tasks over the four concepts at E = 0 and 18 at E = 1,071, while the
  stream test above shows that about 16 solved tasks of the own concept matter even to an experienced learner. 7b mixed how much a
  learner acquires from practice with how well it uses it, and had little evidence to use.
- *Test.* Tasks 513-1,071, both orders. The SAME solved programs of the task's own concept (all the learner had by then, about 16)
  are added to 0, 32 or all (about 183) solved programs of other concepts. T(n) = verified with minus without them.
- *Primary:* T(all) - T(0), both orders pooled, clustered by family. Compounding in the use of evidence only if the interval is
  above zero. *Secondary:* T(32); the same within 1,000 evaluations; per concept.
- *Prediction:* below zero: general and related experience overlap (they are substitutes).
- *Limit:* the programs were found by the experienced learner; the test is about using evidence, not finding it.

**New reach or cheaper search? (`p8_reach.py`; rule written before the deep runs).** The best learner solves 100 / 99 source tasks
at 5k that no untrained search solved within 10k, 24 of them in each order also not solved by L1 at 20k in either order. That does not
yet show new reach, because a larger search might find them. Test: the untrained learner (same language, same two queues) gets
100,000 evaluations, 20 times the learner's budget, on every task of this set (133 over both orders).
- *New reach* is claimed only for tasks still unsolved at 100k. *Prediction:* half of them fall by 100k, so most of the gain is
  cheaper search and a minority is reach at any budget we can afford.

**Cycle 9 outcome (`interact.json`): relevant evidence is worth LESS to a more experienced learner.** 559 tasks x 2 orders, 5k
evaluations, verified of 1,118; the same solved programs of the own concept (16 on average) in every "with" cell:

| solved programs of other concepts | without own concept | with own concept | benefit |
|---|---|---|---|
| 0 | 100 | 302 | +18.1 pp, CI [+14.7, +21.7] |
| 32 | 197 | 306 | +9.7 pp, CI [+7.5, +12.0] |
| all (about 183) | 229 | 298 | +6.2 pp, CI [+4.4, +8.1] |

- *Registered primary*, T(all) - T(0): **-11.9 pp, CI [-15.4, -8.7]**; within 1,000 evaluations -11.7 pp, CI [-14.7, -8.9].
  Prediction met. Compounding in the use of evidence is refuted, now with matched and sufficient evidence.
- **About 16 solved programs of the own concept are worth as much as the whole memory** (302 against 298), and adding any
  amount of other experience to them adds nothing (302, 306, 298). General experience stands in for related experience until
  that arrives; it does not multiply it.
- *Post hoc, privileged:* reading only the related past tasks (concept labels) instead of all of them by similarity: 302 against 298 at 5k
  (+18/-14, +0.4 pp, CI [-0.7, +1.5]) and 264 against 250 within 1,000 (+24/-10, +1.3 pp, CI [+0.3, +2.2]). A better rule for WHAT TO
  READ has no measurable headroom at 5k and a little at small budgets. This is probably why every learned reading rule tied.
- *What experience does improve* is getting the first solutions of a new concept: the frozen learners of 7b solved 4, 13, 14 and 18
  of 64 practice tasks at E = 0, 128, 512, 1,071.
- *Limits:* the programs were found by the experienced learner; and all "with" cells may sit at the same ceiling of what this
  language can solve at 5k, although the same pattern at 1k speaks against a pure budget ceiling.

**New reach, outcome (`reach.json`): mostly cheaper search, with a minority of real reach.** Of the 133 tasks the learner solved at 5k in at
least one order and no untrained search solved within 10k, untrained search with the same language finds 27 by 20k, 67 by 50k and 81 (61%) by
100k evaluations. **52 stay unsolved at 100k**, 20 times the learner's budget; the learner solves 30 of them in the main and 36 in the
shuffled order (11% and 13% of what it solves). Prediction (about half fall) roughly met. The other side: untrained search at 10k solves 25 / 15
tasks that the learner misses at 5k. Not measured: how many tasks the learner misses would fall to 100k untrained evaluations.

**1e outcome, the old slow pathway (`slow_feedback.json`; L1, 40 EVAL_C queries, right after K = 0 / 4 / 8 / 16 practice tasks).**

| | true feedback | permuted feedback | inputs only |
|---|---|---|---|
| no experience, synthetic replay on | 5 / 5 / 7 / 8 | 5 / 7 / 9 / 5 | 5 / 7 / 9 / 5 |
| no experience, replay off | **5 / 7 / 8 / 10** | 5 / 5 / 5 / 5 | 5 / 5 / 5 / 5 |
| 1,071 tasks, replay on | 11 / 10 / 10 / 11 | 11 / 9 / 11 / 11 | 11 / 9 / 11 / 11 |

- Prediction half right. Without replay only true practice improves the learner, as predicted. With replay, true minus permuted is +3 at
  K = 16, which meets my falsifier, but -2 at K = 4 and 8: replay moves the learner by up to 4 queries from inputs alone, in both
  directions, and hides what the labels teach. Permuted and input-only practice are identical everywhere, because nothing is
  verified in either.
- So in Phase 7 the labels were not useless; synthetic replay covered their effect. For the experienced learner neither
  matters. These are 40 queries; no interval is claimed.

**Tests.** `tests/swm2/sl`, `tests/swm2/ws`, `tests/swm2/ng`: 168 passed.

**1d outcome, synthetic episodes with support the learner found itself (`synth_episodes_acquired.json`; 300 episodes, 8 support tasks each,
of which it solves 2.96 on average; every failed search is charged).**

| arm | right of 300 | evaluations per episode |
|---|---|---|
| query only | 115 | 5,000 |
| unrelated support | 101 | 33,000 |
| permuted answers | 115 | 45,000 |
| fixed kernel | 123 | 33,000 |
| uniform reading | 129 | 33,000 |
| meta-trained reading rule | 133 | 33,000 |
| boundary known (privileged) | 138 | 33,000 |
| **the same evaluations spent on the query itself** | **167** | 33,000 |
| generator programs, uniform / meta-trained (privileged) | 219 / 243 | 33,000 |

- The meta-trained rule's advantage over uniform falls from +24 (CI [+3.0, +13.7] pp) with generator programs to +4 (+9/-5, CI [-1.0, +4.0] pp)
  with its own: about a sixth, not the half I predicted. **The Phase 7 gain depended on solutions the learner did not have.**
- Practice helps against no practice (+25/-7, CI [+2.7, +9.7] pp), but searching the query longer beats it clearly (+46/-12, 11.3 pp, CI [4.7, 18.3]).
- Unrelated solutions hurt: 101 against 115.

**1c outcome, calibration cross (`synth_calibration.json`; L1 with 1,071 tasks, 55 composition queries).** Uniform 22; old scale with fixed kernel
6 (Phase 7 reproduced); prefix scale 10; support scale 7; old scale with learned relevance 15; prefix scale with learned relevance 24. **My explanation
is refuted**: a better scale alone recovers 4 of the 16 missing queries, the falsifier was "less than half". The fixed kernel gives new evidence
almost no weight (median mass 0.0004 to 0.003 against 2.0 for uniform); it takes the scale and the learned relevance together to repair that.

**1f outcome, learned reading rule on the locked protocol (`learned_read_leveld.json`; exploratory, the Phase 7 verdict stands).** Right of 40 after
K = 0 / 4 / 8 / 16, relevant practice (other concept): E0 5 / 6 / 8 / 10 (10); E128 8 / 8 / 10 / 10 (8); E512 10 / 10 / 10 / 11 (10); E1,071 11 / 11 / 13 / 12
(11). At K = 16 relevant practice is worth 0, 2, 1 and 1 queries over practice on another concept. I predicted at most 1 query of movement at
E128 to E1,071; it was 2 at E128. No sign of compounding.

**Independent recount, outcome (`recount.json`): passed.** 272 / 281 claimed, all fit the demonstrations and every alternative support; 267 / 275 right on
hidden outputs; none over 5,000 evaluations; outcome and cost identical to the first run on 1,071 of 1,071 tasks in both orders.

**Against L1 on EVAL_C (5k, 1,071 tasks of experience, no practice):** counts 22 of 80 runs over two orders, L1 11 of 40. No difference. The lead over L1 is
shown on the source stream only.

## Cycle 10. Language test: was "no compounding" a ceiling of the language? (criteria before any run on tasks 513 to 1,071)

- *Why.* 687 of 1,071 tasks have no program in the old language that fits even their demonstrations. Counting (90 tasks) and copying (90)
  were never solved by anything. If learners cannot use related evidence because the language cannot express the answer, cycle 9 measured
  the language.
- *Change (engineering, `swm2/sl/place.py`).* A third search queue with two writing operations: `tally` draws a number as equal marks, `stamp`
  copies listed objects; plus numbers, masks and one predicate to say what is counted or copied. WHERE they write is a constant fitted
  to the demonstrations, offered like colour literals and charged to the budget. The queue exists only when a layout fits, so other
  tasks are searched exactly as before. Untrained and trained learners get the same thing.
- *Designed on tasks 1 to 512 of the main order only.* There the layouts fit 33 of 33 counting and 38 of 44 copying tasks and 4 of 435 others;
  the untrained new queue alone solves 18 and 24 of them within 20,000 evaluations (before: 0). Two versions were tried (41, then 42 of 77).
  The language is frozen now. The shuffled order reuses some of these tasks after position 512; results are reported per order too.
- *Test.* The learner's stream is run again in both orders, then cycle 9 exactly: own-concept programs (with / without) x 0 / 32 / all
  programs of other concepts, tasks 513 to 1,071, both orders, 5,000 evaluations, clusters = families.
- *Valid only if* at least 25% of the Count and Copy tasks after position 512 are solved by the learner, and own-concept evidence helps there
  at n = 0 (T(0) above zero in search effort). Otherwise the language still caps the test and it answers nothing for them.
- *Primary 1:* T(all) - T(0) in tasks solved at 5k, all tasks (as in cycle 9). *Primary 2:* the same in doublings of search saved,
  log2(5000 / evaluations), unsolved = 0. Added because many new tasks fall in few evaluations, where solved-or-not is saturated.
- *Verdicts.* Compounding: either interval above zero and the other not below zero. Language ceiling refuted as the explanation: both intervals
  below zero again. Anything else: undecided.
- *Secondary:* the same for Count and Copy only and for other concepts only; at 300 and 1,000 evaluations; new minus earlier language on the
  same tasks.
- *Prediction:* both primaries below zero; for Count and Copy alone nearer zero, because experience with other concepts says little about what
  to count, so there is less to substitute.

**Cycle 10 outcome (`language_test.json`): both registered measures are below zero again.** 559 tasks x 2 orders, same analysis as cycle 9.

| all tasks (1,118 runs) | without own concept, other = 0 / 32 / all | with own concept, 0 / 32 / all | T(all) - T(0) | earlier language, same tasks |
|---|---|---|---|---|
| solved at 5,000, % | 18.4 / 26.7 / 29.2 | 34.9 / 35.2 / 34.1 | **-11.5 pp [-15.1, -8.2]** | -11.9 pp [-15.4, -8.7] |
| doublings of search saved | 0.66 / 1.07 / 1.23 | 2.16 / 2.15 / 2.01 | **-0.71 [-0.87, -0.56]** | -0.69 [-0.86, -0.54] |

- Validity conditions met: 94 of 215 Count and Copy runs after position 512 solved by the learner (43.7%; 0 before); T(0) there +0.40 doublings [0.09, 0.72].
- *Count and Copy only (215 runs):* -0.27 doublings [-0.49, -0.05]; solved at 5,000 -0.5 pp [-4.2, +3.6], at 1,000 +3.7 [0.0, +7.6], at 300 -7.9 [-14.0, -1.9].
  Prediction (nearer zero than the rest) met. *Other concepts:* -14.2 pp [-18.4, -10.2] and -0.82 doublings.
- **A weakness of this test, seen only now:** in Count and Copy the untrained search solves 106 of 215 and all arms together 115. The new
  operations made these tasks easy, so solved-or-not has almost no room there; only search effort is informative.
- *Not predicted:* experience does not help to solve more of the new kinds. Learner against untrained, whole stream, Count and Copy: 86 against 91
  (-2.8 pp [-7.3, +1.1]) and 82 against 91 (-5.0 pp [-9.8, -0.5]) of 180. And in the shuffled order the learner solves fewer of the OTHER
  concepts than with the earlier language: 261 against 281 (-2.2 pp [-3.9, -0.7]); main 263 against 272 (-1.0 [-2.4, +0.2]).

**Cycle 10b, check of the trust setting (post hoc; written before the run).** The prior weight 0.25 was chosen in the earlier language; too much
trust in few counts could produce both the losses above and a negative contrast. All six cells are run again with the weight 2 of
Phase 7 and exactly the same stored programs.
- A larger weight makes small amounts of evidence count for less, which pushes T(0) down by itself. So the verdict changes only if T(all) - T(0) is
  above zero at weight 2 AND the learner with everything (all, with) is better there than the novice with own-concept evidence at 0.25.

**Cycle 10b outcome (`language_test_cautious.json`): the trust setting is not the reason.** Same stored programs, prior weight 2:

| T(all) - T(0) | weight 0.25 | weight 2 |
|---|---|---|
| all tasks, solved at 5,000 | -11.5 pp [-15.1, -8.2] | -9.7 pp [-13.2, -6.4] |
| all tasks, doublings of search saved | -0.71 [-0.87, -0.56] | -0.46 [-0.58, -0.35] |
| Count and Copy, solved at 5,000 | -0.5 pp [-4.2, +3.6] | +0.5 pp [-3.7, +5.0] |
| Count and Copy, doublings of search saved | -0.27 [-0.49, -0.05] | -0.21 [-0.39, -0.01] |

- Neither condition for changing the verdict is met. The experienced learner with everything at weight 2 is worse than the novice with own-concept
  evidence at weight 0.25 (-1.6 pp [-2.9, -0.3]).
- Less trust removes most of the loss against untrained search on Count and Copy (-1.9 pp [-6.0, +2.3] instead of -5.6 pp) and costs 1.9 pp on the other
  concepts. In search effort experience does help on the new kinds (+0.45 doublings [0.17, 0.74]).
- **Verdict of cycle 10: the language limited how much could be solved, but it did not hide compounding.** For the two groups whose language was
  changed this rests on search effort alone (intervals close to zero), because solved-or-not is saturated there. The other ten concepts kept
  their language, so for them the ceiling explanation is made less likely, not tested.

**Correction.** "687 of 1,071 tasks have no fitting program at any budget tried" described the searches available when the failure classes were made.
Counting every run since, 673 were never verified in the earlier language and 572 with the new operations.

**Cycle 10c, why do the other concepts lose tasks? (post hoc; written before the run)** Explanation to test: solutions of counting and copying tasks dilute
the counts used for the other concepts. All 891 other tasks per order are solved again with those solutions hidden. *Supported* if hiding them wins back
at least half of the 9 / 20 lost tasks in each order. Otherwise the loss comes from the different search path of the larger stream.

**Cycle 10c outcome (`language_test_dilution.json`): dilution is not supported.** Hiding all counting and copying solutions wins back 6 of the 9 lost
tasks in the main order (269 against 263, +0.7 pp [+0.2, +1.2]) and none of the 20 in the shuffled order (259 against 261, -0.2 pp [-0.8, +0.4]).
- *What it is instead.* A task without a layout is searched exactly as before, given the same memory. So the rest of the loss must come from OTHER
  solutions the memory holds or lacks. The two shuffled runs differ first at task 5: the new language solves "grow the shape" in 267 evaluations
  with four shifted copies, the earlier one in 2,058 with the operation `a_grow`. That operation is then missing from the memory. By task 24 four tasks solved
  before are unsolved, among them one that had taken 2 evaluations because its operation had been found (at 4,528 of 5,000) fifteen tasks earlier.
- **What is found first decides what can be found later.** A quick shortcut can displace a more reusable solution, because the learner keeps the first
  program that passes and nothing asks which one will be more useful. This is one traced case (post hoc), not a measured rate.
- *Consequence for reading all stream totals:* the family-clustered intervals do not cover this path dependence. Two orders are two samples of it.

**Independent recount with the new language (`recount_place.json`): passed.** 349 / 343 claimed, all fit the demonstrations and every alternative support;
342 / 336 right on hidden outputs; none over budget; outcome and cost identical to the first run on 1,071 of 1,071 tasks in both orders.

## Cycle 11. A learner that builds its own operations

**Diagnosis on tasks 1 to 512 of the main order (metadata used for this analysis only).**
- What varies between tasks is mostly WHICH objects or cells are acted on. 36 of the 67 selection rules of the generator occur in more than one
  concept and cover 453 of 512 tasks. Several are hardly ever solved ("objects outside the container": five concepts, 1 of 21).
- Applying an effect to one object at a time labels the objects of a demonstration as acted on or not, without knowing the rule (`goals.py`).
  211 of 512 tasks get labels on all 24 practice pairs, 106 of them unsolved by the best learner so far. **A failure is then a labelled data set.**
- Searching selection rules directly against the labels, without memory (`rules.py`, a new relational language): 150 of 211 within 5,000 rule
  evaluations, 136 within 300; 52 of them new. This is engineering and every arm gets it. 18 more fall by 100,000.
- Of the remaining 61, a rule built from the labels of 18 pairs holds on 6 kept-out pairs in 23 cases, 9 of them beyond the 100,000 search. The
  same built rules recur in several tasks (one of them in four).

**Learner (`ops.py`).** It names rules that solved a task (store), constructs rules from the labels of failed tasks and keeps them only if they hold on
kept-out supports (build), uses its own rules as atoms of further rules, and replaces an own rule by a new version when that also
explains the evidence the old one came from (revise). Baselines get the same search, labels and budget: no memory, tuned counts
(the strongest fixed learner of phase 8), counts + stored rules. Control: building from the same number of labels on random objects.
The first builder was greedy and recovered 11 of 30 made-up rules; it was replaced by a beam search (25 of 30) before any run of the arms.

**Design runs (tasks 1 to 512).** Solved at 5,000 / within 100 evaluations: no memory 166 / 132, counts 178 / 151, counts + stored 180 / 163, counts + built
181 / 158, own operations 181 / 167, own operations from random labels 180 / 163. Rules built from failures are used in 26 later tasks. **But untrained
search at 100,000 solves 186 of the 244 tasks that have a complete effect, among them every task any learner solves: no new reach.**
*Ceiling:* of 43 labelled tasks beyond 100,000, a rule can be built from all 24 pairs for 30, mostly long patchworks (median 15 symbols), and only 1 of
the 43 is solved by a rule built from another one. On this half of the benchmark the learner had next to nothing to reuse beyond what
search finds. Either the learner is faulty or hard rules do not recur here in a form this language can state.

**Controlled worlds (`p8_ops_world.py`) separate the two.** Hidden rules on three levels, each containing one of the level below. Query: a level-3 rule.
Two development worlds: own operations 4 of 4 queries with parts and one related task, 0 of 4 with either alone; all other arms 0 of 4.
The worlds are written in the learner's rule language: they test whether the mechanism can compound, not whether it generalises.

### Criteria, written before any run on tasks 513 to 1,071, on the unseen concepts or on worlds 100 to 123

*Benchmark (`p8_ops.py test`; 5,000 evaluations; 559 later tasks x 2 orders; 340 tasks of four unseen concepts, frozen after 1,071 tasks). Solved = fits
demonstrations and alternative supports; right on hidden outputs is reported beside it. Tasks a rule was born from never count for it, because a task
is answered before it is learned from. Intervals: bootstrap over task families.*
- **B1 new reach (primary).** Distinct tasks that own operations solve with a rule built from a FAILED other task and that 100,000 untrained evaluations do not
  solve. Fewer than 5 of the 899: the claim that self-built operations extend reach on this benchmark is refused. *Prediction: refused.*
- **B2 against the strongest fixed learner.** Own operations minus counts + stored rules, and minus counts, solved at 5,000; interval above zero or no claim.
  The same at 100,000 for both. *Prediction: under 1 point, no claim.*
- **B3 is it the content of the labels?** Own operations minus the same learner building from random labels.
- **B4 compounding.** T(all) - T(0) as in cycles 9 and 10, in solved tasks and in doublings of search saved, for counts and for own operations. Above zero
  or no claim. *Prediction: at or below zero.*

*Worlds 100 to 123 (48 queries, right on hidden outputs, bootstrap over worlds).*
- **W1 compounding.** T(x) = queries right with minus without one related task, given experience x. T(parts) - T(none) for own operations: interval above zero.
- **W2 it must be the shared parts.** T(parts) - T(other world) above zero; T(other world) - T(none) about zero.
- **W3 it must be the building.** With parts and related task, own operations above counts + stored, and above random labels.
- **W4 not replaceable by computation.** Above 100,000 untrained evaluations and above building from the related task alone with 8,000 instead of 600 rules.
- Falsifier for the learner: W1 or W3 fails. If W1 to W4 pass and B1 and B4 fail, the conclusion is that the mechanism compounds where hard rules share
  parts, and that this benchmark, in this language, does not offer that; it is NOT that the system compounds on the benchmark.
- *Correction, written while the runs compute and before reading any of their output:* "899" is wrong. The later halves of the two orders hold
  different tasks, and the later half of the shuffled order contains tasks of the design half. B1 is therefore counted on tasks that
  were never used for design: positions 513 to 1,071 of the main order (in either order's run, when answered) and the 340 unseen-concept tasks,
  again 899 distinct tasks; the shuffled order's design tasks are reported separately. B2 to B4 keep both orders as in cycles 9 and 10,
  with the main order alone beside them.

**Cycle 11 outcome (`ops_test.json`, `ops_world_test.json`, `ops_recount.json`).**
Solved at 5,000 in the later halves (main / shuffled, of 559): no memory 172 / 184, counts 183 / 195, counts + stored 180 / 199, counts + built 184 / 198,
own operations 185 / 201, random labels 180 / 199. At 100,000: no memory 187 / 206, counts 190 / 208, own operations 194 / 212.
- **B1 passes, and my prediction ("refused") was wrong: 7 distinct new tasks** are solved with a rule built from a failed other task and not by 100,000
  untrained evaluations (bar: 5); 6 are also right on hidden outputs in at least one order. From-failure rules are used in 60 / 51 tasks per order.
  *Tried to break it afterwards (not registered):* 1,000,000 untrained evaluations solve 4 of the 7 (after 227,000 to 579,000); building from the query's
  three demonstrations alone solves 2 of those 4; counts at 100,000 solve 4 of the 7. **Three tasks survive everything, all of one concept
  (InsideOutside)**, solved after 8 to 96 evaluations in the order that solves them right. Two of the 7 come from the same task family as their source. So: real, reproducible and small,
  3 to 7 of 899 tasks; 99 tasks with a complete effect stay unsolved by untrained search.
- **B2 fails as predicted.** Against counts + stored +0.6 points, CI [-0.3, +1.6]; against counts +0.7 [-0.5, +2.1], at 100,000 +0.7 [0.0, +1.5]. Within 100
  evaluations it is ahead of counts by 1.5 points [+0.1, +3.0] and not clearly ahead of stored rules (+0.5 [-0.4, +1.4]).
- **B3 fails.** Against random labels +0.6 [-0.3, +1.6]. Random labels yield no rule at all, so that arm equals counts + stored.
- **B4 fails as predicted: no compounding on the benchmark.** Own operations -1.3 points [-3.2, +0.4], -0.38 doublings of search [-0.54, -0.23]; counts -0.8
  [-2.1, +0.4], -0.34 [-0.45, -0.24]. Learning from the own concept alone solves 393 of 1,118, from everything 386.
- *Unseen concepts:* 89 of 340 for every arm. Untrained search has them all within 49 evaluations; experience makes the first 100 evaluations
  slightly worse (-3.7 points [-6.4, -1.5]). No room to show learning, and a real cost of misplaced counts.
- **W1 to W4 pass.** 48 new queries in 24 worlds, right on hidden outputs: 25 for own operations with parts and one related task; **0 in every other cell and
  arm**: without the related task, without parts, with parts of another world, counts, counts + stored, random labels, untrained at 100,000, and
  the related task alone with 8,000 rules. T(parts) - T(none) = +52 points [+33, +71]. With the related task: 0, 1, 16, 25 right after 0, 4, 8, 12 earlier tasks.
- *Why 23 queries fail:* the level-2 part the query needs is owned exactly in 26 cases, 24 of them right; not owned in 22, 1 right. Level-1 rules are owned
  in 85% of cases, level-2 rules in 64%. A failure is used once, when it happens; if its part is learned later the chance is gone.
- *Recount:* 729 solves checked by a second evaluator that shares no code with the first: 0 fail; 708 right on hidden outputs; 0 over budget; no rule used
  on the task it came from; replay identical on 1,071 of 1,071 tasks in both orders. The two evaluators agree on 1,412 of 1,412 random rules.

**Conclusion.** The learner compounds where hard rules share parts, and the same code does not on this benchmark, where it only reaches a few tasks more.

### Cycle 11b. Trying old failures again (criteria before any run on worlds 200 to 229)

*Hypothesis:* the 22 missing parts are mostly a matter of order. Failures without a rule are kept; after a rule is added or revised up to 6 of them are tried
again, and every retry is charged as building. Five development worlds: 9 of 10 against 8 of 10, building cost x 1.8.
- **R1:** retry minus no retry, queries right with parts and related task, 60 queries in 30 worlds: interval above zero.
- **R2:** retry minus the same learner without retry but with the pool raised from 600 to 1,100 rules (about the same building cost): interval above zero,
  otherwise the gain is computation, not order.
- Falsifier: R1 at or below zero. *Prediction: R1 about +10 points, R2 positive, neither certain to clear zero.*
- On the benchmark retry is run in both orders as an EXPLORATION only; those tasks have now been seen.

**Cycle 11b outcome (`ops_world_retry.json`, `ops_world_retry_parts.json`, `ops_retry_benchmark.json`).** 60 queries in 30 new worlds, right on hidden outputs.
- **R1 passes:** 49 with retry, 45 without: +6.7 points, CI [+1.7, +13.3], 4 gained, none lost. I had predicted about +10.
- **R2 passes:** the same building cost spent on 1,100 instead of 600 candidate rules gives 45, no gain: +6.7 [+1.7, +13.3]. (It cost 250,000 building evaluations per
  world against 222,000 for retry and 138,000 without.) So the gain is order, not computation. Random labels with retry: 0.
- *Mechanism as predicted:* level-2 rules owned rise from 71 to 81%, queries with their part missing fall from 14 to 11. With fewer earlier tasks the gain is larger:
  25 against 16 right after 4 tasks, 39 against 32 after 8 (not registered).
- *Main result repeated on worlds it was not measured on:* own operations 45 of 60 with parts and related task; 2 with the related task alone, 1 with the parts
  alone, 2 with parts of another world, 1 for untrained search at 100,000. T(parts) - T(none) = +70 points [+57, +83]; with retry +77 [+63, +88].
- *Benchmark, exploration on tasks already seen:* solved 188 / 201 against 185 / 201 (+0.3 points [-0.8, +1.2], 10 gained, 7 lost); new tasks beyond 100,000 untrained
  evaluations 10 instead of 7, 9 of them right; building costs six times as much (4,360 / 5,017 evaluations per task). No claim.
- *Never solved by any run:* 495 of 1,071 source tasks, 570 without the rule-search runs. (Cycle 10 said 572; its later cautious runs had solved two more.)

## Cycle 12. Is there a real benchmark whose hard tasks share parts?

Rule from the end of cycle 11: count, before running any learner, how many hard tasks are opened by a rule of ANOTHER hard task (ConceptARC-100: 1 of 43).
Only design splits were opened for screening. ARC-AGI training tasks were not considered, because they may overlap with sealed seeds.

**Candidate 1, OEIS** (oeis.org, CC BY-SA 4.0; "numbers n such that ..." read as sets of integers; `nums.py`, `p8_num.py`; 20,156 tasks, 1,500 for design, 11,656 set aside
and never opened). Untrained search solves 9 of 1,500 at 20,000 evaluations, 18 at 100,000, 26 at 1,000,000. True sets of other hard tasks as parts open 27 of 1,482
hard tasks (1.8%), many of them near-copies. Solving, naming the solutions and searching again reaches 21 with ten rounds of 100,000 (23 with counts
only), **fewer than the 26 of one untrained search with the same total**. Rejected in this language and at this scale. Self-learning on OEIS does work at far
larger scale (Gauthier and Urban, arXiv 2202.11908 and 2301.11479); this is not evidence against that.

**Candidate 2, logic circuits** (`bools.py`, `setlearn.py`, `p8_circ.py`). A circuit is a set of input vectors, each output is one task: see for 75% of the vectors whether
it is on, answer, get feedback on 12.5%, be scored on the hidden 12.5%. Language: the inputs, not, and, or, xor. The split of the vectors is the same for all
outputs of a circuit. Sets: Espresso examples of UC Berkeley (42 circuits after removing copies, 14 for design with 208 outputs, 28 untouched with 396) and
the multi-level circuits of LGSynth91 (55, 18 for design, 37 untouched). The learner of cycle 11 runs unchanged except that every arm, no memory included,
may also build a rule from the query's own labels, because a query shows many. The builder was made faster; the benchmark run of cycle 11 replays identically (1,071 of 1,071, both orders).
- *Reuse check:* 29 of 194 hard outputs (15%) are opened by another output of the same circuit, 0 by outputs of another circuit. By the old rule circuits qualify.
- **The old rule is not enough.** Parts are shared in circles: output 0 is easy given output 1 and the reverse, and neither can be learned first. Of 65 design outputs solved only
  with perfect parts, 8 need only parts that can be learned alone. New check, the **ladder**: start from what is learnable alone, give the TRUE
  functions of that as parts, repeat. Espresso: 64 alone, 90 step by step (26 of 144 hard ones, 18%), 135 with all other outputs given. Third and later steps hold 8 outputs.
- *Perfect shared terms* (the product terms of the other outputs as written in the files) do not help: 52 right against 59 without. Not pursued.
- *Learner on the design circuits* (208 outputs, 2 orders, right on hidden vectors): no memory 59, counts 58.5, counts + stored 66, own operations 64, with retry 65, with retry from random labels 66.
  Contrast T(E) - T(0) on 82 queries: 0.0 for counts + stored, -2.4 for own operations with retry. With 50% instead of 75% of the vectors visible memory gives nothing (43 without, 40 and 41 with). 75% was therefore chosen on design data.

### Criteria, written before any run on the 28 Espresso and 37 multi-level test circuits

*First attempt at each output, 5,000 evaluations plus building from own labels, right on hidden vectors, bootstrap over circuits. Three random orders.*
- **C1 does memory help on a benchmark not built for it?** Counts + stored minus no memory: interval above zero. *Prediction: about +3 points, passes.*
- **C2 against the strongest fixed learner.** Own operations with retry minus counts + stored: interval above zero or no claim. *Prediction: no claim.*
- **C3 compounding (decides the conclusion).** Per query R = four random other outputs of the circuit, E = all remaining ones. T(E) - T(0) =
  [right(E, R) - right(E)] - [right(R) - right(none)] for own operations with retry; up to 12 queries per circuit. Interval above zero or no claim.
  *Prediction: about zero, no claim, because the ladder is short.*
- **C4 is it the content?** Memory of the same circuit minus memory of another circuit's outputs moved to these inputs (E+R against X+R): interval above zero. *Prediction: passes.*
- **C5 reach.** Outputs right with own operations + retry in at least two of three orders and wrong for no memory with 100,000 evaluations and 2,000 instead of 600 rules to build from. Bar: 5.
  *Prediction: around 10.*
- **C6 less evidence.** C1 and C2 with 50% visible. *Prediction: nothing.*
- **Second set.** C1 and C2 on the 37 multi-level circuits, up to 24 neighbouring outputs each, one order.
- All claimed answers are rescored from the raw files by code that shares nothing with the learner. The ladder of the test circuits is NOT computed before the runs.

### Addition after the Espresso results, before any result of the second set was read

The queue was stopped by its two-hour limit after all four Espresso runs and 2 of the 111 streams of the second set (only their run times and shapes were looked at). Cause of the slowness: `p8_circ.py` loaded numpy before the
one-thread limit was set, so four processes fought over four cores. Fixed; the builder now also scores all beam states in one matrix product. 57 finished streams (816 answers, rules included) replay identically;
one of them takes 6 s instead of 675 s. The Espresso contrast for C3 is positive but uncertain (+1.5 points, interval -2.6 to 5.7; counts + stored +2.7, -0.4 to 6.5), so it is repeated on circuits nobody has looked at:

- **C7 compounding on the second set.** T(E) - T(0) as in C3, R = four random other outputs, E = the rest (at most 19), up to 12 queries for each of the 37 multi-level test circuits, own operations with
  retry (decides) and counts + stored. Interval above zero or no claim. If C7 passes and C3 has the same sign, the conclusion changes. *Prediction: about +1, no claim.*

### Second addition: does the length of the ladder decide where memory pays?

Seen when this was written: all Espresso results, the overall result of the streams of the second set, nothing of C7 and no ladder of the second test set. Looking at Espresso circuit by circuit (exploration): the ladder of the test
circuits has 150 outputs learnable alone, 219 step by step (69 of 246 hard ones, 28%; 27 in a third or later step), 275 with all others given. Memory gains 17.3 outputs in the 15 circuits
with a ladder and 2.7 in the 13 without (own operations with retry against no memory; rank correlation 0.68). T(E) - T(0) is +7.5 [-1.2, 17.4] in the eight circuits with a third step and -0.9 [-3.6, 1.9] in those without a ladder. To test this:

- **C8 the ladder predicts the gain.** On the 37 multi-level test circuits: rank correlation between the share of outputs that become reachable after the first step and the gain of own
  operations with retry over no memory, one-sided permutation test, p < 0.05. *Prediction: passes.*
- **C9 a more precise estimate of C3.** All 396 Espresso test outputs as queries, three new random choices of R each (draws 1 to 3), same two learners. Same circuits as C3, so not independent
  evidence. Reported for all 28 circuits and for the eight with a third step. *Prediction: about +1.5 overall with an interval that still includes zero, +5 in the eight.*
- **Decision rule.** The conclusion "learning does not compound on a benchmark nobody built for it" changes only if C7 (new circuits) is above zero and C9 has the same sign. C9 alone would count as a lead.

### Third addition: memory must not cost answers it had without memory

*Failure seen on the Espresso test circuits.* Memory keeps only 91.7% (counts + stored) and 89.5% (own operations with retry) of the answers that are right without memory; the goal is 98%. Most losses are answers built from
the query with own rules that fit every visible and feedback label and are wrong on hidden vectors (worst circuit: 5 of 12 lost). *Change:* when search fails, first build from the query exactly as
the learner without memory would, and use own rules only if that fails (`plain_first`; 600 more evaluations per unsolved query). *Design circuits* (208 outputs, 2 orders): kept 99.2% instead of 90.7 and
89.8%, right 70 and 70 instead of 66 and 65.

- **C10**, the same on the 28 Espresso (3 orders) and 37 multi-level (1 order) test circuits. The circuits were used above, the change was tuned on design circuits only. (a) at least 98% kept, in both
  sets; (b) right answers against the same learner without the change: interval above zero or no claim. *Prediction: (a) passes in both, (b) about +1.5 points, passes on Espresso only.*

### Outcome on the 28 Espresso test circuits (396 outputs)

Right on hidden vectors, 75% visible, mean of three orders: no memory 136, counts 138.3, counts + stored 147.7, own operations 151.3, with retry 156.0, with retry from random labels 144.3.
No memory with 100,000 evaluations and 2,000 rules to build from: 138.

| criterion | result (points, 95% interval over circuits) | verdict | prediction |
|---|---|---|---|
| C1 counts + stored minus no memory | +2.95 [1.27, 5.21] | passes | right (+3) |
| C2 own operations with retry minus counts + stored | +2.10 [-1.20, 6.38]; +0.54 [-1.80, 2.79] without circuit `amd` | no claim | right |
| C3 T(E) - T(0), 263 queries | own operations with retry +1.52 [-2.56, 5.74]; counts + stored +2.66 [-0.40, 6.50] | no claim | right |
| C4 same circuit minus other circuit | +6.46 [2.26, 10.69]; other circuit minus none +1.52 [-1.85, 4.98] | passes | right |
| C5 new reach | 29 outputs in 11 circuits, 17 of them with a built rule in two orders; counts + stored 17, random labels 15 | passes (bar 5) | too low (10) |
| C6 half of the vectors visible | C1 +2.53 [-0.51, 6.11], no claim; C2 +3.11 [0.57, 7.12], above zero, and +1.43 [0.31, 2.75] without `amd` | C2 passes | **wrong** (nothing) |

- `amd` alone gives 6.3 of the 8.3 outputs own operations gain over stored solutions; it is the circuit with the deepest ladder (4, 5, 6, 6, 3 outputs per step). `pope.rom` loses 4 to memory.
- Random labels give 144.3, 11.7 fewer than true labels (+2.95 [0.36, 6.83]): the content of the built rules matters.

### Outcome of C10 and of the streams of the second set

Right on hidden vectors; "kept" = share of the answers right without memory that are still right.

| | Espresso, 396 outputs, 3 orders | kept | multi-level, 620 outputs, 1 order | kept |
|---|---|---|---|---|
| no memory | 136 | | 261 | |
| counts + stored | 147.7 | 91.7% | 278 | 97.3% |
| own operations with retry | 156.0 | 89.5% | 276 | 96.6% |
| counts + stored, plain first | 158.3 | **99.5%** | 284 | **100%** |
| own operations with retry, plain first | **167.0** | **99.3%** | 284 | **100%** |

- **C10 (a) passes in both sets. (b)** Espresso +2.69 [1.02, 4.61] and +2.78 [0.32, 5.49], above zero; multi-level +0.97 [-0.17, 2.59] and +1.29 [0.0, 2.9], no claim. As predicted.
- Against no memory the changed learners gain +5.6 [3.1, 9.1] and +7.8 [3.9, 13.0] on Espresso, +3.7 [1.6, 6.3] and +3.7 [1.8, 6.0] on the second set.
- **Second set, C1:** counts + stored minus no memory +2.74 [0.0, 5.79]: touches zero, no claim. **C2:** -0.32 [-1.18, 0.33], no claim. Self-built operations add nothing there.

### Outcome of C7, and one last registered test

**C7, 381 queries on 37 new circuits:** right with nothing 173, with R 187, with E 182, with both 187. T(E) - T(0) = **-2.36 [-5.31, 0.25]** for own operations with retry and
-2.36 [-5.57, 0.52] for counts + stored. No claim, and the sign is the opposite of Espresso (I had predicted about +1, no claim). By the decision rule the conclusion does not change, whatever C9 gives:
the four related outputs and the other experience replace each other again.

- **C11 the same with the corrected learner.** C7 and C3 used the learner that loses answers to memory, which could hide an effect. Own operations with retry, plain first: the 381 queries of C7 and all
  396 Espresso outputs (draw 1). Same decision rule: above zero on the multi-level circuits and the same sign on Espresso. *Prediction: between -2 and +1 on the multi-level circuits, no claim.*

### A bug, found by replaying: every circuit result above is run again

Of the replayed streams of the first runs all but 4 were identical (560 replayed for the main Espresso run, 196 for the half-visible one). The 4 others differ in single rules, only when a process had worked on something else before. Cause, my error:
`sets.py` kept one table of rule values per number of inputs, looked up by a rule's name and text. Two learners in one process (or two circuits with equally many inputs) that both had a rule `r2` with the same text but different `r1`
below it could read each other's value. No claimed answer was wrong (0 misfits in all recounts), but a run could be influenced by another one. The table now belongs to one call. The engine
of cycles 1 to 11 (`rules.py`) has no such table; the ladder checks make a new table per output, and the OEIS search ran one learner per process and never revised a rule, so both are unaffected. Runs on design circuits were not repeated. **All streams and compounding runs of the test circuits are repeated with the corrected code, criteria unchanged;
the numbers above are kept as a record and are superseded by the table at the end of this cycle.** C9 as first run: +0.34 [-2.03, 2.78] (own operations with retry), -1.09 [-2.70, 0.47] (counts + stored).

### C12, registered while C11 on Espresso and the repeat of C9 were running: is it the learner or the benchmark?

Seen when this was written: the repeated runs of C1 to C7, C10 and C11 on the multi-level circuits (-1.31 [-3.68, 0.52]).
If related evidence never gains value with experience, either the learner fails to use what it has met or these circuits give nothing to gain. A **privileged control**
separates the two: a *perfect memory* that knows the TRUE function of every output it has met, provided that output can be learned step by step from the others it
has met (the ladder inside that set), with the same search for the query. Same queries as C3 and C7, same R and E.

- **C12** T(E) - T(0) of the perfect memory. Interval above zero: the circuits allow compounding and the learner misses it. Otherwise: even a learner that
  remembers and generalises every reachable part perfectly would not compound in this test, and no change to the learner can alter the conclusion here.
  *Prediction: not above zero in either set (between -6 and +2); positive only in circuits with a third step.*

*Outcomes so far (C9 repeat, C12 on the second set and the rescoring are still running).* **C11** Espresso, 396 queries: right with nothing 136, R 166, E 169, both 180:
T(E) - T(0) = **-4.80 [-8.11, -1.71]**, clearly below zero; second set -1.31 [-3.68, 0.52]. **C12** Espresso, 263 queries: perfect memory 109, 121, 134, 148: +0.76 [-3.80, 5.65], not above zero.
**C12** second set, 381 queries: perfect memory 178, 189, 193, 196: **-2.10 [-4.10, -0.26]**, below zero. So the prediction (not above zero in either set) holds; "positive only in circuits with a third step" does not (+8.8 [-3.4, 20.3] on Espresso, -4.2 [-8.3, 4.2] on the second set).

### Final results of cycle 12 (corrected code; these supersede every circuit number above)

Repeating everything changed 46 of 4,689 stored records, nearly all in details (which rule was stored, how many evaluations), and 5 of 30,688 "solved" or "right" outcomes. All five are in C9; two of them are
right answers that became wrong, in cells that cancel. No contrast and no verdict changed.

| criterion | result (points, 95% interval over circuits) | verdict | prediction |
|---|---|---|---|
| C1 memory helps: counts + stored minus none, Espresso | +2.95 [1.27, 5.21] | passes | right |
| C1 second set | +2.74 [0.0, 5.79] | no claim | (none written) |
| C2 own operations with retry minus counts + stored, Espresso / second set | +2.10 [-1.20, 6.38] / -0.32 [-1.18, 0.33] | no claim | right |
| C3 T(E) - T(0), Espresso, 263 queries | +1.52 [-2.56, 5.74] (counts + stored +2.66 [-0.40, 6.50]) | no claim | right |
| C4 same circuit minus other circuit | +6.46 [2.26, 10.69] | passes | right |
| C5 new reach against 100,000 evaluations | 29 outputs in 11 circuits (counts + stored 17, random labels 15; plain first 26 and 20) | passes (bar 5) | too low (10) |
| C6 half visible: C1 / C2 | +2.53 [-0.51, 6.11] / +3.11 [0.57, 7.12], +1.43 [0.31, 2.75] without `amd` | no claim / passes | **wrong** (nothing) |
| **C7 T(E) - T(0), 37 new circuits, 381 queries (decides)** | **-2.36 [-5.31, 0.25]** (counts + stored -2.36 [-5.57, 0.52]) | no claim | right verdict, wrong sign |
| C8 ladder predicts the gain, second set | rank correlation 0.72, p = 0.0001 | passes | right |
| C9 T(E) - T(0), Espresso, 396 queries, 3 draws | +0.34 [-2.03, 2.78] (counts + stored -1.09 [-2.70, 0.47]); eight circuits with a third step +2.75 [-3.19, 8.77] | no claim | verdict right, sizes too high (+1.5 and +5) |
| C10 (a) at least 98% kept | 99.5 / 99.3% on Espresso, 100 / 100% on the second set | passes | right |
| C10 (b) against the same learner without the change | Espresso +2.69 [1.02, 4.61] / +2.78 [0.32, 5.49]; second set +0.97 [-0.17, 2.59] / +1.29 [0.0, 2.93] | passes / no claim | right |
| **C11 T(E) - T(0), corrected learner** | second set **-1.31 [-3.68, 0.52]**; Espresso **-4.80 [-8.11, -1.71]** | no claim | right |
| C12 T(E) - T(0) of a perfect memory (privileged) | Espresso +0.76 [-3.80, 5.65]; second set **-2.10 [-4.10, -0.26]** | not above zero | right on the verdict; wrong that circuits with a third step are positive (+8.8 [-3.4, 20.3] and -4.2 [-8.3, 4.2]) |

- **C8 in outputs.** Second set: memory gains 21 (own operations) in the 13 circuits with a ladder and loses 6 in the 24 without. With the corrected learner +22 and +1; on Espresso
  +28.7 of 228 outputs in the 15 circuits with a ladder and +2.3 of 168 in the 13 without. The ladder check costs minutes, needs no learner run, and says where memory will pay.
  It does not say that learning compounds: in circuits with a ladder T(E) - T(0) is -0.8 [-5.9, 3.5] on the second set.
- **C12 reading.** A perfect memory of everything reachable gains 39 of 263 and 18 of 381 queries over no memory, but the four related outputs are not worth more to it once it knows the rest. Queries that need both: 8 and 2. The control was checked against the
  ladder: in all 29 circuits whose outputs were all queried its first step has the same number of right answers.
- **Interference.** Corrected learner, Espresso: 9 of 396 queries are right with R alone and wrong with E and with both (4 unsolved, 5 answered wrong). The perfect memory is right on 6 of the 7 it was asked. This is a fault of the learner, worth at most about 2.3 points of the contrast.
- **Lesson for choosing benchmarks.** Neither the reuse check of cycle 11 nor the ladder says whether learning can compound; the ladder says where memory pays. The contrast of the perfect memory does, and it needs no learner run.
