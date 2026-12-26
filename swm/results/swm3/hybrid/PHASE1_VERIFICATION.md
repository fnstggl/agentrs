# Phase 1: independent verification of eight suspected failures of the part-engine continual learner

**Date:** 2026-12-20. **Spend:** $0. No model or API call was made.

**Subject.** The amendment-13 learner:
- engine: `swm2.cl.decompose.PartEngine`;
- driver: `experiments/swm3/conceptarc/ca100.py` (`cmd_pe_online`, `cmd_pe_eval`, `cmd_pe_stream`);
- the 150-task online stream `pe_online.jsonl`, the pe2 held-out runs, and their call logs.

**Method.** Everything was re-measured from the code, the stored libraries, the run records and the full call logs.
- Library parts and the model programs recovered from the logs ran only inside the sandbox (`swm2.carc.sandbox.run_programs`).
- Test outputs never entered the sandbox. Correctness was decided on the host, by comparing output hashes.
- Generator metadata (concept, selector, action) was used only for breakdown tables.
- Scripts are in `experiments/swm3/hybrid/phase1/`, with commands at the end of this report. Raw outputs (counts only) are written to `$PHASE1_OUT`, outside the repository.

**Validation of the replay.** The online run overwrote its library after every batch. The per-batch snapshots were rebuilt from provenance (`replay_calibration.py`):
- the original `part_reliability` was re-run batch by batch;
- the final reliability records came out **identical** to the stored `lib_pe_online.json` (0 of 70 entries differ);
- the per-batch check counts equal the run log.

Re-running the engine's own zero-call path (original `PartEngine` code, snapshot library and records) reproduces the record exactly:
- the same 7 tasks take the `parts` path;
- they get the same test scores.

Independently re-derived amendment-13 figures, all matching:
- 33/150 cheap tasks, 89% accurate;
- 47 predicates and 20 actions;
- 43 reliable parts;
- 3 predicates and 4 actions used on 2 or more tasks.

## Summary table

| # | suspected failure | status | magnitude (measured) | impact on the 150-task result | code |
|---|---|---|---|---|---|
| 1 | REPRESENTATION: the selection → action decomposition cannot express many tasks | **confirmed (architectural)** | 43/150 stream tasks (29%) can never use parts: 24 pure additions, 19 where every object changes. 51 more need cells written outside every object. Only 56/150 (37%) are object-local. Across all 16 concepts: 550/1591 (35%) | All 33 cheap solutions come from the 107 decomposable tasks. Cheap path on 30/56 object-local tasks vs 3/51 tasks that add cells | decompose.py:31-44 (PROBE), 222-223 |
| 2 | ABSTRACTION: parts are stored without parameters | **mechanism confirmed; "many near-duplicates" not confirmed** | 67/67 learned parts have an empty domain. 39/47 predicates and 10/20 actions hard-code a small-int (mostly colour) literal in a comparison. Only 1 pair is identical up to literals; 5/47 predicates and 2/20 actions equal a simple parametric family | Lifting literals into parameters adds (prequentially) +8 robust selections and +3 robust full rules (1 on a fallback task), but multiplies chance fits ×5.6 (48 → 270) | decompose.py:181 |
| 3 | DEDUP: identity by code hash, not behaviour | **mechanism confirmed; no redundancy found** | 0 behaviourally identical pairs among 47 predicates and 20 actions on 786 real input grids × 3 segmenters. On the 4 built-in probe grids, 47 predicates collapse to 22 classes | None | learn.py:210-215; library.py:113-122 |
| 4 | WASTED FALLBACK: full solutions are never turned into parts | **confirmed; reuse value small** | Fallback runs with an empty Library, and its program is discarded: 88 verified programs in pe_online (+78 in pe2). 41/88 have per-object structure | Whole-program reuse would cover 6 later stream tasks (4 fallbacks; their tests 10, 10, 8, 9/10). Derived selections add a robust selection on 5 later tasks that lacked one: ≤ ~3% of the stream | decompose.py:256-265; ca100.py:351-355 |
| 5 | CREDIT ASSIGNMENT: the action is blamed for selection failures; reliability is within-task | **confirmed** | 117/225 (52%) action failures in calibration were selection failures. 3/20 actions are unreliable only because of this. 29/43 reliable parts are certified only on their own origin task. Of 30 reliable predicates, only 10 work robustly on any other task | 1 stream task lost (CleanUp93: blocked rule 9/10 vs fallback 6/10). Transfer ceiling of the final library, own parts excluded: selection + action robust on 11/150 tasks | decompose.py:390-403, 436-444 |
| 6 | SEARCH: cap of 6 matches, first 4 tried, first action wins | **mechanism confirmed; harmless at stream scale, harmful at scale** | Stream (≤ 70 parts): cap binds on 1/150 tasks; engine choice correct 7/7. Union library (107 active predicates + actions): cap binds on 67/107 decomposable tasks. First-found scores below the best available rule on 13/40 tasks that have a rule (all-right: first-found 20, best 31) | ~0 tasks in the 150-task run. Becomes material as the library grows | decompose.py:58-61, 75, 226, 232, 238 |
| 7 | LEARNING FROM FAILURE | **confirmed** | The only persistent failure memory is `gen_ok`/`gen_n`. 74/100 tasks with narrow attempts failed: 176 calls, $0.248 (82% of narrow spend) left no trace except 15 predicates. 29 unverified fallbacks ($0.889, 42% of all spend) left no trace | Narrow spend on failed tasks: $0.0021 per fallback task. On 42 paired fallback tasks the engine costs +$0.0025/task more than memoryless: $0.0018 narrow attempts, $0.0006 (n.s.) full generation | see §7 |
| 8 | ENGINEERING | **mostly not realised; 4 real defects** | Real: (a) live fallback shows all 10 test inputs, memoryless shows 2; (b) predicates bypass the pre-registered agreement gate; (c) 15 admitted-but-unused predicates; (d) records incremental and capped (full recalibration flips 7/67, 43 → 38 reliable). Latent: str-hash part names (P(collision) ≈ 3.6% per stream, merge would silently drop a part); errors read as "no match"; reverse blame. None realised: 0 sandbox errors in 596 + 536 engine calls; 0 flips serial vs 8/16-way; dependency tracking correct; no leakage | (a) +947 prompt tokens/call, max_tokens truncation 5.6% vs 2.8%, full-part cost +$0.0006/task [−0.0010, +0.0023] (n.s.); (d) 7 parts' reuse status depends on calibration order and cap | see §8 |

## The most important numbers

1. **The architecture is the binding constraint.**
   - 29% of stream tasks can never be decomposed, and another 34% need the action to write cells outside every object.
   - Even with perfect search, perfect gating, and every part ever learned on the stream (own-task parts excluded), a transferred selection AND a transferred action both hold robustly on only **11/150** stream tasks. 7 of these were already solved cheaply.
   - Of the 107 decomposable stream tasks, 46 have neither half available from other tasks.
   - Zero-call reuse therefore tops out near 11/150 (7%). Everything above that needs narrow model calls, which failed on 74 of the 100 tasks that tried them. Amendment 13's break-even is ~28% cheap coverage.
2. **The learned parts are task-specific, not redundant.**
   - Every part is behaviourally distinct on real inputs.
   - 39/47 predicates hard-code a small-int literal, mostly a colour.
   - Only 10/30 reliable predicates and 5/13 reliable actions work on any other task. A handful of generic actions (5 actions on ≥ 10 other tasks) carry most of the transfer.
3. **Reliability is mostly within-task evidence plus a blame bug.**
   - 29/43 reliable parts were certified only on their own task.
   - Half of all action "failures" are selection failures.
4. **The engine's cost overhead on fallback tasks is mostly the narrow attempts that fail.**
   - Not the fallback itself, and not concurrency or sandbox problems.
   - On 42 paired tasks: +$0.0025/task vs memoryless, of which $0.0018 is narrow attempts.
   - Over the stream the failed attempts total $0.248, 82% of narrow spend. Nothing is learned from them.
5. **No measured engineering defect changes the amendment-13 verdict.**
   - The replay is deterministic.
   - Sandbox failures, timeouts and leakage did not occur.

---

## 1. REPRESENTATION — confirmed (architectural limitation)

**Code.** `PROBE` (decompose.py:31-44) computes, per segmenter, the set of input objects that have a changed cell (`_changed`). A segmenter is skipped when any of the following holds:
- shapes differ;
- no object changes in any demo;
- every object changes in every demo.

`acquire` runs PROBE only when all demos keep their shape (decompose.py:222-223). The step-3 targets probe applies the same condition (decompose.py:238).

**Measured** (`item1_representation.py`, the 3 base segmenters — the only `objects` entries in the part-engine libraries):

| task set | n | output shape ≠ input | never decomposable | of which: pure addition (no object's cells change) | of which: every object changes | decomposable but cells written outside every object | decomposable and object-local |
|---|---|---|---|---|---|---|---|
| stream | 150 | 0 | **43** | 24 | 19 | 51 | **56** |
| EXP | 48 | 0 | 8 | 3 | 5 | 21 | 19 |
| HELD_B | 48 | 0 | 15 | 7 | 8 | 17 | 16 |
| HELD_C | 16 | 0 | 6 | 4 | 2 | 8 | 2 |
| all ConceptARC-100 | 1591 | 0 | **550** | 382 | 168 | 474 | 567 |

**Stream, by concept** (metadata used only here):

| concept | n | never decomposable |
|---|---|---|
| CleanUp | 40 | 0 |
| CompleteShape | 43 | 32 (16 pure additions, 16 all-change) |
| FilledNotFilled | 34 | 4 |
| Order | 33 | 7 |

**Concepts outside the stream:**
- ExtendToBoundary: 97/97 never decomposable;
- Copy: 98/100;
- CompleteShape: 78/100;
- ExtractObjects: 52/100 (every object changes);
- Center: 39/99.

These concepts are essentially unreachable by part reuse.

**Engine path vs category, on the stream:**

| category | n | path taken |
|---|---|---|
| never | 43 | full 43 |
| decomposable, object-local | 56 | parts 7, narrow 23, full 26 |
| decomposable, adds cells | 51 | narrow_action 3, full 48 |

**Accuracy and cost by category:**
- engine on never-decomposable tasks: 82.1% at $0.0118 (they go straight to fallback; no narrow call is made);
- on decomposable tasks: 66.1% at $0.0150.

**Note.** "Every object changes" (19 stream tasks) is refused by PROBE even though a trivially-true predicate plus an action would express it. This is a design choice inside the limitation, not a bug.

## 2. ABSTRACTION ACQUISITION — mechanism confirmed; near-duplicate hypothesis not confirmed

**Code.** `PartEngine._admit` builds `{"domain": {}}` for every narrow answer (decompose.py:181).
- `selections` / `find_action` expand domains (decompose.py:146, 168), so a learned part has exactly one setting.
- The older abstraction paths kept parameters:
  - `lib_fit_grouped2.json`: 31/43 typed parts have domains;
  - `lib_pertask.json`: 17/23.
- The part engine dropped them: `lib_pe_online.json` has 0/67.

**Static analysis** (`item23_abstraction_dedup.py`; AST masking — literals → K, own name → F, then α-renaming of identifiers):
- 67 parts → 66 literal-masked classes. Only one pair differs only in literals: `pred_33_475` / `pred_65_283`, size == 1 vs size == 2.
- α-renaming adds no further merges.
- Token similarity ≥ 0.8: 11 pairs among 11 parts.
- A small-int literal (1-9) inside a comparison, typically a colour and sometimes a size, appears in 39/47 predicates and 10/20 actions.

**Behavioural family test** (786 real train inputs × 3 segmenters): a part is a family member if it is identical, on every probe, to a simple parametric family.
- 5/47 predicates qualify: has_colour(6); colour 7 (under the 4-connected segmenter only); size ≥ 2; size == 1; size == 2.
- 2/20 actions qualify: recolour(3), recolour(2).

So the stored parts are mostly not instances of one parameterised part. They are different, task-specific functions that happen to fix a colour.

**Effect of parameterising** (`item2b_lift.py`, prequential). Each part's colour-like literals (comparisons and grid-cell writes; at most 2 per part) were lifted into parameters, and each stream task's own library snapshot was enumerated without caps:

| | robust selection | robust action (oracle selection) | robust full rule | main-demo matches | chance fits (main ok, an alternative set fails) |
|---|---|---|---|---|---|
| as stored | 28 | 33 | 9 (all 10/10 right) | 126 | 48 |
| literals lifted | 36 | 35 | 12 (11 with a 10/10 rule) | 524 | **270** |

- Gain: +8 robust selections and +3 robust full rules (1 on a task that went to fallback).
- Lifting more than quadruples the under-determined matches. Without the alternative-set calibration, parameterisation would mostly add wrong cheap answers.
- 27 tasks have a robust lifted selection that uses a parameter value different from the original literal (not necessarily their only robust selection).

## 3. DEDUP — mechanism confirmed; no redundancy in the learned library

**Code.** For typed kinds, `_sig` is the contract check plus a sha256 of `norm_code` (learn.py:212-215). Only stages get a behavioural signature. `Library.admit` dedupes by equal signature (library.py:116-122).

**Measured** (786 grids from the train inputs of the 262 selected tasks):
- predicates under all 3 segmenters, and actions on 3 objects per segmenter;
- 47 predicates → 47 behaviour classes; 20 actions → 20;
- no pair is separated by fewer than 15 of the 786 grids;
- greedy separation needs 7 grids for all predicate pairs and 1 grid for all action pairs.

**Counterfactual.** A behavioural signature on the 4 built-in `learn.PROBES` grids (what stages use) would merge 47 predicates into 22 classes: one class of 21 that behave identically on those grids, one of 4, one of 3. That would be 25 wrong merges. Any behavioural dedup must use real experience inputs.

## 4. WASTED FALLBACK — confirmed; reuse value small

**Code.** The fallback calls `llm_stage(self.full, Library(), [], pairs, tests, ...)` (decompose.py:258). The model gets no library, and the returned program is put in the record only (decompose.py:262-265).

`cmd_pe_online` merges only entries of the task's part library (ca100.py:351-355). A full solution therefore never becomes a part, an episode, or a template.

**Recovered** (`item4_fallback.py`). Every fallback call was matched to its task by exact prompt. Its program was re-verified on the demos. Recovered verified programs agree with the record verified flag for every fallback task:

| run | fallback tasks | verified programs recovered | all 10 tests right |
|---|---|---|---|
| pe_online | 117 | 88 | 64 |
| pe2_exp_held_B | 38 | 30 | 22 |
| pe2_exp_held_C | 13 | 10 | 7 |
| pe2_empty_held_B | 41 | 30 | 19 |
| pe2_empty_held_C | 12 | 8 | 7 |

**What reusable structure the 88 pe_online programs contain:**

- **Object structure.** 41/88 build connected components (flood fill over neighbour offsets) and branch per component.
- **Helpers.** Programs are monolithic (mean 39 lines). Only 35 helper functions in 166 programs; 1 masked helper class recurs in 2 tasks.
- **Whole-program reuse.**
  - 17/88 reproduce all demos of another of the 262 tasks;
  - 6 cover a later stream task;
  - 4 of those later tasks went to fallback in the run;
  - the transferred programs score 10, 10, 8 and 9/10 on those 4 tasks' tests.
- **Selection logic** (`item4b_derived.py`). For each program P, the derived predicate is "P changes a cell of this object":
  - it robustly reproduces another task's changed-object sets (main + 7 alternative sets) for 30/88 programs (96 task pairs);
  - 38 of the 44 covered tasks are already covered by the final predicate library;
  - prequentially, it adds a robust selection for only 5 later stream tasks that lacked one in their snapshot; 1 of these also had a robust action.

**Verdict.** Discarding full solutions is a real design gap. It loses verified programs and their cost. On this stream, storing them would have changed the cheap path for about 4-6 of 150 tasks.

## 5. CREDIT ASSIGNMENT — confirmed

**Code.** The two halves of a check share one try block (`CHECK`, decompose.py:390-403):
- `full_ok` stays 0 whenever the selection fails;
- `part_reliability` charges the action a check regardless (`sa["gen_n"] += 1; sa["gen_ok"] += full_ok`, decompose.py:440-443);
- an action exception also zeroes `sel_ok` (reverse blame).

The checks compare a task's main demos with **the same task's** alternative demo sets.

**Measured.** `item56_credit_search.py credit` replays every calibration: EXP plus all 15 batches, the original capped matching, and the CHECK program. It produced 2002 check rows, 0 errors. Rows that carry an action split as:

| selection ok | rule ok | rows |
|---|---|---|
| no | no | **117** |
| yes | no | 108 |
| yes | yes | 804 |

**Blame errors:**
- **117/225 (52%)** of action failures were selection failures.
- Charged only when the selection held, 3 actions flip from unreliable to reliable: act_23_898, act_39_779, act_58_241.
- When CleanUp93 (stream position 73) arrived, act_39_779's record was 0/14, every failure being a selection failure. Its rate given a correct selection is 100%. The gate therefore blocked a rule scoring 9/10, and the task went to fallback, which scored 6/10.
- Reverse blame (action exception charged to the predicate): 0 rows (`item5c_reverse_blame.py`). Latent only.

**Within-task evidence:**
- 29/43 reliable parts have checks only from their own origin task;
- overall, 1260 of 3031 part-checks were on the origin task.

The records are not purely own-task: a part is checked on any task whose main demos it fits. But they never test a part inside a different rule.

**Cross-task reliability** (final library, uncapped, 198 tasks; "works" = main + all 7 alternative sets; `cross`):

| | n | reliable (record) | robust on ≥ 1 other task | reliable but never elsewhere | unreliable but robust elsewhere |
|---|---|---|---|---|---|
| predicates | 47 | 30 | 14 | 20 | 4 |
| actions | 20 | 13 | 10 (5 on ≥ 10 tasks) | 8 | 5 |

**Transfer ceiling** (`item5b_coverage.py`). Robust parts learned on ANOTHER task, stream tasks:
- selection on 33/150;
- action on 39/150;
- both on **11/150** (7 of them were the cheap `parts` tasks).

Of the 107 decomposable stream tasks:

| what transfers | tasks |
|---|---|
| both halves | 11 |
| selection only | 22 |
| action only | 28 |
| neither | 46 |

## 6. SEARCH — mechanism confirmed; harmless at stream scale, harmful as the library grows

**Code:**
- PROBE stops after 6 matches (decompose.py:58-61), segmenter-major, so early segmenters and early parts win.
- `acquire` tries actions for `matches[:4]` (226).
- It asks a narrow action only for `matches[0]` (232), and a narrow predicate only for the first usable segmenter (238).
- ACT returns its first success (75).

**Prequential, on the stream** (`search`; each task against the snapshot and records it actually saw, 25 → 70 entries):
- With reliable parts, 36 tasks have a selection match; 41 with all parts.
- The cap binds on 1 task; trying only the first 4 matches binds on 4 (reliable) or 6 (all).
- Valid rules disagree on the test queries in 1 task.
- The engine's 7 choices were all 10/10, as was the best rule.
- Removing the reliability gate yields 3 more tasks with a rule:
  - CleanUp19: 10/10 rule; the engine solved it cheaply anyway, through a narrow predicate;
  - CleanUp93: 9/10 rule, blocked by the blame defect of §5; the fallback scored 6/10;
  - FilledNotFilled45: 10/10 rule, blocked because its predicate's record was 10/49 and its action's 12/21 (100% whenever the selection held); the fallback scored 0/10.

**As the library grows** (`item6b_scale.py`; union of every typed part learned on ConceptARC-100, 15 segmenters, 69 predicates, 38 actions, seeded subsamples; 107 decomposable stream tasks; library order, no reliability ordering):

| share of union | preds / acts | mean matches / task | tasks > 6 matches | tasks with a rule | first-found all right | best all right | first-found worse than best | > 1 distinct prediction | chance-fit share |
|---|---|---|---|---|---|---|---|---|---|
| 25% | 17 / 10 | 3.8 | 22 | 16 | 13 | 13 | 0 | 4 | 0.43 |
| 50% | 34 / 19 | 8.5 | 46 | 24 | 13 | 19 | 8 | 11 | 0.51 |
| 75% | 52 / 28 | 16.4 | 51 | 29 | 16 | 24 | 10 | 15 | 0.47 |
| 100% | 69 / 38 | 22.9 | 67 | 40 | 20 | 31 | **13** | 22 | 0.44 |

Requiring a rule to also hold on all 7 alternative demo sets restores precision. At 100%, 31 tasks have a robust rule; on 30 of them a robust rule is 10/10, and on 2 some robust rule is wrong.

**Conclusion.** Ordering and selection among candidates, and evidence beyond 3 demos, become the problem. The cap itself does not.

## 7. LEARNING FROM FAILURE — confirmed

**Where failure information is kept or used:**

| place | what | persists? | used by the part engine? |
|---|---|---|---|
| `part_reliability` (decompose.py:409-445) → `reliable()` (448-454) → `_preds`/`_acts` (130-140) | per-part alternative-set pass/fail counts | yes | yes (filter + order), with the blame defect of §5 |
| `llm_stage` near-miss repair (solve.py:213-222) | best failing program + failing example, within one task | no: `tried` discarded (decompose.py:262-265) | within-task only |
| `PartEngine.ask` (decompose.py:209-213) | verifier feedback, 2 tries | no: failure returns None (214) | within-task only |
| agreement gate (decompose.py:287-290) | two verified actions that disagree on test inputs | no: both dropped | no |
| `_narrow_pred` success, then action failure | predicate admitted (decompose.py:321) | yes, but with no mark that its task failed | may be reused later (1 of the 15 was) |
| `ContinualAgent` agree/disagree, `_trusted`, `calibrate` (agent.py:155-171, 249-292, 305-310); `Prior.observe(toks, [])` on failures (agent.py:311-313); `best_near` stored in the record but never read (agent.py:140) | zero-call vs model agreement; base rate | yes | not used by the part engine |
| `learn.abstract` (learn.py:271-294) | failed refactorings, rejected entries | log only | no |
| `cmd_pe_online` records (path, verified, right) | per-task outcome | jsonl, never read back | no |

**Quantified on pe_online** (`item7_failure.py`). All 221 narrow calls were matched to tasks and their answers re-verified offline:
- 100 tasks made narrow calls: 26 succeeded and 74 fell back.
- The failed attempts cost 176 calls and **$0.248, 82% of all narrow spend** ($0.304).
- Of the 74 failures:
  - 54 produced no verified answer at all;
  - 20 produced a verified answer. Overlapping: 15 left an admitted predicate with no record of the failure, and 8 had a verified action discarded (agreement gate or no agreeing second answer).
- 29 fallbacks ended unverified, costing $0.889 (42% of the stream's $2.107). Their near-misses were discarded.

## 8. ENGINEERING

| check | result | type |
|---|---|---|
| silent sandbox failures: errors and timeouts treated as "no match" (decompose.py:151, 174, 434; `_changed_desc` → "" → no question, 303-305) | 596 + 536 engine sandbox calls on 262 tasks with the final library (without / with the record gate): **0 errors**; max 0.38 s against a 90 s call limit (120 s wall). The replay reproduced every calibration check | latent, not realised |
| timeouts under concurrency | 40 tasks probed serially vs 8-way vs 16-way: 0 outcome flips, 0 errors. 150 fallback candidate programs through `solve.check` (4 s per call) serially vs 8/16-way: 0 flips, 0 timeouts, max 1.1 s | not realised |
| nondeterministic ordering / naming | Part names use `abs(hash(key)) % 997` (decompose.py:268, 302). str hashing is randomised per process: 20/20 keys differ between two processes. Tasks in a batch share the `len(lib)` prefix. Given the observed admissions, P(≥ 1 name collision in the stream) ≈ 3.6% (observed 0). The merge would then silently drop the second part (`if n not in lib.entries`, ca100.py:353). Batch merge order and reliability sort are deterministic (replay identical) | latent bug |
| dependency tracking (`deps_of` / `closure`) | PE libraries: 0 missing, spurious or stale deps; every part loads and runs from its own closure. `lib_fit_grouped2.json` (not used by the part engine): 3 retired entries reference functions that do not exist — helper admission does not check free names | correct for the part engine; latent elsewhere |
| batch merge in `cmd_pe_online` | 0 dropped or renamed parts; all record parts are present in the library | — |
| admitted but unused | **15** predicates admitted by tasks that then fell back; 14 stream parts never used by any task | real (library pollution) |
| agreement gate | Applies to narrow ACTIONS only (decompose.py:287-290). Narrow PREDICATES are admitted on one verified answer (318-321). Amendment 12 states it for "a narrow answer" | real (implementation ≠ pre-registration) |
| stale / order-dependent reliability records | Records accumulate only over later batches, and only over the first 6 matches. Full recalibration (original function, all 198 tasks, final library): 43 → 38 reliable, 7 parts flip, `gen_n` changes for 19. Uncapped predicate recalibration: 30 → 28 reliable, 4 flips. 2 parts end with no record | real, small |
| cached vs live fallback | pe_stream reused the memoryless record (2 test inputs in the prompt). pe_online and pe2 run the fallback live, with **all 10 test inputs** (decompose.py:258 with `tests` = all 10, ca100.py:347). The memoryless reference shows 2 (ca100.py:56). On 42 paired tasks: prompt 2,583 vs 1,636 tokens/call; completion 5,360 vs 5,228; max_tokens truncation 5.6% vs 2.8%; full-generation cost +$0.0006/task [−0.0010, +0.0023]. Over the 50 reference tasks, engine 66.0% vs memoryless 60.8% accuracy | real procedural difference; small cost effect; possible accuracy confound (more test inputs shown) |
| data leakage | Alternative demo sets: 0 of 4,158 pairs equal a test pair or test input; 32 duplicate a main demo, so alternative-set checks are slightly optimistic. Across tasks: 5 test pairs equal an alternative demo pair of another task; 20 test inputs reuse another task's demo input (generator grid reuse). No task id, concept name or metadata word in any system or user message of the 2,385 part-engine calls. Test outputs are read only for scoring (ca100.py:60, 266, 288); the agreement gate uses test inputs only | no leakage found |

## Engineering bugs vs architectural limitations

**Engineering defects** (fixable, small measured effect on amendment 13):
1. **Blame in `part_reliability` / `CHECK`.**
   - Actions are charged for selection failures; exceptions are charged to both halves.
   - Measured cost: 3 actions mislabelled, 1 stream task lost.
2. **Narrow predicates bypass the agreement gate,** contrary to amendment 12.
3. **Predicates from failed tasks are admitted with no record** (15 parts).
4. **Fallback prompt differs from the memoryless reference** (10 vs 2 test inputs).
5. **Incremental, capped, order-dependent reliability records** (7 status flips on recalibration).
6. **Latent:**
   - hash-seeded part names with silent drop on collision;
   - sandbox errors read as "no match";
   - reverse blame;
   - unresolved free names in helper admission (fit library only).

**Architectural limitations** (these, not the bugs, decide the amendment-13 result):
1. **Representation.**
   - One segmenter → predicate → per-object action cannot express 29% of the stream, or 35% of ConceptARC-100.
   - It fits only 37% of the stream cleanly (object-local).
2. **Transfer ceiling.**
   - Parts the model writes for a task are behaviourally distinct and mostly task-specific.
   - With every stream part available and own parts excluded, both halves transfer robustly to 11/150 tasks.
   - Parameterising literals adds ~3 rules and 5.6× more chance fits.
3. **Under-determination grows with the library** (§6). With 3 demos, 43-51% of main-demo matches are chance fits. As the union library grows, first-found is all-right on 13 of 13 tasks with a correct rule at 25% of the union, but only on 20 of 31 at 100%. Additional evidence (alternative demo sets, or held-out-demo replay) is what restores precision.
4. **No learning from the dominant event, failure.**
   - Narrow attempts fail on 74 of the 100 tasks that try them, and full solutions are discarded.
   - Nothing in the state changes how the next task is attempted, other than part counts.
   - There is no model of when a narrow attempt will succeed, so its expected cost ($0.0021 per fallback task) is paid blindly.

## Reproduce

```
cd swm/experiments/swm3/hybrid/phase1
PHASE1_OUT=/tmp/phase1_out ./run_all.sh
```

- Runtime: ~30-40 min on 4 cores.
- Python: `/home/user/carc/venv/bin/python`. Data: `/home/user/carc/ca100`, `/home/user/carc/ca`.
- No API key is needed.
- `item8_engineering.py concur` measures timing; run it on an otherwise idle machine. Other agents were running during this measurement (load average 3-5); flips were 0 regardless.

**Scripts:**

| script | item | what it does |
|---|---|---|
| `item1_representation.py` | 1 | decomposability of every task |
| `item23_abstraction_dedup.py` | 2, 3 | static AST masking, behavioural classes, parametric families |
| `item2b_lift.py` | 2 | literal lifting, prequential |
| `item4_fallback.py`, `item4b_derived.py` | 4 | fallback recovery, transfer, derived selections |
| `item56_credit_search.py credit\|cross\|search` | 5, 6 | calibration rows, cross-task reliability, prequential search |
| `item5b_coverage.py` | 5 | transfer ceiling |
| `item5c_reverse_blame.py` | 5 | reverse blame |
| `item6b_scale.py` | 6 | search as the library grows |
| `item7_failure.py` | 7 | fate of failed attempts |
| `item8_engineering.py sandbox\|concur\|hashseed\|deps\|stale\|fallback\|leakage` | 8 | engineering checks |
| `replay_calibration.py` | — | per-batch snapshots and determinism check |
| `enum_lib.py` | — | uncapped sandboxed enumerator |
| `p1common.py` | — | shared helpers |
