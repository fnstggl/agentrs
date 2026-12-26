# Representation growth: LLM-proposed primitives for the wake-sleep learner (dev smokes v1, v2; v3 sanity run)

Status: **mechanism built and tested; two dev smokes on the first 128 EXPERIENCE tasks, then v3 (the design frozen in
amendment I1, `PREREG.md`) with a 64-task sanity run (§9).** The full runs and their analysis are in
`ws_invent_results.{json,md}`.

- **v1** (proposal → gate): 24 proposals, nothing adopted.
- **v2** (stated instantiation, sandboxed execution feedback with up to 2 repair turns, probation pool): 16
  conversations, **1 primitive adopted**.

The full 1,071-task run is not started; it awaits pre-registration. Generator metadata (concept, family) appears
below for analysis only; the learner and the prompts never see it.

## 1. Why

The full run of `swm2.ws` showed that about 90% of evaluation failures are **DSL reach** (`ws_results.md` §9):

- the base DSL finds no consistent program even at 100k evaluations;
- the Copy, Count and Order concepts are 0/270 in the experience stream;
- library abstractions only re-weight what the DSL can already express.

To add new capabilities, acquisition must be able to add genuinely new primitives. Design:

- **During sleep:** a frozen LLM (Claude Haiku 5.5) proposes new, generic, typed primitives from the learner's own
  recent **failures**.
- **Adoption:** the learner keeps a primitive only if objective, sandboxed verification shows it makes **≥ 2
  previously failed experience tasks** solvable, with programs that also pass those tasks' alternative support sets.
- **Evaluation:** CPU-only; no LLM.

## 2. Code

| file | role |
|---|---|
| `src/swm2/ws/invent.py` | Sandbox side: static AST check, restricted execution, guarded calls, fork isolation, dynamic check, direct-fit / feedback computation, adoption gate, probation pool, failure clustering, checkpoints |
| `src/swm2/ws/invent_box.py` | Sandboxed entry point: `segment` (stream up to the next invention point), `feedback` (one repair turn), `eval`, `wake`, `diag` |
| `src/swm2/ws/teacher.py` | Trusted side: schema validation of everything read from the sandbox, DSL listing, prompts, regex-only parsing of replies and stated parameters, repair messages, `Teacher` |
| `experiments/swm3/hybrid/ws_invent.py` | Driver (the trusted teacher process): `stream` (checkpoints, `--resume`), `eval`, `report`, `diag` |
| `tests/swm2/ws/test_ws_invent.py` | 63 tests, no network or API; the whole `tests/swm2/ws` suite passes |
| `experiments/swm3/hybrid/ws_invent_analyze.py` | Amendment I1 analysis: INV1-INV4 verdicts, attribution, flips, router view |

- **Hooks in existing files: none.**
  - Invented primitives are installed into the sandboxed process's DSL table (`dsl.PRIMS`, `dsl.INNATE_LOGW`).
  - Every `Registry` built afterwards includes them: the learner's, the library's and the recognizer's.
  - Under `Config.recog_base` (amendment L1), `rec_reg = Registry()` therefore counts adopted invented primitives
    as base productions, which is the intended semantics.
  - The gate resets the learner's cached registries (`_reg`, `_base_reg`) and calls `refit_prior()`.
- **Code pinning.** A run snapshots the code the sandbox executes into its run directory. `--code-rev` takes the
  existing `swm2.ws` modules from a git revision.
  - v1 used `35172d19`, the code of the main run.
  - v2 used `c07f32ac`, the L1 learner, and was run with `--recog-base`.

## 3. Security model

**Two processes.**

**1. Trusted teacher** (the driver; has network access).
- It never executes, imports, evals, compiles, AST-parses or unpickles anything written by the model or by a
  sandboxed process. It reads only JSON it validates by schema:

  | read from the sandbox | content allowed |
  |---|---|
  | requests | **opaque task uids only**; each must be an EXPERIENCE task at position ≤ E |
  | verdicts and probation events | typed numbers, regex-checked tags, pids |
  | stream lines and evaluation rows | numbers, program text matching a strict character class, SHA-256 digests of predictions |
  | v2 feedback | **validated grids** (ints 0–9, ≤ 30×30, produced only from TRAIN inputs), error classes from a **fixed whitelist** of tokens, and counts |

- Static-check failures cross as fixed tokens; no identifier from a proposal crosses.
- Whether a produced grid "matches" is computed on the trusted side, against the TRAIN outputs it holds.
- The demonstration grids in a prompt come from the trusted task store, **TRAIN pairs only**.
- Model replies (source and stated parameters) are handled with regular expressions only.
- Scoring compares prediction digests with digests of test outputs, which never leave the trusted side.
- Test inputs and outputs are never sent to the model.

**2. Sandboxed learner** (`swm2.sandbox.runner`).
- No network; seccomp profile `skill`.
- Read-only: the venv, `/usr/local`, the code snapshot, and the one input file it needs.
- Writable: one bind, the run's `box/` directory.
- Scrubbed environment (no API keys); rlimits.
- Inputs: demo pairs, test inputs and alternative supports, under opaque uids. Test outputs, task ids and generator
  metadata never enter the sandbox.
- Everything that executes programs runs here: wakes, gate, feedback, probation checks, compression, dreams,
  evaluation. Checkpoints are pickles that only sandboxed processes load.

**Defence in depth inside the sandbox.**
- **Static AST whitelist.**
  - Exactly one plain `def`.
  - None of: imports, `try`, `with`, `class`, `global`, `yield`, `**`, `<<`, f-strings.
  - No forbidden names: `open`, `exec`, `eval`, `compile`, `__import__`, `getattr`, ….
  - No name or attribute starting with `_`; the bare `_` is allowed since v2, see §8. No attribute stores.
  - No dangerous attribute names: `tofile`, `dump`, `load`, `save`, `ctypes`, `view`, ….
  - No defaults, decorators or annotations.
  - Bounded constants and source length.
- **Restricted globals.**
  - A small set of builtins: `range` is capped; no `pow`.
  - A whitelisted, size-capped `np` namespace and a small `math`.
  - `bg_of`, `objects(g, mode)` (fresh copies of segmentation objects) and `EvalError`.
- **Guarded calls.**
  - Arguments are typed and copied.
  - A 0.5 s CPU-time interval timer; any exception becomes `EvalError`.
  - Return values must be valid G/C/I values.
  - The primitive is disabled after 3 timeouts in a process.
- **Fork isolation.** Wakes, gate searches, the dynamic check, feedback, probation checks and evaluations run in
  forked children, each with a hard wall-clock SIGKILL timeout and an address-space limit.

**Tested (no network):**
- an infinite loop is interrupted and the search continues;
- open, import, eval and `np.load` variants are rejected statically;
- inside the sandbox, all of these fail: writing to the repository, reading `tasks.json` or the spend ledger,
  sockets and DNS; no key variables are present;
- the teacher handles a malicious reply as text, with `exec`, `eval`, `compile`, `ast.parse` and `pickle` patched
  to raise;
- forged feedback is rejected: free text in place of an error token, or out-of-range grid values;
- requests with foreign uids are rejected;
- a sandboxed wake is deterministic;
- a planted primitive is adopted, both through the gate and through probation; useless, alias, slow and unsafe
  proposals are rejected.

## 4. Proposal loop

**Common to v1 and v2.**
- **Signature.** Arguments ⊂ {G, C, I, D}, 1–3 of them; return type ∈ {G, C, I}. P/A-typed returns were **not**
  implemented.
- **Name** `n<k>`, group `llm_invented`.
- **Prior weight:** the median innate log-weight of the base productions with the same return type (0.0 for G, C and
  I). Then the normal prior refit and recognition apply.
- **Persisted:** source text, signature, doc and provenance.
- **Prompt:** a DSL listing auto-generated from `dsl.PRIMS`, the adopted primitives, the last 8 rejected proposals
  (with reasons), and the cluster's TRAIN pairs.
- **Model:** `claude-haiku-5-5`, effort medium, `max_tokens` 8000.
- **Budget:** guarded client, group `p5inv`, cap `INV_CAP` = $3.
- **Stopping:** a model mismatch, an exceeded budget or an API failure stops the run.

| | v1 | v2 |
|---|---|---|
| clusters × samples per round | 3 × 2 | **4 × 1** |
| cluster seeds | failures since the last round | failures since the last round |
| cluster neighbours (2) | failures since the last round | **any still-failed task seen so far** |
| reply | sig + def | sig + **one stated parameter line per shown task** (`# A: 3, (0, 1)` / `# B: none`) + def |
| feedback | none | sandbox runs `f(input, *stated params)` on each shown task's TRAIN inputs and returns, per pair, the produced grid or an error token, plus per task the **best match count over all parameter assignments**; **up to 2 repair turns** |
| "already tried" | – | each shown task lists earlier failed or probation proposals that targeted it |
| version sent to the gate | the only one | the best version: most demos matched under the stated parameters, ties to the later turn |

**Exhaustive check domains:** C = the task's colours; I = 0–9; D = the 8 directions; an extra G argument = the
input; at most 4,000 assignments.

**Repair stopping:** a conversation stops repairing once every shown task's demos all match, or after 2 repairs.

## 5. Adoption gate (sandboxed)

**1. Static check, then compile.**

**2. Dynamic check** (forked child). Probes are real (input, output) pairs from memory with random typed
arguments, each run twice. Rejection reasons:

| reason | condition |
|---|---|
| `slow` | any timeout, mean > 10 ms or max > 200 ms CPU |
| `bad_return` | an invalid return value |
| `nondeterministic` | the two runs differ |
| `never_defined` | fewer than 2 defined outputs |
| `constant` | fewer than 2 distinct outputs |
| `identity` | returns its grid argument unchanged |
| `alias:<name>` | agrees on every probe with an existing primitive of the same signature |

**3. Utility** (forked children; candidate installed; prior refit).
- Wake each still-failed motivating task at 20k.
- **Gate searches are one unconditioned 20k phase, not the portfolio**: the recognizer's vocabulary does not include
  the candidate. Stream wakes use the learner's normal portfolio.
- A task counts only if the program selected for the corpus is consistent, passes every alternative support set and
  **uses the candidate**.
- If ≥ 1 counts: wake the 24 nearest other still-failed tasks.
- **Adopt iff ≥ 2 distinct tasks count.** Those tasks enter the corpus; the prior is refit; the next sleep retrains
  recognition.

**4. Probation (v2).**
- A candidate that passes the static and dynamic checks and counts on **exactly 1** task enters a probation pool
  (cap 64, FIFO), together with that task.
- At every later invention round, **before any model call**, every probation primitive is tested by direct
  application, with exhaustive typed-parameter enumeration, on the round's new failures.
- Hits, plus the original task, get the full 20k search. Adoption needs ≥ 2 distinct verified tasks; the time from
  entering probation to adoption is logged.

## 6. Dev smoke v2 (first 128 EXPERIENCE tasks, `ws_split.json` order)

**Configuration.**
- L1 learner (`recog_base`), code `c07f32ac`.
- Wake 20k; sleep every 16; checkpoints 0, 16, 32, 64, 128; invention every 32 (4 rounds).
- R = 4, S = 1, ≤ 2 repairs; probation on; 3 worker processes.
- **Reference:** `/home/user/carc/ws/L1_main` (same code and schedule; no invention).
- **No checkpoint at E = 8.** L1_main has no sleep at E = 8: its positions 9–16 run without recognition. A
  checkpoint at 8 would add a sleep and make the smoke diverge from the reference from position 9.

**Results.**

| | v2 smoke |
|---|---|
| conversations / model calls | 16 / 48 (all 16 used all 3 turns; one matched every demo at its last turn) |
| LLM cost | **$0.0989**, the same in the session ledger (`p5inv_inv_v2`); 428k input and 152k output tokens; about $0.025 and 70–80 s wall per round |
| final versions parsed | 16 / 16 |
| static check | 15 passed; 1 rejected for using `_` as a loop variable (fixed afterwards, §8) |
| dynamic check | 11 passed; 3 `never_defined`, 1 `bad_return` |
| utility | **1 adopted** (2 tasks / 25 searched); **4 to probation** (1 task each); 6 rejected (0 tasks) |
| probation | 4 entries (E = 32, 64, 96, 128); 6 checks against 21–25 new failures each; **0 hits, 0 adoptions from probation**; the E = 128 entry was never checked |
| CPU | wake 336 s; sleeps 23 s; gate and probation checks 360 s; stream wall 11.2 min; frozen evaluation 28 s wall |

### Adopted primitive

**n0 `(G, D, I) → G`.** The model's doc: "Re-stack multicolour objects along the axis of d, ordered by key i (1 height
asc, 2 width desc, else size asc), keeping cross-axis positions and the first original gap."

- **Kind of operation:** a parameterised **reordering of objects along an axis** (sort objects by a selectable key
  and re-pack them). This is an object-ordering capability the hand-written DSL lacks; the Order concept was 0/270 in
  the main run's experience stream.
- **Its key parameter is an ad-hoc enumeration** (1, 2, else). The direction and key are typed parameters, but the
  key menu was shaped by the three examples.
- **Repair trajectory:** 6 → 6 → 9 of 9 demos matched; all three tasks matched at turn 2.
- **Gate:** stage 1 found 3/3 consistent and 2/3 verified with n0; stage 2 found 0 of 22.

### Repair trajectories

Demos matched under the stated parameters after each turn, out of 9 (3 tasks × 3 TRAIN pairs). The signature may
change between turns. Concepts are analysis only.

| id | cluster (concepts) | final signature | doc (model) | turns | verdict |
|---|---|---|---|---|---|
| r1c0s0 | Order ×3 | G D I → G | re-stack objects along d's axis ordered by key i, keep cross-axis positions and first gap | 6 → 6 → **9** | **adopted n0** (2/25) |
| r1c1s0 | Order ×3 | G C C → G | swap colours c, d between same-mask objects | 0 → 0 → 0 | utility 0/3 |
| r1c2s0 | Center, Count, Center | G C → G | paint a radius-1 plus of c at the bbox centre of each object | 0 → 3 → 3 | probation (1/23) |
| r1c3s0 | InsideOutside, ExtractObjects ×2 | G → G | erase objects that share a row/column with another object | 1 → 0 → 0 (static) | utility 0/3 (turn 0 sent) |
| r2c0s0 | Count ×3 | G C I → G | paint every k-th background cell along the 4 rays of interior cells | 0 → 0 → 0 | utility 0/3 |
| r2c1s0 | CleanUp ×3 | G C → G | erase colour-c cells alone in their row and column | 0 → 0 → 0 | utility 0/3 |
| r2c2s0 | MoveToBoundary, InsideOutside ×2 | G D C → G | slide single cells along d until they abut a colour-c cell | 0 → 1 → 0 | utility 0/3 (turn 1 sent) |
| r2c3s0 | Center, MoveToBoundary, Center | G D → G | crop the largest non-enclosing object and paste it into a blank grid at corner d | 3 → 3 → 3 | probation (1/27) |
| r3c0s0 | InsideOutside ×3 | G C → G | slide objects to the nearest colour-c wall in their band | 0 → 0 → 0 | static (`_`) |
| r3c1s0 | ExtractObjects ×2, CompleteShape | G C I → G | paint background cells with ≥ k non-background neighbours | 0 → 0 → 0 | utility 0/3 |
| r3c2s0 | TopBottom2D, Center ×2 | G C I → G | paint a Manhattan ball of radius k−1 at each object's bbox centre | 3 → 4 → 5 | probation (1/27) |
| r3c3s0 | CleanUp, Center, Order | G → G | fill the bbox of colours covering ≥ 50% of it | 0 → 0 → 0 | dynamic: never defined |
| r4c0s0 | InsideOutside ×3 | G → G | clear corners of solid rectangles inside another object's bbox | 0 → 0 → 3 | probation (1/27) |
| r4c1s0 | ExtractObjects, Order, ExtractObjects | G C D → G | keep rectangle-shaped objects, pack them toward d | 0 → 0 → 0 | dynamic: never defined |
| r4c2s0 | ExtractObjects ×3 | G D → G | stack object patches along d, largest first | 0 → 0 → 0 | dynamic: bad return |
| r4c3s0 | ExtractObjects ×2, Order | G C → G | crop to the interior of the largest c-object with a solid border | 0 → 0 → 0 | dynamic: never defined |

**Tasks fully matched under the stated parameters:**
- 4 of 48 shown tasks at turn 0;
- 7 of 48 at each conversation's best turn;
- 1 of 16 conversations matched all its tasks.

### Stream vs L1_main (first 128 tasks)

With n0 adopted at E = 32, the stream is identical to L1_main up to the first adoption (positions 1–35); it diverges
afterwards.

| | solved | verified (corpus) | selected test-correct |
|---|---|---|---|
| L1_main, tasks 1–128 | 31 | 26 | 28 |
| v2 smoke at wake, tasks 1–128 | 34 | 29 | 29 |
| … of which the selected program uses n0 | 2 | 2 | 2 |
| tasks re-solved by the gate (failed at wake, positions 19 and 28) | 2 | 2 | 2 |
| verified in total (stream ∪ gate) | | **31** (L1_main 26) | |

**Tasks newly solved because of n0** (n0 in the selected, verified program):
- 4 experience tasks: 2 through the gate, 2 later in the stream. All are verified and test-correct.
- 1 EVAL_B task (§ below).
- **All 5 are in one generator family: Order / `reorder_objects`**, across two layouts:
  - `uniform_interior_containers_with_fill_states` × 2;
  - `gapped_aligned_objects` × 3, including the EVAL_B task.
- The first 128 experience tasks hold 15 Order/`reorder_objects` tasks; n0 solved 4 of them.

**Changes not attributable to n0** (the learner state differs after the adoption):
- gained: one CompleteShape task solved, verified and correct; one CompleteShape task consistent but not verified;
- lost: TopBottom2D and CleanUp tasks are still verified but now test-wrong, and one Center task lost its consistent
  but unverified program.

### Frozen E128 evaluation at 5k (sandboxed, scored from digests)

| split | L1_main E128 (solved / correct)* | v2 smoke E128 (solved / correct) | of which use n0 |
|---|---|---|---|
| EVAL_B (72) | 7 / 5 | **10 / 7** | 1 / 1 (Order, `reorder_objects`) |
| EVAL_C (40) | 12 / 8 | 10 / 7 | 0 |

\* **Provisional.** L1_main's E128 numbers are my computation, through the same sandboxed evaluation path, from its
`ckpt_E128.pkl.gz`, in a scratch directory (not in the results files). That path reproduced the old main run's E128
exactly. Confirm against your own L1_main evaluation when it exists.

**Task-level differences:**
- **EVAL_B:** +1 correct via n0. The other changes do not use n0: +1 correct (TopBottom2D), +2 solved but wrong,
  and −1 solved (wrong in both).
- **EVAL_C:** no task uses n0. −1 correct net (−2 correct, +1 correct) and −2 solved.
- **Order variance.** The old main run and its shuffled-order run differ by this much at E128 5k: EVAL_B 6/5 vs 9/5,
  EVAL_C 10/7 vs 8/5 (`ws_l1_results.json`). Only the n0 rows are attributable to invention.

## 7. Dev smoke v1 (earlier, for the record)

**Configuration.** Main-run code (`35172d19`); 3 clusters × 2 samples; no feedback, no probation; 4 rounds.

**Results.**
- 24 proposals: 23 parsed, 1 truncated.
- Static check: 23/23 passed. Dynamic check: 20 passed.
- Utility: 17 × 0 tasks verified, 3 × 1 task; **0 adopted**.
- Cost: $0.0603.
- The stream and the E128 evaluation were identical to the main run: stream 27/23/24; EVAL_B 6/5; EVAL_C 10/7.

**Sandboxed diagnosis.** 18 of 23 proposals fit none of their own motivating tasks on their own, for any parameter
assignment. This motivated v2.

## 8. Failure modes and deviations

**Failure modes (v2).**
1. **Feedback helps, but rarely closes the gap.**
   - Fully matched tasks went from 4 to 7 of 48.
   - 9 of 16 conversations stayed at 0 matched demos on all turns.
   - In 12 of 16 conversations the signature changed between turns: the model often re-proposes instead of repairing.
2. **The 2-task bar binds.**
   - Four candidates verified exactly one task and went to probation; the adopted one verified two in stage 1 and
     none in the wider window.
   - Probation entries are specific (plus-painting at object centres, crop-and-place at a corner, Manhattan balls,
     corner clearing). None fit any of the roughly 70 new failures they were checked against.
3. **Indirect effects.** Adopting a primitive changes the learner state (corpus, prior, recognizer vocabulary).
   Unrelated tasks then flip in both directions:
   - stream: +2 / −3;
   - EVAL_B: net +2 solved, +1 correct;
   - EVAL_C: −2 solved, −1 correct.

   At 128 tasks this is the size of order variance. The pre-registration should count as attributable only the tasks
   whose selected program uses an invented primitive, and should compare against a no-invention control on the same
   code and order (L1_main).
4. **Code checker.**
   - 1 static false positive: the bare `_`.
   - 3 proposals were never defined on probes, and 1 returned invalid grids. Their chosen versions had 0 matched
     demos anyway.

**Deviations from the v2 brief.**
- **No checkpoint at E = 8:** it would add a sleep that L1_main does not have (§6).
- **"Already tried."** Seeds are, by construction, new failures. To make "already tried" possible, and the clusters
  more coherent, neighbours come from every still-failed task seen so far. The "already tried" note is attached to
  any shown task, seed or neighbour.
- **Matching.** The sandbox does not report "matches"; the trusted side computes it from its own TRAIN outputs.
- **Post-smoke change:** the bare `_` is now allowed (a plain local name). Underscore-prefixed names get their own
  fixed feedback token (`name:underscore`), so a repair message can say what was wrong. This affects later runs
  only.
- **Accounting gap.** If the model refuses, the shared client raises before booking that call's cost; the proposal
  is recorded with `usd = null`. No refusal occurred.

**Choices for the pre-registration.**
- **Cost of the full run** (about 33 rounds): about $0.8 of LLM spend and about 50 CPU-min of gate time.
- **Attribution.** Count only tasks whose selected program uses an invented primitive, against a no-invention
  control.
- **Probation.** Whether probation checks should also cover all older failures; a direct fit is cheap.
- **Signature changes.** Whether a repair turn may change the signature, or must keep it.
- **Repeats.** Seeds or orders: one adoption in one family is a single event.

## 9. v3 (amendment I1) and the 64-task sanity run

**Changes from v2** (frozen in amendment I1):
1. **Seed-first.**
   - The cluster's seed is "Task A (THE TARGET TASK)". The two neighbours are listed under "other failed tasks that
     may share structure (optional context: a parameterisation that also covers them is welcome but not required)".
   - Parameter lines are required for task A and optional for the others.
   - The repair message gives feedback on task A only and says "Fix the mismatches on task A … The signature may
     change if needed."
   - A conversation stops repairing as soon as task A's demos all match.
   - The version sent to the gate is the best by task A's matched demos, then all tasks, then the later turn.
   - The neighbours' matches are still computed and logged, never shown.
2. **Wider probation checks.**
   - Each round, every probation entry is direct-fit against **all still-failed experience tasks seen so far**.
   - A direct fit depends only on the primitive and the task's demos, so each (entry, task) pair is checked once and
     remembered (`entry["checked"]`). This gives the same answers as re-checking everything every round, at a
     fraction of the cost.
   - The fits of all entries run in parallel forked children. Searches on hits then run oldest entry first,
     skipping tasks solved meanwhile.
   - A probation adoption updates memory immediately, so later entries in the same round see those tasks as solved.
3. **Kept from the post-v2 change:** the bare `_` is allowed.
4. **Also changed:** a task's "invented primitive used" flag now sees through library abstractions: the selected
   program is inlined before its names are read.
5. **Tests:** one for each change.
   - Seed-first prompt and stop rule; v2 behaviour unchanged.
   - Probation catching OLDER failures, with no repeated checks.

**Order.** `--shuffle-experience` reproduces `ws_run.py`'s fixed shuffle exactly: all 1,071 positions equal
`L1_shuf`'s.

**Evaluation paths agree.** My sandboxed frozen evaluation of `L1_main`'s E128 checkpoint at 5k equals `ws_run.py`'s
non-sandboxed evaluation in every field of every task, on EVAL_B (72) and EVAL_C (40).

**Sanity run** (first 64 tasks, main order, L1 learner, 2 rounds, 2 workers).
- **Equivalence:** identical to `L1_main` for positions 1–39 (first adoption at E = 32).
- **Proposals:** 8 conversations, 17 calls, $0.043. 7 parsed; 1 reply was truncated at 8000 output tokens.
- **Seed fit:** the seed fully matched under its stated parameters in **4 of 8** conversations: 1 at turn 0, 3 after
  one repair. In v2, only 1 of 16 conversations matched all its tasks.
- **Verdicts:** 1 adopted, 3 probation, 2 never defined, 1 utility 0/3, 1 teacher failure.
- **Adopted:** `n0 (G, D) → G`, "Reflow multicolour objects along direction d, ordered by width descending, keeping
  the original gap sequence". This is again an object re-stacking primitive. It re-solved 2 failed Order /
  `reorder_objects` tasks, both test-correct.
- **Probation:** both entries were checked against 45 failures each; 0 hits.
- **Stream:** verified at wake 14 vs 15 for the control (one InsideOutside task flipped by the changed learner
  state); 16 including the gate re-solves.
- **Defects found:** none in the mechanism. One report-only bug: the probation pool size was read before the last
  round's gate. It was fixed in the analysis script before the full runs. The hypotheses are unchanged.

**Full runs.** `inv_main` and `inv_shuf` (1,071 tasks each, against `L1_main` / `L1_shuf`) are reported in
`ws_invent_results.md`.
- **Workers.** Each stream ran with 2 workers while the control pipeline was running. After the pipeline finished, the
  box's `run.json` was edited between segments to 3 workers (from about E = 450–510 on). This changes wall time only.

## 10. Reproduce

All commands run from `swm/experiments/swm3/hybrid/` with `/home/user/carc/venv/bin/python`.

```
# v2 smoke
INV_CAP=3.0 INV_EFFORT=medium python ws_invent.py stream --run inv_v2 --n 128 --budget 20000 --sleep-every 16 \
    --invent-every 32 --ckpts 0,16,32,64,128 --workers 3 --recog-base --clusters 4 --samples 1 --repair-turns 2 \
    --neighbour-pool all --code-rev c07f32ac --max-usd 1.0
python ws_invent.py report --run inv_v2 --ref /home/user/carc/ws/L1_main/stream.jsonl    # -> ws_invent_inv_v2.json
python ws_invent.py eval --run inv_v2 --ckpts 128 --splits EVAL_B,EVAL_C --budgets 5000   # -> ws_invent_eval_inv_v2.json

# v3 sanity run and full runs (amendment I1)
INV_CAP=5.0 INV_EFFORT=medium python ws_invent.py stream --run inv_sanity --n 64 --budget 20000 --sleep-every 16 \
    --invent-every 32 --ckpts 0,64 --workers 2 --recog-base --clusters 4 --samples 1 --repair-turns 2 \
    --neighbour-pool all --design v3 --max-usd 4.9
#   full: --run inv_main / --run inv_shuf --shuffle-experience, --n 1071 --ckpts 0,128,512,1071 (add --resume after
#   an interruption); then ws_invent.py eval --ckpts 128,512,1071 --budgets 5000,20000; ws_invent_analyze.py

# v1 smoke
#   earlier code state: no feedback or probation; 3 clusters x 2 samples; --code-rev 35172d19; ckpts 0,8,16,32,64,128

cd ../../.. && python -m pytest -q tests/swm2/ws/test_ws_invent.py
```

The run directories stay on the container at `/home/user/carc/ws_inv/{inv_smoke,inv_v2}/`. They hold the raw
replies, proposal sources, prompts with task grids, feedback files and pickles.
