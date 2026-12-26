# Next-generation track: research log (DEV only; VAL_B / VAL_C never opened)

Baseline: the committed L1 learner (`swm2.ws`, amendment L1), kept unchanged and reproducible. New code lives in
`swm/src/swm2/ng/` and `swm/experiments/swm3/nextgen/`. Changes to `swm2.ws` are two default-off hooks:
- an `observe` callback in `enumerate_programs`;
- its pass-through in `WakeSleepLearner.search`.
With no callback, behaviour is identical (`tests/swm2/ng/test_fast.py`).

Every cycle records: bottleneck, hypothesis, falsifier, implementation, paired result, competing explanation and
decision.

---

## Cycle 1: why did Level D (WS4) fail? (diagnostics; no new learner)

### 1a. Reproduction and support-vs-sham (`ng_leveld.py`, run `d1`)

Each cell is correct queries out of 40 EVAL_C tasks (10 per concept) at K = 0 / 4 / 8 / 16. Support comes from the
TARGET_STREAM at wake budget 20k, with consolidation and sleep after each block.

| practice | E0, 5k | E0, 20k | E1071, 5k | E1071, 20k |
|---|---|---|---|---|
| relevant (protocol) | 5 / 5 / 7 / 8 | 10 / 7 / 9 / 11 | 11 / 10 / 10 / 11 | 11 / 11 / 11 / 11 |
| sham (same sleeps, no tasks) | 5 / 5 / 5 / 5 | 10 / 10 / 10 / 10 | 11 / 10 / 9 / 10 | 11 / 11 / 11 / 10 |
| irrelevant (another target concept's stream) | 5 / 9 / 6 / 8 | 10 / 11 / 9 / 8 | 11 / 10 / 9 / 10 | 11 / 11 / 10 / 11 |

- **Reproduction:** the relevant rows reproduce the committed WS4 numbers exactly (5 / 5 / 7 / 8 and 11 / 10 / 10 / 11).
- **At E0,** irrelevant practice helps as much as relevant practice. The E0 gain is generic: any solved programs teach
  the innate learner a better prior. No concept-specific information is extracted.
- **At E1071,** relevant minus sham is 0 / 0 / +1 / +1 at 5k, and relevant minus irrelevant is the same. Re-sleeping
  with no new information alone moves results by up to 2 tasks (sleep re-initialises recognition and draws new dreams).
  The original WS4 curve is within this sleep noise.
- **Equal-compute search control:** the first run gave it no extra budget (bug: support evaluations were counted only
  for variants that run support). It is fixed (K × 20k evaluations spread over the queries) and is being re-run.

### 1b. Headroom on the Level D queries (oracle data from every earlier run)

| EVAL_C (40 tasks) | frozen LLM correct | frozen LLM wrong |
|---|---|---|
| ever correct in the DSL (any ws run, checkpoint or budget) | 10 | 3 |
| no consistent base-DSL program within 100k evaluations | 17 | 8 |
| other | 0 | 2 |

- Only **13 / 40** queries have ever been solved correctly in the DSL; 25 are beyond the base DSL at 100k evaluations.
- The E1071 learner already gets 11 at 5k, so **any search-prior adaptation has about 2 tasks of headroom.** WS4
  could not have shown a gain at E1071 whatever the learning rule.
- At E0 the same headroom is 8 tasks, and E0 gained 3.
- By concept, the known DSL-correct queries are FilledNotFilled 2, HorizontalVertical 4, SameDifferent 6 and
  TopBottom3D 1.

### 1c. Is there information to transfer? (`ng_learnability.py`; verified experience programs)

Description length (bits) of a held-out verified program under a local Dirichlet prior (a = 4) built from k = 3
other programs, compared with the leave-one-out global prior:

| support programs from | bits saved (L1_main) | programs saving > 2 bits | programs made worse | shared parent-child pairs |
|---|---|---|---|---|
| same generator family | **4.19** | 81% | 2% | 74% |
| same concept, other family | 0.43 | 15% | 41% | 41% |
| other concepts | −0.86 | 0% | 79% | 27% |

The shuffled order gives the same picture (3.40 / 0.49 / −0.61).
- **Concept labels carry little computational structure in this DSL; generator families carry a lot.**
- But families are sparse:
  - 635 families across 1,071 experience tasks, median 1 task per family;
  - only 44 families have 2 or more verified programs.
- **Level D support is concept-level.**
  - Within K = 16, only 4–6 of 10 queries per concept have even one practice task of the same family. That task must
    also be solved to contribute anything.
  - Only 2–8 of 16 support tasks are solved at 20k.

### 1d. Failed tasks carry no update in L1, by construction

`WakeSleepLearner.sleep` trains recognition on verified corpus programs plus dreams. Dreams use memory INPUT grids
only. A failed task therefore changes nothing except which input grids dreams are drawn from. Its demonstration
outputs, failed candidates and near-misses never reach any learned component.

### Cycle 1 conclusion (Milestone 1)

**Level D failed for three compounding reasons:**
1. Little headroom: most queries are outside the representation.
2. Little transferable information at the level of the support given (concept, not family), and few support tasks
   are solved.
3. An update rule that is dominated by sleep noise and ignores failures.

**Competing explanation still open:** the learner might fail to extract information that IS there. 1c bounds this
with an oracle (the information exists only within families). Cycle 2 tests whether a better update rule extracts
it where it exists.

---

## Cycle 2: a fast timescale over episodic memory (frozen slow learner + disposable local state)

**Bottleneck (from cycle 1).** The slow update makes each new verified program 1/(N+1) of a full retraining, with
sleep noise on top. The fast path must therefore be able to act after a single observation.

**Hypothesis.** Experience contains task-specific information that the slow learner's recognizer does not deliver for
a new task, and a fast state read by task-similarity retrieval can deliver it without retraining.

**Falsifier.** The fast path saves no bits or tasks over the slow learner, or a retrieval control with memory programs
paired with the WRONG tasks' features does as well.

**Implementation.** `swm2/ng/fast.py`:
- evidence items = (task features, production counts, kind);
- the query grammar is a Dirichlet posterior (concentration a) around the slow learner's own conditioned distribution;
- kernel retrieval exp(−‖D(f_q − f_s)‖² / τ d);
- K = 0 / empty-state identity with L1 is tested exactly.

### 2a. Description-length loop (`ng_surrogate.py`; 127 verified programs at positions > 512, L1_main)

Memory is verified programs strictly before each query; "all" = every earlier position.

| slow learner | slow alone (bits) | + retrieval, τ = 0.25, a = 2 | + mismatched-retrieval control | + uniform local prior (no retrieval) |
|---|---|---|---|---|
| E0 (innate) | 21.87 | 13.58 (−8.28) | 17.88 (−3.98) | 15.79 (−6.08) |
| E128 | 19.30 | 13.38 (−5.91) | 17.36 (−1.93) | – |
| E512 | 14.65 | 12.26 (−2.38) | 15.42 (+0.78) | 15.97 (+1.33) |

**Learned update (read) rule.** τ, a and per-feature relevance are fitted by grid search plus coordinate descent on
chronologically valid episodes. The training queries are positions not yet consolidated by the checkpoint used as
base (`protocol_v2`).

| test slow learner | learned rule | hand-set default | rule fitted on shuffled programs |
|---|---|---|---|
| E0, fitted on positions (32, 512] | **−9.94** | −8.28 | −6.71 |
| E0, fitted on positions (32, 128] only | −9.11 | −8.28 | |
| E128, fitted on (128, 512] with E128 as base | **−6.78** | −5.91 | −4.22 |
| E512, fitted on (128, 512] with E128 as base | −2.23 | −2.38 | −0.25 |

- **More training episodes make a better update rule** at E0: −9.11 → −9.94 bits.
- **Shuffled labels destroy the gain.**
- **Learning the rule adds nothing at E512,** where the slow learner already carries most of the information.
- **First attempt invalid (disclosed).** Fitting the E512 rule on queries the E512 learner had already consolidated
  learned to trust the slow learner (−0.15 bits). It was replaced by the chronological protocol above.

### 2b. Search validation (`ng_search_validate.py`; the same 127 queries, frozen; correct = all test outputs)

| slow learner | slow, 1k | + retrieval, 1k | mismatched retrieval, 1k | slow, 5k | + retrieval, 5k | mismatched retrieval, 5k |
|---|---|---|---|---|---|---|
| E0 | 12 | **79** | 48 | 42 | **98** | 75 |
| E128 | 58 | **82** | 61 | 80 | **98** | 82 |
| E512 | 79 | 80 | 69 | 95 | **102** | 91 |

- **Retrieval over verified memory with the innate prior equals the trained E512 slow learner:** 79 vs 79 at 1k and 98
  vs 95 at 5k.
- On top of E512 it adds +1 (1k) and +7 (5k). The parametric recognizer has learned a compressed version of what
  retrieval reads directly.
- **Relevance matters, and its value shrinks as the slow learner improves.** Fast minus mismatched retrieval at 1k:
  +31 (E0), +21 (E128), +11 (E512).
- It holds for queries with no earlier same-family verified program. At 5k, E0: 47 (retrieval) vs 32 (mismatched) vs
  17 (slow); E512: 51 vs 45 vs 48.
- **Caveat:** the queries are tasks L1 eventually verified at 20k (a selected set).

### 2c. Failed searches (`ng_failed.py`; innate grammar, 2k evaluations, 200 tasks that failed)

| evidence from the failed search | mean bits saved (median) | worse | re-search at 2k: correct |
|---|---|---|---|
| near-miss (change-aware, identity / blank controls, every demo positive) | 0.48 (−0.08) | 52% | 22 |
| naive pixel agreement | 0.87 (0.63) | 33% | 9 |
| random generated candidates | −0.62 | 80% | 2 |
| equal compute: innate grammar at 4k | | | 22 |

- **Near-misses carry some information over random candidates, but no more than spending the same compute on plain
  search.** The two find different tasks: 4 of 22 overlap.
- **Where near-misses look strongest** (top score > 0.8, 76 tasks), re-search with them solves 2 against 13 for extra
  budget. Strong-looking near-misses are mostly misleading local optima.
- **Verdict:** partial agreement is weak evidence here, useful at most as search diversification.

### 2d. Structure (`ng_structure.py`; trained on positions ≤ 512, tested on the 127 later programs)

| model | bits |
|---|---|
| innate | 21.87 |
| unigram fitted to the 132 earlier programs | 16.19 |
| parent-child (slot-conditioned) with back-off | 14.89 |
| unigram + retrieval (fast path) | **12.78** |
| parent-child + retrieval (naive merge) | 13.68 |

Structure adds 1.3 bits and retrieval 3.4. A structure-aware enumerator is not the highest-value step at this data
scale; it is deprioritised, with the reason recorded.

### 2e. Is the learned read rule better in SEARCH, and does more experience make it better? (E0 slow learner, all memory)

The memory and the slow learner are fixed; only the update (read) rule's training experience varies. Correct out of
127:

| read rule | 1k | 5k |
|---|---|---|
| hand-set default (τ = 0.25, a = 2) | 79 | 98 |
| learned on positions (32, 128] | 85 | 102 |
| learned on positions (32, 512] | **89** | 101 |
| learned on shuffled programs (control) | 67 | 89 |

- **A controlled learning-to-learn effect in how memory is read.** With the same memory, a rule trained on more
  experience extracts more from it at the tight budget (79 → 85 → 89). The shuffled-label rule does worse than the
  default.
- It saturates at 5k.
- **Caveat:** E0's feature standardisation uses statistics over all verified tasks' features, a look-ahead on feature
  scales only; to be tightened in the locked run.

### 2f. A learned per-query gate (how far to trust the evidence) adds nothing: discarded

The gate is a_q = exp(θ·φ_q), with φ = [1, log(1 + mass), log(1 + n_eff), slow-learner entropy, max kernel weight],
fitted on the same chronological episodes on top of the learned kernel. Bits saved:

| slow learner | learned kernel, global a | + learned gate | gate fitted on shuffled programs |
|---|---|---|---|
| E0 | 9.94 | 9.96 | 9.81 |
| E128 | 6.78 | 6.90 | 6.89 |
| E512 | 2.23 | 2.25 | 2.18 |

The Dirichlet posterior already shrinks by evidence mass. A learned gate has nothing left to add here, and a simpler
method matches it, so it is rejected.

### 2g. Does representation growth get cheaper with experience? (existing invention logs; no new spend)

| invention run | proposals | adopted | $ | $ per adoption |
|---|---|---|---|---|
| main, E ≤ 512 | 64 | 16 | 0.345 | 0.022 |
| main, E > 512 | 68 | 7 | 0.375 | 0.054 |
| shuf, E ≤ 512 | 64 | 13 | 0.354 | 0.027 |
| shuf, E > 512 | 68 | 7 | 0.415 | 0.059 |

- **Teacher-assisted capability acquisition shows diminishing returns, not compounding.** Cost per adopted primitive
  roughly doubles in the second half.
- **Competing explanation:** the remaining failures are harder. These logs cannot separate that from a lack of
  compounding.

### 2h. Near-miss decomposition (`ng_residual.py`): discarded

The test takes a strong near-miss c as an intermediate state and searches for a repair r with r[x := c] consistent.
On the 200 failed experience tasks, both arms use 4,000 evaluations in total:

| method (4,000 evaluations each) | correct | of which only by this method |
|---|---|---|
| plain search | 22 | 21 |
| 2,000 search + 2 near-misses × 1,000 repair | 3 (all verified on alternative supports) | 2 |

Near-misses are poor intermediate states in this DSL. Combined with 2c, a failed search's partial agreement is not a
productive learning signal here.

### 2i. The dual-timescale learner on the full experience stream (`ng_stream.py`; same schedule, budget 20k)

| 1,071-task stream, main order | solved | verified | selected program test-correct |
|---|---|---|---|
| L1 (slow only) | 309 | **259** | **246** |
| L1 + fast retrieval in the conditioned phase | 295 | 242 | 233 |

- The two overlap on 236 verified tasks. The fast stream found 6 tasks L1 did not, and lost 23 that L1 found.
- By stream segment (verified, fast vs L1): positions 1–256: 57 vs 59; 257–512: 68 vs 73; 513–1071: 117 vs 127.
- **At a generous budget the fast path does not help acquisition, and displaces some solutions the recognizer would
  have found.** This is the same crowding mechanism seen with invention: retrieval evidence pulls the conditioned
  phase toward similar-looking tasks' operations.
- The difference (−17 verified) is at the edge of the order-to-order variance between L1's two orders (13).
- The fast path's value is tight-budget efficiency (2b), not coverage. A protected allocation (the fast posterior as
  its own phase inside the same total budget) would avoid displacing the slow phases. Coverage at 20k is
  reach-limited regardless.

---

## Cycle 3: the fast learner on Level D, and the failed-feedback test (`ng_leveld.py`, run `d2`)

The slow learner is frozen; the fast state is built online from the K support tasks (each support task is searched
at 20k with the current fast state). Query budget 5k; correct out of 40.

| variant | E0: K = 0 / 4 / 16 / 32 | E1071: K = 0 / 4 / 16 / 32 |
|---|---|---|
| fast, relevant practice | 5 / 10 / 12 / 12 | 11 / 11 / 10 / 11 |
| fast, other concept's practice | 5 / 9 / 10 / 9 | 11 / 11 / 11 / 11 |
| fast + near-miss evidence from failed practice | 5 / 12 / 12 / 12 | 11 / 11 / 10 / 11 |
| fast, **permuted feedback** (same inputs, outputs given to the wrong inputs) | 5 / 5 / 5 / 5 | 11 / 11 / 11 / 11 |
| fast + near-miss, permuted feedback | 5 / 5 / 5 / 5 | 11 / 11 / 11 / 11 |
| slow learner (wake + sleep), permuted feedback | 5 / 7 / 8 / 6 | 11 / 9 / 10 / 11 |
| retrieval over the slow learner's own memory, no practice | 5 (empty) | 10 / 10 / 10 / 10 |
| equal-compute search (query budget + K × 20k / 10) | 5 / 7 / 12 / 12 | 11 / 11 / 11 / 11 |

The slow learner's true-feedback curve, from `d1`, is E0: 5 / 5 / 7 / 8 and E1071: 11 / 10 / 10 / 11 at K = 0 / 4 / 8 / 16.

**Failed-feedback test (identical learners and inputs, different feedback).**
- **The slow learner's E0 practice gain does not depend on the feedback.** Permuted outputs give 8 at K = 16, the same
  as true outputs.
  - With permuted feedback nothing is solved, so the change comes from dreams over the practice tasks' INPUT grids.
  - The internal trace confirms it: no corpus additions, yet a different recognizer.
- **The fast learner's gain depends entirely on correct feedback.** Permuted feedback leaves it flat at 5.
- Near-miss evidence adds +2 at K = 4 only. Under permuted feedback it neither helps nor hurts.

**Support vs controls.**
- **E0:** relevant minus other-concept practice is +1 / +2 / +3 (K = 4 / 16 / 32).
  - At K ≥ 16, equal-compute search does as well (12).
  - At K = 4 the fast learner beats it, 10 vs 7.
- **E1071:** nothing moves, not even 14× more search compute.

**Per concept** (E0 fast, K = 32 / known DSL-correct ceiling): FilledNotFilled 1 / 2, HorizontalVertical 4 / 4,
SameDifferent 6 / 6, TopBottom3D 1 / 1.
- The E0 fast learner reaches 12 of the 13 queries ever solved in the DSL; the E1071 slow learner sits at 11.
- The only concept-specific gain over other-concept practice is SameDifferent (6 vs 3), and equal-compute search
  matches it.

**Reading.**
- On EVAL_C, Level D is bounded by the representation ceiling (13 / 40), reached by several routes: experience,
  practice and compute.
- T(E, K) cannot grow with E there: E1071 has 2 tasks of headroom and E0 has 8, of which the fast learner takes 7.
- This environment cannot measure learning-to-learn. The controlled environment (cycle 4) and growth of the
  representation (cycle 5) are the remaining tests.

---

## Locked evaluation (pre-registered in `NG_PREREG.md`, commit 3ee434a7)

**Sequencing disclosure.** The main-order `fast_recent` arm of L2 was launched a few minutes before the
pre-registration was committed. Its output had not been inspected, and the run is deterministic, so a re-run is
identical.

### L2. The value of the same new experience as prior experience grows (main order, 127 later verified tasks)

| slow learner | slow, 1k | + recent experience, 1k | **V(E), 1k** | + all memory, 1k | slow, 5k | + recent, 5k | **V(E), 5k** | + all memory, 5k |
|---|---|---|---|---|---|---|---|---|
| E0 | 12 | 54 | **+42** | 79 | 42 | 77 | **+35** | 98 |
| E128 | 58 | 74 | **+16** | 82 | 80 | 91 | **+11** | 98 |
| E512 | 79 | 82 | **+3** | 80 | 95 | 103 | **+8** | 102 |

- **Pre-registered prediction confirmed: V(E) decreases with E** (+42 → +16 → +3 at 1k).
- More prior experience makes the same new experience LESS valuable here. Diminishing returns, not learning to learn.
- The final accuracy with the new experience does rise with E: 54 → 74 → 82 at 1k, and 77 → 91 → 103 at 5k.
- The shuffled-order replicate is running.

### L3. Retention at matched compute (re-solve with frozen checkpoints; selected-output test correctness primary)

| checkpoint (tasks test-correct in the main stream up to E) | arm | needed budget: correct | demo-consistent | verified available | 5k: correct |
|---|---|---|---|---|---|
| E512 (122) | slow | 119 (97.5%) | 119 | 118 | 122 (100%) |
| E512 (122) | slow + fast | 117 (95.9%) | 117 | 116 | 122 (100%) |
| E1071 (246) | slow | 239 (97.2%) | 241 | 232 | 244 (99.2%) |
| E1071 (246) | slow + fast | **228 (92.7%)** | 230 | 221 | 243 (98.8%) |

- **The fast state hurts retention at tight budgets as memory grows.** At E1071 it costs −11 tasks at the needed
  budget: retrieval pulls the conditioned phase toward neighbours' programs and displaces a task's own solution. This
  is the same mechanism as the in-stream loss (2i).
- The 98% target is met only by the slow learner at 5k, and by neither arm at the needed budget.
- **Reference reconciled.** The earlier "89%" (WS5) counted all 309 stream-solved tasks for demonstration consistency
  at E1071: 275 / 309. The verified-corpus subset is **258 / 259 (99.6%)**, confirming the historical finding.
  - The low number comes from solved-but-unverified tasks, whose solutions were fragile to begin with.
  - Test-correct retention, the measure that matters, is 97.2% at the needed budget.

### L2, shuffled-order replicate (132 later verified tasks of `L1_shuf`)

| slow learner | slow, 1k | + recent, 1k | **V, 1k** | + all memory, 1k | mismatched retrieval, 1k | slow, 5k | + recent, 5k | **V, 5k** | + all memory, 5k | mismatched retrieval, 5k |
|---|---|---|---|---|---|---|---|---|---|---|
| E0 | 16 | 76 | **+60** | 91 | 59 | 56 | 94 | **+38** | 106 | 91 |
| E128 | 69 | 87 | **+18** | 92 | 73 | 82 | 99 | **+17** | 105 | 96 |
| E512 | 87 | 87 | **0** | 94 | 83 | 104 | 106 | **+2** | 107 | 98 |

**Pre-registered L2 verdict: learning-to-learn (V increasing with E) is NOT supported in either order.** V decreases
with E in both:

| order | V at 1k: E0 / E128 / E512 | V at 5k: E0 / E128 / E512 |
|---|---|---|
| main | +42 / +16 / +3 | +35 / +11 / +8 |
| shuffled | +60 / +18 / 0 | +38 / +17 / +2 |

**The relevance effect replicates.** Retrieval minus mismatched retrieval is positive in all 12 cells (both orders,
three checkpoints, two budgets) and shrinks with E: +31 / +21 / +11 (main, 1k) and +32 / +19 / +11 (shuffled, 1k).

### L1. Level D on EVAL_C, locked fast learner (main order; correct out of 40 at 5k; K = 0 / 4 / 8 / 16)

| E | fast, relevant practice | fast, other concept's practice | fast, permuted feedback | headroom (13 − K = 0) |
|---|---|---|---|---|
| 0 | 5 / 10 / 11 / 12 | 5 / 9 / 9 / 10 | 5 / 5 / 5 / 5 | 8 |
| 128 | 8 / 8 / 8 / 8 | 8 / 8 / 8 / 8 | 8 / 8 / 8 / 8 | 5 |
| 512 | 10 / 10 / 10 / 10 | 10 / 10 / 10 / 10 | 10 / 10 / 10 / 10 | 3 |
| 1071 | 11 / 11 / 11 / 10 | 11 / 11 / 11 / 11 | 11 / 11 / 11 / 11 | 2 |

**G(E)** (the original WS4 statistic, in tasks): E0 +5.25, E128 0, E512 0, E1071 −0.25.
- **G(1071) − G(0) = −5.5 tasks (−0.14).**
- T(1071, 16) is −1 against other-concept practice and −1 against permuted feedback.
- **Pre-registered L1 verdict: improved acquisition NOT supported** (as predicted).
- K = 0 equals L1 at every E (8, 10 and 11 match the committed L1 frozen evaluations at 5k).

**E128 is the informative row.** It has 5 tasks of headroom and the fast learner gains nothing from 16 relevant practice
tasks. Its practice programs are verified and enter the fast state, but they carry no information that moves these
queries. The E0 gain is generic: other-concept practice gives most of it.

### L1, shuffled-order replicate (E0 is the same empty learner in both orders)

| E | fast, relevant practice | fast, other concept's practice | fast, permuted feedback |
|---|---|---|---|
| 128 | 5 / 5 / 5 / 6 | 5 / 6 / 6 / 6 | 5 / 5 / 5 / 5 |
| 512 | 9 / 9 / 9 / 9 | 9 / 9 / 9 / 10 | 9 / 9 / 9 / 9 |
| 1071 | 9 / 9 / 10 / 10 | 9 / 9 / 9 / 9 | 9 / 9 / 9 / 9 |

- **G (shuffled):** E128 +0.25, E512 0, E1071 +0.63. G(1071) − G(0) = −4.6 tasks.
- **T(1071, 16)** is +1 against both controls in this order and −1 in the main order. **Not robust to order.**
- **Locked L1 verdict (both orders): not supported.**

---

## Cycle 5: growing the representation during practice (teacher-assisted invention in Level D; agent-built, verified here)

**Design.** `ng_inv_leveld.py` plus the sandboxed `ws/practice_box.py`:
- K = 32 practice tasks per concept, invention rounds every 8 (design v3, probation on);
- frozen EVAL_C evaluation after K = 0 / 8 / 16 / 32;
- ledger group `p6lvd`, cap $3; the teacher only ever sees practice tasks.

**Conditions.**
- **(a)** experienced: `inv_main` E1071, with 23 primitives, invention on;
- **(b)** fresh E0, invention on;
- **(c)** = (a) with invention off;
- **(d)** = (a) practising on another concept (teacher help without relevant practice).

EVAL_C correct out of 40 (verified here from the raw scored files):

| condition | K = 0, 5k / 20k | K = 8 | K = 16 | K = 32 | spend |
|---|---|---|---|---|---|
| (a) experienced + invention | 7 / 9 | 9 / 11 | 11 / 11 | 12 / 12 | $0.316 |
| (b) fresh + invention | 5 / 10 | 7 / 10 | 10 / 11 | 11 / 11 | $0.330 |
| (c) experienced, invention off | 7 / 9 | 9 / 11 | 11 / 11 | 12 / 12 | $0 |
| (d) experienced + invention, other concept's practice | 7 / 9 | 10 / 11 | 9 / 11 | 9 / 11 | $0.323 |

- **The teacher added nothing net:** (a) equals (c) in every cell.
  - The only query-level differences are at TopBottom3D, K = 32: one previously never-solved query became correct
    through the practice-invented primitive `n23`, and one other query lost its ranking.
- **The practice gain is relevant practice without invention:** (a) − (d) = +3 at K = 32 and 5k.
- **(a) vs (b): no clear evidence that experience accelerates teacher-assisted acquisition.** Gains from K = 0 to 32
  are +5 vs +6 at 5k, with the same teacher spend; final totals differ by one.
- **Adopted practice primitives rarely fire on later practice tasks.** The inherited 18-entry probation pool gave 0 hits
  over about 1,580 checks.
- **Audit (done here).** All 457 task handles in teacher requests are practice tasks. None of the 352 model calls
  contains an EVAL_C handle. The agent also checked that no distinctive EVAL_C grid block appears in any prompt.
- Total spend $0.98 (ledger group p6lvd).

---

## Cycle 6: protected allocation of ONE budget (fast phase share 25%; slow phases keep their own grammars)

`FastConfig(mode="phase", share=0.25)`: a separate "fast" phase gets 25% of the same total budget. The slow learner's
conditioned and unconditioned phases split the remaining 75% exactly as in L1. Nothing the slow phases search is
displaced, only delayed.

| 127 later tasks, main order | slow alone, 1k / 5k | fast replaces the conditioned phase | fast as a protected 25% phase |
|---|---|---|---|
| E0 | 12 / 42 | 79 / 98 | 67 / 89 |
| E128 | 58 / 80 | 82 / 98 | 76 / 92 |
| E512 | 79 / 95 | 80 / 102 | 81 / 99 |

| retention, E1071 (246 test-correct tasks) | needed budget | 5k |
|---|---|---|
| slow alone | 239 | 244 |
| fast replaces the conditioned phase | 228 | 243 |
| fast as a protected 25% phase | 232 | 244 |

- **Protected allocation trades part of the acquisition gain for less interference.**
- It does not remove the trade-off at the needed budget, which is by definition the minimum the slow schedule needed,
  so any reallocation of the same budget costs tasks there.
- At 5k it is free.

---

## Cycle 7: controlled environment with real shared latent structure (Milestone 2; `ng/synth.py`, `ng_synth.py`)

**Families over the base DSL** (agent-built; verified here from the summary file):
- **template:** one latent program; colours, directions and constants are re-sampled per task.
- **compose:** a shared pool of 3–4 operations; each task is a different composition.
- **negative:** independent programs matched in size and difficulty.

**Tasks.** Every task is innate-hard: the innate grammar at 5k finds no correct program. Every task is also
identifiable: its own-program oracle grammar selects a correct program at 5k. Inputs come from real EXPERIENCE input
grids.

**Scale.** 11–12 families per kind, 8 support and 5 query tasks per family. Query budget 5k; correct queries out of
55 / 55 / 60; K = 0 / 1 / 2 / 4 / 8.

| kind, E | fast, no kernel | fast, feature kernel | fast, other family's support | slow learner, relevant (wake + sleep) | slow, sham |
|---|---|---|---|---|---|
| template, E0 | 0 / **13** / 13 / 13 / 16 | 0 / 13 / 13 / 13 / 16 | 0 / 0 / 0 / 0 / 0 | 0 / 11 / 13 / 20 / 22 | 0 / 0 / 0 / 0 / 0 |
| template, E1071 | 2 / 7 / 15 / 16 / **21** | 2 / 3 / 4 / 5 / 11 | 2 / 2 / 2 / 2 / 3 | 2 / 2 / 5 / 8 / 16 | 2 / 4 / 2 / 2 / 3 |
| compose, E0 | 0 / 9 / 12 / 18 / **25** | 0 / 9 / 11 / 16 / 25 | 0 / 2 / 3 / 2 / 3 | 0 / 12 / 11 / 12 / 14 | 0 / 0 / 0 / 0 / 0 |
| compose, E1071 | 3 / 5 / 5 / 13 / **22** | 3 / 3 / 3 / 4 / 6 | 3 / 4 / 4 / 3 / 3 | 3 / 4 / 7 / 10 / 9 | 3 / 4 / 5 / 4 / 5 |
| negative, E0 | 0 / 1 / 1 / 0 / 0 | 0 / 1 / 1 / 0 / 0 | 0 / 0 / 0 / 3 / 2 | 0 / 6 / 3 / 2 / 5 | 0 / 0 / 0 / 0 / 0 |
| negative, E1071 | 5 / 5 / 3 / 4 / 4 | 5 / 5 / 5 / 5 / 5 | 5 / 5 / 5 / 5 / 4 | 5 / 6 / 6 / 3 / 4 | 5 / 7 / 6 / 2 / 5 |

**Milestone 2: rapid adaptation where shared latent structure exists is demonstrated.**
- The fast learner goes from 0 to 13 / 55 after ONE support task on template families, and to 25 / 55 by K = 8 on
  compose families.
- The negative control and other-family support give nothing.
- The slow learner also adapts, more slowly on compose families (14 vs 25 at K = 8).

**Learning-to-learn on the same families (E1071 vs E0): not shown.** Fast learner without kernel, K = 8 gain over
other-family support:

| kind | E0 | E1071 |
|---|---|---|
| template | +16 | +18 |
| compose | +22 | +19 |

Mixed sign; E1071 starts from 2–3 rather than 0.

**Plasticity suppressed by accumulated experience: a found failure mode.** At E1071 the feature kernel retrieves almost
nothing (mean evidence mass 0.004–0.09, against 0.2–1.7 at E0):
- the kernel scales features by the slow recognizer's training statistics;
- on novel tasks every distance looks large, so retrieval is switched off by what was learned before;
- result at K = 8: template 11 vs 21 without the kernel; compose 6 vs 22.

## Cycle 8: meta-learning WHICH experience transfers (Milestone 3; `ng_meta.py`, unknown context boundaries)

**Setup.**
- Episodes: the support is 2 tasks from each of 4 families, shuffled and unlabelled; the query comes from one of them.
- The read rule (kernel scale per feature, τ, a) is meta-trained on 600 episodes from 120 TRAINING families (seed 21).
- Test: 300 episodes from 60 held-out families (seed 22).
- Base: the innate prior. Metric: bits of the query's true program.

| read rule | bits | saved |
|---|---|---|
| none | 25.72 | 0 |
| hand-set feature kernel | 22.12 | 3.60 |
| uniform over all 8 supports (local learner, no relevance) | 17.82 | 7.90 |
| **meta-trained** | **15.28** | **10.45** |
| meta-trained on shuffled query programs (control) | 23.85 | 1.88 |
| rule learned on real experience (cycle 2) | 21.56 | 4.16 |
| oracle boundary (only the target family's supports) | 13.03 | 12.69 |

Meta-training curve (bits saved): 60 episodes 9.52; 180 episodes 10.47; 600 episodes 10.45. It saturates at about
180 episodes.

- **The meta-trained rule beats the fixed rule, the uniform local learner and the shuffled-label control.** It
  recovers about half of the gap between uniform and oracle-boundary.

**Synthetic-to-real transfer: none beyond the hand-set default.** On the 127 real later-task queries (E0 base, all
memory), bits saved:

| read rule | bits saved |
|---|---|
| synthetic-trained | 8.39 |
| real-data default | 8.28 |
| synthetic-trained on shuffled programs | 6.53 |
| real-trained | 9.94 |

- In the other direction, the real-trained rule is poor on synthetic families (4.16 saved).
- **The learned "which experience transfers" is domain-specific feature relevance, not a general acquisition
  strategy.**

### Cycle 7, continued: learning from FAILED support tasks in the controlled environment

The agent added `fast_nm`: near-miss evidence from failed support searches, kernel none, one program-equivalent per
failed support. Verified here from `ng_synth_summary.json`. Correct out of 55 at K = 0 / 1 / 2 / 4 / 8; "seen" = queries
whose exact program was among the supports.

| kind, E | fast, verified programs only | fast + near-miss evidence | + near-miss, other family's support |
|---|---|---|---|
| template, E0 | 0 / 13 / 13 / 13 / 16 (13 seen) | 0 / 20 / 20 / 30 / **35** (24 seen) | 0 / 0 / 0 / 0 / 1 |
| template, E1071 | 2 / 7 / 15 / 16 / 21 (12 seen) | 2 / 8 / 18 / 24 / **33** (22 seen) | 2 / 2 / 2 / 2 / 2 |
| compose, E0 | 0 / 9 / 12 / 18 / 25 (all unseen compositions) | 0 / 17 / 28 / 34 / **45** | 0 / 5 / 4 / 4 / 4 |
| compose, E1071 | 3 / 5 / 5 / 13 / 22 | 3 / 13 / 22 / 35 / **45** | 3 / 3 / 2 / 2 / 1 |
| negative, E0 | 0 / 1 / 1 / 0 / 0 | 0 / 4 / 3 / 5 / 4 | 0 / 2 / 2 / 3 / 1 |
| negative, E1071 | 5 / 5 / 3 / 4 / 4 | 5 / 4 / 2 / 3 / 3 | 5 / 3 / 1 / 1 / 1 |

- **Where real shared structure exists, failed support tasks ARE informative.** Near-miss evidence:
  - roughly doubles transfer: compose 25 → 45 of 55, with every query a composition never seen in support;
  - verifies more support tasks: 126 / 272 vs 74 / 272 at E0;
  - only helps when the support is relevant: irrelevant near-miss evidence of the same mass gives nothing.
- **This revises the real-data verdict.** In cycles 2c and 2h, on real experience, near-miss evidence was no better
  than equal-compute search within a task. In cycle 3 it added only +2 at K = 4 on EVAL_C. The difference is not the
  mechanism but the environment: on real data the failed tasks rarely share structure with what follows.
- **Bootstrapping is the gate.** Within a family, transfer is all-or-nothing until one support task is solved.
  Near-miss evidence breaks that deadlock.
- **Still no learning-to-learn.** K = 8 gain over irrelevant near-miss evidence:

| kind | E0 | E1071 |
|---|---|---|
| template | +34 | +31 |
| compose | +41 | +44 |

  The slow learner's T shrinks from E0 to E1071: template +22 → +13, compose +14 → +4. That is dilution of 8 new
  programs among 1,071 memories.
- **The slow path forgets within an episode; the fast path does not.** The slow learner loses compose queries it had
  solved at smaller K (5 at E0, 8 at E1071). The fast learner never loses one as K grows.
- **Limitation.** Most template gains are on exactly-seen parameterisations (24 of 35 at E0). The unigram Dirichlet
  learns constant VALUES as content, not as slots. A slot-aware update is a natural next step.
- **Not run:** 20k queries, E128 / E512, and an equal-compute search control for `fast_nm`.

### Cycle 8, search validation (`ng_meta_search.py`; the same 300 held-out episodes, budget 5k, correct)

| read rule | template (150) | compose (150) | total (300) |
|---|---|---|---|
| none (innate) | 41 | 74 | 115 |
| hand-set kernel | 79 | 87 | 166 |
| uniform over all 8 supports | 111 | 108 | 219 |
| **meta-trained** | **129** | **114** | **243** |
| oracle boundary | 138 | 121 | 259 |

- **Confirmed in search.** The meta-trained read rule beats the uniform local learner by +24 and recovers 60% of the
  uniform-to-oracle gap.
- These test families were generated without the difficulty filter (`check="none"`), so the innate grammar already
  solves 115.
