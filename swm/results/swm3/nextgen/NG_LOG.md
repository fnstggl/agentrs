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
