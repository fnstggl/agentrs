# Hybrid track: synthesis (2026-12-20)

**Question.** Can a small trainable learner become progressively better at *acquiring* unfamiliar tasks from
accumulated experience? The learner combines:
- persistent executable symbolic knowledge;
- generative replay;
- objective verification;
- an evolving acquisition mechanism.

Held constant: the foundation model (frozen Claude Haiku 5.5, used only as a proposer and as the memoryless baseline),
the test-time compute and the feedback.

**Status.** Every number below is on **DEV** data: the 1,071-task EXPERIENCE stream, EVAL_B (72 tasks, familiar
concepts) and EVAL_C (40 tasks, 4 concepts absent from experience).
- The reserved VAL_B / VAL_C sets have **not** been opened. Their one-time confirmatory test is pre-registered
  (PREREG amendment V) but needs the user's authorisation.
- Nothing here is a confirmed result or a state-of-the-art claim.
- Total model spend for the whole session is $89.80 of the $146 cap; the hybrid track's invention work used $1.69.

Documents: `DIAGNOSTICS.md` and `PHASE1_VERIFICATION.md` (Phases 0–2), `MECHANISMS.md` (design), `ws_results.md` (first
full run), `ws_l1_results.md` (library fix), `ws_router.md` (cost view), `INVENTION.md` and `ws_invent_results.md`
(learned growth of the representation), `PREREG.md` (all decision rules, written before the data).

---

## 1. What was built (Phase 3, A–H)

**The learner.** `swm2.ws` is a CPU wake-sleep program-synthesis learner over a typed grid DSL of 88 operations:
- **Wake:** cost-ordered enumeration with observational-equivalence pruning.
- **Sleep:** fits a prior over operations, compresses a library of abstractions, and trains a small numpy MLP
  recognition model on real solutions plus dreams.
- **Invention:** an LLM proposes new typed primitives from failures, and the sandboxed learner decides whether to
  adopt them.

| component | status | where |
|---|---|---|
| A. episodic memory including failures | built: every wake record is kept; failures drive invention and probation | `learner.py`, `invent.py` |
| B. multiple learnable representations | built: DSL weights, library abstractions, invented primitives, recognition features | `dsl.py`, `library.py`, `invent.py` |
| C. abstraction / consolidation | built: anti-unification library under MDL | `library.py` |
| D. parametric recognition / search guidance | built: MLP predicting per-task grammar weights; ranker | `recognition.py`, `learner.py` |
| E. neural-guided compositional search | built: 50/50 portfolio of recognition-conditioned and unconditioned search | `learner.py` |
| F. credit assignment and knowledge revision | partial: alternative-support verification before a solution enters the corpus; adoption gate; probation pool. No retraction of adopted knowledge | `learner.py`, `invent.py` |
| G. generative replay / wake-sleep | built: dreams for recognition training (no measurable effect, §3) | `learner.py` |
| H. verified harness evolution | **not built**. The closest analogue is invention: proposals change the learner's DSL only behind an objective gate. Scoring, budgets, sandbox and integrity checks are outside anything the learner or the proposer can change | `invent.py`, `invent_box.py` |

**Autonomous vs engineer-made.**
- **Engineer-made**, from diagnoses:
  - the base-form recognition target (amendment L1);
  - the portfolio split;
  - the invention protocol itself.
- **Autonomous** (learned from the stream without human edits):
  - the prior;
  - library abstractions;
  - recognition weights;
  - the 23 + 20 adopted invented primitives.

**Sandbox.** Every generated program, including LLM-written primitive source, runs in the sandbox: no network, no
writes outside its box, seccomp. The trusted side never executes, unpickles or evaluates sandbox output; it parses
validated JSON only.

## 2. What fundamentally prevented generalisation (Phases 1–2, verified)

1. **Representation reach.**
   - The previous engine (PartEngine) fits only about a third of stream tasks: 29% can never be decomposed into its
     parts, and another 34% need writes outside every object.
   - Even with perfect search, robust cross-task transfer of both parts held on 11 of 150 tasks.
   - In the new DSL learner's first full run, 82 of the 94 EVAL failures at E1071 had no consistent base-DSL program
     even within 100k evaluations. Copy, Count and Order were 0 of 270 experience tasks.
   - More search over the same vocabulary cannot fix this.
2. **What was learned was task-specific.**
   - Of the old engine's 47 learned predicates, 39 hard-code a literal.
   - 29 of its 43 reliable parts were certified only on their own task.
3. **The library stole search mass from the base DSL.** In the first full run the no-library ablation beat the full
   learner on every measure.
   - The diagnosis found a bug: recognition was trained to predict sparse, task-specific abstractions instead of the
     shared base operations.
   - The fix (amendment L1) predicts base-form weights.
   - It recovered +49 and +18 verified tasks over the old design. The library is now "safe", but not "helpful"
     (within 5% of no library).
4. **The frozen LLM already solves the easy tasks.** The memoryless LLM gets 42/72 and 27/40. The tasks the learner
   can reach are mostly among those, so the learner's value is cost, not new correct answers.

## 3. What the new system learned, and how experience changed computation

The learner is **L1**: base-form recognition plus portfolio search. Comparisons are on EVAL tasks at a fixed
5k-evaluation budget unless stated.

**What it learned.**
- A prior and a per-task recognition model that put the right base operations first.
- About 18% of base-DSL search effort is enough to match the untrained learner given four times the budget:
  - EVAL_C: E1071 at 5k gets **11/40** correct, against **10/40** for E0 at 20k, using 0.58 vs 3.21 CPU s per task.
  - EVAL_B: **11/72** against **7/72**, using 0.59 vs 3.29 s.
  - Shuffled order: 9/40 and 11/72.
- In this regime experience **substitutes for search compute**. The median first-hit evaluation count on solved EVAL_C
  tasks falls from 926 (E0) to 49 (E1071). These medians are over different task sets; the paired WS3 test was
  inconclusive.

**Where the gain comes from (ablations, first full run and L1).**

| component | effect |
|---|---|
| recognition (parametric) | carries the transfer to unfamiliar concepts: full 10/7 vs prior-only 8/5 on EVAL_C |
| real experience | required: a recognizer trained only on generic base-DSL dreams stays at the E0 level |
| library abstractions (symbolic consolidation) | at best neutral after the L1 fix |
| dreams (generative replay) | no measurable effect |
| ranking | almost irrelevant: few candidates per task |

**Invention (symbolic growth of the representation).**
- Adoptions: 23 primitives (main order) and 20 (shuffled), at $0.72–0.77 per 1,071-task stream.
- Verified experience tasks: 335 vs 259 and 306 vs 246.
- EVAL_B at E1071, 5k: 19 vs 11 and 13 vs 11 correct.
- Copy, which was 0 in the first run, now reaches 9 and 5 tasks. Count stays at 0.
- Masking the invented productions puts EVAL_B back at the control's level. The gain is the new primitives
  themselves, not side effects on the prior or recognizer.

**Attribution in one line.** Faster acquisition is **parametric**: recognition and prior over the base DSL.
**Reach extension** is **symbolic**: invented primitives, proposed by the frozen LLM and verified by the learner.
Library consolidation and replay contribute nothing measurable. **Harness evolution** was not attempted.

## 4. Does it learn faster, transfer and retain? (pre-registered verdicts)

| hypothesis | verdict | evidence |
|---|---|---|
| WS1: more reach on familiar concepts | supported | EVAL_B solved at 5k: 3 → 14 (E0 → E1071) |
| WS2: transfer to unfamiliar concepts | supported | EVAL_C correct at 5k: 5 → 11 (main), 5 → 9 (shuffled); at 20k 10 → 11 |
| WS3: benefit grows with experience | not supported | the paired speed-up test conflicts; coverage alone rises monotonically: EVAL_B 3/7/11/14 and EVAL_C 7/12/14/15 solved at E0/128/512/1071 |
| WS4: learns a *new* concept faster from K examples | **not supported** | difference-in-differences −0.053 |
| WS5: retention at the needed budget | **not supported** | 89.0% at the needed budget; 98.7% at 20k |
| INV1: invention extends reach | supported | +76 / +60 verified experience tasks; 117 / 82 attributable |
| INV2: invention helps familiar transfer | supported | EVAL_B up in both orders and budgets |
| INV3: invention does not hurt unfamiliar concepts | **not supported** | main order −4 tasks at 5k and −2 at 20k. About 3 are the new productions crowding the search, the rest is changed learner state (§8 of `ws_invent_results.md`) |
| INV4: acquisition through invention gets cheaper | supported | 71–75% of second-half attributable tasks solved at wake with no model call; router spend 1–7% lower |

## 5. Phase 9 success criteria (DEV only)

| criterion | outcome |
|---|---|
| ≥ 10 pp unfamiliar-task accuracy at matched compute | **met at 5k only**: +15 pp (main), +10 pp (shuffled). At 20k: +2.5 pp |
| **OR** ≥ 30% lower acquisition cost at comparable accuracy | **CPU: met.** E1071 at 5k matches or beats E0 at 20k with ~82% less learner CPU (pooled 22 vs 17 correct; shuffled 20 vs 17). **Model $: not met.** The router saves 25% (main, 28 vs 27 correct) and 9% (shuffled, 26 vs 27) on EVAL_C |
| **AND** no material degradation | **not met** at the tight budget: retention 89% |
| **AND** positive transfer beyond near-duplicates | met: EVAL_C concepts are absent from experience, and gains hold in both orders at 5k |
| **AND** more experience gives more benefit | **partial**: coverage rises monotonically; the pre-registered paired test (WS3) is not supported |

**Overall: not met.** The learner becomes a cheaper acquirer within its representation, and invention widens that
representation for familiar concepts. But:
- it does not learn new concepts faster from a few examples;
- it loses retention at tight budgets;
- invention's growth costs some unfamiliar-concept accuracy;
- absolute accuracy (11/40) is far below the frozen LLM's 27/40.

## 6. Strongest evidence against our interpretation

1. **The gains are search-efficiency gains inside a fixed vocabulary.**
   - At 20k the experience benefit on EVAL_C nearly vanishes (10 → 11).
   - The learner has learned *where to look*, not *how to represent new things*.
   - The one mechanism that adds representation, invention, relies on the frozen LLM. The learner verifies; it does
     not invent.
2. **WS4 fails.** Within a new concept, seeing K more tasks does not speed acquisition beyond what E0 achieves. This
   is the most direct test of "learning to learn", and it is negative.
3. **Small paired sets and order variance.**
   - 40 EVAL_C tasks; one seed per order.
   - Two experience orders differ by 2–4 tasks per cell, the size of several effects reported here.
   - Nothing is confirmed on held-out data.
4. **Invented primitives are often whole-task transformations for one generator family.**
   - 43 primitives yield 199 attributable tasks.
   - They rarely combine: 3 tasks use two.
   - This looks more like caching family solutions than building a compositional vocabulary.
5. **The practical system is the router, and the LLM does most of the work.**
   - On EVAL_C the router gets 25–28 correct of 40 at every checkpoint, against 27 for the memoryless LLM.
   - Experience lowers spend by 9–25%. It does not raise accuracy over the memoryless LLM.

## 7. What is required next

1. **Run the confirmatory VAL test (amendment V)**, once, on the frozen L1 and invention designs. It is
   pre-registered and needs the user's authorisation. Without it, every claim above stays exploratory.
2. **Reach without the frozen LLM.** The learner must propose its own primitives, for example by:
   - anti-unifying its *failed* near-miss programs;
   - training a small program-writing model on its verified corpus and dreams.
   This is the core of "learning to learn without foundation-model pretraining", and it has not been attempted.
3. **Make the representation's growth free for existing knowledge.** Weight invented productions by the recognizer's
   evidence for each task, or reserve a base-only share of the search budget. §8 of `ws_invent_results.md` shows that
   about 3 of the main-order EVAL_C losses come from the new productions crowding the search.
4. **A real few-shot learning signal (WS4).**
   - Today nothing in the learner adapts *within* a concept from a handful of tasks: the recognizer is retrained only
     at sleep.
   - A fast-weights or episodic-retrieval path for recognition, conditioned on the last K tasks, is the direct test.
5. **Retention.** A replay-based check that keeps a sample of solved tasks solvable at the tight budget after each
   sleep, with a revert when it fails. This would address WS5's 89%.
6. **More seeds and orders before drawing quantitative conclusions** about effects of 2–4 tasks.
