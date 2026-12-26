# ConceptARC: does accumulated experience make a frozen-model agent acquire new tasks better and cheaper? (2026-12-18)

The pre-registration and its amendments, each written before the runs it governs, are in `PREREG.md`. The
mechanistic analysis is `ANALYSIS.md`, the architecture `ARCHITECTURE.md`, and the literature and published
baselines `LITERATURE.md`. Raw records stay on the container; this directory holds counts only.

## Bottom line (corrected after the independent audit, `AUDIT.md`)
1. **Accuracy.** Experience improved accuracy on new tasks on VAL. On the sealed FINAL split the direction was the
   same but not significant.
   - The experience is the agent's own label-free record of solved tasks: worked examples plus an executable
     library.
   - VAL: **+7.8 points per test input [+3.1, +13.0]** (H1 supported; robust to a cluster t-test, p = 0.013).
   - FINAL: +4.2 [−2.6, +10.4] (H4 not supported).
   - Exploratory pooled estimate: +6.0 [+1.3, +11.5].
   - No negative transfer was declared on unfamiliar concept groups.
2. **The gain is not concept-specific and does not grow with experience, so it is not compounding.**
   - Familiar and unfamiliar groups gain the same (B − C +0.5).
   - The gain is already present after 8 experienced tasks and does not rise to 32.
   - The per-call verified rate at the familiar level FELL with experience (+0.10 → +0.05 → +0.01 over n = 8, 16,
     32), contrary to amendment 2's prediction.
   - **A post-hoc control settles it** (amendment 6, VAL): showing every task the SAME first 3 solved tasks gives
     +5.7 [+1.0, +10.4] over fresh. Retrieval from all 29 adds only +1.8 [−1.8, +5.7]. Most of the gain is a generic
     few-shot effect available after 3 solved tasks: learn once, not compounding.
3. **Cost, the north star: not achieved.** The pre-registered cost measure moved the wrong way.
   - VAL: +$0.0013 per task (+16%). Worked examples lengthen prompts and the model thinks more.
   - FINAL: ≈ 0.
   - The small reduction in model calls is fragile and did not lower cost.
4. **Memory and retention work, but they are not generalisation (level A).** Experienced tasks are re-solved from
   episodic programs at 0.56 calls instead of 2.50, with no forgetting. A stored program also keeps its mistakes:
   one FINAL task duplicates an EXP task's demonstrations, and the stored program scored 0/3 on it.
5. **The executable library is mechanistically sound but too sparse here.** Learned pieces recombine (a predicate
   from one task with an action from another), but at 32–64 experienced tasks they rarely produce zero-call
   solutions that can be trusted. The learned-trust layer correctly keeps the untrustworthy ones out.

## Setup
- **Data.** ConceptARC corpus (16 concept groups × 10 tasks, 3 test inputs each). Seeded split: GA/GB halves of 8
  groups; per group 4 EXP, 2 DEV, 2 VAL and 2 FINAL tasks. FINAL was sealed by the loader until amendment 4.
- **Model.** Claude Haiku 5.5 only, medium effort.
- **Budget per task.** Rounds of 2 samples, ≤ 10 calls; up to 3 predictions per test input (the official allowance).
- **Learning is label-free.** Only demonstrations and the agent's own demo-verified programs are used; test outputs
  only for scoring.
- **Agent** (`swm/src/swm2/cl`):
  1. episodic reuse;
  2. composition search over learned stages, and over typed predicate × action object rules, with zero-call answers
     accepted only under learned trust;
  3. the model, with a relevance-gated library API and the 3 nearest own solved tasks as worked examples.

  After each task the agent refactors the verified program into library functions (verified by recomposition),
  assigns credit, and stores the episode and the worked example.

## Baselines
| system (DEV unless noted) | per-input any-of-3 | first attempt | calls/task | USD/task |
|---|---|---|---|---|
| memoryless agent, 2 repeats (agree on 29/31 tasks) | 82.8% | 76.6% | 2.78 | 0.0070 |
| memoryless agent, VAL | 77.1% | 74.5% | 3.66 | 0.0082 |
| memoryless agent, FINAL | 86.5% | 83.9% | 2.91 | 0.0077 |
| existing SWM learner (EnsembleCarcLearner), test input 0 only, with correct/incorrect feedback (`swm_control.md`) | 93.8% solved | 84.4% | 7.81 | 0.0126 |
| existing SWM, after experience | no change beyond noise; prompts ~50% longer | | | |

**Where the memoryless agent fails.** 8 of its 11 DEV failures are demo-verified programs that are wrong on one test
input. The demonstrations under-determine the rule, so these are selection errors, not search errors. Example: a
program shifts objects right, where the intended rule moves them toward a boundary.

## Development log (DEV, exploratory; hypothesis → falsifier → result)
| step | hypothesis | result | consequence |
|---|---|---|---|
| v1: executable library, prompt API, stage search | a growing library raises zero-call coverage and per-call success | accuracy −3 to −8 points (32 tasks: −8.1 [−17.8, 0.0]); zero-call 19% at level B but mostly wrong; leave-one-task-out zero-call agreement 0/30 | **falsified.** Grid→grid stages weld property and action, so they don't recombine; more entries mean more chance-consistent compositions (multiple comparisons) |
| v2: typed predicates/actions + combinators + relevance gate | pieces recombine, so coverage grows faster than the library | reuse rises (9 entries used by ≥2 tasks); a recombined rule fires on an unfamiliar group; leave-one-task-out agreement 1/26 | mechanism works, too sparse at this scale |
| learned trust in zero-call solutions | agreement with the model on replayed tasks separates trustworthy pieces | no piece reached 2 agreements, so zero-call is effectively off | prevents v1's harm |
| ASSISTED: 3 same-group solved tasks shown (experimenter labels) | the right experience makes acquisition cheaper | same-group: per-call verified 0.816 (per task) vs 0.769, calls −0.28, accuracy +2.6; other-group format control ≈ 0 | value of the right experience exists but is modest |
| retrieval probe | label-free similarity finds same-concept experience | precision@3 = 0.21 (chance 0.06); shared library pieces barely indicate concept | retrieval is weak |
| v3: retrieved worked examples (+ v2, gated) | experience raises accuracy without harm | DEV accuracy +2.6 to +4.7 (16 tasks: [+1.6, +8.3]); calls slightly lower; **USD +15–25%** | taken to confirmation |
| low thinking effort | experience substitutes for thinking, so cost can fall | low effort alone −6.8 accuracy, −30% cost; with experience on familiar groups +12.5 [0.0, +27.1] vs low-effort fresh | only on familiar concepts; dropped |
| thinking disabled | the cheapest tier | 50% accuracy (6 tasks); one request refused by a classifier | dropped |

## Confirmatory results (pre-registered, amendments 3–4)
**Arms.** fresh × 2 and v3 × 2 per experience state. The states are the GA or GB stream after 32 EXP tasks:
library, prior, episodes, a bank of 29 solved tasks and trust calibration. Crossover: each test task is level B for
one state and level C for the other.

| split | level | v3 | fresh | accuracy diff [95% CI] | calls diff | USD diff | verdict |
|---|---|---|---|---|---|---|---|
| VAL | B (familiar concept groups) | 84.9% | 77.1% | **+7.8 [+3.1, +13.0]** | −0.31 [−0.56, −0.06] (fragile, p≈0.06) | +0.0013 [+0.0000, +0.0026] | H1 supported; H2 not (cost up 16%) |
| VAL | C (unfamiliar groups) | 84.4% | 77.1% | +7.3 [+0.5, +15.1] (fragile: t-interval [−0.8, +15.4]) | −0.38 [−0.78, −0.03] (fragile) | +0.0013 [−0.0006, +0.0031] | no negative transfer |
| FINAL | B | 90.6% | 86.5% | +4.2 [−2.6, +10.4] | −0.34 [−0.97, +0.28] | −0.0001 [−0.0022, +0.0021] | **H4 not supported** |
| FINAL | C | 90.1% | 86.5% | +3.6 [−4.7, +12.5] | −0.28 [−0.78, +0.19] | +0.0006 [−0.0013, +0.0023] | no negative transfer |

**Other pre-declared measures, VAL level B:**
- per-call verified rate +4.2 [−1.3, +11.0];
- top-1 +5.2 [−1.6, +12.5];
- both n.s.

**FINAL:** excluding the duplicated task MoveToBoundary10 (demonstrations identical to an EXP task), H4 = +5.4
[−1.0, +11.8].

**Experience curve, VAL, GA state, accuracy diff vs fresh:**

| level | 8 tasks | 16 tasks | 32 tasks |
|---|---|---|---|
| B | +8.3 | +6.3 | +6.3 |
| C | +14.6 | +10.4 | +9.4 |

The gain is flat or slightly falling with more experience: **no compounding**.

## Levels of generalisation
| level | what | result |
|---|---|---|
| A, new instances of experienced tasks | v3@GA32 on its own 32 EXP tasks | 26/32 answered from stored programs with no call; calls 0.56 vs 2.50 (−1.94 [−2.56, −1.38]); accuracy 81.2% vs 86.5% for fresh (−5.2 [−13.5, +3.1]). A stored program keeps the original attempt's quality: the stream's own first pass scored 82.3%, so nothing is forgotten |
| B, new tasks of experienced concept groups | VAL/FINAL level B | +7.8 (significant) / +4.2 (n.s.) |
| C, unfamiliar concept groups | VAL/FINAL level C | +7.3 / +3.6, no negative transfer: transfer is domain-level |
| D, learning new concepts faster | `run_d.py` (amendment 5): agents learn online through GB's 32 EXP tasks, one concept group at a time; experienced start (GA state) vs empty start | no difference: accuracy −1.0 [−10.4, +9.4], calls −0.19, USD +$0.0005. The within-group curves (task 1..4 of each new group) are alike. The fresh learner gets the same few-shot benefit after its first tasks (`levelD.json`) |

## Official protocol (amendment 4B; all 160 tasks, 480 test inputs, up to 3 attempts per input; `official.json`)
Both agents saw the same tasks in the same seeded order. The continual learner started EMPTY and learned online,
label-free. It is prequential: each task was scored before the learner learned from it, in batches of 8.

| | memoryless | online continual learner | difference [95% CI] |
|---|---|---|---|
| per-input accuracy, any of 3 attempts | **83.1%** (399/480) | **87.3%** (419/480) | **+4.2 [+0.2, +9.2]** |
| per-input accuracy, first attempt | 81.7% (392/480) | 80.4% (386/480) | −1.3 [−5.2, +3.1] |
| total USD (USD per input) | 1.16 (0.0024) | 1.43 (0.0030) | +$0.0017 per task [+0.0003, +0.0033], i.e. +24% |
| model calls per task | 2.96 | 2.90 | −0.06 [−0.36, +0.24] |
| FINAL subset (32 untouched tasks) | 94.8% | 93.8% | −1.0 [−9.4, +8.3] |

- **Where the gain comes from.** It lies entirely in attempts 2–3. The learner recovered 33 test inputs through a
  second or third prediction, against 7 for the memoryless agent. Only 2 of those came from the library's
  composition search. The rest are additional distinct verified programs from the model. Experience diversified the
  candidates; it did not make the first choice better.
- **Prequential curve** (`northstar_official.png`):

  | tasks already experienced | 0–31 | 32–63 | 64–95 | 96–127 | 128–159 |
  |---|---|---|---|---|---|
  | accuracy diff (points) | +6.3 | +2.1 | +10.4 | +8.3 | −6.3 |
  | cost diff (USD per task) | +0.0025 | +0.0037 | +0.0015 | −0.0015 | +0.0025 |

  **The cost of acquiring a new task does not fall as experience accumulates.**

**Comparison with published results** (`LITERATURE.md`; per test input).
- Humans: 91% (3 attempts).
- ARC-Kaggle first place: 51.9% (3 attempts).
- GPT-4 one-shot: 33% (3 attempts).
- Cleanest published single-attempt API results: o3-medium 77.1%, o4-mini with tools 77.7%.
- Qwen3.5-27B: 86.7% (single attempt; its authors flag possible contamination).
- ARChitects test-time training: 73.3% (2 attempts).

**This is not a like-for-like SOTA claim.**
- Our memoryless agent already scores 83.1% (3 attempts) and 81.7% first attempt. That level comes from a newer
  base model (Claude Haiku 5.5, 2026) and a program-synthesis harness that writes, verifies and repairs programs
  with up to 10 calls. It is not from continual learning.
- The corpus files include later corrections to four tasks.
- The continual-learning contribution on the official protocol is +4.2 points at 3 attempts, at +24% cost, and none
  on the first attempt.
- By the program's own standard (SOTA *through* continual learning, at matched inference spend), SOTA was **not**
  shown.

## Why the cost curve does not fall here (mechanism)
1. **Floor.** With thinking on, 26 of 32 tasks are acquired in the first round. Cost can only fall by answering with
   no model call (search or episode) or by thinking less.
2. **No-call answers need trusted generalisation.** For new tasks, learned compositions fit 2–3 demonstrations by
   chance more often than they are right (v1). Recombination (v2) is real but sparse at 32–64 tasks. Trust
   calibration keeps the wrong ones out, and so admits almost nothing.
3. **Thinking less needs the right experience.** Worked examples raise success modestly. Their tokens cost about as
   much as they save, and retrieval of same-concept experience is weak (precision@3 = 0.21). The model therefore
   reads more and thinks slightly more.
4. **What transfers is domain-level.** A domain-level gain arrives after a few experienced tasks and then saturates.
   Concept-level gains would need concept-level retrieval or abstraction, and the data here do not support that at
   this scale.

## Remaining bottlenecks (ranked by the evidence)
1. **Retrieval of relevant experience without labels** (precision 0.21). The assisted arm shows a modest upper bound
   when it is perfect.
2. **Selection under under-determination.** It accounts for most residual errors of a strong model. A learned prior
   over which consistent rule is intended is the target. Experience-derived worked examples move it a little (VAL
   +7.8), not reliably (FINAL +4.2).
3. **Library density.** Recombination needs many small typed pieces. The model factored only about 10 predicates and
   actions per 32 tasks.
4. **Token cost of experience.** Any context channel must pay for itself in thinking saved. Here it did not.

## What to build next (ranked by what the evidence says limits the north star)
1. **Make the zero-call channel dense, then let trust admit it.** Only answers that need no model call can make the
   cost of a new task fall.
   - That needs a far larger concept-structured stream than 32–64 tasks, e.g. the 1,600 generated tasks of
     ConceptARC-100, or RE-ARC.
   - The abstraction step must factor every solution into small typed predicates and actions, and compress across
     tasks.
   - Trust stays calibrated by leave-one-task-out replay.
   - Prediction: cost falls once trusted coverage of new tasks exceeds the token cost of carrying experience. CGW,
     with a small basis, showed exactly that curve.
2. **Learned selection among consistent hypotheses.** Most residual errors are under-determination. Experience
   already diversifies the candidates (attempts 2–3 recover 33 inputs), but the first choice did not improve.
   - A label-free way to learn the selector: replay experienced tasks with one demonstration held out, and learn
     which candidate features (description length under the library, agreement, structure) predict the held-out
     demonstration.
3. **Experience must pay for itself.** A per-task controller that decides whether to show worked examples, and at
   which effort, learned from the agent's own outcome history (a bandit on cost × success). Worked examples help on
   some tasks and only add tokens on others.
4. **Concept-level retrieval without labels.** Train the retrieval metric on the agent's own programs, using program
   similarity as the target. Label-free structural retrieval reaches only 0.21 precision@3.
