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
   - With no arm that shows a FIXED set of worked examples, a generic few-shot effect cannot be ruled out as the
     whole explanation.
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
| D, learning new concepts faster | `run_d.py`, see below | (filled in below) |

## Official protocol (all 160 tasks, 480 test inputs, 3 attempts per input)
(filled in below)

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
