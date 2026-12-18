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
