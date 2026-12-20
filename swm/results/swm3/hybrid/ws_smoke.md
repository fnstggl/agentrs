# ws track — smoke results (CPU-only wake–sleep learner, $0, no LLM)

Code: `swm/src/swm2/ws/` (dsl, grid, program, library, features, recognition, ranker, dreams, learner, data).
Driver: `swm/experiments/swm3/hybrid/ws_run.py`. Tables: `ws_report.py`. Tests: `swm/tests/swm2/ws/` (29 tests).
Raw per-task logs, including programs, stay under `/home/user/carc/ws/` in the container. They are not committed.
This file has counts only: no grids and no eval-task programs.

## 1. What was built

- **DSL** (`dsl.py`): 88 generic ARC-style typed operations (35 predicates, 19 actions, and 34 grid, colour and
  object functions) plus 28 constants, for 116 productions. Eight types: Grid, Color, Int, Dir,
  Seg (6 segmenters → Objs), Obj, Pred, Action.
  - Grid operations: geometry, colour maps, regions (enclosed fill, cell gravity, connect), symmetry completion,
    overlay, period repair, and the object combinators `apply`, `keep`, `crop_sel`, `the_obj`, `count_sel` and `bar`.
  - Predicates (35): size, extremes, colour, border, rectangle, hollow, lines, orientation, uniqueness, symmetry,
    inside/contains, above/below/left/right-of (a reference predicate), adjacency, hits, not, and.
  - Actions (19): recolour, delete, fill bbox, outline, fill holes, move until blocked, move to border, move by k,
    rays (three kinds), mirror, copy, reflect, row/column lines, grow, centre.
  - `c_own` is the acting object's own colour.
  - Each primitive has a docstring, is size-guarded (≤30×30) and runs bounded loops.
  - There is a generic "innate" prior: `x` is common, literals are common, `apply` is the workhorse,
    diagonal directions are rarer.
- **Enumerator** (`program.py`): bottom-up search in increasing integer cost, where each production costs
  `round(2·(−log2 P))` (the Probe/TF-Coder scheme).
  - It prunes by observational equivalence on the demo inputs, for every value type.
  - It deduplicates predicates by their truth values on the objects of the demo inputs and outputs.
  - **Demand-driven scheduling:** a type-T sub-expression is built only at global level
    `own cost + h[T]`. `h[T]` is a lower bound on the cost of embedding it in a Grid program.
    This cut the share of evaluations spent on Obj and Int side channels from about 30–45% to 0.6%, and made the
    first solution about 3× cheaper (2.6–3.3× on the 5 tasks it solved).
  - Consistent programs are never merged with each other. Each one is run on the test inputs and kept if its
    predictions differ from those of every cheaper consistent program.
  - The budget counts evaluations of non-Action sub-expressions on all demo inputs.
- **Library** (`library.py`): candidates are anti-unifications of sub-expressions from solutions of different tasks.
  - `x` is always a parameter, so abstractions are closed.
  - Scoring is by MDL in bits under the current grammar: `uses·(concrete_bits − call_bits) − concrete_bits ≥ 2`,
    with at least 2 tasks.
  - Each abstraction is added greedily and the corpus is rewritten. Every rewritten program is re-executed and must
    reproduce its demo outputs, or the abstraction is rejected.
  - Provenance, versions and rollback are kept, and abstractions may nest.
  - Behavioural dedupe uses probe arguments. An abstraction that agrees on all probes is recorded as an alias with
    its agreement count; a separating probe is recorded as a witness.
- **Recognition** (`recognition.py`): a numpy MLP (51 generic features → 64 tanh → one output per production).
  - The outputs form a softmax within each return type. Training uses count-weighted cross-entropy, the same
    quantity the enumerator's costs use.
  - The predicted distribution is mixed with the unconditional grammar (ε = 0.1).
  - It is retrained from scratch on the full replay at every sleep: real solutions rewritten with the current
    library, plus 600 dreams at weight 0.3 relative to the real examples.
- **Dreams** (`dreams.py`): programs sampled from the learned grammar at temperature 0.7 and run on real experience
  inputs. Identity, constant-output and duplicate dreams are discarded.
- **Ranker** (`ranker.py`): Occam (highest log prior) by default.
  - Optional: a logistic ranker trained without labels from the alternative support sets of EXPERIENCE tasks.
    A program consistent on support set 1 counts as positive only if it reproduces all 7 other support sets.
  - It uses 33 features of the program and its behaviour on test inputs.
- **Learner** (`learner.py`):
  - `wake` runs: search, then rank, then verification on the alternative support sets. Every attempt is recorded,
    failures included.
  - The corpus program for a task is the best-ranked one that passes verification. Consistent programs that fail
    verification are excluded as spurious.
  - `consolidate` runs compression and then refits the unconditional weights to the rewritten corpus (pseudo-counts
    from the innate prior).
  - `sleep` generates dreams, retrains the recognition model and retrains the ranker.
  - Checkpoints are gzip-pickled plain data. The learner sees only opaque task hashes, demo pairs and test inputs;
    concept names, task ids and generator metadata never reach it.
- **Parallel stream:** the stream runs blocks of `sleep_every` tasks in parallel (fork, 4 workers).
  This is exactly equivalent to sequential order, because only consolidate and sleep change search state.

## 2. Acceptance

- `pytest -q tests/swm2/ws`: **29 passed** (about 25 s). The tests cover:
  - every primitive, checked against hand-computed semantics;
  - parse/print and grammar normalisation;
  - the scheduling inequality;
  - that the enumerator finds known 1-, 2- and 3-step programs;
  - that compression discovers `(apply $0 s_cc4 p_largest (a_move $1))` from 3 synthetic solutions, and that the
    rewritten corpus re-executes identically and inlines back to the originals;
  - rollback, and probe-alias and witness recording;
  - that recognition learns a separable mapping, plus its round-trip;
  - that dreams are non-degenerate, plus ranker fitting and its round-trip;
  - a full wake → consolidate → sleep cycle and checkpoint round-trip (same library, weights, grammar and search trace).
- **Determinism:** I reran the whole smoke (stream plus evaluation) from scratch. The per-task stream log is
  identical, and all six evaluation summaries are identical apart from wall time and CPU (`ws_eval_smoke_rerun.json`).

## 3. Base-DSL coverage on EXPERIENCE

This is the first 200 tasks, with the innate prior and no learning, at a budget of 30,000 evaluations
(`ws_coverage.json`).

| Measure | Value |
|---|---|
| Demo-consistent program found | **24.5%** |
| Found program passes all 7 alternative support sets | 22.5% |
| Selected program correct on all 10 test queries | 23.5% |
| Solved within 1k evaluations | 4.5% |
| Solved within 2k | 7.0% |
| Solved within 5k | 14.5% |
| Solved within 10k | 18.5% |
| Solved within 20k | 22.0% |
| Solved within 30k | 24.5% |
| Mean CPU per task | 4.5 s |

By concept, for analysis only (solved / tasks):

| Concept | Solved |
|---|---|
| MoveToBoundary | 15/19 |
| ExtendToBoundary | 8/18 |
| Center | 7/25 |
| InsideOutside | 5/22 |
| TopBottom2D | 4/13 |
| CleanUp | 3/11 |
| CompleteShape | 3/15 |
| AboveBelow | 2/9 |
| ExtractObjects | 2/18 |
| Copy | 0/15 |
| Count | 0/14 |
| Order | 0/21 |

Before `c_own`, `a_grow` and `a_center` were added, coverage was 20% on the first 100 tasks at 20k.

## 4. Smoke stream: 64 EXPERIENCE tasks, budget 5k, consolidate + sleep every 8, checkpoints 0/16/64

- **Solved:** 10/64. 9 of these passed alternative-support verification and entered the corpus. In the other one,
  every consistent program failed the alternative supports, so it was rejected as spurious.
- **Correctness:** 9/10 selected programs were correct on all 10 test queries. This was checked afterwards for
  analysis only and never fed back to the learner.
- **Abstractions:** 3 were learned, and they nest:
  - `f0(G,S,P,D)`, added at E = 16: "apply move-in-direction to the selected objects";
  - `f1(G,P)`, added at E = 24: a specialisation of `f0` with segmenter fixed to `s_cc4` and direction fixed to up;
  - `f2(G,S,P)`, added at E = 48: a specialisation of `f0` with direction fixed to down.
- **Reuse:** `f0` is used, directly or through `f1`/`f2`, by 6 of the 9 corpus tasks. On new tasks at E = 64, 3 of
  the 7 solved EVAL_B tasks select a program that calls a learned abstraction (2 of them correct). None of the 12
  solved EVAL_C tasks does, at either budget.
- **Ranker:** 18 alternative-support-labelled examples (9 positive) by E = 64. That is too few to matter.

Frozen-checkpoint evaluation: no learning, each task independent, test outputs used only for scoring.

| Checkpoint E | Split | Budget | Condition | Coverage | Acc (all 10) | Per-query acc | Oracle | Selection precision | Median evals to first consistent | CPU s/task |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | EVAL_B | 5k | full | 4.2% (3/72) | 2.8% (2) | 4.0% | 2.8% | 67% | 2481 | 1.03 |
| 16 | EVAL_B | 5k | full | 6.9% (5/72) | 2.8% (2) | 5.3% | 4.2% | 40% | 405 | 1.40 |
| 64 | EVAL_B | 5k | full | **9.7% (7/72)** | **5.6% (4)** | 8.1% | 6.9% | 57% | 792 | 1.03 |
| 0 | EVAL_C | 5k | full | 17.5% (7/40) | 12.5% (5) | 15.5% | 15.0% | 71% | 926 | 0.98 |
| 16 | EVAL_C | 5k | full | 12.5% (5/40) | 5.0% (2) | 7.5% | 7.5% | 40% | 318 | 1.40 |
| 64 | EVAL_C | 5k | full | 17.5% (7/40) | 10.0% (4) | 13.8% | 12.5% | 57% | 217 | 1.12 |
| 0 | EVAL_B | 20k | full | 13.9% (10/72) | 9.7% (7) | 12.9% | 9.7% | 70% | 6012 | 2.90 |
| 64 | EVAL_B | 20k | full | 15.3% (11/72) | 9.7% (7) | 13.1% | 11.1% | 64% | 1441 | 3.91 |
| 0 | EVAL_C | 20k | full | 30.0% (12/40) | 25.0% (10) | 28.0% | 27.5% | 83% | 1326 | 3.09 |
| 64 | EVAL_C | 20k | full | 30.0% (12/40) | 22.5% (9) | 26.2% | 25.0% | 75% | 2759 | 4.56 |

How to read the columns:
- **Coverage:** at least one demo-consistent program was found.
- **Acc:** the selected program is correct on all 10 test queries.
- **Oracle:** some consistent program is correct.
- **Selection precision:** acc divided by coverage.

Ablations at E = 64, budget 5k:

| Condition | EVAL_B coverage / acc | EVAL_C coverage / acc |
|---|---|---|
| Full: library + learned prior + recognition | 9.7% / 5.6% | 17.5% / 10.0% |
| `--prior-only`: library + learned unconditional prior | 8.3% / 5.6% | **25.0% / 20.0%** |
| `--no-recognition`: library, innate prior | 6.9% / 5.6% | 17.5% / 12.5% |
| `--rank learned` | 9.7% / 5.6% | 17.5% / 10.0% |
| `--random-rank` | 9.7% / 6.9% | 17.5% / 10.0% |

The `--no-library` and `--no-dreams` flags are implemented, but they are training-time ablations. I did not run
them in the smoke.

Paired E0 → E64 at budget 5k, on tasks solved under both:
- **EVAL_B:** 3 tasks. All 3 stay solved and 4 new ones are solved. Median evaluations to the first consistent
  program fall 3.1× (log2 ratio −1.62).
- **EVAL_C:** 6 tasks. 1 is lost and 1 gained. The median speed-up is 1.2× (mean log2 ratio −1.5).

At 20k:
- **EVAL_B:** 6 tasks solved under both, median speed-up 3.1×. Coverage goes from 10 to 11 tasks; 4 are lost and
  5 gained.
- **EVAL_C:** 11 tasks solved under both. Coverage goes from 12 to 12 tasks; 1 lost, 1 gained.

### Honest reading (small samples: differences of 1–4 tasks are within noise)

1. **The learner gets cheaper on familiar concepts.** After 64 tasks (9 solutions), EVAL_B tasks solved by both
   checkpoints are found about 3× faster, and at 5k coverage rises from 3 to 7 tasks. Abstractions are reused on
   EVAL_B, not on EVAL_C.
2. **No transfer to unfamiliar concepts, and the recognition model transfers negatively.**
   - On EVAL_C, the full learner is no better than E0. At E = 16 it is worse: 5 tasks against 7.
   - The learned unconditional prior without recognition does best (10/40 against 7/40), but that is 3 tasks.
   - The recognition model, trained on 9 real solutions plus dreams, concentrates mass on the familiar
     feature → production associations and pushes unfamiliar tasks' programs deeper.
3. **Selection gets worse as search gets sharper.** Precision drops from 67–71% at E0 to 40–57% after learning.
   The learned grammar reaches spurious-but-consistent programs that use familiar parts earlier, and the Occam prior
   under that grammar prefers them. The learned ranker has 18 examples so far and has no effect yet.
4. **The ceiling is the DSL's reach.** At 20–30k evaluations the enumerator reaches about 20–23 bits, which is
   roughly a 5–7-node program under the innate prior. Copy, Count and Order are 0% at E0.

## 5. Timing and full-run sizing (4 cores, shared with other agents)

- **Wake at 5k:** mean 1.0–1.4 CPU s per task, max 4.2 s. At 20k: about 3–4.5 s. At 30k: 4.5 s.
- **Sleep:** about 3.6 CPU s (600 dreams ≈ 2.5 s, MLP training ≈ 1.1 s). Compression takes under 0.01 s at this
  corpus size.
- **Smoke wall time:** stream 61 s. Evaluation of 3 checkpoints × 2 splits at 5k: about 2 min. Total smoke about
  3.5 min, plus about 15 min for the 20k evaluations, the ablations and the 200-task coverage run.
- **Full stream** (1,071 tasks, 5k, sleep every 8): about 5 min of wake plus 134 sleeps × about 5 s ≈ 15–20 min.
  At 20k: about 35 min.
- **Full evaluation:** 8 checkpoints × 2 splits × 3 budgets (5k/20k/50k) ≈ 1 h.
- **Resources:** each worker uses about 600 MB of RAM (the parsed task store). Checkpoints are under 1 MB at E = 64.

## 6. What blocks a full run, and what to fix first

- **Nothing technical blocks a full run.**
- **Before claiming transfer, address recognition's negative transfer on EVAL_C.** Options, none tried yet:
  - a portfolio wake that spends half the budget under the unconditional prior or the innate prior;
  - a larger ε, or a cap on per-type sharpness;
  - early-stopping the MLP on held-out experience;
  - weighting dreams toward productions absent from the corpus.
- **Selection.** The full stream will give the ranker about 40 labelled programs per solved task. Compare
  `--rank learned` against prior ranking on EVAL_B only.
- **Experience budget.** At 5k the stream solves 10/64. At 20k it would solve about 20%. A larger acquisition budget
  than evaluation budget is legitimate and gives more learning signal.
- **The DSL ceiling is the binding limit** for Copy, Count and Order. Learned abstractions can only shorten programs
  the DSL can already express.
- I tuned nothing on EVAL_C or VAL_*. VAL_* were never run, and the driver refuses them.

Reproduce from `swm/experiments/swm3/hybrid/`:

```
python ws_run.py stream --run smoke --n 64 --budget 5000 --sleep-every 8 --ckpts 0,16,64
python ws_run.py eval --run smoke --ckpts 0,16,64 --splits EVAL_B,EVAL_C --budgets 5000
python ws_run.py eval --run smoke --ckpts 64 --budgets 5000 --prior-only    # likewise --no-recognition, --rank learned, --random-rank
python ws_run.py eval --run smoke --ckpts 0,64 --budgets 20000
python ws_run.py coverage --n 200 --budget 30000
```

Use `/home/user/carc/venv/bin/python` (numpy only). Alternative support sets are converted once by
`ws_convert_alt.py` (needs pandas/pyarrow) from `ConceptARC-100-8.parquet` to
`/home/user/carc/ca100/ws_alt_supports.json`, for EXPERIENCE and TARGET_STREAM tasks only: 1,411 tasks, 9,877 sets.
