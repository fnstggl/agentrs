# Continual library learner (`swm/src/swm2/cl`): design and the reasons for it

The design follows from `ANALYSIS.md`. Experience must change the computation on a new task, in three places:
- what can be computed without the model (e_S);
- what the model's programs are built from (r_S);
- which consistent hypothesis is chosen (s_S).

It must also do so through a closed loop with credit assignment.

## Persistent state
| object | content | used by |
|---|---|---|
| `Library` (`library.py`) | verified, named functions. *stage* `f(grid, **params) -> grid` with a finite domain per parameter; *helper* `f(grid, ...) -> value`. Entries may call earlier entries (hierarchy). Each keeps origin task, tasks whose solutions used it, times shown, composition-search hits | composition search (stages); the model's namespace and prompt API (all kinds) |
| `Prior` (`learn.py`) | naive-Bayes usefulness of each entry, given fixed structural task tokens (`features.py`: shape relation, colour changes, object counts, what changes) | ordering of the search; choice of the 12 API entries shown |
| episodes | demo-hash → the task's (refactored) program | level A reuse and retention |

## Per task (`agent.py: acquire`; the test outputs are never seen)
0. **Episode.** If the demonstrations are identical to an experienced task's, re-run its program (no model call).
1. **Composition search** (`solve.py: search`).
   - A beam search, sandboxed with its own time limit, over chains of up to 3 library stages, ordered by the prior,
     with every parameter value in each stage's domain.
   - It returns up to 3 consistent chains and records their steps, so the entries used can be credited.
2. **Model** (`solve.py: llm_stage`).
   - Claude Haiku 5.5 writes `transform(grid)`. The prior's top 12 library entries are defined in its namespace and
     listed (signature, doc, parameter domains) in its prompt.
   - Rounds of 2 samples; from round 2, one slot repairs the best near-miss with a diff. Stop at the first round with
     a demonstration-verified program; at most 10 calls.
3. **Predictions.** Up to 3 per test input: distinct outputs of verified programs, ordered by vote. If no program
   is verified, the best near-misses are used.

## After each task (`agent.py: learn`; label-free)
- **Abstraction** (`learn.py: abstract`).
  - One model call refactors the verified program into a short `transform` that calls library functions, plus new
    general functions for concepts the library lacks, written in terms of existing entries where possible.
  - The new functions are admitted only if the refactored program reproduces every demonstration and the original
    program's test outputs.
  - Duplicates are merged by a behaviour signature on fixed probe grids.
- **Credit assignment.** Every entry the solution used, including its dependencies, records the task. Shown
  entries record a showing. The prior observes (task tokens, entries used).
- **Episode.** The refactored program is stored as the task's episode.

## Properties
- **Memoryless control built in.** With an empty library and learning off, the agent is the memoryless baseline:
  same prompt, same budget, same selection.
- **Retention by construction.** Admitted entries are never edited or removed, and episodes keep each task's
  program. Revision changes only ORDERING (the prior), never the code a past solution depends on.
- **Model-free channel.** Library code runs only in the sandbox (`swm2.carc.sandbox.run_programs`; `call_s` is now
  settable, so the search gets its own time limit instead of the 4-second load timer that capped the earlier
  composition search).

## What is deliberately not in the first version (added only if an experiment shows it is the bottleneck)
- Cross-task compression: merging near-duplicate entries into one parameterised entry.
- Learned selection among consistent hypotheses: description length under the library.
- Learned strategy choice: search depth, sample count, when to stop.
- Replay of past failures against the grown library.

## Additions after the DEV experiments (amendments 1–2)
- **v2: typed object rules** (`objrule.py`).
  - One shared interface for all pieces: an object is a list of (row, col, colour); kinds `objects(grid)`,
    `predicate(obj, objs, grid)` and `action(grid, obj, objs)`.
  - Two generic combinators: `apply_rule` (apply an action to each object with a predicate) and `select_crop` (crop
    the one object with a predicate).
  - Three generic segmenters are architecture, present at zero experience.
  - The abstraction prompt asks for predicates and actions as SEPARATE general pieces.
  - A model-free search over segmenter × predicate (and its negation) × action, and over crops, recombines pieces
    learned from different tasks. A $0 test shows a predicate from task A and an action from task B solving a new
    task C with no model call.
- **Relevance gate** (`solve.ground`, cfg `api_gate="ground"`).
  - A stage is shown only if it moves every demo toward its output constructively: it creates a correct
    non-background cell, or reproduces the demo.
  - Other entries are shown only if used by ≥2 tasks and above the median prior.
  - With nothing qualifying, the prompt is the memoryless one.
- **Learned trust in zero-call solutions** (`agent._trusted`, `calibrate`; cfg `trust="calibrated"`).
  - A consolidation replay re-solves each experienced task with that task's own entries removed, and counts
    agreement with its stored verified program.
  - Zero-call solutions are accepted alone only if all their parts have ≥2 agreements; otherwise they are one
    candidate next to the model's.
  - Reason: a growing library alone multiplies chance-consistent compositions.
- **v3: worked-example bank** (cfg `examples=3`).
  - The agent keeps its own solved tasks (one demo + the verified program).
  - Before the first call it retrieves the 3 structurally nearest: a z-scored cosine over generic "what changes"
    descriptors (`features.struct_vec`).
- **Online, batched learning** (`learn_batch`). Abstraction calls run in parallel against library copies; the new
  entries are merged in task order.
- **Tried and dropped (exploratory):**
  - extended thinking disabled: much lower accuracy, and one request refused by a classifier;
  - low thinking effort: 30% cheaper, but lower accuracy, except on familiar concepts with experience.
