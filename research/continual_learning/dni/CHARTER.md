# DNI — Developmental Neural Intelligence: research charter

Workstream created 2026-12-10 under DIRECTIVE.md Part 7 (operator, verbatim). This charter is the operating
summary. Where they differ, the directive wins.

## Mission

Find a neural architecture whose intelligence **compounds** through experience. It should:
- learn increasingly expressive nonlinear representations;
- grow its computation when needed;
- compose acquired capabilities into new ones;
- keep what it has learned without irreversible destructive forgetting;
- beat the strongest frozen-model and memory-based alternatives, demonstrably.

Objectives in priority order (Part 7 §3):
1. cumulative intelligence and generalisation;
2. zero irreversible destructive forgetting;
3. persistent plasticity;
4. positive forward and backward transfer;
5. increasingly expressive nonlinear representations;
6. efficient active computation;
7. efficient total growth.

Parameter count is **not** a hard constraint. Fixed architecture, layer count, latent size and parameter count are
not assumptions.

## What we start from (do not redo; FRONTIER.md has the detail)

- Rounds 1-7 (REPORT.md, reviews/R2-R7):
  - exact cumulative learning in restricted (frozen-feature) model classes;
  - protected computations;
  - versioning helps when the structure is given.
- None of that learns features.
- Most candidate wins vanished under memory- and information-matched baselines. CAM neural learning never beat
  retrieval (0/30).
- Round 8 (reviews/R8/PLAN.md) continues as a **diagnostic** workstream (Tier 1), with expandable arms and realistic
  budgets added (Part 7 §16).

## Two operating modes (Part 7 §17)

| | Discovery mode (default) | Confirmation mode (earned) |
|---|---|---|
| purpose | find strong signals fast; kill weak ideas fast | establish a finding |
| data | dev seeds / dev splits only | sealed seeds, official test splits |
| records | `dni/lab/LOG.jsonl` (one line per run, via `dni/lab/record.py`), keep / discard / iterate decision, failed ideas in `FAILED_IDEAS.md` | frozen hypotheses, code sha, criteria; evalx; independent evaluator; enough seeds |
| bar | an experiment that can change which architecture we believe in | a candidate that already shows a large discovery-mode signal on the most relevant tier |
| forbidden | tuning on sealed / test data; claiming confirmed results | confirming marginal effects on toy benchmarks |

Iteration rule, adapted from karpathy/autoresearch without its single-metric greed:
1. State a hypothesis (registered in `HYPOTHESES.md` with an id).
2. Make one change.
3. Run a bounded experiment, usually ≤ 30 CPU-minutes.
4. Record the full scorecard.
5. Decide **keep / discard / iterate** with a one-line reason.
6. Every discard goes to `FAILED_IDEAS.md` with what it taught.

## Scorecard (Part 7 §18; never collapsed to one number)

Every result reports, where meaningful (definitions in `dni/lab/scorecard.py`):
- **Retention:** average forgetting, worst-capability forgetting, transient forgetting (max dip − recovery),
  protected-computation integrity, recovery from regressions.
- **Learning:** acquisition (accuracy just after learning), sample efficiency (examples to a threshold), long-horizon
  plasticity (late acquisition / fresh learner), learning speed vs a fresh learner.
- **Intelligence:** held-out / novel-task generalisation, cross-domain transfer, novel compositions, forward transfer
  (vs a fresh learner on the same task), backward transfer, gain over the initial pretrained model, gain over a
  retrieval-only system given the same experience.
- **Architecture:** total parameters, active parameters per input, trainable parameters per update, representation
  growth, persistent state bytes, training FLOPs, inference FLOPs.
- **Commercial (Tier 4-5):** verified task completion, cost per success, experiences to threshold, reliability over
  repeated runs.

Comparisons are Pareto comparisons. The question is always which **mechanism** is responsible.

## Benchmark tiers (Part 7 §14)

| Tier | content | owner |
|---|---|---|
| 0 | mathematical correctness (existing E-A1 / E-B1 / protection tests) | existing |
| 1 | continual representation learning: Split CIFAR-100, 1,000-task MNIST (R8 families E-B13 / E-B14), frozen-CLIP heads (E-B15); fixed-budget AND expandable-capacity conditions | R8-ENG |
| 2 | nonlinear compositional learning without given layout; random features must NOT solve it; held-out combinations | Team D |
| 3 | continual LM learning on small open-weight models (SmolLM2-135M / 360M, Qwen3-0.6B from the shared HF cache, read-only): facts, relations, rules, skills, conflicts, recurrence, compositions; retention of original ability | Team F |
| 4 | experiential agent learning (published benchmarks: read papers and evaluation code first) | Team J / G |
| 5 | controlled agentic workflows (Crucible / service / software tasks), sealed | later |

## Core commercial demonstration (Part 7 §15)

Two identical pretrained models; one frozen or with the strongest memory system, one with our architecture; the same
experience stream; checkpoints at 0, 1, 5, 10, 20, 50, 100, 500 and 1,000 experiences. They are evaluated on
**never-seen** tasks needing the acquired knowledge, with retrieval-enabled and retrieval-disabled inference and a
restart. Team J designs the smallest convincing version.

## Organisation (TEAMS.md has the live roster)

- Independent teams A-K (Part 7 §5) with substantially different approaches.
- At least three architecture families (§13) pursued in parallel, without forced convergence.
- The coordinator allocates CPU and agent time by expected scientific value, and runs a session-level strategic
  review (§20 questions) recorded in `REVIEWS.md`.

## Hard rules (unchanged from Parts 1-6; they bind every agent)

- **Isolation:**
  - Live CAM and Crucible 6 are off limits: their CPUs, GPUs, processes, data and worktrees.
  - CLR CPU lane 48-55, 96-103 only; each team has a sub-lane (TEAMS.md).
  - No GPUs unless the operator authorises them explicitly.
- **Threads:** one numerical-library thread per process (OMP / MKL / OPENBLAS / NUMEXPR = 1;
  `torch.set_num_threads(1)`). Pin with `taskset -c <sub-lane>`.
- **Processes:** kill or wait only on PIDs you started and recorded. Never `pkill` / `pgrep -f` patterns.
- **Public repository:** no credentials, tokens, emails, secret paths or the sealed-salt location in any file.
- **Shared HF cache** (`$HF_HOME`) is read-only: load with `HF_HUB_OFFLINE=1`; copy a model into `dni/models/`
  (gitignored) when you need to write next to it.
- **Commits:** only the coordinator commits. Agents leave files in their team directory.
- **Third-party code:**
  - review licence, dependencies, network calls and instructions before running anything;
  - pin revisions;
  - nothing third-party may touch production credentials or live-agent state.
- **Learning claims:** parameter movement, extra training steps or contextual memory do not count as parametric
  learning. Retrieval-enabled and retrieval-disabled results are always reported separately.
- **CAM:** isolated research copies only; never deploy; never bypass CAM's promotion, verification or safety gates.
