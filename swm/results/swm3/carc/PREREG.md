# Continual-ARC shake-down: ds-flash + SWM stores (skills, knowledge) vs the same learner reset

Written 2026-12-13 before the shake-down runs below. Benchmark: github.com/unifyai/continual-arc at commit `1abf1eb`
(Apache-2.0, arXiv 2611.14505), unmodified, inside the Colima VM (`experiments/swm3/carc/setup_vm.sh`, `vm.sh`,
`run.py`). Adapter: `src/swm2/carc` at the commit that contains this file. This is a shake-down of the adapter, not a
result: one seed, a cut stream, no intervals.

## What was looked at before this file (development)
- Fake-model plumbing runs (no model, no cost).
- One live instance (stream position 0 of `arc2-smoke` seed 0), and one-shot probes of the model's reasoning settings
  on positions 0, 1 and 3 (6 calls; only pass / fail and token counts were read, no grid or program). They showed
  that ds-flash with reasoning spends 11k-16k+ reasoning tokens per call and is cut off at a 16k cap, and that
  ds-flash without reasoning is wrong one-shot on all three. Hence the call plan below. Development spend: $0.06.
- No prompt was written from task content: the prompts state only the interface (grids of integers 0-9, example
  pairs, `transform(grid)`); the stores start empty.

## Design
Schedule: `arc2-smoke`, seed 0, the first 30 rounds of its stream (`Schedule.first_rounds(30)`; 4 tasks, met 6, 6, 15 and 2 times;
the smoke tasks are 8 of the 25 tasks of `arc2` seed 0's own block, so no sealed block is touched;
seeds 1-2 are refused by the driver).

| run | learner | schedule |
|---|---|---|
| `s30_ours` | `SWMCarcLearner`, stateful | the cut stream |
| `s30_reset` | the same learner, same settings, no knowledge-consolidation call (it would be wiped) | the same stream with `reset_each()` (the benchmark's reset reference) |
| `s30_seen_ours` | final state of `s30_ours`, frozen | the seen test of `arc2-smoke` seed 0, restricted to the tasks the cut stream met (4 instances each), one round |
| `s30_ho_ours` | final state of `s30_ours`, frozen | the held-out test of `arc2-smoke` seed 0 (8 tasks, their own pairs), one round |
| `s30_ho_reset` | the same learner wiped before each | the same held-out test, width 1 |

Settings, all runs: model `ds-flash` for every call; per instance at most 6 model calls in the order `fffTff`
(f = reasoning off, at most 6,000 tokens; T = reasoning on, at most 28,000 tokens); 2 examples bought for a new
task, at most 4 per instance; consolidation call (ours only): reasoning on, at most 8,000 tokens. Generated programs
run only in the namespace sandbox. Ledger caps per run: 0.40 / 0.55 / 0.10 / 0.15 / 0.15 USD (total DeepSeek cap for
this work: 1.50). A run that reaches its cap stops at the last whole round and is reported as cut.
Not run: the repository's own program-library baseline (`BareProgramLibraryLearner`). It needs the baselines' proxy
and sandbox stack and a second full set of derivations on a budget that does not hold it.

## Measures
Per run: budget used (100 x mean charge / 16; lower is better), solve rate, examples bought and wrong answers per
instance, model calls, USD. Stream: the same by exposure index (first / 2nd-3rd / 4th-6th / 7th+) and by third of
the stream, ours vs reset on the same instances; skills stored, re-applied (tries / hits / misses), repaired;
helpers and concepts admitted. Tests: budget used and solve rate, ours vs reset.

## Reading rules (fixed now)
- 30 instances of 4 tasks, one run: a difference is a description, not a significance claim.
- "Recurring tasks get cheaper" is supported if ours' budget used on exposures 2+ is below both its own first
  exposures and the reset's on the same instances. The reset has no such trend by construction.
- "ds-flash is capable enough on arc2 for a full run" needs the reset to solve a non-trivial share of FIRST
  exposures (at least 2 of the 4 tasks met), because the library can only re-apply what the model once derived. If
  the reset's stream solve rate is below 20%, the answer is no at these settings.
- Held-out: 8 instances; only a floor / non-floor reading. No claim about generalisation from this.
