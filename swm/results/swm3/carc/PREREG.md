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

---

# Round 2 (2026-12-14): suite + counterexample-guided derivation + ensemble, proposer `claude-haiku-5-5`

Written before any paid call of this round. Learner: `swm2.carc.ensemble.EnsembleCarcLearner` (suite per task =
bought pairs + confirmed input/output pairs + answers judged wrong; K=3 programs derived in independent conversations,
each repaired against the failing suite cases shown as cell diffs; at least 2 consistent programs that all agree ->
submit, a split -> buy ONE example and re-filter; a wrong answer -> negative constraint + one example + repair; a
reply cut at its token limit is repeated once with reasoning off; nothing unverified is stored: a fallback-solved
task gets a post-hoc derivation against its suite or is marked unsolved; helper library as before). Prompts state
only the interface; stores start empty. Settings, all runs: 12 model calls per instance (the per-instance cap; the
USD cap of a run is set high enough not to bind and a run that reaches it is reported as cut), 2 examples for a new
task, at most 5 bought per instance, 16,000 output tokens per call (reasoning included), model default effort.
**The slice is not fresh**: `arc2-smoke` seed 0, first 30 stream rounds, is the slice of the shake-down above, whose
per-instance rows were read when this learner was designed (no task content is in the code or prompts; the design
answers the failure modes listed in RESULTS.md). The smoke held-out test (8 tasks) was also run once before.
Development before the runs: fake-model plumbing, and live probes on stream positions 0-2 only (pass / fail, token
counts and latency are read, no grid or program), at most 0.30 USD.
Runs (one each, seed 0): `e30_ours` (stateful) and `e30_reset` (the same learner, `reset_each`, no learning calls)
on the 30 rounds; then from `e30_ours`' final state, frozen: `e30_seen_ours` (seen test restricted to the tasks met,
4 instances each) and `e30_ho_ours` (held-out, 8 tasks); and wiped before each instance: `e30_seen_reset`,
`e30_ho_reset`. Reported: budget used, solve rate, the curve by exposure index (first / 2nd-3rd / 4th-6th / 7th+),
purchases and wrong answers per instance, derivation calls and waves, agreement kind of each submission vs its
correctness, replies cut / forced, USD. Reading rules: one run per cell, differences are descriptions. "Stateful
clearly ahead" = budget used on exposures 2+ at least 10 points below the reset on the same instances; "solves most
first exposures" = at least 3 of the 4 tasks solved at first exposure by the stateful learner. Only if both hold is
a cost estimate for the full `arc2` seed-0 run produced (and nothing launched). Held-out with vs without the library
= `e30_ho_ours` vs `e30_ho_reset` (budget used, solved, derivation calls); with 8 tasks only a floor / non-floor
reading, and "no gain" is reported as such. If code is changed after rows of a run are seen, the pre-change run stays
in the table and the change is stated. Seeds 1-2 and the non-smoke blocks stay sealed. Anthropic budget of the round:
10 USD; no DeepSeek spend.

**Amendment, 2026-12-14, after the two development probes and before any measurement run.** Probes (reset arm,
stream positions 0-2, counts only): `dev_e3` (K=3, agree 2, 12 calls; by mistake 8,000 tokens per call) 2 of 3
solved, 0.07 USD; `dev_e3b` (K=5, agree 3, 24 calls, 16,000 tokens, effort `high` after a dry wave) 2 of 3 solved,
0.24 USD, of which 0.21 on the one unsolved instance (4 high-effort waves, no consistent program). One attempt
between them died at start-up (memory watchdog: the first read of the 143 MB cost ledger in five threads at once;
fixed by reading it once before the threads; watchdog limit of this driver 500 -> 900 MB), no model call. Settings of
the measurement runs, replacing those above: K=5 programs per task, at least 3 consistent programs that agree, 20
model calls per instance, 16,000 tokens per call, NO effort escalation (it multiplied the cost by ten on the hard
instance and solved nothing more there; the code path stays, off), up to 10 calls for a post-hoc derivation. Run caps
2.00 / 2.50 USD (streams) and 1.00-1.50 (tests). Everything else as written above.

**Post-hoc variant, written 2026-12-14 after the rows of all six `e30_*` runs were read, before it is run.** In
`e30_ours` 13 of the 82 budget units went to examples bought because the stored members split, in 5 instances whose
final answer was right in every case. Variant `e31_ours`: the same stream, stateful, with `--split-rule majority`
(more than half of at least 3 live members agree -> submit their answer; otherwise buy as before); nothing else
changed. It is a second sample on a slice already seen, chosen after seeing the data: reported beside `e30_ours`,
which stays the pre-registered result. One run; run-to-run variation of the stream is not measured.

---

# Round 3 (2026-12-14): escalated derivation (Haiku ensemble, `claude-opus-5-5` for the tasks it cannot derive)

Written before any paid call of this round, after all rows of round 2 were read (the limit there was derivation:
one stream task and 6 of 8 held-out tasks never got a consistent program). **Same slice again** (`arc2-smoke` seed 0,
first 30 rounds; held-out 8): seen three times now; one run per cell; differences are descriptions.
Mechanism (code written after the round-2 rows): everything as in `e30_ours` (K=5 Haiku programs, 3 must agree,
20 Haiku calls per instance, split -> buy). Trigger, mechanical: when 2 waves of the Haiku ensemble in an instance
(10 calls) have left NO suite-consistent program, the task's derivation in that instance goes to `claude-opus-5-5`:
one conversation, at most 3 replies of at most 12,000 tokens, same prompt, same suite, repaired from the same cell
diffs, verified by the same sandbox runs; Haiku continues with its remaining calls only if Opus fails too. A
consistent Opus program counts as agreement on its own, is submitted, and is stored as a member like any other
(nothing unverified is stored); on a return it is re-run at no model cost. A task is escalated in at most 2
instances of a stream. No server-side model fallback; a refusal is retried with the same request. When the Opus cap of
a run is reached, escalation stops for the rest of that run and the run is reported as such.
Runs: (a) `x30_ours` stream, stateful (Opus cap 1.50 USD) vs `e30_ours` (17.1% / 90%) and `e30_reset`; (b) from its
final state, frozen: `x30_seen_ours` (Opus cap 1.00; vs 5.5% / 100%) and `x30_ho_ours` (Opus cap 2.50; vs 78.1% /
2 of 8); (c) reference `o8_ho_reset`: the held-out 8, learner wiped before each, Opus as the ONLY proposer, one
program (K=1), at most 4 replies of 12,000 tokens per instance, cap 2.00. Reported: budget used, solved, curve by
exposure, tasks escalated and whether they then have a program (the stream's program-less task in particular),
Opus calls and USD, total USD per instance, held-out tasks with a consistent program. Then a revised cost estimate
for full `arc2` seed 0 with escalation; nothing launched. Budget of the round: 10 USD Anthropic, Opus at most 7.

---

# Round 4 (2026-12-14): full `arc2` seed 0 -- Haiku ensemble + Opus escalation, one run

Written before any paid call of this round. The user gave the go-ahead for seed 0 of `arc2` (its whole task block is
opened by this; seeds 1-2 stay sealed and the driver refuses them).

**Code added before the run (after all round-3 rows were read; unit test `tests/swm2/carc/test_escalation.py`, real
sandbox, scripted proposers; NOT re-run on the smoke slice).** Two further mechanical escalation triggers, within one
instance, next to the first ("2 Haiku waves with no suite-consistent program"): (2) `wrong_consistent`: 2 answers
submitted from suite-consistent programs have been judged wrong (both are negative constraints by then; one example
is bought after each, as before) -> the strong proposer takes the derivation; (3) `split`: the live members still
disagree after 2 examples bought for their split -> escalate instead of buying a third. In all three the strong
proposer has one conversation of at most 3 replies of 12,000 tokens on the same suite; its consistent program
decides (also against a split of Haiku members), is stored, and is re-run on returns. Without a strong proposer
(the reset reference) nothing changes. A task is escalated in at most 2 instances of the stream. Also: frozen tests
can run in parts (`--offset/--limit`; instances of a frozen test are independent). No other change; no code change
after launch.

**Runs (one each).** `f200_ours`: stream, 200 instances, stateful, Haiku 5.5 (K=5, 3 agree, 20 calls per instance,
16,000 tokens) + Opus 5.5 escalation. From its final state, frozen: seen test (100) as `f200_seen_p0..p3` and
held-out test (100) as `f200_ho_p0..p3`, 25 instances each in schedule order. Reference: `f200_reset`: the same
learner, `reset_each`, Haiku only, NO escalation, stream only. No Opus-only arm. Caps are per instance (20 Haiku
calls, 3 Opus replies); the USD caps of the runs are safety limits not meant to bind, and a run that reaches one is
reported as such (a stream stops at a whole round; when the Opus cap of a run is reached escalation stops for the
rest of that run). Budget 32 USD. Held-out stop rule: after each part the held-out spend so far is projected to 100
instances; if the projection passes 24 USD, the test stops after the largest number of whole parts that fits, decided
from spend alone, and the result is reported for those instances (the first 25 / 50 / 75 in schedule order). API
failures and watchdog exits are resumed in place; nothing is re-run.

**Read-outs.** Budget used and solve rate on stream, seen, held-out; curve by exposure index; tasks escalated, by
trigger, and whether they then have a program; programs stored, zero-cost re-uses; Haiku and Opus calls and USD,
USD per instance; the reset reference on the stream. All of it twice: all tasks, and without the tasks of the smoke
slice (the 8 stream tasks of `arc2-smoke` seed 0 and its 8 held-out tasks, which were run three times in
development; 4 of the 8 stream tasks were actually met there). Reported next to the published seed-0 records of the
track (program library 14.3% / 91% stream, 2.8% / 99% seen, 76.8% / 30% held-out; demo cache 43.4% / 71%; stateless
floor 62.5% / 61%).
**Not comparable / not claimed.** The published runs use one mid-priced model (Kimi K3.1 Pro) throughout; ours uses a
small model plus a frontier model on escalation. Our model calls do not go through the benchmark's tracking proxy, so
this is not a leaderboard entry. One seed, one run: no intervals. The design was developed on the smoke slice of this
same seed.
