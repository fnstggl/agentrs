# swm3/arch: fast evaluation loop and architecture changes on `deepseek-flash` (2026-12-13)

Executor and learner `deepseek-flash` everywhere (executor thinking off unless stated, learner thinking on). Code:
`src/swm2/clb/` (switches in `arch=`; with no switch the system is the CL-Bench round-6 one), `experiments/swm3/arch/`.
Pre-registration of the confirmation: `PREREG.md`. Count-only summaries: `dev_bsm.json`, `dev_db.json`,
`dev_drift.json`, `confirm.json`. Traces are git-ignored.

## 1. The fast loop
| piece | what it does | wall-clock |
|---|---|---|
| `replay.py --dry` | recorded run replayed through the real adapter code, no model call: when sessions would run, material size | 1 s for 40 instances |
| `replay.py` | same with the real learner (no executor calls): sessions, tokens, cost, coverage of identifiers later instances used, contradicted entries | 7-11 min for 40 database instances (39 / 19 sessions, other jobs running) |
| `check.sh <arm> db` | an arm on the 10 hold-out database questions (21-30), 3 repetitions concurrently, cached per arm | 3.5-7 min |
| `check.sh <arm> drift` | 5 + 5 hold-out questions around a migration of our own design (not the benchmark's), 4 runs concurrently | 4-7 min |
| `check.sh <arm> bsm` | 36 scans in each of 3 generated worlds with their own channel grids, concurrently | 11-18 min (2 min for the plain arm); the reasoning learner is the time |
| `compare.py` | pairs cached arms run by run: learning curve mean ± spread, paired difference, sessions, cost | 1 s |
The database checks answer in minutes; the spectrum check does not reach "minutes" with a learner session every 2 scans.

## 2. Changes tried (dev fixtures; mean reward, difference to the current system on the same fixtures)
| change (switch) | task | runs | reward | vs current | learner sessions / run | cost / instance | verdict |
|---|---|---|---|---|---|---|---|
| current system | spectrum | 3 x 36 | 0.467 ± 0.084 | | 17 | $0.0033 | (plain: 0.344) |
| system-kept statistics per recurring thing (`evidence`) | spectrum | 3 x 36 | 0.487 | +0.020 (3/3 worlds, s.e. 0.006) | 17, 18 of 51 empty | $0.0046 | small; a third of its sessions were lost (below) |
| + executor reasoning | spectrum | 3 x 36 | 0.509 | +0.043 (2/3) | 17 | $0.0073 | not separated from noise |
| + standing result, first wording (`standing`) | spectrum | 3 x 36 | 0.483 | +0.017 (1/3) | 17, 23 of 51 empty | $0.0043 | slower early, higher late (last block 0.61 vs 0.49) |
| + standing result, second wording + learner reply room (`budget`) | spectrum | 3 x 36 | 0.531 ± 0.069 | **+0.065 (3/3, s.e. 0.006)** | 17, none empty | $0.0068 | best on dev; taken to the confirmation, where it FAILED (section 3) |
| current system | database | 6 x 10 | 0.649 ± 0.083 (48/60 right) | | 9 | $0.0031 | |
| executor reasoning (`thinking on`) | database | 6 x 10 | 0.719 ± 0.030 (55/60) | +0.070 (3/6, s.e. 0.036) | 9 | $0.0040 | not confirmed: -0.033 on the migration fixture (4 runs) |
| graded-use counts + open questions (`support,open`) | database | 3 x 10 | 0.673 | +0.029 (s.e. 0.062) | 9 | $0.0040 | not distinguishable |
| the two together | database / migration | 3 x 10 / 4 x 10 | 0.718 / 0.658 | +0.073 (3/3) / +0.038 (2/4) | 9 | $0.0043 | positive in both, within noise |
| reviewed final result, up to 2 checks (`review`) | database | 3 x 10 | 0.556 | -0.089 (0/3) | 9 | $0.0059 | dropped: checks nearly every result, +1.5 queries |
| `support,open,review`, one selective check | database / migration | 3 x 10 / 4 x 10 | 0.520 / 0.610 | -0.124 (0/3) / -0.010 | 9 | $0.0057 | dropped |
| surprise trigger + dedup + reply room, executor reasoning (`trigger,dedup,budget`) | database | 3 x 10 | 0.771 ± 0.065 (28/30) | +0.127 vs current (3/3), +0.051 vs reasoning alone | 8.7 | $0.0036 | best database arm; components not separated; no session saved online |
| surprise trigger + dedup, OFFLINE replay of the recorded 40-instance run | database | 1 | (no reward) | coverage 0.937 vs 0.889 | 19 vs 39 (-51%), learner cost -44% | | call reduction shown offline only |

Learning curves, spectrum dev (reward by blocks of 6 scans, mean ± spread over the 3 worlds): current 0.37±0.10,
0.46±0.10, 0.47±0.11, 0.49±0.09, 0.51±0.07, 0.49±0.06; `evidence,standing,budget` 0.41±0.10, 0.51±0.13, 0.55±0.08,
0.56±0.05, 0.57±0.06, 0.58±0.05. Database dev (blocks of 2 questions): current 0.49±0.24, 0.47±0.13, 0.59±0.22,
0.77±0.17, 0.92±0.02; executor reasoning 0.58±0.09, 0.49±0.12, 0.73±0.13, 0.87±0.03, 0.92±0.02; trigger arm 0.51±0.24,
0.74±0.24, 0.83±0.03, 0.86±0.02, 0.91±0.02.

Findings from reading the runs:
- **Lost learner sessions.** A reasoning learner whose reasoning used the whole 8000-token reply limit returned
  nothing and the session ended silently: 18 of 51 sessions in the `evidence` arm and 23 of 51 in the first `standing`
  arm (1 of 51 in the current system, whose sessions are lighter). `budget` (16000 tokens, one retry at double after
  an empty reply) removed it: 0 of 51.
- **Online, the surprise trigger saved nothing**: the executor reported a memory gap in 22 of the 26 sessions, so
  nearly every request triggered a session. The mechanical signals alone (rejected result, failed action, change,
  unusual effort, sparse periodic pass) give the -51% of the offline replay.
- **Database errors** on the dev questions are the same three questions in every arm (a unit trap answered after one
  query, corrupted timestamps read as data errors, a flag encoded differently in look-alike tables); the first two
  questions cost 6-10 queries in every arm. On our migration fixture the current system already recovers; the losses
  after the change are those same questions.

## 3. Confirmation (pre-registered): `blind_spectrum_monitoring`, default schedule, permutation 3, one run per arm
| | mean reward | scans 1-30 | 31-60 | 61-90 | learner sessions (empty) | cost / scan (executor + learner) | wall |
|---|---|---|---|---|---|---|---|
| pre: current system | **0.466** | 0.337 | 0.543 | 0.518 | 44 (0) | $0.0046 ($0.0010 + $0.0036) | 25 min |
| new: `evidence,standing,budget` | 0.405 | 0.369 | 0.376 | 0.469 | 44 (0) | $0.0063 ($0.0018 + $0.0045) | 35 min |
Blocks of ten: pre 0.26 0.35 0.40 0.48 0.58 0.57 0.59 0.52 0.44; new 0.30 0.39 0.42 0.38 0.36 0.39 0.44 0.46 0.51.
new - pre = **-0.061** (paired s.e. 0.012). By the rule fixed in advance: **not improved; worse by more than the 0.05
threshold.** The dev result (+0.065) did not transfer. Plain `deepseek-flash` scored 0.220 and the current system 0.369
in the canonical order (CL-Bench track), so the current system varies by 0.10 between two orders; one run per arm.
No plain-Opus number exists for this task.

Why, from the run (looked at after the result): the new arm reported about 30 transmitters per scan in stages 2-3
(the corpus has 13); its standing result kept every narrow one-off sighting ("never drop one for silence") and those
cover the narrow free gaps the score is computed on (free spectrum wrongly reported as occupied: 15-19 MHz of 33,
against 11-17 for pre). Over 90 scans false detections pile up; in the 36-scan dev worlds they did not yet.
The system-kept evidence in the same memory was right: 15 entities had recorded occurrences, among them all 13
channels of the corpus with median centres within about 1 MHz. A report assembled mechanically from those entities
(median centre and width, at least 2 occurrences) would have scored 0.79 on the task's metric at the end of the run
(0.76 with no threshold, 0.69 with at least 5) -- computed afterwards from the README's channel grid, not run, not
tuned. So the stores learned the structure and the loss is in the hand-off from stores to answer.

## 4. Where this stands against plain Opus
Database (reference 0.555, canonical order, different questions on dev): `deepseek-flash` + the current stores scored
0.680 on the default schedule in the CL-Bench track's run, and 0.65-0.77 on the dev questions here. None of my changes
was run on the default database schedule. Spectrum: no Opus reference; the current stores more than double plain
`deepseek-flash`.

## 5. Not verified
- No change is confirmed to improve reward. The one confirmation was negative for the arm that looked best on dev.
- The 0.79 for an evidence-built report is an after-the-fact calculation on one run, using the published grid.
- Database arms: 3-6 repetitions of the same 10 questions; only the review's harm is outside the noise. Executor
  reasoning has opposite signs on the two database fixtures. The components of the trigger arm are not separated.
- `budget` was only run together with the second standing wording, so their contributions are not separated.
- The surprise trigger was not run online on the spectrum task or on a 40-instance stream; the -51% is offline.
- The spectrum dev worlds share the benchmark's noise settings and lifecycle (their grids differ); I read the task
  README, which describes the benchmark's grid and an ideal learner, before writing the `evidence` instructions.
- Sales prediction was not touched. Unit tests cover the switches with a scripted model only.

## Cost
DeepSeek $6.95 of the $8.00 allowed (run ids `arch_*`): spectrum dev $3.63, database dev $1.27, migration dev
$0.85, offline replay $0.22, confirmation $0.98 (stopped and superseded runs included in their task). No Anthropic call.

# Round 2 (2026-12-13): answer-assembly skill and entity-keyed checks, on `claude-haiku-5-5`

Executor and learner `claude-haiku-5-5`. Pre-registration: the "Round 2" part of `PREREG.md`. Summaries:
`r2_dev_*.json`, `r2_confirm_*.json`. The learner's reply room (round 1's `budget`) is on for every arm.

## What was built
- **Assembler skill** (`arch=evidence,assemble`; `src/swm2/clb/assembler.py`). The system keeps the evidence (occurrences
  and values per MAP entity, recorded by the learner with `observe`). The learner installs a small Python program
  (`assembler_set`) that maps `{evidence, current request}` to the reply. It runs only in the sandbox
  (`swm2.sandbox`: own namespaces, no network, limits); if the sandbox is not available nothing runs. A version is
  activated only if, on the current evidence and each of the last four requests, it runs, is deterministic and its
  output validates against the reply schema; the learner is shown how stable the output is between recent requests
  and how much of the newest request it reflects (diagnostics, not gates). Versions are kept with their use
  (accepted / deviated, the executor's stated reasons, graded outcomes where feedback exists, run failures). Before
  every request the active version's output is shown to the executor, which submits it with `"assembled": "accept"`
  (the system fills in the fields, nothing is copied by the model) or replies itself with a reason.
- **Checks** (`arch=checks`): the learner writes properties keyed to MAP entities (`check_set`); a check is appended to
  the result of the first action of a request that names one of its entities. No extra model call, no forced action.
- **Profile gate** (`arch=profile`): a final result resting on an entity no request has used before is sent back once
  for a value profile. Tried in two forms, dropped (below).
- Informed by having read the spectrum README: keeping per-thing running statistics and promoting what recurs (the
  README sketches such a learner). Prompts and code name no spectrum concept, grid, width or threshold; every
  threshold is chosen by the learner inside its program (the programs I read used "at least 2 occurrences, or
  matched by the current request" and medians).

## Dev (same fixtures as round 1; 3 repetitions, 4 on the migration fixture)
| arm | task | reward | vs current (Haiku) | note |
|---|---|---|---|---|
| current | spectrum 3 x 36 | 0.486 ± 0.112 | | blocks of 6: 0.36 0.45 0.47 0.51 0.53 0.59 |
| `evidence,assemble`, first run | spectrum | 0.543 | +0.057 (3/3, s.e. 0.008) | an assembler was installed in only 1 of 3 worlds: mostly the effect of `evidence` |
| `evidence,assemble` with the install nudge | spectrum | 0.510 ± 0.096 | +0.024 (3/3, s.e. 0.010) | installed in 3/3 by scan 4-8, accepted in 15-22 of 36 scans; blocks: 0.37 0.44 0.47 0.55 0.61 0.62 |
| current | database 3 x 10 / migration 4 x 10 | 0.642 / 0.743 | | |
| `checks` + field-level profile gate | database / migration | 0.682 / 0.635 | +0.040 / -0.108 | the gate fired in nearly every request |
| `checks` + entity-level profile gate | database / migration | 0.647 / 0.662 | +0.004 / -0.082 | still fired in about half of the requests |
| `checks` alone | database / migration | 0.709 / 0.675 | +0.067 (2/3) / -0.068 (1/4) | within noise, opposite signs |
Wall-clock per check on Haiku: spectrum 7-10 min, database 3.5-5.5 min, migration 4.5-8 min. The shared VM held only
3-4 of my runs at a time (other tracks used 1.6 GB); one batch of nine concurrent runs was stopped by the memory
watchdog and repeated.

## Confirmation 1: `blind_spectrum_monitoring`, default 90 scans, permutations 5 and 6, two runs per arm
| | mean | run p5 | run p6 | scans 1-30 | 31-60 | 61-90 | cost / scan |
|---|---|---|---|---|---|---|---|
| current system | 0.320 | 0.336 | 0.305 | 0.275 | 0.320 | 0.366 | $0.0024 |
| `evidence,assemble` | **0.485** | 0.516 | 0.454 | 0.347 | 0.542 | 0.567 | $0.0039 |
Blocks of ten (mean of the two runs ± spread): current 0.24±0.02 0.28±0.02 0.31±0.03 0.31±0.01 0.31±0.00 0.34±0.04
0.34±0.09 0.36±0.08 0.39±0.07; new 0.28±0.01 0.35±0.07 0.40±0.01 0.52±0.06 0.55±0.03 0.56±0.05 0.52±0.08 0.58±0.13
0.60±0.13. new - current: +0.181 and +0.149, pooled **+0.165** (paired s.e. 0.008). By the rule fixed in advance:
**improved** (>= +0.05, both pairs positive). The assembler was installed by scan 5 and 7, 2 and 3 versions, accepted
unchanged in 51 and 56 of 90 scans; the learner recorded about 250 occurrences per run; no session wrote nothing, no
refusal. The new arm reported 14-17 transmitters per scan in the last stage (the corpus has 13), the current system
7-9. Still short of what the evidence could give (round 1's calculation: 0.79): the assembled reply was not the
one submitted in about 40% of the scans (the first scans before a program existed included), and run p6 fell back in the last stage (0.55 -> 0.49). No plain-Opus number exists for this task in the
CL-Bench track's RESULTS.

## Confirmation 2: `database_exploration`, default 40 instances, permutations 6 and 7, two runs per arm
| | mean | run p6 | run p7 | stage 1 | stage 2 | correct | queries / question | cost / instance | vs plain Opus 0.555 | vs best Haiku run 0.713 |
|---|---|---|---|---|---|---|---|---|---|---|
| current system | 0.677 | 0.703 | 0.650 | 0.777 | 0.577 | 60/80 | 1.6 | $0.0040 | +0.122 | -0.036 |
| `checks` | 0.663 | 0.635 | 0.692 | 0.643 | 0.683 | 59/80 | 1.7 | $0.0046 | +0.108 | -0.050 |
Blocks of five: current 0.77 0.61 0.81 0.92 | 0.36 0.75 0.56 0.64; new 0.45 0.42 0.88 0.83 | 0.43 0.83 0.65 0.83.
new - current: -0.068 and +0.042, pooled -0.013 (paired by question, s.e. 0.043): **not distinguishable**, as
expected from dev. 3 checks were written per run and shown in 30 and 16 of 40 requests. The pattern inside the runs
(new lower in the first ten instances, higher after the migration: stage 2 0.68 vs 0.58) is two runs per arm and
was not predicted. Both arms are above plain Opus's 0.555 (other order, one run) and below the best earlier Haiku
run.

## Reading
- The assembler is the first skill in this track that carries score: the same model with the same evidence
  mechanism scored 0.405 in round 1 when the learner wrote the answer as prose, and here the program-built reply
  lifts the current system by 0.165 on two unseen orders. (Round 1 was `deepseek-flash`, so that comparison is across
  models; the within-round comparison is the confirmation above.)
- Entity-keyed checks as built do not move the database score, and anything that forces an action (review, profile
  gate) costs more than it recovers. The three recurring error classes are not fixed.

## Not verified (round 2)
- The spectrum arm bundles `evidence` and the assembler; on dev the run WITHOUT an installed assembler scored higher
  (0.543 vs 0.510), so how much of the +0.165 is the program rather than the statistics is not separated on the
  90-scan schedule. An `evidence`-only arm on the default schedule would settle it.
- The validation gates never had to reject a harmful-but-valid program; rejections seen were crashes. Self-consistency
  is shown to the learner, not enforced. The per-version outcome record was exercised only by the unit test (the
  spectrum task gives no feedback).
- Two runs per arm; the database result cannot tell -0.07 from +0.04.
- The assembler was not tried on the database or sales tasks (their answers are not a function of accumulated
  evidence in the form the system keeps).
- No Opus reference for the spectrum task; all database references are in other orders.

## Cost, round 2
Anthropic $4.54 of $12.00 (run ids `arch_*`, Haiku only): dev about $2.7 including the batch the memory watchdog
stopped, spectrum confirmation $1.14, database confirmation $0.68. No DeepSeek call.

# Round 3 (2026-12-13): is it the program or the statistics; sales; change recovery (`claude-haiku-5-5`)

Pre-registration: the "Round 3" part of `PREREG.md`. Summaries: `r3_*.json`.

## 1. Program minus statistics (spectrum, default 90 scans, permutations 5 and 6)
`evidence` alone (system-kept statistics per recurring thing, no assembler program), two runs, paired with the
round-2 runs of the same permutations.

| | mean | p5 | p6 | scans 1-30 | 31-60 | 61-90 | transmitters reported, last stage | cost / scan |
|---|---|---|---|---|---|---|---|---|
| current system | 0.320 | 0.336 | 0.305 | 0.275 | 0.320 | 0.366 | 7-9 | $0.0024 |
| `evidence` | **0.522** | 0.513 | 0.530 | 0.322 | 0.539 | 0.705 | 12-14 | $0.0042 |
| `evidence,assemble` | 0.485 | 0.516 | 0.454 | 0.347 | 0.542 | 0.567 | 14-17 | $0.0039 |
Blocks of ten: `evidence` p5 0.22 0.31 0.38 0.42 0.52 0.60 0.66 0.72 0.79, p6 0.26 0.35 0.41 0.51 0.58 0.61 0.66 0.67
0.72; `evidence,assemble` p5 0.29 0.41 0.41 0.47 0.53 0.59 0.58 0.67 0.70, p6 0.27 0.30 0.40 0.56 0.58 0.52 0.46 0.49
0.51; current p5 0.22 0.27 0.29 0.31 0.31 0.36 0.41 0.42 0.44, p6 0.25 0.29 0.33 0.32 0.31 0.31 0.29 0.31 0.34.

- **Program minus statistics: -0.037** (pairs +0.003 and -0.076; paired s.e. 0.010). In the last stage -0.138.
  **The learned program adds no score over the statistics; it costs some.** By the wording fixed in advance (under
  0.05) the whole-run difference is "not distinguishable"; the last-stage difference is not small.
- **Statistics minus current system: +0.202** (pairs +0.178 and +0.225; s.e. 0.011); +0.339 in the last stage. The
  round-2 gain was the system-kept evidence, not the skill.
- With statistics alone the curve keeps rising through all three stages (0.72-0.79 in the last block, where the
  current system is at 0.34-0.44): the plateau of the earlier rounds is gone on this task.
- The `evidence` runs were made a few hours after the runs they are paired with, with the round-3 code; nothing on
  the `evidence` path changed in between. Two runs per arm.

## 2. Assembler on `sales_prediction`: built, not measurable on Haiku today
Built: where the agent works by running commands, the active program is run by the system as the first action of a
request in the task's own container (no model call; the program may read the workspace files), its printed JSON
becomes the default final result (`"assembled": "accept"` at the final prompt). A new version is on probation: a
failed first run withdraws it and brings back the earlier version with the best recorded outcomes. Every graded
outcome is recorded per version; a version whose mean outcome falls more than 0.03 below an earlier version's (or,
with no earlier version, below the agent's own recent results after two uses) is rolled back, and the learner is
told. Unit-tested with the real sandbox (`test_assembler_flags_contradiction_and_rolls_back`).
Measured: nothing. Haiku declined the FIRST request of every attempt (`reasoning_extraction`; the task's reply format
asks for a "thought"): assembler arm 3 runs x 8 attempts on the default schedule and 3 attempts on a generated
world, and one stores-only run x 3 attempts with the unchanged round-2 prompt -- every attempt, 4 requests each
(the in-run retries), none billed. The stores-only prompt is the one that ran in the CL-Bench track's rounds 3-4, so
this is the classifier today, not the assembler wording. No rewording, no fallback model; DeepSeek was not allowed
this round. So: no reward curve, no acceptance count, no rollback observed on this task.

## 3. Change recovery (`arch=recover`)
Built: on a change notice (or a verified piece failing, or an error that names an entity earlier requests used) map,
knowledge and check entries are quarantined; the first request after it carries a two-step plan derived from the
quarantined entries (re-list all entities with their fields; profile the fields those entries talk about) and a
final result is sent back until both steps were taken; the learner then rebuilds the map and settles each quarantined
fact against the profile.

Dev (our migration fixture, 4 runs of 5 + 5 questions): post-change 0.650 vs 0.620 for the current system, pre-change
0.72 vs 0.87. By half: fixture x post-change 0.873 vs 0.807 (pre-change of the current system 0.86: within 0.05, the
target); fixture y 0.427 vs 0.433 (its post-change questions are the three the system misses without any change).

Confirmation, `database_exploration` default, permutations 8 and 9, two runs per arm:
| | mean | p8 | p9 | stage 1 | stage 2 | stage 2 by run | instances 21-25 | correct (stage 2) | queries / question |
|---|---|---|---|---|---|---|---|---|---|
| current system | **0.735** | 0.758 | 0.712 | 0.742 | **0.728** | 0.773, 0.683 | 0.71, 0.72 | 66/80 (32/40) | 1.6 |
| `recover` | 0.639 | 0.607 | 0.672 | 0.727 | 0.552 | 0.507, 0.597 | 0.37, 0.72 | 57/80 (24/40) | 1.7 |
Blocks of five: current p8 0.68 0.72 0.68 0.89 | 0.71 0.71 0.93 0.75, p9 0.87 0.68 0.51 0.91 | 0.72 0.73 0.55 0.73;
`recover` p8 0.68 0.53 0.88 0.73 | 0.37 0.37 0.73 0.55, p9 0.87 0.68 0.55 0.89 | 0.72 0.56 0.55 0.56.
new - current: whole run -0.096 (s.e. 0.036); stage 1 -0.015; **stage 2 -0.177** (pairs -0.267 and -0.087; s.e.
0.056). By the rule fixed in advance: **not recovered; the routine makes stage 2 worse in both pairs. Dropped.**
What the runs show: the recovery request itself took 6 and 4 actions (current: 4 and 3); after it 7-10 entries were
still quarantined at the start of the next requests (current system: 5-6 stale map entries) and wrong answers still
came after 2-4 queries (9 and 7 wrong in stage 2, against 3 and 5). Why the rebuild left more unsettled was not
investigated. In these two orders the current system does not lose anything at the migration on Haiku (stage 2 0.728
vs stage 1 0.742); the stage-2 weakness was an order/run effect in round 2 (0.577) and a `deepseek-flash` effect.
Against plain Opus (0.555, other order): current system +0.18 here; best Haiku run so far is now 0.758 (p8).

## 4. Housekeeping
`propose` now warns the learner when a program's output contains none of the numbers the newest request showed, and
when its output moves by more than half between recent requests on the same evidence (shown at activation and kept
in the learner's material; not a gate). Rollback on a worse graded outcome and withdrawal after a failed run are
implemented and tested (15 adapter tests pass). Neither warning nor rollback occurred in a measured run.

## What is kept
- `evidence` (system-kept statistics per recurring thing): keep; +0.20 on the spectrum default schedule, two unseen
  orders. This is the result of the three rounds.
- The assembler: not kept as a default. On the one task where it could be measured it adds nothing over the
  statistics. The container mode, records and rollback stay in the code behind `assemble`, unmeasured.
- `recover`, `checks`, `profile`, `review`, `standing`: off. Learner reply room: on.

## Not verified (round 3)
- Why the program loses to the executor reading the same statistics (candidates: the executor deviated from or
  preferred the program in the wrong scans; the programs' inclusion rule; run p6 only) -- not analysed.
- Anything about the assembler with graded feedback (sales): not run.
- `recover` after its entity trigger was narrowed was not re-run on dev; its failure in the confirmation was on
  notice-triggered changes, which that edit does not touch.
- Two runs per arm everywhere; database runs differ by 0.05-0.10 between orders.

## Cost, round 3
Anthropic $1.61 of $12.00 (Haiku; refused requests were not billed): `evidence` runs $0.75, recovery dev $0.18,
recovery confirmation $0.68. Track total on Anthropic $6.15. No DeepSeek call.

# Round 4 (2026-12-13): the small model (`deepseek-flash`, executor thinking off, learner thinking on)

Pre-registration: the "Round 4" part of `PREREG.md`. Summaries: `r4_*.json`. No refusals on either task.

## 1. Does the statistics gain transfer? Spectrum, default 90 scans, permutations 5 and 6, one run per arm per order
| | mean | p5 | p6 | scans 1-30 | 31-60 | 61-90 | cost / scan |
|---|---|---|---|---|---|---|---|
| current system, ds-flash | 0.396 | 0.402 | 0.390 | 0.350 | 0.474 | 0.365 | $0.0043 |
| `evidence`, ds-flash | 0.416 | 0.343 | 0.489 | 0.388 | 0.419 | 0.442 | $0.0061 |
| current system, Haiku (rounds 2-3) | 0.320 | 0.336 | 0.305 | 0.275 | 0.320 | 0.366 | $0.0024 |
| `evidence`, Haiku (round 3) | 0.522 | 0.513 | 0.530 | 0.322 | 0.539 | 0.705 | $0.0042 |
Blocks of ten, ds-flash: current p5 0.28 0.38 0.41 0.44 0.42 0.42 0.42 0.42 0.42, p6 0.28 0.34 0.40 0.47 0.53 0.56 0.35
0.29 0.30; `evidence` p5 0.32 0.42 0.43 0.39 0.30 0.31 0.30 0.31 0.31, p6 0.28 0.44 0.44 0.49 0.51 0.52 0.58 0.58 0.57.
`evidence` - current: -0.059 (p5) and +0.099 (p6), pooled **+0.020** (paired s.e. 0.011). By the rule fixed in
advance (>= +0.05, both pairs positive): **the gain does not transfer to `deepseek-flash`.** One order looks like the
Haiku result (rising through all stages to 0.58), the other falls after scan 30 and stays at 0.31. Both ds-flash
learners recorded evidence (15 and 17 entities with occurrences at the end; no empty session); why the p5 run's
reports got worse after scan 30 was not analysed. The current system on ds-flash (0.40) is above the same system on
Haiku (0.32) in these orders and close to the CL-Bench track's 0.37.

## 2. Assembler with graded feedback: `sales_prediction`, default 12 instances
Runs completed: assembler arm 3, stores-only arm 2 (the budget did not allow the third; one assembler run was lost
to a bug of mine, below).

| run | mean | 1-4 | 5-8 | 9-12 | program ran in | steps (7-12) | executor input tokens (7-12) | cost |
|---|---|---|---|---|---|---|---|---|
| S p1 | 0.796 | 0.69 | 0.85 | 0.85 | - | 6.1 (3.3) | 55k (26k) | $0.12 |
| S p2 | 0.628 | 0.64 | 0.63 | 0.62 | - | 6.3 (4.2) | 67k (42k) | $0.13 |
| A p1 (program never executed: bug) | 0.844 | 0.69 | 0.91 | 0.93 | 0 valid | 7.3 (7.2) | 83k (96k) | $0.25 |
| A p2 | 0.818 | 0.70 | 0.86 | 0.89 | 4 of 12 | 9.2 (8.5) | 106k (104k) | $0.22 |
| A p3 | 0.801 | 0.79 | 0.67 | 0.94 | 10 of 12 | 5.7 (3.8) | 51k (28k) | $0.20 |
Per instance: S p1 .58 .53 .85 .81 .84 .86 .84 .86 .84 .86 .86 .82; S p2 .57 .67 .67 .64 .65 .61 .63 .63 .62 .61 .61
.62; A p1 .59 .56 .87 .74 .83 .93 .95 .95 .94 .93 .96 .89; A p2 .57 .51 .93 .81 .77 .77 .95 .95 .93 .93 .72 .98; A p3
.58 .85 .86 .85 .83 .00 .93 .94 .93 .94 .94 .95. References (CL-Bench track, other code version): S 0.819 (3 runs),
plain 0.713, Haiku + stores + code skill 0.850.

- Reward: the two valid assembler runs average 0.809, my two S runs 0.712 (difference +0.097, s.e. over the 12
  instance means 0.046); against the earlier S reference of 0.819 the difference is -0.01. One of my S runs is
  unusually low (0.63, flat). **Not distinguishable.** In instances 7-12 every assembler-arm run is at 0.92-0.94
  against 0.85 (S p1) and 0.62 (S p2) -- including A p1, where no program ran, so that is not evidence for the
  program.
- **Accepted unchanged, by the system's measure: 0 of 36.** The learner's programs printed a reply for the command
  step (and wrote the forecasts to a file) instead of the final predictions object, so `"assembled": "accept"` never
  applied at the final prompt. In A p3 the executor then read the file and typed the program's forecasts into the
  final reply itself (its stated plan in the 8 instances from 5 on; I read two of them) -- and in instance 6 it
  submitted an empty list (reward 0), the lost-answer failure the accept path was meant to remove.
- Versions: A p2 installed 2 (the first ran in instances 3-5, the second failed its first run and was withdrawn; no
  program afterwards); A p3 installed 6 (one withdrawn on probation; version 6 ran in instances 7-12). Three or
  more programs per run were refused for size (6000, then 10000 characters) or malformed arguments.
- **Rollbacks: 0, and none could have happened**: outcomes are recorded per version only when its output is
  accepted, and none was. The feedback-driven keep-best logic is still exercised only by the unit test.
- Effort: where the program ran through (A p3, instances 7-12) the request took 3.8 steps and 28k input tokens,
  the same as S p1 at that point (3.3 steps, 26k); A p2 was more expensive than S throughout.
- Bug in the first assembler run: the system put the program into the longest string field of the action, which
  was the reasoning field; the environment executed the placeholder text and every version was withdrawn. Fixed
  (the field the environment executes is chosen by name, test added) before A p2 and A p3. Also found: in command
  environments the program is additionally tried in the host-side sandbox at the start of each request (it fails
  there for lack of the files; harmless, but it logs a failure). Not fixed.

## 3. Why the program lost to the executor reading the same statistics (spectrum p6, Haiku; from the traces, not run)
Last stage of the two round-2/3 runs on permutation 6 (categories computed afterwards against the README's grid):

| | reward | entries not matching any channel, per scan | channels missing, per scan | free spectrum wrongly reported occupied |
|---|---|---|---|---|
| `evidence` (executor composes the report) | 0.685 | 0.2 | 0.2 | 7.3 MHz |
| `evidence,assemble` | 0.485 | 3.2 | 0.7 | 12.2 MHz |
Both memories held the same picture (16 and 19 entities with at least two occurrences). The executor's reports in
the `evidence` run were, by the end, exactly the 13 channels. The program's output had three kinds of entry the
executor would not have written: (a) every entity with at least 2 recorded occurrences -- after 80 scans a false
detection that happened to fall near an earlier one has 2 occurrences too, and the executor, shown "seen in 2 of 80
requests" next to "seen in 20 of 80", left those out; (b) every peak of the current scan that matched no entity,
i.e. that scan's false detections, reported with their raw values; (c) raw current values where its matching
tolerance missed. The rule "n >= 2" was written at scan 6 and kept at scan 48, when the second version was
installed: a constant that fit the evidence when it was chosen and stopped fitting as the stream grew. The executor
re-judges at every request with the counts in front of it. Where the executor deviated from the program it did
slightly better (0.52 against 0.47 for accepted scans), but it accepted the program in 21 of the 30 scans.
What this implies:
- A skill should OWN the answer only for the part of the mapping that does not depend on how much evidence there
  is: matching, typical values, formatting, bookkeeping. On this task those were already carried by the system-kept
  statistics, which is why adding the program added nothing.
- Any inclusion or threshold judgement grows stale as evidence accumulates. A program may own it only if the
  threshold is a function of the evidence (a rate against opportunities, not a count) AND the validation can see
  when it stops fitting; mine told the learner to do the former and enforced neither. Otherwise the skill should
  INFORM: compute the table (per entity: rate, typical values, a suggested in/out) and leave the decision to the
  model that sees the current counts.
- "Accepted unchanged" was the wrong target here: it rewarded handing a judgement to a frozen rule.

## What transfers to `deepseek-flash`
- Not the `evidence` gain as measured (+0.02, one order up, one down). The Haiku result (+0.20) stands for Haiku.
- The stores as they are: ds-flash + current stores 0.40 on spectrum (plain 0.22), 0.71-0.80 on sales in my runs
  (reference 0.82, plain 0.71), 0.68 on the database task (CL-Bench track; plain Opus 0.555).
- The assembler: not shown to help on either model.

## Not verified (round 4)
- One run per arm per order on spectrum; the two orders disagree in sign, so "+0.02" is a mean of -0.06 and +0.10,
  not a measured small effect.
- Sales: 2 valid assembler runs against 2 stores-only runs that differ by 0.17 from each other; the per-version
  outcome record and the rollback never operated in a measured run; no run in which the program's output was
  submitted by the system.
- The analysis in section 3 is one pair of runs, with categories assigned after the fact from the published grid.

## Cost, round 4
DeepSeek $2.77 of the $3.00 cap: spectrum $1.86, sales $0.91 (five runs). No Anthropic call. A per-run cap applies to
the executor's and the learner's client separately, so a run can spend up to twice its `cap_usd`; the caps were
sized with that in mind after the first sales pair showed it, and no run reached a cap.

# Round 5 (2026-12-13): compute-and-present, the ds-flash collapse, a guard (`claude-haiku-5-5`; no DeepSeek call)

Pre-registration: the "Round 5" part of `PREREG.md`. Summary: `r5_dev_guard.json`; the presenter numbers are below.

## 1. Compute-and-present (`evidence,present`) against `evidence` alone: spectrum, default scans 1-60, three orders
The learner installs a presenter program; before each request the system runs it in the sandbox, checks its table
against the record (a row for every entity with occurrences; count, last sighting, opportunities and typical values
must agree with the recorded evidence) and shows the table in place of the raw per-entity statistics. No threshold
lives in the program; a table that drops an entity is refused.

| order | `evidence` 1-60 | `present` 1-60 | present - evidence (paired s.e.) | scans 31-60: evidence / present | executor input tokens per scan: evidence / present |
|---|---|---|---|---|---|
| p5 | 0.478 | 0.454 | -0.025 (0.008) | 0.614 / 0.595 | 9.6k / 8.6k (-11%) |
| p6 | 0.430 | 0.375 | -0.055 (0.011) | 0.545 / 0.438 | 9.3k / 8.1k (-13%) |
| p7 | 0.459 | 0.443 | -0.016 (0.008) | 0.557 / 0.537 | 9.5k / 9.2k (-3%) |
| pooled | 0.456 | 0.424 | **-0.032 (0.005)** | 0.572 / 0.523 | -9% |
Blocks of ten: `evidence` p5 0.25 0.36 0.42 0.54 0.65 0.65, p6 0.26 0.31 0.37 0.49 0.58 0.57, p7 0.28 0.36 0.45 0.53 0.59
0.55; `present` p5 0.24 0.31 0.39 0.54 0.61 0.63, p6 0.24 0.30 0.40 0.41 0.44 0.47, p7 0.26 0.36 0.43 0.51 0.53 0.57.
The presenter was installed once per run (by scan 4), shown in 56 of 60 scans, and never failed its check or was
refused. By the rule fixed in advance: not better (all three orders negative), not "cheaper at equal reward" (9%
fewer executor input tokens, under the 10% line; total cost per run about the same, $0.22-0.26 against $0.23):
**no advantage; slightly and consistently worse.** With the raw system statistics the model already decides well;
a learned table on top does not help it. `evidence` alone repeats across the three orders (0.43-0.48 over scans 1-60,
0.55-0.61 over 31-60).

## 2. Why `evidence` fell after scan 30 on `deepseek-flash`, order p5 (from the traces; no new run)
| scans | reward | entries reported | entries matching no channel (MHz covered) | channels missing | free spectrum wrongly reported occupied |
|---|---|---|---|---|---|
| 21-30 | 0.43 | 19.8 | 7.1 (22) | 0.3 | 14.3 MHz |
| 31-40 | 0.39 | 21.9 | 8.9 (30) | 0.0 | 17.5 MHz |
| 41-90 | 0.30-0.31 | 23.0, the same list every scan | 10.1 (35-38) | 0.0-0.1 | 21 MHz of 33 |
- Not the evidence: the record held all 13 channels by scan 30 (nothing missing), with their counts.
- **The learner's rewrite of KNOWLEDGE.** Around scans 33-40 it wrote a "candidate inventory" entry -- a "FIXED UNION
  of 23 slots ... once added they stay forever ... reuse this list verbatim" -- next to entries saying that low
  power is never a reason to drop a peak, that absence is never evidence of departure and that a credible candidate
  is kept rather than dropped. Ten of the 23 were one-off or two-off detections. The prose list overrode the counts.
- The executor (no reasoning) then did what the memory said: the same 23 entries in every scan from 41 on.
- On Haiku the same order rose because the Haiku learner never froze a list; its executor kept deciding from counts.
  This is the round-1 `standing` failure again, produced by the learner on its own initiative.
Generic changes that would prevent it: (a) system counts outrank learner prose where they disagree, and the memory
says so next to the entity (implemented, section 3); (b) a write guard: a KNOWLEDGE entry that enumerates MAP
entities as things to report is checked against the record at write time, and entities whose rate is far below
what recurs are named back to the learner (not implemented); (c) a regression guard after each learner session:
re-answer the last k requests from the new stores and from the previous ones and keep the previous stores when the
new answers lean more on low-rate entities (no feedback) or score worse (with feedback) -- this costs k executor
calls per session and was not built.

## 3. Guard (`evidence,guard`): counts outrank prose
The system appends to an entity's statistics that it is "far below what recurs here" when its rate is under a fifth
of the median rate of the entities seen three times or more (computed from the run's own data; needs three such
entities and five requests since first sighting); the executor is told that the counts decide where KNOWLEDGE
disagrees; the learner is told not to write keep-forever lists.
Dev worlds, Haiku, 3 x 36 scans: `evidence` 0.539 (0.453, 0.548, 0.615); `evidence,guard` 0.514 (0.417, 0.504, 0.619);
difference -0.025 (per world -0.035, -0.044, +0.004; s.e. 0.007). Blocks of six: 0.37 0.44 0.50 0.55 0.65 0.72 against
0.38 0.43 0.49 0.55 0.60 0.63. By the rule fixed in advance this is "no harm" (above -0.03), but it is lower in two
of three worlds and in the last two blocks; in 36 scans the label also marks real things that are still rare.
**Not adopted.** It could not be exercised where it matters: the collapse needs a learner that freezes a list, which
Haiku did not do, and `deepseek-flash` could not be run this round.

## 4. Fixes
- Command environments: the system records the fields of the reply that completes a request and shows them to the
  learner; a program whose printed object lacks them fails its probation with that reason, so an installed program's
  output is one the accept path can submit.
- The host-side sandbox attempt is no longer made in command environments (it logged a false failure per request).
Both are covered by unit tests only (17 adapter tests pass); no sales run this round (Haiku refuses that task).

## What is kept after five rounds
- `evidence` (system-kept statistics per recurring thing) and the learner's reply room. Haiku: +0.20 on the default
  spectrum schedule, repeated here on three orders' first 60 scans. `deepseek-flash`: not shown (+0.02, orders
  disagree), and section 2 says why one order failed.
- Not kept: assembler (owning the answer), presenter (informing it), guard as built, recover, checks, profile,
  review, standing, trigger.

## Not verified (round 5)
- One run per arm per order; the presenter's loss is small but has the same sign in all three orders.
- The guard against the failure it was designed for (a learner that freezes a list): untested.
- The command-environment fixes in a real run.
- Section 2 is one run read after the fact, with categories assigned from the published grid.

## Cost, round 5
Anthropic $2.63 of $10.00 (Haiku): the six spectrum runs $1.42 plus $0.28 for a first batch that the VM's memory
watchdog stopped (another track was using 1.8 GB); guard check $0.93 ($0.73 for the six reported runs, the rest
restarted attempts). No DeepSeek call.

# Round 6 (2026-12-13): Opus as the learner only; system authority over learner prose (Haiku executor; no DeepSeek)

Pre-registration: the "Round 6" part of `PREREG.md`. Summary: `r6_dev_authority.json`.

## 1. Strong learner, small executor: `claude-opus-5-5` learner (sparse), `claude-haiku-5-5` executor
The Opus learner ran sparsely (a session per 5 instances on the database task, per 10 scans on spectrum) because a
session after every instance would cost about as much per instance as plain Opus. The Haiku-learner runs it is
compared with (reused) had a session per instance / per 2 scans: strength and frequency are confounded by design.

Database, default 40 instances, current system:
| order | learner Haiku (39 sessions) | learner Opus (7 sessions) | difference | stage 1: Haiku / Opus | stage 2: Haiku / Opus | queries per question: Haiku / Opus |
|---|---|---|---|---|---|---|
| p8 | 0.758 | 0.658 | -0.100 | 0.743 / 0.653 | 0.773 / 0.663 | 1.6 / 2.1 |
| p9 | 0.712 | 0.657 | -0.055 | 0.740 / 0.723 | 0.683 / 0.590 | 1.6 / 2.0 |
| pooled | 0.735 | 0.658 | **-0.078** (paired by question, s.e. 0.038) | 0.742 / 0.688 | 0.728 / 0.627 | |
Blocks of five, Opus learner: p8 0.43 0.72 0.72 0.75 | 0.49 0.55 0.76 0.85; p9 0.59 0.67 0.71 0.93 | 0.55 0.71 0.56 0.55.
Cost per instance: Haiku learner $0.0041 ($0.0019 executor + $0.0022 learner); Opus learner **$0.0315** ($0.0017 +
$0.0299); plain Opus $0.078. So 40% of plain Opus -- under the half I set, not "far below" -- and 7.7 times the
all-Haiku system, for a lower reward. Both remain above plain Opus's 0.555 (another order).
Wrong answers by class (keyword classification of the question; both orders together): price / unit 9 (Haiku
learner) and 11 (Opus learner); timestamps 1 and 5; encoded flag 1 and 0; other 3 and 4; total 14 and 20. The Opus
learner DID write the trap knowledge (one entry lists which price field is dollars, which is integer cents and which
is incomplete, with confirmed conversions; the timestamp encodings per table; the text against integer flags), and
the price questions were still missed as often. The recurring errors are not a gap a stronger learner fills; and
with a session only every fifth instance the executor works four instances in five on older memory (2.0-2.1 queries
per question against 1.6).

Spectrum, default scans 1-60, `evidence`:
| order | learner Haiku (30 sessions) | learner Opus (6 sessions) | difference (paired s.e.) | scans 31-60: Haiku / Opus |
|---|---|---|---|---|
| p5 | 0.478 | 0.498 | +0.020 (0.010) | 0.614 / 0.635 |
| p6 | 0.430 | 0.515 | +0.084 (0.012) | 0.545 / 0.686 |
| p7 | 0.459 | 0.434 | -0.025 (0.007) | 0.557 / 0.525 |
| pooled | 0.456 | 0.482 | **+0.026 (0.007)** | 0.572 / 0.615 |
Blocks of ten, Opus learner: p5 0.22 0.40 0.46 0.49 0.68 0.74; p6 0.22 0.37 0.44 0.60 0.72 0.74; p7 0.22 0.39 0.41 0.50
0.53 0.54 (Haiku learner: p5 0.25 0.36 0.42 0.54 0.65 0.65; p6 0.26 0.31 0.37 0.49 0.58 0.57; p7 0.28 0.36 0.45 0.53 0.59
0.55). Cost per scan: $0.0039 with the Haiku learner, **$0.031** with the Opus learner ($0.0015 executor + $0.029
learner). By the rule fixed in advance: not better (one order negative, pooled under +0.05). Two orders reach 0.74
in the last block with six learner sessions, so a sparse strong learner can match or pass a frequent weak one here,
at eight times the cost. No plain-Opus reference exists for this task.

**Reading:** the frontier model as a sparse teacher is not a win as configured. On the database task it lowers reward
and multiplies cost by eight; on spectrum it gains +0.03 at eight times the cost.

## 2. System authority over learner prose (`evidence,authority`)
Built: (a) at write time, a KNOWLEDGE entry or note that names three or more things whose recorded rate is far below
what recurs (under a fifth of the median rate of the entities seen three times or more) is sent back once with the
counts and the reason; a rewrite, or the same text again, is then written; (b) every KNOWLEDGE entry and note is
rendered with the system's current counts for the entities it mentions, by name or by a value that falls inside the
recorded range of exactly one entity, LOW where far below; (c) the executor is told that the record decides where
the two disagree.
Unit test (`test_system_record_has_authority_over_a_frozen_list`): a scripted learner tries to write "FIXED UNION ...
once added they stay forever" over four recurring things and three one-offs -- refused with the counts; a rewrite
listing only what recurs is written and shown with its record; a text describing the one-offs as doubtful is
written on the second attempt and shown with three LOW marks; a note with the frozen list is refused too.
Dev worlds, Haiku, 3 x 36 scans: `evidence` 0.539 (0.453, 0.548, 0.615); `evidence,authority` 0.520 (0.414, 0.498,
0.648); difference -0.019 (per world -0.038, -0.050, +0.033; s.e. 0.007); blocks of six 0.36 0.44 0.50 0.52 0.61 0.69
against 0.37 0.44 0.50 0.55 0.65 0.72. By the rule fixed in advance this is NOT "no harm": two worlds are lower by
more than 0.03. **Not adopted on Haiku.** Like the round-5 guard it marks things as LOW that are real but still rare
in a 36-scan stream, and Haiku does not produce the failure it prevents.
The confirmation that matters -- `deepseek-flash`, permutation 5, where the collapse happened (0.343 with `evidence`,
0.402 current) -- was not run (no DeepSeek budget). Command, about $0.55 (the cap applies to the executor's and the
learner's client separately):
`ARM_MODEL=ds CAP=0.45 experiments/swm3/arch/arm.sh d7auth "blind_spectrum_monitoring --schedule default" "5" "evidence,authority" --system.code-skills off --system.block 2`
then `python3 experiments/swm3/arch/compare.py --block 10 d4bsmpre d4bsmev d7auth`. Add `"5 6"` for both orders
(about $1.10); p6 is the order where `evidence` rose on that model and shows whether the check costs anything there.

## What is kept after six rounds
`evidence` and the learner's reply room, with a Haiku learner after every block. Not kept: Opus as sparse learner,
authority and guard as built, and everything dropped earlier.

## Not verified (round 6)
- One run per order; learner strength and session frequency were not separated (an Opus learner at the Haiku
  frequency was not run: on the database task it would cost about what plain Opus costs).
- The error classes are a keyword classification of the question text, not a reading of each failure.
- The authority check against the collapse it targets (needs `deepseek-flash`).
- Why the first attempt of both database runs ended before completion (both were restarted from the beginning by the
  launcher; I did not keep their logs).

## Cost, round 6
Anthropic $14.06 of $18.00: Opus-learner runs reported here $7.99 (spectrum $5.47, database $2.52 for the two
completed attempts, executor included), attempts that did not complete $5.65 (two spectrum runs stopped by the VM
memory watchdog near their end, $3.46; the first attempts of the two database runs, $2.19), authority check $0.42.
No DeepSeek call.

# Round 7 (2026-12-13): knowledge in the action interface -- learned semantic layer, holds, system-owned entries (`claude-haiku-5-5`; no DeepSeek)

Pre-registration: the two "Round 7" parts of `PREREG.md`. Summaries: `r7_offline_holds.json`, `r7_confirm_db.json`,
`r7_confirm2_db.json`. Code: `src/swm2/clb/semantic.py` (switch `arch=semantic`; `cover` is the post-hoc addition),
hooks in `system.py`, `learner.py`, `stores.py`; `experiments/swm3/arch/offline_holds.py`, `semgap.py`.

**Headline: built and working as a mechanism; no reward gain.** Two pre-registered confirmations (6 runs per arm
each) are "not distinguishable" from the current system (-0.004 and -0.018, 3 of 6 pairs positive both times). The
knowledge-action gap as defined is closed (0 and 3 of 240 requests against 11 and 37 retroactively for the current
system), but the price / unit errors did not drop. The limit moved: the Haiku learner builds only a thin layer
(views used in 13% and 24% of requests), and what it builds passes its probes while still encoding the wrong
reading of the data (results through a view were right 67% and 64% of the time, below the run average).

## 1. What was built
- **Semantic layer.** The learner proposes named views (`view_set`: name, base entity, one SELECT, the full field
  list with "replaces <raw field>" on each normalised field, machine-checkable properties as scalar queries,
  optionally a rejected earlier result it claims to fix) and trap entries (`trap_set`: entity, fields, sentence,
  check). Nothing proposed is shown to the executor. The system verifies each proposal with PROBE QUERIES IT ISSUES
  ITSELF through the task's own query action at the start of a later request (no model call; they count against
  that request like any query -- the adapter still never reads the task's metadata): the view executes; its row
  count equals the base's where it claims one row per row; every listed field exists and a normalised field is not
  NULL everywhere; every stated property returns 1; a claimed fix is replayed (the rejected request's final query
  re-run under the new version must give the value the feedback stated); up to two confirmed final queries through
  the previous version must still give their confirmed values. One batched probe verifies everything pending; when
  it errors, the error's identifier fails the definitions that mention it and the rest is probed again, else one
  by one (at most 3 probes per request). Verified views are prepended as a CTE prelude to every executor query that
  names them (its own CTEs keep precedence); the executor is shown the verified views as the schema, with each
  field's stated unit / format, and the MAP entry of a raw entity that has a view only as "RAW, use the view".
- **Versions, provenance, rollback.** Every version keeps which graded requests went through it and how they were
  graded; a version with at least two rejections whose confirmation rate is below its predecessor's is rolled back
  and the predecessor returns through verification.
- **Holds.** Each executor action is read with a CONSERVATIVE TOKENIZER (comments and string literals removed,
  identifiers compared case-insensitively; no SQL grammar -- "reads entity.field" means both identifiers occur,
  which over-approximates in joins of look-alikes). (a) A query that reads a raw field which a verified view
  replaces, without naming any of its canonical fields, is held once: the message names the field, the view, the
  canonical field and its stated meaning; the same action sent again goes through. (b) A final answer behind which
  stands an entity.field with a verified trap entry that no view resolves is held once the same way. (c) Every
  hold is logged with what followed (changed / kept the raw field / repeated) and the graded result. Nothing else
  triggers a hold.
- **The system owns the entries.** A verified view or trap cannot be deleted by the learner; it is replaced only by
  a version that passes verification, or withdrawn when its probe fails. After a change notice (or an error from
  inside a definition) every verified entry is re-verified by probe before the executor's first call; only what
  fails is withdrawn and shown to the learner with the failing reason. This replaces the dropped recovery routine.
  Limit: KNOWLEDGE and MAP prose is still the learner's; "cannot contradict" is enforced for the structured entries
  only.
- **Abstract interface.** The layer is written against `ActionInterface` (what an action reads; how definitions are
  applied to an action; how a batch of checks becomes one probe action and how its result is read). `SqlInterface`
  is the only implementation. Needed for the other two tasks, not built: `sales_prediction` (shell commands) -- a
  definition would be a wrapper script or loader function in the workspace with the canonical columns, a probe a
  command that runs assertions and prints id/value lines, "reads" a tokenizer over commands and file contents,
  "apply" a prepended import; `blind_spectrum_monitoring` (one structured report, no exploratory action) -- there is
  no action to probe with, so verification could only use the system-kept statistics, and a hold would be a
  post-condition on the report (an entity reported against its recorded rate). 22 adapter tests pass (5 new: tokenizer /
  prelude / probe; verify-hold-protect-reverify end to end on a stand-in SQL environment; fix replay, regression
  refusal and rollback; the `cover` nudge).

## 2. Offline replay (zero model calls; the go/no-go)
55 recorded database runs (1000 requests, 241 wrong answers) against a hand-written reference layer (private, not
read by the system), in two tiers: what probes alone can establish (units, encodings) and what needs graded
feedback (which of two fields is current).
| | wrong answers | hold would fire on the final supporting query: probe tier / with feedback tier | agent's own final query becomes right under canonical fields (lower bound): probe / feedback |
|---|---|---|---|
| all runs | 241 | 109 / 141 | 27 / 47 |
| before the change | 137 | 83 / 83 | 26 / 26 |
| after the change | 104 | 26 / 58 | 1 / 21 |
| current Haiku system, 4 default runs | 34 of 160 | 12 / 21 | 2 / 9 |
The same rule fires on the final query of 305 / 363 of the 759 RIGHT answers: without a layer every use of those
fields is a raw read. Reading at the time: a hold applies to 59% of wrong answers, at least 20% are preventable by
the field alone, worth at most about +0.05 for the current system: go, with a modest expectation.

## 3. Dev (Haiku, 4 repetitions per arm)
| fixture | current | `semantic` | note |
|---|---|---|---|
| hold-out questions | 0.670 (0.46-0.82) | 0.760 (0.63-0.89), then 0.627 (0.52-0.72) after the hold rule was fixed | two sets of four runs of the new arm, opposite signs |
| migration fixture | 0.722 (0.62-0.80) | 0.635 (0.53-0.76) | 0 of 4 pairs higher (one tie) |
In ten-request streams a verified layer existed only from request 4-9 on; the system's probes cost 0.2-0.4 queries
per question. What dev showed is the mechanism: proposals verified or refused with the failing check, views used,
holds fired, views withdrawn by re-verification after the change. No reward conclusion.

## 4. Confirmations: `database_exploration`, default 40 instances, three runs per arm per order
| | first: permutations 10, 11 (`semantic`) | second, post hoc: permutations 12, 13 (`semantic,cover`) |
|---|---|---|
| current system: mean (range over 6 runs) | 0.684 (0.628-0.727) | 0.659 (0.577-0.730) |
| new: mean (range) | 0.680 (0.613-0.745) | 0.641 (0.463-0.753) |
| new - current, pooled (range of pairs; positive pairs) | **-0.004** (-0.113..+0.050; 3 of 6) | **-0.018** (-0.267..+0.145; 3 of 6) |
| stage 1 / stage 2: current | 0.742 / 0.626 | 0.738 / 0.581 |
| stage 1 / stage 2: new | 0.749 / 0.610 | 0.697 / 0.586 |
| correct of 240: current / new | 182 / 182 | 176 / 173 |
| queries per question: current / new (of which system probes) | 1.54 / 1.62 (0.07) | 1.56 / 1.68 (0.08) |
| cost per instance: current / new | $0.0041 / $0.0042 | $0.0042 / $0.0045 |
| knowledge-action gap: current (retroactive) / new (own record) | 11 of 240 (4 wrong) / **0** | 37 of 240 (15 wrong) / **3** (2 wrong) |
| wrong by class, current: price / timestamp / flag / other | 31 / 8 / 3 / 16 | 34 / 9 / 8 / 13 |
| wrong by class, new | 35 / 9 / 7 / 7 | 40 / 9 / 4 / 14 |
| view versions proposed / verified / refused / withdrawn / rolled back | 12 / 7 / 5 / 0 / 0 | 13 / 12 / 1 / 1 / 0 |
| traps verified | 2 | 2 |
| requests answered through a view (right / wrong) | 30 of 240 (20 / 10) | 58 of 240 (37 / 21) |
| holds fired (query / answer); changed / repeated; right / wrong afterwards | 4 (0 / 4); 1 / 3; 2 / 2 | 14 (11 / 3); 8 / 6; 8 / 6 |
By the rules fixed in advance: both **not distinguishable** (inside +-0.10; 3 of 6 pairs positive). "Gap closed"
(at most one request in 40 per run) holds in both. In the second, views served 24% of requests, under the quarter
below which the prereg says the reward comparison says nothing about the layer. Against plain Opus 0.555 (another
order, one run): current +0.13 / +0.10, new +0.12 / +0.09. Against the current system's 0.735 on permutations 8-9:
the current system itself scores 0.684 and 0.659 on these four orders with three runs each, so 0.735 was the upper
end of its spread; single runs of one arm in one order differ by up to 0.15.
Classes are assigned by the benchmark's own tags on the question (first of price, timestamp, flag), not by reading
each failure.

## 5. Reading
- **The gap closes and the errors stay.** With a layer, the executor almost never goes around a verified entry
  (the action was changed after 7 of 11 query holds; 5 of 7 held answers were sent again unchanged). But a
  wrong answer that used to be "raw field read wrongly" becomes "no definition for that field yet" or "definition
  that passes its probes and is still the wrong reading". Probes establish that a view runs, keeps rows and
  satisfies ranges; they cannot establish which of two plausible fields is the one requests mean. That needs graded
  feedback, and the feedback-driven parts (fix replay, rollback) did not operate: 0 rollbacks, and most views were
  verified at the change (request 21) or later.
- **The learner is the bottleneck now.** 12-13 view versions in six 40-request runs; the nudge (`cover`) doubled the
  share of requests served through a view (13% -> 24%) and raised verification success (7 of 12 -> 12 of 13) without
  moving reward.
- The offline replay's lower bound (9 of 34 wrong answers preventable for the current system) was not realised.

## 6. What did not work / was not adopted
- `semantic` and `semantic,cover` as defaults: not adopted (no gain; +0.07 queries per question in probes).
- Dev fixtures of ten requests cannot evaluate this mechanism (the layer exists for the last few requests only).
- First launch of the confirmation with twelve concurrent runs filled the VM root disk (each run copies the 400 MB
  database; earlier runs had left 11 orphaned copies). No model call was made by those attempts. I removed the
  orphaned copies after checking that no process held them and that no benchmark run was active, and ran both
  confirmations in three waves of four -- a deviation from "all twelve together" in the first prereg paragraph.

## 7. Not verified
- Whether a stronger learner would build a layer that pays: not run (Opus learner at this frequency costs about
  what plain Opus costs; see round 6).
- Fix replay, regression refusal and rollback in a live run: unit tests only; whether any `fixes` claim was made
  live was not counted.
- The retroactive gap of the current system depends on which layer the paired new run happened to verify (11 vs 37);
  it is not a property of the current system alone. The new arm's gap is its own record under the tokenizer rule;
  "contradicted" answers (right field, wrong use) are not detectable mechanically and are not in it.
- The hold rule's false-positive rate (a look-alike's field of the same name in one query) was seen on dev and
  narrowed once; not measured.
- Whether the lower reward in stage 1 of the second confirmation (0.697 vs 0.738) is the nudge or run spread.
- `deepseek-flash`: not run (provider cap). Command for a later confirmation, about $1.2 for the six runs of one
  wave pair (caps apply per client):
  `ARM_MODEL=ds CAP=0.50 experiments/swm3/arch/arm.sh d7dbpre "database_exploration --schedule default --run-mode replicate --task.run-index 12" "12" "" --system.code-skills off`
  and the same with prefix `d7dbnew` and arch `"semantic,cover"` (`USE_RUN_INDEX=0` for both; repeat with index 13),
  then `scripts/vm/run.sh python experiments/swm3/arch/semgap.py 'd7dbpre_' 'd7dbnew_'` with the `--questions` and
  `--classes` arguments used above. At most four database runs at a time on the VM disk.
- `src/swm/llm.py` carries an uncommitted edit of `PROVIDER_CAPS` that predates this round; left as found, not
  committed.

## Cost, round 7
Anthropic $4.90 of $15.00 (Haiku; run ids `arch_s7*`, `arch_c7*`, `arch_c8*`): dev $0.83, first confirmation $2.00,
second $2.07. No DeepSeek call.

# Round 8 (2026-12-13/14): the system searches for the reading itself -- batched repair probes, system profile, mis-read record (`claude-haiku-5-5`; no DeepSeek)

Pre-registration: the "Round 8" part of `PREREG.md`. Summaries: `r8_offline_repair.json` (the first, sequential
offline check), `r8_offline_batch.json`, `r8_offline_current.json` (batched, the live code path), `r8_confirm_db.json`,
`r8_confirm_repair.json`. Code: `src/swm2/clb/repair.py` (switches `repair`, `sysprofile`; both need `semantic`),
hooks in `system.py`, `semantic.py`, `stores.py`, `learner.py`; `experiments/swm3/arch/repair_report.py`,
`confirm8.sh`. 23 adapter tests pass (1 new, end to end on a stand-in SQL environment).

**Headline: all seven parts built and working as mechanisms; no reward gain -- "not distinguishable", sign
negative.** Pre-registered confirmation (permutations 14 and 15, three runs per arm per order): current system
0.563 (0.463-0.652), new 0.527 (0.257-0.688), new - current **-0.036** (pairs -0.238..+0.074; 4 of 6 positive).
The confirmation ran on an overloaded VM (other agents' jobs; load average 18-30 on 6 CPUs): 23% of the current
system's queries and 21% of the new arm's hit the environment's 10 s limit (about 4% in round 7), so both arms are about
0.1 below their usual level and the absolute numbers, including the distance to plain Opus, do not compare with
earlier rounds. The paired difference is not a timeout artefact: on the requests in which no query timed out the
current system has 0.644 (188 requests) and the new arm 0.606 (182). The search does what it was built to do --
8 readings adopted in 6 runs, graded results through them 29 confirmed and 6 rejected, 77% of the requests that
went through a view right against 63% overall -- but it explains too few rejections (of 88 wrong answers, 7 by one reading and 5 more
ambiguously) for its price (0.46 probe queries per question, 0.53 with the layer's own).

## 1. What was built (all seven items; generic -- nothing in code or prompts names a benchmark table, field or question)
1. **Batched probes.** After a rejection whose feedback states the right value, ONE probe query at the start of the
   next request runs the rejected request's final query under up to 12 readings (UNION ALL of scalar sub-selects,
   each with its own shadow definition of the entity; the first row is returned packed). Order: look-alike field,
   only-positive rows, look-alike field + rescale, rescale, then non-positive as missing / temporal decodings /
   text literals, larger rescales, look-alike entity, two-edit combinations, numeric literals. A field compared
   for equality with another identifier (a join key) is not rescaled or filtered: such readings made the probe run
   for 30 s on recorded cases. The batch shrinks when the rejected query was slow (5 s budget against the
   environment's 10 s limit, from the query's measured time net of the harness's own). One probe per rejection; no
   second batch (in the sequential check, readings beyond the first 12 added 23 of 448).
2. **Readings as versions, competing readings as hypotheses.** Exactly one reproducing reading (and a stated value
   that is not a whole number under 10) becomes a version of the view `v_<entity>_fix` in the round-7 layer -- the
   entity's fields plus a canonical field for the reading, "replaces" the raw field, provenance = the rejected
   request -- and a system-owned trap entry with the sentence "requests like <request>: ... reproduced with
   <reading>". It is active at once (the probe that found it is its verification), a raw read is then held once
   with a message that names the rejection, graded results through it are recorded, it is withdrawn after two
   rejections that outnumber the confirmations, and after a change it goes through the layer's re-verification.
   Readings that are no field definition (only-positive rows, look-alike entity, literal) get the trap entry
   alone; the trap holds a final answer once unless the request's queries already read the data that way.
   Several reproducing readings are kept as OPEN HYPOTHESES (shown to executor and learner); for every later graded
   request the system records which of them the final query went through (by identifiers and literals) and the
   grade: a confirmed one is adopted, a rejected one eliminated, the last one standing adopted; a hypothesis that
   reproduces a second rejection's stated value is adopted.
3. **Mis-read answers.** A rejection whose stated value stands in the final query's result is not searched; its
   class is recorded (format / rounding, answer not in the result, wrong row, wrong column, wrong cell). A final
   answer is held once when a recorded class is about to recur -- enabled only for "not in result" and "format".
4. **Profile from request 1.** One probe reads the schema (entities, fields, declared types); one probe per up to
   six entities (the touched one and its look-alikes first) profiles a 20 000-row sample: non-null and distinct
   counts, storage types, numeric mean / range / non-positive count, how many values look like ISO dates, other
   text dates, epoch seconds or milliseconds, and the values of fields with at most six. Derived candidates
   (look-alike fields of one entity at different scales or with different values, mixed storage types or time
   encodings, a minority of non-positive values, a field that differs between look-alike entities in scale, type,
   time encoding or value set) are shown as OPEN HYPOTHESES from the first request on. On the benchmark's
   databases: 12 entities, two profile probes per stage, 12 candidates kept (10 shown).
5. **Reading space extended**: temporal decodings (only for fields the profile found time-like), look-alike
   entities united, two-edit combinations (look-alike field or rescale, plus only-positive rows); a two-edit
   reading is dropped when its single-edit part reproduces the value as well.
6. **After a change notice** the layer re-verifies by probe (round 7); the schema is read again and entities are
   re-profiled; open hypotheses of the old schema are closed; a system-made view that fails re-verification has
   its search re-run once against the changed environment (with the unchanged query as a control).
7. **Reporting**: `repair_report.py` (per arm: errors by half, what happened to each wrong answer, repeat rate by
   an offline replay that is the same for both arms, probe counts, the live log) and `semgap.py` (reward, pairs,
   classes, queries, cost, holds).

## 2. Offline, batched (zero model calls; one probe of 12, 10 s limit)
| | all recorded runs (82 runs, 1840 requests) | current system, the 12 runs of the round-7 confirmations (480 requests) |
|---|---|---|
| wrong answers (first / second half) | 443 (208 / 235) | 122 (40 / 82) |
| stated value stood in the final result (mis-read): wrong column / wrong row / not in result / format | 100: 42 / 38 / 13 / 7 | 30: 13 / 14 / 1 / 2 |
| searched with one probe | 343 | 92 |
| exactly one reading reproduces the value | **57 (17%)** | **16 (17%)** |
| several readings reproduce it | 48 | 15 |
| one reading, but a whole number under 10 | 2 | 0 |
| none | 207 | 51 |
| the probe exceeds the time limit | 29 (8%) | 10 (11%) |
| winning kind (unique): field + rescale / field / only-positive / rescale / temporal | 28 / 13 / 9 / 5 / 2 | 11 / 2 / 3 / 0 / 0 |
| probe seconds, median | 0.97 | 0.65 |
| REPEAT RATE: wrong answers with an identified cause that repeat a cause identified earlier in the run | 36 of 207 (17%) | 17 of 61 (28%) |
| "not in result" hold would fire on right / wrong answers | 35 / 10 | 6 / 3 |
| "wrong row" hold: right / wrong; "wrong column": right / wrong | 50 / 6; 247 / 83 | 19 / 3; 97 / 42 |
Reading: one probe of 12 reproduces the stated value for 31% of the searched rejections (the sequential check
needed a median of 7 probes for 34%), but only half of those are a single reading. The ceiling is low: about 1.3
unique repairs and 1.4 repeats per 40-request run of the current system. The mis-read class is a quarter of the
wrong answers and is almost all "the value was in another row or column of the result"; no condition that can be
checked before submission separates those from right answers (the column condition fires on 97 right answers for
42 wrong ones), so the hold is enabled only for the two classes with few false alarms, and those are rare.

## 3. Dev (Haiku, 4 repetitions; ten-request streams, mechanics only)
Hold-out questions 0.663 (0.53-0.80) against the current system's 0.670 in round 7; migration fixture 0.617
(0.55-0.65) against 0.722. All probe kinds ran; after the change notice the schema was re-read and the entities
re-profiled; 8 searches found no reading, 5 mis-reads were recorded, no mis-read hold fired. In ten requests the
probes alone are 0.5-0.9 queries per question. (Run before the join-key rule, the net-time batch size and the
six-entity profile probe; those were not re-run on dev.)

## 4. Confirmation: `database_exploration`, default 40 instances, permutations 14 and 15, three runs per arm per order
| | current system | new (`semantic,repair,sysprofile`) |
|---|---|---|
| reward: mean (range over 6 runs) | 0.563 (0.463-0.652) | 0.527 (0.257-0.688) |
| by order: permutation 14 / 15 | 0.560 / 0.567 | 0.440 / 0.614 |
| new - current: pooled (range of pairs; positive pairs) | | **-0.036** (-0.238..+0.074; 4 of 6) |
| pairs: wave a p14, p15; b p14, p15; c p14, p15 | | +0.051, +0.036; -0.172, +0.031; -0.238, +0.074 |
| stage 1 / stage 2 (requests 1-20 / 21-40) | 0.646 / 0.481 | 0.597 / 0.457 |
| wrong answers of 240: requests 1-20 / 21-40 | 85: 32 / 53 | 88: 34 / 54 |
| wrong by class: price / timestamp / flag / other | 34 / 8 / 11 / 32 | 34 / 14 / 8 / 32 |
| queries per question (of which system probes) | 2.36 (0) | 2.84 (0.53) |
| queries that hit the 10 s limit: the executor's; the system's probes | 130 of 567; - | 132 of 554; 14 of 128 |
| reward on requests without a timed-out query / with one (post hoc) | 0.644 (188) / 0.273 (52) | 0.606 (182) / 0.279 (58) |
| cost per instance | $0.0047 | $0.0054 |
| distance to plain Opus 0.555 (measured on a quiet VM, another order) | +0.008 | -0.028 |
By the rules fixed in advance: **not distinguishable** (inside +-0.10; 4 of 6 pairs positive; pooled sign negative,
carried by order 14 in waves b and c). Wave c ran under the heaviest load (43-53 timed-out queries per run in three
of its four runs; one current-system run died and was restarted from the beginning, as pre-registered).

What the system did with the new arm's 88 wrong answers (its own log; 6 runs):
| | count |
|---|---|
| repaired by search: one reading reproduced the stated value (one probe each) | 7: look-alike field + rescale 4, look-alike field 2, only-positive rows 1 |
| several readings reproduced it (or one, for a small whole number) -> open hypotheses | 5 (then: 1 confirmed by a later graded request and adopted, 1 eliminated, 3 open or stale at the end) |
| mis-read (stated value stood in the final result): wrong row / wrong column / not in result | 11: 7 / 3 / 1 |
| unrepaired: no reading in the space reproduces the value | 55 |
| unrepaired: the probe timed out / failed / the environment changed before the search ran | 5 / 2 / 3 |
| readings adopted (view version or trap entry), of them withdrawn after two graded rejections | 8, 2 |
| graded requests that went through an adopted reading: confirmed / rejected | 29 / 6 |
| requests answered through a view: all / through a system-made view; right / wrong | 64 of 240 / 54; 49 / 15 |
| view versions: made by the system / proposed by the learner and verified (refused) | 8 / 5 (2) |
| holds on a raw read of a field a view replaces: fired; changed / repeated; right / wrong afterwards | 14; 3 / 11; 9 / 5 |
| mis-read holds fired; answer changed / repeated; right / wrong afterwards | 5; 3 / 2; 1 / 4 |
| system probes per run: schema / profile / repair | 2.2 / 4.0 / 12.3 |
| candidates from the profile held at the end of a run (at most 10 shown) | 5.5 |

REPEAT RATE, by the same offline replay for both arms (`r8_confirm_repair.json`: one probe of 12 readings per
searched rejection; run on the loaded VM with a 15 s limit, where 30 probes per arm still ran out of time, so both
rates are censored alike and rest on about 30 identified causes each):
| | current system | new |
|---|---|---|
| wrong answers with an identified cause (mis-read class / reproducing reading) | 33 (17 / 16) | 30 (11 / 19) |
| of them repeats of a cause already identified earlier in the same run | 5 (15%) | 7 (23%) |
Rule "repeats prevented" (new at most half of current, at least 20 causes per arm): **not met**; the target of 0
is not reached and the new arm's rate is not lower. With seven and five repeats this says only that no reduction
is visible; a replay on a quiet VM would identify more causes (a reading for 31% of the searched rejections in
section 2 against 24-25% here).

## 5. Reading
- **The search works and is too narrow to pay.** A reading from the space explained 12 of the new arm's 88 wrong
  answers at all (7 uniquely, 5 with competitors); offline it is 17% unique. What it adopted was mostly right
  (29 of 35 graded uses confirmed; the two readings that were not were withdrawn by the two-rejection rule), and
  requests through a view were right more often than the rest. But 55 rejections had no reading in the space, and
  each cost a probe: 12 repair probes and 6 schema / profile probes per run are 0.46 queries per question, about
  -0.02 reward, for about one adopted reading per run.
- **The profile's hypotheses did not prevent first-time errors.** Requests 1-20 have as many wrong answers with
  the profile shown from request 1 as without (34 against 32); the price class is unchanged (34 / 34). Shown as
  text, a candidate trap is again knowledge the executor may or may not act on -- the round-7 finding.
- **Mis-reads cannot be held before submission.** A quarter of the current system's wrong answers have the stated
  value in the final result, almost all in another row or column. The two classes that can be checked without
  flooding right answers are rare; the hold fired 5 times and none of the 3 changed answers became right.
- **The executor mostly goes around a system-made view once told it may**: 11 of 14 held raw reads were sent again
  unchanged (7 of those were then right -- the softer hold text for system-made readings lets a request that needs
  the raw field through, as intended; the round-7 hold was changed after 7 of 11).
- **The load confound.** Both arms lost about 0.1 against round 7 to timed-out queries. The paired design absorbs
  most of it (the executor's timeouts are 130 and 132), but a 12-reading probe is the most timeout-prone query in
  the run (14 of 128 probes), so the new arm's probe cost is somewhat overstated here.

## 6. What did not work / was not adopted
- `semantic,repair,sysprofile` as default: not adopted (no gain; +0.5 queries per question, +15% cost).
- The mis-read hold for "wrong row / column": not enabled (offline it fires on 97 right answers for 42 wrong ones
  in 12 runs); for "not in result": enabled, no benefit shown (offline 6 right / 3 wrong; live 1 right / 4 wrong).
- Field + rescale and filter readings of join keys: removed from the space (probes of 30 s).
- A second batch per rejection: not built in (not worth a query on the sequential check's numbers).

## 7. Not verified
- The confirmation on a quiet VM: not run. Everything in section 4 is under load; whether the sign holds without it
  is open. Command (permutations 16 and 17 are unused; about $2.4 and 80 minutes; nothing else heavy on the VM):
  `experiments/swm3/arch/confirm8.sh "16 17" "semantic,repair,sysprofile"` (it writes the `c9<wave>` directories:
  move the present ones away first), then `semgap.py 'c9?dbpre_' 'c9?dbnew_'` and `repair_report.py --label ...`.
- `repair` and `sysprofile` separately: not run (one arm with both); which of the two costs or helps is not known.
- The re-run of a search after a system-made view breaks at the change (item 6): unit-level only; in the six runs
  no system-made view failed re-verification (the readings' fields survived the migration), so it never ran live.
- Elimination among competing hypotheses happened twice in six runs (1 confirmed, 1 eliminated); "which reading a
  query goes through" is read from identifiers and literals without a grammar and was not audited by hand.
- Whether an adopted reading generalises to the right KIND of request: only through the grades (29 / 6).
- Dev was run before the last three changes to the probes (join keys, batch size, profile batch).
- The first offline pass of this round had no second batch; "a second batch adds little" rests on the previous
  engineer's sequential check (23 of 448 beyond the first 12).
- `src/swm/llm.py` still carries the uncommitted `PROVIDER_CAPS` edit that predates round 7; left as found.

## Cost, round 8
Anthropic $3.03 of $12.00 (Haiku; run ids `arch_s8*`, `arch_c9*`): dev $0.37, confirmation the rest (one
restarted run included). No DeepSeek call.


# Round 9 (2026-12-14): experience as a test suite, knowledge as a verified solution archive (`claude-haiku-5-5`; no DeepSeek)

Pre-registration: the "Round 9" part of `PREREG.md`. Summaries: `r9_offline_scalar_all.json`,
`r9_offline_scalar_current.json`, `r9_offline_solver.json`, `r9_confirm_db.json`, `r9_confirm_repair.json`. Code:
`src/swm2/clb/archive.py` (switch `arch=archive`; `nohold` switches the hold off), hooks in `system.py`, `stores.py`;
`experiments/swm3/arch/offline_archive.py` (+ `.sh`), `archive_report.py`, `confirm9.sh`. 24 adapter tests pass (1 new,
end to end on a stand-in SQL environment). Infrastructure change picked up before any model call of this round:
`llm_anthropic` read the whole cost ledger (130+ MB) on every model call, 2-5 s each; fixed on swm3/main (fa6751709,
incremental read, semantics unchanged) and cherry-picked here.

**Headline: built and working as a mechanism; no reward gain -- "not distinguishable", sign negative, on a quiet
VM.** Pre-registered confirmation (permutations 16 and 17, three runs per arm per order): current system 0.633
(0.587-0.718), archive arm 0.609 (0.535-0.777), new - current **-0.024** (pairs -0.157..+0.127; 2 of 6 positive).
The two arms answer equally often right (169 and 170 of 240); the difference is the price of the system's probes
(0.53 queries per question). The archive did what it was built to do -- 95% of requests were shown verified worked
examples, 69% of final results went out through a one-cell query, the solver re-solved 27 of 70 rejected requests,
91 verified queries survived the change by re-run and all 12 broken ones were re-derived -- and none of it moved
accuracy. Two reasons, both measured: the examples shown contained the whole reading of the request's reference
solution in only a quarter of the requests (61 of 240; offline 20-30%), and where they did the executor was right
no more often than the current system on the same requests (44 against 42 of 61). Half of the wrong answers of
either arm already read every field the reference reads and are wrong for another reason.

## 1. What was built (generic: nothing in code or prompts names a benchmark table, field or question)
1. **The suite.** Every graded request is a test: what was asked (the lines of the request that no other request
   contains, a change notice removed), the correct value (the accepted result, or the value the rejection stated),
   the stage (number of change notices before it). Nothing is dropped during a run.
2. **The archive.** Per test a query whose result is exactly the value. Confirmed request: its own final query when
   that returned one cell equal to the value; when the value stood in a larger result, the same query with the cell
   selected by column and row (`SELECT "<column>" FROM (<query>) LIMIT 1 OFFSET <row>`; no action needed). Rejected
   request: a SOLVER (a model call after the request; it sees the structure, up to three similar verified solutions,
   the executor's last four queries with results, the stated value and what its earlier candidates returned) proposes
   up to 3 candidates per round, 3 rounds. The system refuses unrun a candidate that contains the value it is to
   reproduce (unless the request states that number), reads no entity or names an entity the structure does not
   have; the rest is run as ONE batched probe at the start of the next request (each candidate a one-column CTE; per
   candidate the row count and first value come back; a candidate with several columns makes the batch fail with an
   error that names it; a timed-out batch is split). Reproduces = exactly one row whose value is the stated value to
   the precision it is written in (a whole number exactly). The solver is told what each candidate returned, with
   the distance read for it (a power of ten: a unit; a few percent: a filter or definition). Candidates of round 1
   start a probe; rounds 2-3 ride along with the next probe that goes out anyway.
3. **Use.** The ten most similar solved tests of the current stage (idf-weighted shared words, cosine) go into the
   request as WORKED EXAMPLES: request, verified query, value, and how it was verified (the agent's own query
   confirmed / found by the system / re-derived after the change). A request that repeats a solved one of the same
   stage word for word is told the confirmed value (no query; never from a carried or a weak solution).
4. **Reading the result off.** The final result is compared with the executor's last successful query: one cell that
   is the same value -> the cell is submitted; one cell that agrees only after rounding -> the executor's rounded
   value goes out; one cell that differs -> held once; a last result of more than 8 cells -> held once with a request
   for a one-cell query (the executor may repeat its result). The task asked for a hold after EVERY larger result;
   section 2 (c) is why that was not built in.
5. **Change.** One probe reads the structure in each stage. After a change notice: verified queries that name an
   identifier the structure no longer has are carried without a run; the others are re-run by batched probe (up to
   two batches per request, sized by the time their queries took). Still reproducing -> stays, and its value now
   counts as confirmed after the change. Otherwise CARRIED: open again against the value confirmed before the change;
   up to 8 are re-derived by the solver on the new structure (the rest is closed). **How carried values are
   treated:** a re-derived query is shown as a worked example with the label "re-derived after the change; value
   confirmed before it" and nothing else -- it never proposes a result, and tests still open at the change are
   closed. Only values confirmed in the current stage (graded there, or reproduced there by a query verified before)
   count as confirmed.
6. **Cost.** Every probe is an action of the request it runs in; the environment counts it like any query.
Not built: the round-7 view layer under the archive (queries in the archive are self-contained; "a change to the
layer must keep every verified query reproducing" has therefore nothing to check), see section 7.

## 2. Offline go/no-go (before any live run; no executor call)
**(c) the one-cell rule (zero model calls).**
| last successful query of a request returned | all 104 recorded runs, default and dev schedules (2570 requests) | current system, 12 runs (480) |
|---|---|---|
| right answers: one cell / a larger result / no query | 295 / 1566 / 12 of 1873 | 60 / 297 / 1 of 358 |
| wrong answers: one cell that IS the stated value (the rule alone fixes it) | **15 of 697** | **2 of 122** |
| wrong answers: one cell, not the stated value (the query is wrong) | 117 | 17 |
| wrong answers: a larger result with the stated value in it (a hold could help) | 140 | 29 |
| wrong answers: a larger result without it | 420 | 74 |
Mis-read rate by size of the last result (the recorded 40-request default runs only, 2036 requests with a query;
the pre-registration calls both sets "all 104 recorded default runs", which is imprecise; wrong answers with the stated value in the result / requests
ending on such a result): 2-3 cells 21 / 829 (3%), 4-8 cells 28 / 420 (7%), 9-20 cells 27 / 262 (10%), more 35 / 162
(22%); one row 40 / 1150, several rows 71 / 514. A query costs 1/15 of a right answer (0.067), so a hold that buys
one more query pays only where the mis-read rate is above about 8%: after long results. The rule "every final result
through a one-cell query" would add a query to up to 84% of right answers (about -0.04) to fix at most 6% of requests.

**(a) the solver (Haiku; 263 calls, $0.39; three rounds, candidates run one by one against the stage's database,
10 s limit).**
| 12 current-system runs | count |
|---|---|
| wrong answers (all state the value) | 122 |
| solved in round 1 / 2 / 3 | **44 / 11 / 3 = 58 (48%)** |
| ... of them a whole number up to 12 (weak evidence) | 1 |
| ... whose (entity, field) pairs equal the benchmark reference solution's | 42 of 58 |
| unsolved after three rounds | 64 |
| candidates proposed / refused unrun / error / timed out | 842 / 1 / 2 / 9 |
| right answers that give a verified query of their own (of them by selecting the cell; reproduce when run) | 287 of 358 (227; 227) |
| at the change: verified queries re-run / still reproduce / break (named a vanished identifier; another value or error) | 181 / 159 / 22 (17; 5) |
| carried and re-derived by the solver in one round | 22 of 22 |
Round 1 solves a test per 2.8 probes, rounds 2-3 one per 5.6 -- hence later rounds without a probe of their own.

**(b) would a retrieved example have carried the reading?** For each request, the archive as it stood before it
(solver solutions available from the request after their round), against the benchmark's reference query for the
request (read by the offline script for scoring only): do the retrieved examples together read every (entity, field)
pair the reference reads / and use every kind of transformation it uses (scaling, date decoding, casts and the like).
| examples shown | requests with all pairs covered (of 480) | ... and all transformation kinds | wrong answers with all pairs covered (of 122) | mean share of pairs covered |
|---|---|---|---|---|
| 1 | 54 | 27 | 9 | 0.27 |
| 3 | 79 | 55 | 20 | 0.41 |
| 4 | 94 | 74 | 23 | 0.44 |
| 6 | 114 | 93 | 24 | 0.47 |
| the whole archive | 144 | 125 | 38 | 0.51 |
452 of 480 requests have at least one example. **This is the ceiling, and it is low:** the requests of a run ask
about different fields; for two thirds of the wrong answers no earlier solved request -- right or re-solved -- read
the fields their solution needs. Reading at the time: go with a small expectation (0 to +0.04): about three of ten
wrong answers per run have their reading in the archive at best; the probes cost about 0.02.

## 3. Mechanics pilot (Haiku; our own migration fixture, two ten-request runs; before the hold was narrowed)
Reward 0.56 and 0.59 (the current system on this fixture: 0.72 over four runs in round 7; two runs say nothing).
All parts ran: structure probes, solver probes, worked examples from request 2 on, all verified queries carried at
the change (our fixture renames everything) and 8 of 9 re-derived. The hold for a one-cell query fired on 11 of 20
requests and bought a query each time; that, with (c), is why the confirmation arm holds only after long results.

## 4. Confirmation: `database_exploration`, default 40 instances, permutations 16 and 17, three runs per arm per order
VM quiet throughout: 1-minute load average 0.3 / 0.1 / 0.3 before the three waves and 0.1 / 0.3 / 1.6 after; no run
restarted; no wave reached the 8% discard rule (highest share of timed-out queries in one run 5.3%).
| | current system | new (`archive`) |
|---|---|---|
| reward: mean (range over 6 runs) | 0.633 (0.587-0.718) | 0.609 (0.535-0.777) |
| by order: permutation 16 / 17 | 0.609 / 0.658 | 0.571 / 0.647 |
| new - current: pooled (range of pairs; positive pairs) | | **-0.024** (-0.157..+0.127; 2 of 6) |
| pairs: wave a p16, p17; b p16, p17; c p16, p17 | | -0.052, -0.157; +0.030, +0.127; -0.093, -0.002 |
| requests 1-20 / 21-40 | 0.691 / 0.576 | 0.668 / 0.549 |
| right answers of 240 | 169 | 170 |
| wrong answers: requests 1-20 / 21-40 | 71: 27 / 44 | 70: 27 / 43 |
| wrong by class: price / timestamp / flag / other | 38 / 10 / 9 / 14 | 32 / 9 / 13 / 16 |
| same request, same order and wave: right in one arm only | 17 | 18 |
| queries per question: executor / system probes | 1.59 / 0 | 1.60 / 0.53 |
| queries that hit the 10 s limit: executor; system probes | 8 of 382; - | 1 of 385; 14 of 126 |
| cost per instance | $0.0042 | $0.0051 |
| distance to plain Opus 0.555 (another order, one run) | +0.078 | +0.054 |
| REPEAT RATE (round-8 offline replay; wrong answers with an identified cause that repeat one identified earlier in the run) | 12 of 39 (31%) | 8 of 36 (22%) |
By the rules fixed in advance: **not distinguishable** (inside +-0.10; 2 of 6 pairs positive; sign negative).

What the archive arm did (its own record; 6 runs, 240 requests):
| | count |
|---|---|
| requests shown worked examples (right / wrong); without (right / wrong) | 228 (163 / 65); 12 (7 / 5) |
| examples shown, by origin: the executor's own confirmed query / found by the solver / re-derived after the change | 1427 / 256 / 89 |
| final result through a one-cell last query (right / wrong) | 166 = 69% (121 / 45) |
| final result after a larger last result (right / wrong) | 67 (46 / 21) |
| not classified (the first request of a run, before the form of a final result is known; no result) | 7 (3 / 4) |
| hold for a one-cell query (last result of more than 8 cells): fired; right afterwards | 18; 14 |
| hold because the final result differed from the one cell | 0 |
| tests: confirmed / rejected with the value stated | 170 / 70 |
| confirmed requests with a verified query of their own (of them the cell selected from a larger result); without | 153 (44); 5 (the other 12 broke at the change, below) |
| rejected requests re-solved by the solver / unsolved | 27 (39%) / 43 |
| solver calls; candidates run | 117; 279 |
| at the change: verified queries that still reproduced / carried / re-derived | 91 / 12 / 12 |
| probes: structure / re-run after the change / solver candidates | 12 / 12 / 102 |
| requests that repeated a solved one word for word | 0 (the benchmark asks no question twice in a run) |

Post hoc (`archive_cover.py`, `r9_confirm_cover.json`; the reference queries read for scoring only):
| | requests | archive arm right | current system right on the same requests |
|---|---|---|---|
| the examples shown read every (entity, field) pair of the reference solution | 61 | 44 (72%) | 42 (69%) |
| they did not | 167 | 119 (71%) | 121 (72%) |
| no examples | 12 | 7 | 6 |
Mean share of the reference's pairs in the examples shown: 0.51. Of the wrong answers, the final query read every
pair the reference reads in 36 of 71 (current system) and 33 of 70 (archive arm); exactly one pair was missing in
31 and 32.

## 5. Reading
- **Verified exemplars are not what this task lacks.** The archive was full early (95% of requests had examples;
  40 tests per run, 32 of them with a verified query at the end) and correct (every entry reproduced its value in the live environment), and
  accuracy did not move: 170 against 169, the same requests lost and won (17 / 18). Where the examples contained
  the reference's whole reading the executor was right 72% of the time, the current system 69% on those requests.
- **The transfer on the other benchmark came from one policy reused by every request; here each request has its own
  reading.** Coverage is the structural limit: the examples carried the full reading for a quarter of the requests
  (offline 20% with four examples, 30% with the whole archive), and half of the wrong answers already read the right
  fields and fail on something a neighbouring request's query does not show (a filter, a definition, the unit of one
  more field, the read-off).
- **The solver is worth less than its probes.** 39% of rejected requests re-solved live (48% offline with three
  full rounds), for 17 probes per run (0.43 queries per question): about one re-solved request per four probes, and
  the re-solved examples (256 of 1772 shown) did not lower the error count. The probe cost is the whole reward
  difference. 14 of 126 probes timed out (a batch of several heavy candidates), and a timed-out batch was re-run in
  smaller batches -- up to 13 single-candidate probes in one run; that policy is wasteful and was not changed after
  the confirmation (the committed code is the code that ran).
- **The one-cell rule changed the executor's habit, not its accuracy.** Final results through a one-cell query went
  from about 17% (recorded runs) to 69% at almost no extra executor query (1.60 against 1.59), and those were right
  73% of the time against 69% after a larger result; mis-reads with the value in the result fell from 11 to 9. The
  "format" and "not in result" classes appeared instead (3 each). No final result ever differed from its one cell,
  so the system's submission of the cell never changed an answer.
- **Change handling works and is cheap**: 91 of 103 verified queries survived the migration by re-run (two probes per
  run), all 12 broken ones were re-derived against their old value in one round. Requests 21-40 stayed as hard as
  before (43 wrong against 44).
- The repeat rate is lower in the archive arm (8 of 36 against 12 of 39); with these counts that is not a difference.

## 6. What did not work / was not adopted
- `archive` as default: not adopted (no accuracy gain; +0.53 queries per question, +21% cost).
- A hold after every larger result (as the task asked): not built in, on the offline numbers (section 2 c); the
  pilot's unrestricted hold fired on 11 of 20 requests and bought a query each time.
- Solver rounds 2-3 with probes of their own: not built in (offline one solved test per 5.6 probes).

## 7. Not verified
- `archive` without the solver (own confirmed queries, structure and re-run probes only: about 0.1 system queries
  per question) was not run; by the accuracy above it would be expected at the current system's level, not above.
- The archive under the round-7 view layer (shared definitions; a change to the layer checked against every verified
  query) was not built: archive queries are self-contained.
- Whether the examples were USED: only through outcomes (accuracy with / without covering examples). Whether the
  executor's query followed an example's reading was not measured.
- "Covered" compares (entity, field) pairs through the tokenizer; the transformation kinds are too coarse to count
  (the solver's reproducing queries match the reference's pairs in 42 of 58 offline, its transformation kinds in 5).
- The offline solver check ran candidates one by one; the live system batches them, and 14 of 126 live probes timed
  out. A solver-made query that reproduces a value by a wrong route is possible (one weak value offline, none live);
  the 27 live solutions were not audited by hand.
- The derived one-cell query of a confirmed request (cell selected by row offset) is not re-run when made; offline
  227 of 227 reproduced; live it is re-run only at the change.
- The duplicate path (a request repeated word for word) never fired; unit-tested only as part of the end-to-end test
  (not triggered there either).
- Dev: two pilot runs before the hold was narrowed; the final arm was not run on dev.
- `deepseek-flash`: not run. `src/swm/llm.py` still carries the uncommitted `PROVIDER_CAPS` edit; left as found.

## Cost, round 9
Anthropic $2.76 of $15.00 (Haiku; run ids `arch_r9off*`, `arch_s9arc*`, `arch_c10*`): offline solver $0.42, pilot
$0.10, confirmation $2.24. No DeepSeek call.
