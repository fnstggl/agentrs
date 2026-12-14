# swm3/arch: pre-registration of the one confirmation (written 2026-12-13, before the confirmation runs)

**Task and schedule.** `blind_spectrum_monitoring`, schedule `default` (the frozen 90-scan corpus, 3 stages), permutation
`run_index` 3 (scans shuffled within each stage; the task has no run-index argument, so the launcher sets the index
on the runner's own permute path: `ARCH_RUN_INDEX=3`, `experiments/swm3/clb/run_clb.py`. A first launch with a
`--task.run-index` argument was rejected by the CLI before any model call). Nothing was tuned on this
corpus or this order: development used three generated worlds with their own channel grids and seeds
(`experiments/swm3/arch/setup_dev.sh`; 36 scans each). What I had seen of the default corpus before writing this: the
task README (which describes the benchmark's grid), the per-scan reward curves and final reports of the earlier Haiku
run and the reward curve of the CL-Bench agent's `deepseek-flash` runs in the canonical order (stores 0.369, plain
0.220). Chosen because the fast loop showed its most reliable effect here (+0.064 mean reward over the current system
on the dev worlds, higher in 3 of 3 worlds, per-instance s.e. 0.008; on the database dev set the best change, executor
reasoning, gave +0.070 with s.e. 0.036, higher in 3 of 6 repetitions).

**Arms, one run each, started together.** Executor and learner `deepseek-flash` (`ds-flash`), executor thinking off,
learner thinking on, `max_tokens` 8000, `code_skills=off`, a learner session every 2 scans (`block=2`) in both arms.
**pre** = the system as it was (`arch=""`, the code path of CL-Bench round 6). **new** = `arch=evidence,standing,budget`:
system-kept statistics per recurring thing (`observe`), the learner's standing result that the executor starts from,
and room for the reasoning learner (16000-token replies, one retry after an empty reply). No other difference; the
surprise trigger, open questions, support counts and the reviewed final result are NOT in the confirmed arm.

**Read-outs.** Mean reward per arm, per stage (scans 1-30, 31-60, 61-90) and in blocks of ten; new - pre paired by
scan with its standard error; learner sessions, sessions that wrote nothing, cost per scan (executor and learner
apart); plain `deepseek-flash` (0.220, canonical order, the CL-Bench agent's run) for scale. A plain-Opus number for
this task is reported if one exists in `results/swm3/clb/RESULTS.md` of the CL-Bench track when the runs finish;
none exists now.

**Rules fixed now.** "Improved" needs new - pre >= +0.05 in mean reward (the CL-Bench track's threshold for this task)
AND new's last stage not below its first stage. A difference below 0.05 in either direction is "not distinguishable".
One run per arm: run-to-run variation is not measured here (on the dev worlds the spread across worlds was 0.07-0.08).
A run that dies on a provider error is restarted once from the beginning; a run that reaches its spend cap ($0.55 pre,
$1.05 new) is reported as the prefix it completed, paired with the same prefix of the other arm.

# Round 2 (written 2026-12-13, before the round-2 confirmation runs)

Model for the whole round: `claude-haiku-5-5`, executor and learner (`max_tokens` 4096, the learner's reply room 16000
with one retry after an empty reply -- on for every arm since this round, it is a bug fix). A run that dies on a
provider error or on a refusal that persists through the adapter's three in-run retries is started again from the
beginning (at most 3 attempts; no rewording, no fallback model). Two runs per arm, all started together; pairing is by
permutation index. "pre" is the current system (`arch=""`).

**Spectrum.** `blind_spectrum_monitoring`, schedule `default`, 90 scans, permutation indices 5 and 6 (not used so
far: 0 = canonical order, 3 = round 1), `block=2` in both arms. **new** = `arch=evidence,assemble`: system-kept
statistics per recurring thing, and the learner's ASSEMBLER program (run in the sandbox before every request; versions
activated only if they run, are deterministic and fit the reply schema on the recent requests; the executor submits
its output unless it states a reason to deviate). Dev (3 generated worlds x 36 scans, Haiku): current 0.486; new 0.543
in the first run of the arm (the assembler was installed in only 1 of 3 worlds) and 0.510 after a nudge that makes
the learner install one (installed in 3 of 3, accepted in 15-22 of 36 scans); higher than current in 3 of 3 worlds
both times. Read-outs: mean reward per arm and run, stages, blocks of ten, new - pre per pair and pooled with a
paired standard error, how often an assembler was active / accepted / deviated from, versions installed and rejected,
cost per scan. Rule: "improved" needs the pooled new - pre >= +0.05 AND both pairs positive; a pooled difference
within +-0.05 is "not distinguishable"; anything else is reported as it falls.
What in this arm was informed by having read the task README: the idea of keeping per-thing running statistics and
promoting what recurs (the README sketches such a learner), and my round-1 after-the-fact calculation used the
README's channel grid. The prompts and the code name no spectrum concept, no grid, no width and no threshold; the
recurrence threshold and every other constant are chosen by the learner inside its program from the evidence.

**Database (appended before the database confirmation runs; the spectrum runs were in progress, none read).**
`database_exploration`, schedule `default`, 40 instances, permutation indices 6 and 7 (not used so far by this track
or, as far as its RESULTS show, by the CL-Bench track: 0 and 1). **new** = `arch=checks`: the learner writes CHECKS
keyed to MAP entities (a property every action on them must respect); a check is shown to the executor together with
the result of the first action of a request that touches its entities. No extra model call and no forced action.
The first-use profile gate (`profile`) is NOT in the arm: with it the dev arms lost reward on the migration fixture
(-0.108 field-level, -0.082 entity-level; it fired in about half of the requests). Dev for the arm as confirmed
(Haiku): hold-out questions 0.709 vs 0.642 (+0.067, 2 of 3 repetitions higher, s.e. 0.066), migration fixture 0.675 vs
0.743 (-0.068, 1 of 4 higher, s.e. 0.057): no distinguishable effect, opposite signs. It is confirmed anyway because
the round's brief asks for one database confirmation of the entity-keyed check; I expect "not distinguishable".
Read-outs: mean reward per arm and run, stage 1 (1-20) and stage 2 (21-40), blocks of five, correct answers, queries
per question, checks written / shown, new - pre per pair and pooled with paired s.e. (by stream position), cost per
instance; distance of each arm to plain Opus 0.555 and to the best earlier Haiku run 0.713 (both in other orders).
Rule: "improved" needs pooled new - pre >= +0.10 (the CL-Bench track's threshold for this task) AND both pairs
positive; within +-0.10 is "not distinguishable".

# Round 3 (written 2026-12-13, before the round-3 database confirmation; `claude-haiku-5-5` throughout)

**Change recovery, database.** `database_exploration`, schedule `default`, 40 instances, permutation indices 8 and 9
(not used so far: 0, 1, 6, 7), two runs per arm, started together, paired by permutation. **pre** = current system
(`arch=""`). **new** = `arch=recover`: on a change notice (or a verified piece failing, or an error that names an
entity earlier requests used) map, knowledge and check entries are quarantined (STALE, not to be answered from); the
first request after the change gets a two-step recovery plan derived from the quarantined entries (re-list every
entity with its fields; profile the fields the quarantined entries talk about) and a final result is sent back until
both steps were taken (at most 3 times); the learner session after it rebuilds the map and settles every quarantined
fact against the profile. Dev (our own migration fixture, 4 runs of 5 + 5 questions): post-change reward 0.650 vs
0.620 for the current system; by fixture half 0.873 vs 0.807 (x) and 0.427 vs 0.433 (y, whose post-change questions
are the three the system gets wrong without any change); pre-change 0.72 vs 0.87 (two wrong answers in one run and
one false trigger of the entity rule, which was then narrowed to errors that name the entity itself; the narrowed
rule was not re-run on dev). The dev target (post-change within 0.05 of pre-change) was met on x only.
Read-outs: mean reward, stage 1 (1-20) and stage 2 (21-40) per run, the five instances right after the change, blocks
of five, correct answers, queries per question, recovery events, entries still STALE at the end, new - pre per pair
and pooled (paired by question id) for the whole run and for stage 2, cost per instance. Rules: stage 2 "recovered"
needs pooled new - pre >= +0.10 in stage 2 with both pairs positive AND stage 1 not lower by more than 0.05; a
stage-2 difference within +-0.10 is "not distinguishable".

**Program minus statistics, spectrum (the runs were started before this was written; none was read).** `evidence`
alone on `blind_spectrum_monitoring`, default 90 scans, permutations 5 and 6, paired with the round-2 runs of the
current system and of `evidence,assemble`. Read-out: (`evidence,assemble`) - (`evidence`) per pair and pooled with a
paired standard error, and `evidence` - current likewise. No threshold was fixed for it in round 2; a pooled
difference under 0.05 is called "not distinguishable".

# Round 4 (written 2026-12-13, before any round-4 call; `deepseek-flash`, executor thinking off, learner thinking on)

**Transfer, spectrum.** `blind_spectrum_monitoring`, default 90 scans, permutations 5 and 6, `block=2`, one run per arm
per permutation: current system (`arch=""`) and `evidence`. Read-outs as in round 3 (mean, stages, blocks of ten,
`evidence` - current per pair and pooled with a paired s.e., cost per scan), next to the Haiku runs of the same
permutations. Rule: the gain "transfers" if the pooled difference is >= +0.05 and both pairs are positive.
**Assembler with graded feedback, sales.** `sales_prediction`, schedule `default`, 12 instances, `code_skills=off`:
stores only (`arch=""`, the round-5 "S" configuration, here with the learner's reply room) and `arch=assemble`
(container-mode program: run by the system as the first action, probation, per-version outcome records, rollback).
Three runs per arm if the $3.00 budget allows after the spectrum runs, otherwise as many pairs as fit (stated).
Read-outs: reward per instance and thirds, assemble - S on the per-instance means with a standard error over the 12
instances, share of instances with a program available / its output accepted unchanged, versions installed,
withdrawn and rolled back, executor steps and input tokens per instance, cost. Rule: a mean difference under 0.05 or
within two standard errors is "not distinguishable". Per-run caps: spectrum $0.45 (current) / $0.58 (`evidence`),
sales $0.17; a run that reaches its cap is reported as the prefix it completed.

# Round 5 (written 2026-12-13, before any round-5 call; `claude-haiku-5-5`, `block=2`)

**Compute-and-present.** `blind_spectrum_monitoring`, default schedule, scans 1-60 only (`only=1-60`; the remaining
scans are closed without a model call and not counted), permutations 5, 6 and 7 (7 is new), one run per arm per
order: `evidence` and `evidence,present` (the learner's presenter program computes the evidence table for the
request -- a row per entity with occurrences, opportunities, last sighting, typical values; no thresholds, nothing
dropped; the system checks every table against the record and shows the raw statistics when a table fails).
Read-outs per order: mean reward over scans 1-60 and over 31-60, present - evidence with a paired s.e., executor
input tokens per scan, how often a table was shown / failed its check / was rejected at install. Rule: "better" needs
all three orders positive and a pooled difference >= +0.05; "cheaper at equal reward" needs |pooled difference| <
0.05 and executor input tokens lower by 10% or more; otherwise "no advantage".
**Guard.** `evidence,guard` against `evidence` on the three generated dev worlds (36 scans each), one run per arm per
world: the system marks entities whose rate of occurrence is far below the median rate of the entities seen three
times or more, tells the executor that the counts outrank prose, and tells the learner not to write keep-forever
lists. Read-outs: mean reward, last third, entries reported per scan in the last third. It is a check that the guard
does not cost reward where no collapse occurs; the collapse it is meant for was seen on `deepseek-flash`, which this
round cannot run. Rule: "no harm" if the pooled difference is above -0.03.

# Round 6 (written 2026-12-13, before any round-6 call)

**Strong learner, small executor.** Executor `claude-haiku-5-5` (every per-instance call); learner `claude-opus-5-5`
(the block sessions only; its own client and spend cap). At Opus prices a learner session after every instance would
cost about as much per instance as plain Opus ($0.078 on the database task), so the Opus learner runs SPARSELY:
`block=5` on the database task (a session after every 5 instances: 7 in a run), `block=10` on spectrum (5 sessions
in 60 scans). The Haiku-learner runs they are compared with ran with `block=1` (database) and `block=2` (spectrum),
so learner strength and session frequency are confounded by design; the question asked is the practical one --
reward and total cost of this configuration against the existing ones. Database: `database_exploration`, default 40
instances, permutations 8 and 9, current system (`arch=""`), one run each, against the round-3 Haiku-learner runs
(0.758, 0.712). Spectrum: default scans 1-60 (`only=1-60`), permutations 5, 6, 7, `arch=evidence`, one run each,
against the round-5 Haiku-learner `evidence` runs (0.478, 0.430, 0.459). Read-outs: reward, stages, paired difference
per order, learner sessions, cost per instance split executor / learner, next to plain Opus; for the database the
wrong answers by class (unit or scale trap, timestamp encoding or corruption, look-alike encoded differently, other),
classified by me from the question and the feedback, in both arms. Rule: "better" needs every order positive and a
pooled gain >= +0.05 (spectrum) / >= +0.10 (database); the cost condition is total cost per instance under half of
plain Opus's $0.078 on the database task.
**System authority over learner prose** (`evidence,authority`): a KNOWLEDGE entry or note that names three or more
things whose recorded rate is far below what recurs is sent back once with the counts; every such entry is rendered
with the system's counts for the entities it mentions (LOW where far below). Dev worlds, Haiku, 3 x 36 scans, against
the round-5 `evidence` runs (0.539): "no harm" if the pooled difference is above -0.03 and at most one world is lower
by more than 0.03.

# Round 7 (written 2026-12-13, before any round-7 confirmation call; `claude-haiku-5-5` executor and learner)

**Semantic layer with holds, database.** `database_exploration`, schedule `default`, 40 instances, permutation indices
10 and 11 (not used so far: 0, 1, 6, 7, 8, 9), THREE runs per arm per order, all twelve started together, paired by
order and repetition (a/b/c). **pre** = current system (`arch=""`). **new** = `arch=semantic`: the learner proposes
canonical views and trap entries; the system verifies each by probe queries it issues itself through the task's
query action (they count against the request they run in), supplies verified views as a prelude to every query that
names them, holds once a query that reads a raw field a verified view replaces and a final answer behind which
stands a verified unresolved trap, keeps versions with graded provenance, rolls back a version that does worse than
its predecessor, refuses deletion of verified entries, and after a change notice re-verifies mechanically and
withdraws only what fails. Zero-model-call go/no-go done first (offline replay of 55 recorded runs against a
hand-written reference layer: a hold would have fired on the final supporting query of 141 of 241 wrong answers,
109 with what probes alone can establish; the agent's own query becomes right under canonical fields in 47, a lower
bound; for the current Haiku system on four default runs 21 and 9 of 34). Dev (Haiku, 4 repetitions per arm): hold-out
questions 0.670 current against 0.760 and, repeated after a fix to the hold rule, 0.627 for the new arm; migration
fixture 0.722 against 0.635. In ten-request streams a verified layer exists only from request 4-9 on and its probes
cost 0.2-0.4 queries per question, so dev shows the mechanism working (proposals verified or refused with the
failing check, views used, holds fired, views withdrawn by re-verification after the change) and no gain; neither
dev difference is outside run-to-run spread (single runs range 0.46-0.89). I expect "not distinguishable" and run
the confirmation because the 40-request stream is the first place the layer can pay for its probes.
Read-outs: mean and range of reward per arm (6 runs), per order, stage 1 / stage 2, new - pre per pair and pooled;
the knowledge-action gap per arm (new: the system's own record; pre: retroactively against the paired new run's
verified layer at the same stream position) with target 0; holds fired and what followed (changed / kept the raw
field / repeated) with their graded results; wrong answers by class (price or unit, timestamp, flag, other, by the
benchmark's own tags on the question); queries per question with the system's probe queries apart; views verified,
refused, withdrawn, rolled back; cost per instance; distance to plain Opus 0.555 and to the current system's 0.735
on permutations 8-9. Rules fixed now: "improved" needs pooled new - pre >= +0.10 (this track's threshold for the
task) AND at least 5 of 6 pairs positive; a pooled difference within +-0.10 is "not distinguishable" (reported with
its sign and the number of positive pairs); "gap closed" needs the new arm's gap at or under 1 instance in 40 per run
on average. A run that dies on a provider error or persistent refusal is restarted from the beginning (3 attempts);
no rewording, no fallback model.

**Round 7, second confirmation (written after the first was read; a post-hoc iteration, labelled as such).** The first
confirmation showed the layer was barely built: the learner proposed 12 view versions in six runs, 7 were verified,
and views were used in 30 of 240 requests. One change, behind its own switch (`cover`): a KNOWLEDGE write that states
something about a field of a MAP entity that no definition covers is still written, and its tool result (and the
layer status in the next material) names those fields and says the fact acts only as a definition. Nothing else
changes; no dev run was made for it. `database_exploration`, default 40 instances, permutations 12 and 13 (unused),
pre = current system, new = `arch=semantic,cover`, three runs per arm per order in three waves of four runs (the VM
disk holds four database copies at a time; the first confirmation was run the same way, not "all twelve together"
as written above). Same read-outs and the same rules as the first confirmation; in addition the number of view
versions proposed / verified and the share of requests answered through a view, against the first confirmation's
12 / 7 and 30 of 240. If the layer is again used in under a quarter of the requests, the reward comparison says
nothing about the layer and is reported as such.

# Round 8 (written 2026-12-13, before any round-8 confirmation call; `claude-haiku-5-5` executor and learner)

**Counterfactual repair search with batched probes, system profile, mis-read record; database.**
`database_exploration`, schedule `default`, 40 instances, permutation indices 14 and 15 (not used so far: 0, 1, 6-13),
THREE runs per arm per order in three waves of four runs (the VM disk holds four database copies at a time), paired by
order and wave (a/b/c). **pre** = current system (`arch=""`). **new** = `arch=semantic,repair,sysprofile`: the round-7
layer, and in addition (all by probe queries the system issues itself through the task's query action, each counted
against the request it runs in; at most two per request on top of the layer's own): (1) after a rejection whose
feedback states the right value, ONE batched probe at the start of the next request runs the rejected request's
final query under up to 12 single-edit readings (look-alike field, only-positive rows, look-alike field + rescale,
rescale, non-positive as missing, temporal decodings where the profile shows a time encoding, look-alike entity
alone or united, neighbouring literal, two-edit combinations last; join keys are not rescaled; fewer readings when
the query was slow); (2) exactly one reproducing reading becomes a view version `v_<entity>_fix` in the round-7
layer with the request as provenance plus a trap entry (a raw read is then held once), is withdrawn after two graded
rejections through it that outnumber the confirmations, and after a change is re-verified by probe and its search
re-run once if it breaks; several reproducing readings are shown as open hypotheses and eliminated by the grade of
the next request whose final query goes through one of them; (3) a rejection whose stated value stood in the final
query's result is recorded as a mis-read with its class (format, not in result, wrong row / column / cell) and a
final answer is held once when a recorded class is about to recur -- only for "not in result" and "format", because
offline the "wrong row / column" conditions fire on right answers far more often than on wrong ones; (4) the schema
is read with one probe and each entity profiled on a sample (one probe per up to six entities, the touched one and
its look-alikes first) and what the profile suggests (look-alike fields at different scales, mixed storage types or
time encodings, non-positive values, look-alike entities that encode a field differently) is shown to the executor
as open hypotheses from request 1.
Zero-model-call check done first (`experiments/swm3/arch/repair_report.py`, the live code path, one batched probe of
12, 10 s limit as in the environment) on the 12 current-system runs of the two round-7 confirmations (480 requests,
122 wrong answers, 10.2 per run): the stated value stood in the final result in 30 (mis-read: wrong row 14, wrong
column 13, format 2, not in result 1); of 92 searched, one reading reproduces the value in 16 (look-alike field +
rescale 11, only-positive rows 3, look-alike field 2), several in 15, none in 51, the probe exceeds the time limit
in 10; median probe time 0.65 s. Of the 61 wrong answers with an identified cause, 17 (28%) repeat a cause already
identified earlier in the same run -- the errors a repair could prevent, about 1.4 per run, most of them the coarse
mis-read classes. Expected probe cost: about 8 repair probes and 4-6 schema / profile probes per run, 0.3 queries
per question, about -0.015 reward. Dev (Haiku, 4 repetitions, ten-request streams; mechanics only): hold-out
questions 0.663 (0.53-0.80) against the current system's 0.670 from round 7; migration fixture 0.617 (0.55-0.65)
against 0.722; all probes ran, schema re-read and entities re-profiled after the change notice, 8 searches found no
reading, 5 mis-reads recorded, no hold fired. **I expect "not distinguishable", with the sign open**: the search can
prevent at most the repeats (about +0.02) and costs about as much; whether showing the profile's hypotheses from
request 1 prevents first-time errors is the open part.
Read-outs: mean and range of reward per arm (6 runs), per order, new - pre per pair and pooled; wrong answers in
requests 1-20 and 21-40; wrong answers by class (benchmark tags, as in round 7); per wrong answer of the new arm what
the system did (repaired by search with kind and probes used / competing / mis-read class / unrepaired with the
reason); the REPEAT RATE of both arms by the same offline replay (share of wrong answers with an identified cause
that repeat a cause identified earlier in the same run; target 0 for the new arm); readings adopted and their graded
use; holds; queries per question with system probes apart; cost per instance; distance to plain Opus 0.555.
Rules fixed now: "improved" needs pooled new - pre >= +0.10 AND at least 5 of 6 pairs positive; within +-0.10 is
"not distinguishable" (reported with its sign and the number of positive pairs); "repeats prevented" needs the new
arm's repeat rate at most half the current system's with at least 20 identified causes per arm. A run that dies on a
provider error or persistent refusal is restarted from the beginning (3 attempts); no rewording, no fallback model.

# Round 9 (written 2026-12-14, after the offline check and a two-run mechanics pilot, before any round-9 confirmation call; `claude-haiku-5-5` executor, learner and solver)

**Experience as a test suite, knowledge as a verified solution archive; database.** `database_exploration`, schedule
`default`, 40 instances, permutation indices 16 and 17 (not used so far: 0, 1, 6-15), THREE runs per arm per order in
three waves of four runs, paired by order and wave (a/b/c). **pre** = current system (`arch=""`). **new** =
`arch=archive` (`src/swm2/clb/archive.py`; the round-7/8 layer, repair search and profile are OFF): (1) every graded
request is a test (what was asked; the accepted value, or the value the rejection stated), kept for the run with its
stage; (2) a confirmed request contributes its own final query when the value stands in the result it was shown (the
query itself when that is one cell, else the cell selected by column and row -- no extra action); for a rejected
request a solver (one model call per round, up to 3 candidates, 3 rounds) proposes queries that must return exactly
the stated value, the SYSTEM runs them as one batched probe action at the start of the next request, compares and
returns the mismatch; candidates of the first round start a probe, later rounds ride along with the next probe; a
candidate that contains the value it is to reproduce or reads no entity is refused unrun; (3) the ten most similar
solved tests of the current stage (idf-weighted shared words) are shown to the executor with query and value as
worked examples; a request that repeats a solved one word for word in the same stage gets that value proposed (no
query); (4) a final result is compared with the last query's result: a one-cell result that agrees is what is
submitted, a one-cell result that differs is held once, and a final result after a last result of MORE THAN 8 CELLS
is held once with a request for a one-cell query (the executor may send the same result again); (5) the structure is
read by one probe per stage; after a change notice verified queries that name something that no longer exists are
carried without a run, the rest is re-run by batched probe (two batches per request), what reproduces its value
stays (value confirmed after the change), what does not is carried: up to 8 carried tests are re-derived by the
solver on the new structure against the value confirmed BEFORE the change, shown as worked examples with that label,
and never used to propose a result; (6) every probe is an action of the request it runs in and is counted by the
environment like any query.
**Deviation from the task as given, decided on the offline numbers:** the hold for a one-cell query fires only after
a last result of more than 8 cells, not after every larger result. Offline (all 104 recorded default runs) 84% of
right answers end on a larger result; the stated value was read off wrongly after 3% of last results of 2-3 cells,
7% of 4-8, 10% of 9-20 and 22% of larger ones, and a query costs 1/15 of a right answer: below about 9 cells a hold
that buys a query cannot pay even if it fixed every mis-read. In the pilot the unrestricted hold fired on 11 of 20
requests.
Offline go/no-go done first (`r9_offline_scalar_all.json`, `r9_offline_solver.json`; the 12 current-system runs of
the round-7 confirmations, 480 requests, 122 wrong, Haiku solver, $0.39): (a) a reproducing query for 58 of 122 wrong
answers within three rounds (44 in the first, 11 in the second, 3 in the third; one of them a small whole number;
its (entity, field) pairs equal the reference solution's in 42 of 58); 287 of 358 right answers give a verified
query of their own (227 by selecting the cell; all 227 reproduce when run); at the change 159 of 181 verified
queries still reproduce their value, 22 break and all 22 were re-derived in one round; (b) the four most similar
solved tests available before a request read ALL (entity, field) pairs of its reference solution in 94 of 480
requests (23 of the 122 wrong ones), the whole archive in 144 (38 of 122) -- a low ceiling: at most a third of the
wrong answers had their reading in the archive at all, hence ten examples; (c) the one-cell rule by itself is
certain to fix 2 of 122 wrong answers (15 of 697 over all recorded runs: the last result was one cell and was the
stated value); in 29 of 122 (140 of 697) the stated value stood in a larger last result.
Expected probe cost: about 10 first-round solver probes, 2 structure probes and 2-4 re-run probes per run, 0.35-0.45
queries per question, about -0.02 reward. **I expect "not distinguishable" with a small positive sign (0 to +0.04):**
by (b) the archive can prevent at most about three of ten wrong answers per run and will prevent fewer.
Read-outs (`archive_report.py`, `repair_report.py`): mean and range of reward per arm (6 runs), per order, by half,
new - pre per pair and pooled; wrong answers by half and by class (benchmark tags, as in rounds 7-8); the repeat
rate of error causes for both arms by the round-8 offline replay; the share of requests whose final result went out
through a one-cell last query and their accuracy, the holds and what was right afterwards; the share of requests
shown worked examples and their accuracy; the archive's counts (solved by own query / by the solver / unsolved /
survived the change / carried / re-derived; solver calls); queries per question split executor / system; cost per
instance; distance to plain Opus 0.555; the VM's load average before and after each wave and the share of queries
that hit the 10 s limit.
Rules fixed now: "improved" needs pooled new - pre >= +0.10 AND at least 5 of 6 pairs positive; within +-0.10 is
"not distinguishable" (reported with its sign and the number of positive pairs). **Load rule:** a wave in which more
than 8% of all queries of its four runs (executor and system) hit the 10 s limit is discarded whole and run again
once under a new letter; if the repetition exceeds 8% as well it is kept and flagged. No wave is started while the
VM's 1-minute load average is 6 or more. A run that dies on a provider error or persistent refusal is restarted from
the beginning (3 attempts); no rewording, no fallback model.
