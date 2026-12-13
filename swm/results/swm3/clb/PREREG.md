# CL-Bench `database_exploration`: does Haiku + SWM stores learn as it goes? (pre-registration)

Written 2026-12-12 before any call on the `default` schedule; replaces an earlier DeepSeek draft of the same day
(design changed by the user: Anthropic models, "do we learn as we go" first). Benchmark:
github.com/pgasawa/continual-learning-bench at commit `5f8c50e` (Apache-2.0, arXiv 2606.05661), unmodified, inside
the Colima VM (`experiments/swm3/clb/setup_vm.sh`, `live.sh`, `run_clb.py`). Adapter: `src/swm2/clb`, frozen at the
commit that contains this file.

## Questions
1. (primary) Does the reward of Haiku + SWM stores rise over the stream relative to the same Haiku system without
   memory?
2. Does cheap Haiku + SWM approach or beat expensive Opus without it, on reward and on cost per instance?

## Design: one task, schedule `default` (20 questions, a schema migration, 20 questions), canonical order, one run
| | system | model | pass |
|---|---|---|---|
| A | `swm_cl`: map + knowledge + verified actions, written by the block learner after every instance, placed in context at the start of each instance | `claude-haiku-5-5` (executor and learner) | the runner's stateful run |
| B | the same `swm_cl` | `claude-haiku-5-5` | the runner's built-in baseline (fresh system per instance) |
| C | `plain_cl`: the same executor prompt and loop, no stores, no learner | `claude-opus-5-5` | one sequential run (it has no state, so one pass is its stateless result) |
| B' (control, not an arm) | `plain_cl` | `claude-haiku-5-5` | one sequential run |

Why B': checked before the run without any model call, the runner's baseline worker serves instances 21-40 from the
ORIGINAL database and without the migration notice, while they are graded against post-migration answers. B is the
benchmark's official stateless number, but in stage 2 it is not "the same environment without memory". B' is that:
no memory, the live (migrated) database. C runs the same way as B', so C is compared with A and B' only.
All arms: adaptive thinking (no `thinking` parameter), effort left at the model default (medium for both models),
`max_tokens` 8000, through `swm2.llm_anthropic` (official SDK), every call in the track ledger under provider
`anthropic`. Prices: platform.claude.com/docs/en/about-claude/pricing, checked today (Haiku 5.5 $0.10 / $0.50 per
MTok, cache write $0.125, cache read $0.01; Opus 5.5 $4 / $20, $5, $0.20).
Opus instances: all 40. The 3-instance estimate on the development fixture cost $0.324 ($0.108 per instance,
about $4.3 for 40), below the $7 limit; had it been above, stream positions 1-10 and 21-30 would have been run.

## Measures
Per arm: mean reward (r_max = 1, so this is the normalised reward), accuracy, queries per question, tokens, cost,
cost per instance. For Q1: the per-instance reward curves of A, B, B'; gain A-B (official) and A-B'; mean reward
of the first third (instances 1-13) vs the last third (28-40), and per stage (1-20, 21-40); store growth per
instance (map / knowledge / verified-action entries and tokens at the start of each instance); and reuse per
instance, counted from the actions themselves: saved action templates that apply to an executed action (every
fixed part of the template occurs in it, in order, white space ignored: the same test a template must pass against
an executed action to be saved), map entities named in an action; plus the entries the executor cites in its `uses`
field (self-report, reported separately). Final store content.

## Reading rules (fixed now)
- One run of 40 instances; per-instance reward is near-bimodal (0 when wrong), so a mean has a standard error of
  about 0.07. Differences below 0.10 are "not distinguishable"; no significance claims.
- "Learns as it goes" is supported if A - B' >= 0.10 overall AND A's last-third mean exceeds its first-third mean by
  more than B' changes between the same thirds. If A - B' < 0.10 the answer is "not shown".
- Skills "doing work" = later instances execute actions that a saved template applies to; the count is reported
  whatever it is (in development it was 0 of 9 with whole-action skills, before templates were limited to pieces).
  A count alone does not show that reward came from the skill; that would need an ablation, which is not run.
- Q2: A "approaches" C if A's mean reward is within 0.10 of C's on the instances C ran; "beats" if higher by >= 0.10.
- Floor: if A, B' and C are all below 0.10, report that the task is out of reach and stop.

## Development (what was looked at)
`default` was not run. A `seed` override is ignored by the task's variants, so other seeds are not valid;
development used a hold-out fixture: questions 21-30 of `questions.json`, which the default schedule does not use
(it takes the first 20 and the 20 post-migration ones), on the original database, no migration. So the database of
stage 1 was seen in development; the migration was not. The adapter's prompts name no table, column, format or
answer of the benchmark (`SYSTEM` in `system.py`, `INSTRUCTIONS` in `learner.py`), and the adapter never reads
`query.metadata` (it carries the path of the live database file). Development results on the 10 hold-out questions
(Haiku; n = 10, noisy): stateless 0.61 / 0.62, stateful 0.71 / 0.53 in two runs, with reward 0.84 in the last third
of both stateful runs; the stateful failures after the first request were look-alike-format errors made with one
query, which led to one generic caution each in the executor prompt and the learner instructions. An aborted DeepSeek development run (92 calls,
$0.02) preceded the design change; nothing of it is reported as a result.

## Budget
Anthropic hard cap $15.00 for the whole task, enforced per run id: development <= $1.50; A+B `p3x_clb_m1_swm`
$1.50; B' `p3x_clb_m1_plain_haiku` $1.00; C `p3x_clb_m1_plain_opus` $7.00. DeepSeek: $0.02 spent, no more.
The repo's `icl` reference is not run unless budget is left at the end.

## Round 2 (appended 2026-12-12, before the A2 run)
Changes, all generic (`src/swm2/clb`, commit containing this paragraph): (1) KNOWLEDGE holds durable facts only;
notes about single requests go to a scratch list of 8 with eviction; a write that overflows a budget is kept and a
compaction session follows (oldest entries are evicted, and logged, only if that fails). (2) Change handling from
evidence: a new sentence in a request saying the environment changed, or a verified piece that now errors, marks
every map entry and piece STALE, requires one structure re-inspection before a final result in that request, and
the learner rebuilds; an error on an action naming mapped entities marks those entries stale. (3) Skills are no
longer written by the learner: pieces (runs of at least 8 tokens) are mined mechanically from the error-free
actions of at least 2 different requests with positive feedback; an application = a later action containing the
piece (the admitting test). Change handling was exercised only by unit tests: development (questions 21-30, no
migration; one run: stateful 0.61, last third 0.91, 2 trivial pieces mined, 0 applications) cannot trigger a
notice. **Check: one arm, A2** = the fixed system, Haiku 5.5, stateful pass only (`swm_cl_nb`), schedule `default`
with `run_index` 1: the benchmark's own permutation shuffles the questions within each stage; the migration stays
after instance 20 (checked without a model call). The default order was run once in round 1 and its traces were
read to diagnose round 1, so the questions are no longer unseen; the prompts still name nothing of the task.
Compared with round-1 A (0.597; stage 2 0.410), B' (0.320) and C (0.555), none re-run -- they ran in the other
order, so per-instance pairing is by question id, and order effects are confounded with the fixes. Read-outs:
stage-2 mean vs 0.410 and overall vs 0.597 (differences below 0.10 are "not distinguishable", one run each);
piece applications per instance, and mean queries of instances that applied a piece vs those that had pieces and
did not (descriptive: an application does not show that the piece caused anything). Cap $0.80
(`p3x_clb_r2_a2`); round-2 Anthropic cap $3.00.

## Round 3: `sales_prediction` with code skills (appended 2026-12-12, before the measured runs)
Task `sales_prediction`, schedule `default` (12 yearly instances, shell commands in the task's own container, whose
workspace persists), one run per arm, Haiku 5.5. **A** = `swm_cl_nb` (stores + code skills, stateful; the adapter
at the commit containing this paragraph). **B'** = `plain_cl` (same executor, no stores) run sequentially with
`clean_workspace_between_instances=true`: the workspace is wiped before every instance, but, like A, each prompt
still carries the benchmark's feedback on the previous year. The runner's own baseline (not run) is a valid and
stricter stateless control: a fresh container per instance and no previous-year feedback in the prompt. No Opus
arm: at Opus prices the tokens of Haiku's first development instance come to about $0.35, about $4 for 12, above
the $1.50 limit (a price conversion, not an Opus run). Code skills, generic and mechanical: a file the agent wrote
(read from its here-documents) that ran without error in a request whose outcome was not below the median of the
outcomes so far is registered with its header documentation, run command and outcome; the registry is shown at
the start of every request; a skill whose use precedes an outcome more than 0.05 below its previous one is flagged
(flagged twice: retired; good again: repaired); a new file that is a near copy of a skill is sent back once
("edit in place"). The adapter runs nothing itself: generated code runs only in the task container, which is
started with a memory ceiling (320 MB) because the VM is shared. Development: three 4-instance runs on worlds the
task GENERATES from other seeds (777, 778, 779; schedule `dev_gen`), never the frozen default corpus: rewards rose
within each (0.15->0.83, 0.53->0.90, 0.15->0.74); skills were registered in two and called in one instance.
Counted per instance from the executed commands: skills available, skills called (a registered file run or
imported), lines of new code (added lines of files written, plus inline code), steps, executor tokens. Read-outs:
A's reward curve against B'; skills called per instance (> 0? rising?); steps, new code and tokens of instances
that called a skill against those that did not. Rules: one run each, 12 instances, so a mean difference below
0.10 is "not distinguishable"; "skills do work" needs skills called in at least half of the instances that had
any AND fewer new lines or steps there than in A's first instances -- a call count alone is not proof of benefit,
and no ablation without skills is run. Caps: A $1.00 (`p3x_clb_r3_a`), B' $0.60 (`p3x_clb_r3_b`); round 3 $4.00.

## Round 4: isolating the code skill, and a callable skill (appended 2026-12-12, before the runs)
`sales_prediction`, schedule `default`, Haiku 5.5, one run each; round-3 A (0.850) and B' (0.683) are not re-run.
**A-noskill** = `swm_cl_nb` with `code_skills=off`: map, knowledge and notes as in round 3; no registry, no
skill description tool for the learner, and neither of the two executor rules that came with skills ("compute
many values with code in a file" and the CODE SKILLS rule), no copy guard. What still persists for it: the
benchmark's workspace (every file the agent wrote stays in the container), the previous-year feedback in each
prompt, and the stores. So A - A-noskill is the effect of registry + skill rules together, on one run each.
**A3** = `code_skills=on` with the skill made callable, by generic means only: the executor rule now says a skill
is called with this request's values as arguments or through a data file it reads, and its code is edited only to
fix or extend it; the registry shows each skill's call signature read from its text (argument names / positions,
data files opened) or says that it takes no inputs yet; a rewrite of a skill that changes only numbers and quoted
strings is sent back once per request. Counted per instance from the commands: calls of a registered skill
WITHOUT an edit of its code in that request ("unedited"), calls after an edit, new code lines, lines written to
data files (separately), steps, executor tokens. Read-outs and rules: reward curves of A-noskill and A3 next to A
and B'; a difference in mean reward below 0.10 is "not distinguishable" (12 instances, one run); "callable skill"
is shown if unedited calls occur in at least half of the instances after the skill exists and new code lines
there are below round-3 A's 17 per instance; if Haiku keeps editing in place, that is the result. Development:
one or two runs on generated worlds (`dev_gen`, now 6 instances, new seeds), never the frozen corpus. Refusals:
in-run retries, a run is restarted from the beginning if a refusal persists (no rewording, no fallback). Caps:
$0.60 per run (`p3x_clb_r4_*`); round 4 $4.00.

## Round 4, second task: `blind_spectrum_monitoring` (appended 2026-12-13, before the measured runs)
Schedule `default` (90 scans, 3 stages; one report per scan, no graded feedback is shown to the system), Haiku
5.5, one run per arm, all 90 instances (estimated well under $1.50 for both arms). **A** = `swm_cl_nb` with
`code_skills=off` (no shell here) and a learner session every 2 instances (`block=2`, for time). **P** =
`plain_cl`, the same executor without stores, run sequentially. Only a 6-scan smoke test preceded this, on scans
drawn from other seeds with the benchmark's own channel layout (rewards 0.20 -> 0.41 over the 6); no prompt or
code was changed after it. Read-outs: mean reward per arm and per stage (1-30, 31-60, 61-90), the curve in blocks
of ten, store sizes, cost. Rule: a difference in mean reward below 0.05 is "not distinguishable" (90 instances of
a smooth score). Refusals as before: in-run retries, whole-run restart (at most 3 attempts per arm), no rewording,
no fallback; if no attempt completes, the longest prefix is reported as such. Caps $0.60 per attempt.

## Round 5: the skills experiment on a very small model (appended 2026-12-13, before the first measured call)
`sales_prediction`, schedule `default`, 12 instances, one run per arm, executor AND learner `deepseek-flash`
(`ds-flash` through our `LLMClient`, api.deepseek.com); executor with thinking off, learner with thinking on (as on
ServeLearnBench); `max_tokens` 8000. The adapter is the round-4 code; the only additions are provider plumbing (a
separate learner client for the thinking setting, the DeepSeek key in the launcher). No prompt differs from round 4.
**P** = `plain_cl`, sequential, workspace wiped before every instance. **S** = `swm_cl_nb`, `code_skills=off`
(stores only). **K** = `swm_cl_nb` with code skills as built in round 4 (callable skill: signature in the registry,
values-only rewrites sent back once, unedited calls counted apart from edit-then-run). Order: P first; after its
first 3 instances, if the model is at the floor (rewards about 0 or below) or cannot produce the task's actions,
everything stops and that is the report. Read-outs: reward per instance for P, S, K; S - P (what the stores add)
and K - S (what the skill adds) with paired standard errors over the 12 instances; steps, executor input tokens,
new code lines, unedited and edited skill calls per instance; cost per instance, executor and learner apart. A
mean difference within two paired standard errors is "not distinguishable". If all three complete with budget
left, S and K are each run once more and K - S is reported for both pairs; nothing else. A run that dies on a
provider error is started again from the beginning (at most 2 attempts). Caps: $0.30 per run
(`p3x_clb_r5_*`), DeepSeek $2.00 for the round. No Anthropic call.

## Round 6: the other two tasks on the small model (appended 2026-12-13, before any round-6 call)
Executor and learner `deepseek-flash` (executor thinking off, learner thinking on, `max_tokens` 8000), same code
as round 5, no prompt change. Two arms per task, one run each. **`database_exploration`**, schedule `default`,
permutation 1 (`run_index` 1, the order of the Haiku A2 run): `plain_cl` sequential, and `swm_cl_nb` with
`code_skills=off` (the round-2 stores with the round-4 structural-error rule; no shell on this task).
**`blind_spectrum_monitoring`**, schedule `default`, 90 scans: `plain_cl` sequential, and `swm_cl_nb` with
`code_skills=off`, `block=2` (as the Haiku run). Per task the plain arm runs first; after its first 3 instances,
if the model is at the floor or cannot produce the task's actions, that task stops there. Read-outs per task:
reward curve, stages / thirds, queries (database task), cost per instance with executor and learner apart, store
sizes, and one table across models: plain ds-flash, ds-flash + stores, plain Haiku, Haiku + stores, plain Opus
where it exists, with cost per instance. The Haiku and Opus numbers are the earlier runs, not re-run; on the
database task plain Haiku and plain Opus ran in the canonical order and Haiku + stores in permutation 1, which is
stated in the table. Rules: database task, a mean difference below 0.10 is "not distinguishable"; spectrum task,
below 0.05. A run that dies on a provider error is restarted from the beginning (at most 2 attempts). Caps: $0.40
per run (`p3x_clb_r6_*`); DeepSeek $2.00 for the round ($4.00 with round 5). No Anthropic call.

## Rounds 5-6, additions (appended 2026-12-13, before the runs they describe)
(1) Repetitions: the `deepseek-flash` + stores arm gets 3 runs per task (plain `deepseek-flash` stays at 1):
`sales_prediction` S a third run; `database_exploration` two more runs in permutation 1; `blind_spectrum_monitoring`
two more runs, on the first 45 scans only if a 90-scan run takes more than about 20 minutes (the remaining scans
are then answered without a model call and excluded). Reported as reward against instance index, mean and range
over the 3 runs. (2) Frontier references, one run each, not re-run later: plain `claude-opus-5-5` (`plain_cl`,
sequential; no stores) on `sales_prediction` (12 instances, workspace wiped per instance, like B') and on
`blind_spectrum_monitoring` (all 90 scans). From this point the adapter requests no server-side model fallback for
any model (the round-1 Opus run on the database task used the client's default, which allowed it); a refused
request is repeated as it is and otherwise ends the run, which is then restarted. Cost: the full-run cost is
projected from the first 2 instances; if projection x 1.3 exceeds the run's cap ($10 sales, $8 spectrum) or the
two together would exceed $25, the run is stopped and the number reported instead. Budgets: DeepSeek $6.00 for
rounds 5-6 together; Anthropic $25 for the references. Score comes first in the reading: the question is whether
the small model with stores beats the plain frontier model.

Amendment (2026-12-13, before any of the runs it concerns; supersedes the lengths above for the spectrum task):
the stages of `blind_spectrum_monitoring` are 30 scans each. One `deepseek-flash` + stores run covers all 90 scans
(does it keep learning when later stages add structure?); its repetitions 2 and 3 and the plain Opus reference
cover the fixed prefix of scans 1-45, which contains the initial learning phase and crosses the first stage
boundary at scan 30 (scans 46-90 are answered without a model call and excluded). Plain `deepseek-flash` already
ran all 90. `database_exploration` stays at 40 instances (it must cross the migration at 20) and
`sales_prediction` at 12. DeepSeek budget for rounds 5-6: $9.00.
