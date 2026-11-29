# AR — adaptive, progress-aware resource management

Operator directive 2026-11-29e (`docs/amendments/2026-11-29e_adaptive_resource_management.md`). Code commit
`883741b1` on `feat/cam-live`. Files changed: `runtime/budget.py` (new), `runtime/loop.py`, `runtime/tasks.py`,
`harness/auth/{limits,policy,evaluate}.py`, `tasks/discord_100_planning.yaml`. Tests:
`tests/runtime/test_ar_adaptive_budget.py`, `tests/harness/auth/test_ar_adaptive_limits.py`.

## What is soft and what is hard

| Bound | Adaptive task (`limits.adaptive.enabled: true`) | Task with fixed limits |
|---|---|---|
| `duration_s`, `compute_s`, `max_decisions`, `max_external_actions` | **soft**: initial budgets, extended by the runtime while the run makes progress; the authorization service does not enforce them | hard, as before (runtime and service) |
| `money`, `money_per_action`, `money_per_day` | **hard** (service and runtime); never extended | hard |
| signed authorization window (`not_before` / `not_after` of the record, the rental deadline) | **hard** (service: `L-WINDOW`); required in live mode (`L-ADAPTIVE` without it); the runtime stops at a checkpoint `stop_before_window_end_s` before it ends | hard (service) |
| existing rate limits (per destination, writes, global writes, primitives, per-tool) | **hard**, unchanged | hard |
| `limits.adaptive.external_actions_per_hour` | **hard** (service: `L-RATE-EXTERNAL`, sliding hour, every declared external step and every undeclared external primitive); required (`L-ADAPTIVE` without it, and the task loader refuses the file) | — |

The adaptive block is part of the task file, so it is part of the TaskSpec hash the operator signs: a runtime or
learner that presents a task with a different block (a higher rate, adaptive switched off) gets `P-LIVE-AUTH` /
`P-TASK-MISMATCH`. The learner never receives the block (`learner_view` drops it) and has no call that changes a
budget; it influences a review only through the results of the actions it chooses.

Carrying the block: the YAML says `limits.adaptive`; `parse_task` stores it as `TaskSpec.resources["adaptive_limits"]`
because the `Limits` contract has a fixed set of numeric fields (adding a field would change every task's hash).

## The review (runtime, `runtime/budget.py`)

Triggered when a soft budget is reached, and every `review_every_decisions` (W) decisions. It reads the last W
decisions from the runtime's own records (waits excluded; `internal.*` operations excluded as bookkeeping):

* **new results**: environment actions that executed and whose result fingerprint (status, failure, observation text
  and quantities, volatile parts such as times, ids and long numbers removed: the normalisation of
  `agent.result_signature`) was not returned before in this objective;
* **repeats**: environment actions (executed or refused) repeating an earlier operation with the same arguments and
  an identical result fingerprint;
* **verified effects**: executed `external_write` actions the environment confirmed (`ActionResult.verified`) that
  are not such a repeat; and a rise of the verifier's signed value since the previous review.

Raw activity, tool execution and spent compute never count. The fingerprint is computed by the runtime, not taken
from the learner's `result.new` resolution, so the learner cannot report its way to an extension.

* **Progress** (a verified effect, a verifier gain, or new-result share >= `min_new_share` with repeat share <=
  `max_repeat_share`): every reached soft budget grows by `extend_fraction` x its initial value; consequential event
  `budget_extended` with the evidence. A regular review with progress logs `budget_review`.
* **Stall**: consequential event `budget_review_stalled`; CAM receives a factual observation (`via:
  budget_review`, quantities `runtime.review.*`), e.g. "of the last 12 decisions, 12 were environment actions
  (sandbox.list_files x9, ...); 1 returned a result not returned before in this objective; 9 repeated an earlier
  action (same operation and arguments) with the same result; 0 made a change the environment confirmed. Used so
  far: ...", plus the rule that applies next. No advice. `probation_reviews` stalled reviews in a row are tolerated
  (a reached budget is extended once more on probation); the next stalled review stops the objective with status
  `exhausted`, reason `stalled: ...`. Progress resets the count.
* **Window**: the runtime reads the window end from the service (`limits_state`, at most once a minute, so a newer
  record that extends the window is picked up) and stops `stop_before_window_end_s` before it (event
  `budget_window_end`, status `exhausted`); its wake-up deadline includes that time.

Every stop path ends through `_end_objective` / `_finish`, which commit a forced learner checkpoint (the stall stop
may first measure pending outcomes, never past the window stop). Budget state (current limits, extensions, review
counters, fingerprints) is in the sealed state and survives a restart (`test_the_budget_state_survives_a_restart`).
`state.json` shows it under `adaptive_budget`; `limits` rows of soft budgets carry `initial` and `soft: true`.

## Planning task thresholds (`tasks/discord_100_planning.yaml`)

Initial budgets unchanged (duration 21600 s, compute 7200 s, 120 decisions, 60 external actions, money 1).
`review_every_decisions: 12` (about 40 min at attempt 6's pace of ~18 decisions/hour), `extend_fraction: 0.5`
(+3600 s compute, +60 decisions, +30 external actions, +10800 s duration per extension), `min_new_share: 0.25`,
`max_repeat_share: 0.5`, `probation_reviews: 1`, `external_actions_per_hour: 20` (attempt 4 met Discord rate limits;
the per-tool and per-destination limits stay), `stop_before_window_end_s: 900`. `stop_conditions` unchanged (all
are schema values; the soft-budget names still describe the stop of a stalled review).

## Not changed

Matched budgets for controlled comparisons (eval harness, arms, validation, experiments) use tasks without an
adaptive block and behave exactly as before (`test_a_task_with_fixed_limits_behaves_as_before`,
`test_a_task_with_fixed_limits_keeps_its_totals`, the existing loop / tasks / limits test files). Staging task files
are unchanged. The learner's own notion of its deadline (`agent._deadline`, from `learner_view`'s `duration_s`) is
the initial duration; the decision records' `situation.remaining` shows the current soft budgets.

## Launch

Nothing new in the signed record: the rate and the thresholds are in the task file it signs; the record's `budgets`
for the soft totals are ignored for an adaptive task, its money budgets still apply, and its window is the hard
time bound. Choose `HOURS` so that the window ends before the rental deadline with time for the backup; the run stops
at a checkpoint 15 minutes before the window ends. A run must use a code snapshot that contains `883741b1`.
