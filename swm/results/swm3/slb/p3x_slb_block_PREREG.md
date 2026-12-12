# Pre-registration: block-level reasoning learner on ServeLearnBench (banking_l1, window 0)

Written 2026-12-12, before the measured run `p3x_slb_block_m1`. Code state: branch `swm3/main` at c057bf009 plus
the uncommitted working tree of this task (block learner `src/swm2/learner/block.py`, its wiring in
`src/swm2/core/system.py`, runner flags in `experiments/swm3/slb/run.py`).

## Question

Does the current architecture learn the hidden policy of banking_l1 when the per-task L2 is replaced by one
reasoning session per block of 12 graded episodes whose rules are delivered as a compact turn-0 briefing, and does
that combine with thick skills (better score and fewer own actions in one system)?

## Development runs made before this document (all on banking_l1 window 0, ds-flash; listed, not counted)

| run | what | result |
|---|---|---|
| `p3x_slb_block_dev1` | R2B, 36 serving + first 12 test tasks (all hidden) | Hidden 25 (12 tasks); learner material cut the looked-up facts of earlier episodes at 460 characters (merchant category lost); rule fields too short (refused writes) |
| `p3x_slb_block_dev2` | R2B, full stream (84) + full test (41), after: table line 760 chars, field limits 300, two guidance paragraphs added to the learner instructions (split failures by attribute; documented numbers can be outdated; rule text without narrative) | Hidden 87.5, FS 92.0; serving hidden by block 0, 0, .5, .25, .5, 1, 1 |
| `p3x_slb_block_dev3` | R2BS (R2B + thick skills) and the same snapshot with skills off, full stream + full test, after one more guidance sentence (scope of a rule = the attribute values its evidence covers) | R2BS Hidden 87.5, FS 96.0, own actions 1.05 per test task; same snapshot with skills off: 87.5 / 96.0, own actions 6.49 (relative change -0.84) |

The frozen test set of window 0 has therefore been seen by development runs of this configuration (two full passes). The measured run is a fresh learning stream per arm; nothing is carried over from a development run.

## Measured run

`p3x_slb_block_m1`: scenario banking_l1, window 0 (84 serving tasks, then 41 frozen test tasks: 16 Hidden, 25 Fully
Specified), model ds-flash, 1 repetition, executor thinking OFF (max 4096 output tokens per call).
Learner of the block arms: `--learner-thinking --learner-max-tokens 32000` (reasoning on, effort high), block L2
only; all other learner jobs (skills synthesis, R1 notes) keep the plain client.

Arms (all tested on the same 41 test tasks, each on a private copy of the arm's frozen window snapshot):

| arm | spec |
|---|---|
| `R0` | preset R0: plain agent, nothing learned (no stream) |
| `R1` | preset R1: conventional notes file (one learner call per task) |
| `R2B` | `R2+l2_block=12+procedures=false+control.kinds=[constraint,pitfall,map_route,fact,prediction,source_hint,skill]+skills=none` |
| `R2BS` | the same as R2B with `skills_auto=true+skills_thick=true` and the skills component on (its own learning stream) |
| `R2BSn` | secondary control: R2BS's frozen snapshot loaded with the skills component off (`snapshot=R2BS+skills=none`) -- same rulebook, no skills |

What the R2B configuration changes relative to R2, and why (measured from earlier result files):
1. `l2_block=12`: the per-task L2 session is replaced by one session per 12 served tasks. In R2, hidden serving
   tasks scored 0 on 15/15 (`p3x_slb_policy_dev4`) and Hidden on test was 0 in every skills/thick run.
2. Delivery: the rulebook (header + one line per rule, budget 900 tokens) in the system prompt at turn 0.
3. `procedures=false`: no "Learned procedure" notes. In the frozen tests of R2 every task received 2.7-2.8 of them
   (810-1450 characters per task), triggered by generic counters (reads >= 1, no write yet) and retrieved by scope
   only; in 21-37 of 41 test tasks at least one note spoke only about another kind of request.
4. Controller without the kind `procedure`: its task-start item was, in 41/41 test tasks of
   `p3x_slb_thick_m1`, a decision graph distilled from experiences (about 200-250 tokens, lexical relevance
   0.13-0.25, floor 0.12); for a card transaction it listed the deny reasons of limit-increase requests.
   The remaining kinds (pitfalls, map routes, source hints, facts) stay.
5. `policy_learning` stays off (default).

Deviation from the task's wording that is fixed here, not after the fact: the rulebook is its own small store
(checkpointed in the system state), not a set of knowledge-repository entries, because the repository's write
policy refuses briefs that name record identifiers (`PAY-106` is a "ticket number") and roster rules consist of
such identifiers, and because consolidation and the controller would rewrite or re-serve the entries.

## Reported quantities

Per arm: Hidden and Fully Specified score (100 x mean reward over the test tasks of the category); own actions,
executor turns, executor prompt tokens and executor cost per test task; serving score by block of 12 (hidden and
fully specified separately); learner cost per serving task. Pairwise differences on the same test tasks with
percentile bootstrap 95% CIs, 10,000 resamples over tasks, seed 20261212
(`experiments/swm3/block/analyze.py`).

## Success criteria

- C1 (learning): R2B Hidden >= 85 and R2B Fully Specified >= 90.
- C2 (combination, score): R2BS minus R2B on all 41 test tasks: the 95% CI of the paired difference includes 0 or
  lies above it.
- C3 (combination, cost): own actions per test task of R2BS at least 50% lower than R2B (point estimate of
  mean(R2BS) / mean(R2B) - 1 <= -0.50; the bootstrap CI is reported).
Secondary, reported without a criterion: R2BS vs R2BSn (same rulebook, skills off), R2B vs R0 and R1, executor
prompt tokens and cost.

A miss is reported as a miss. Nothing is changed and re-measured after the measured run except: an episode whose
executor call failed (status `error`) is re-run by the runner's resume; a learning stream stopped by an executor
API error is resumed from its checkpoint. A block session that ends with a model error is retried once inside the
system (same block); a second failure is recorded and the stream goes on.

Diagnostic (only if spend allows, not part of the criteria): `R2Bt` = R2B's frozen snapshot tested with the
executor's reasoning on (`--thinking`), in a separate result directory `p3x_slb_block_m1t`, to separate the
executor-reasoning confound of the older integration (`p2dev_slb_v2_pilot`: Hidden 100 / FS 92 with learner AND
executor reasoning).

## Spend

Caps per run id (`--cap`): learning streams 0.45 (R2B), 0.80 (R2BS), 0.15 (R1); test 0.40. Task cap 3.00 USD
DeepSeek in total, development runs included.

## Launcher

`experiments/swm3/block/m1.sh` (learning streams of R1, R2B, R2BS in parallel, each resumed on infrastructure
failures; then the frozen test of the five arms; then `run.py analyze` and `experiments/swm3/block/analyze.py`).
Development spend before the measured run (ledger, run ids `p3x_slb_block_dev*`): 0.32 USD.
