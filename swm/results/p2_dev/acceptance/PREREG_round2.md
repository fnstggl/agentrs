# Pre-registration: Round-2 acceptance runs (A, B, E, G-R2, H2, I) under the R2.0 protocol

Status: **approved by the coordinator's review (about 02:30 UTC, 2026-12-10), nothing run.**
- Written 2026-12-10, about 02:00 UTC.
- Updated about 02:20 UTC with the knowledge-quality team's R2.2–R2.4 (4d3eb8c).
- Updated about 02:45 UTC with the review's decisions 1–6:
  - H fixtures bypass the learner write path;
  - G-R2 is added;
  - the plain baseline is included;
  - caps, timing and freeze.

It becomes binding when committed with the frozen snapshot (see "Freeze"). All costs below are estimates.

## What changes from round 1

| | Round 1 (live A, E, H; A ablation) | Round 2 |
|---|---|---|
| executor budget | 20 turns, 40 actions | **AutomationBench protocol** (`AB_PROTOCOL`): 50 turns, no action cap, last turn's calls not executed |
| budget visible to the executor | no | yes: a `[budget]` line after every tool result |
| repetitions | 1 (A ablation: 3) | **≥ 3 per arm** for A and E, with a cluster bootstrap over tasks (repetitions averaged within a task) |
| L1 | fires on any big surprise or repeated error; notes may prescribe | **R2.5 gate**: no call on successful reads or on errors that state their cause; notes diagnose; chains scored by outcome |
| learned procedures | none | **R2.1**: the learner may write `procedure` entries; L0 checks their triggers and injects them |
| retrieval | global BM25 statistics | **R2.7**: scope-local statistics (99ae5f3) |
| knowledge write path | wave 2, no write policy | **R2.2–R2.4** (4d3eb8c, `archaeology/P2_round2_knowledge.md`) with the repository write policy **enforced** in every arm: `SWMConfig(knowledge_write_policy="enforce")`, harness flag `--write-policy enforce`, written into each new system's `repo.json` at creation |
| episode-scoped entries | n/a | served only in their own episode: the runtime passes the episode's evidence id as retrieval context (briefing, `wm` pull channel, procedures) |
| L3 duplicate finders | lexical Jaccard, one kind | `method="signature"` (fact and rule as one class; a mixed-kind group is merged in place); under the enforced policy a merged general entry that lacks support stays a hypothesis |
| L2 prompt | no refusal handling | names the refusal tags `[outcome]`, `[ids]`, `[duplicate]`, `[scope]`, `[promotion]` and the response to each (open a question; restate without ids or `episode_scoped`; `kn_confirm` / `same_as` / `distinct_from`; keep the observed scope; leave it a hypothesis) |
| scopes | `ab/<app>` | unchanged: `ab/<app>` (task-family scopes considered and not adopted, see below) |
| flagged tasks | not reported | the four tasks with an unsatisfiable Slack assertion are **flagged and kept** |

- **Baselines.** Every baseline is re-run under R2.0. No round-1 number is reused as a baseline.
- **What gets credit.** The harness changes (R2.0 budget and budget line) go to every arm. Learning is credited only
  with differences *between* arms that share the protocol.

## Freeze

- **Code.** A snapshot of the working tree, recorded by git tree hash, with the Round-2 code complete:
  - R2.0, R2.1, R2.5, R2.6 and R2.7 here, and R2.2–R2.4 from the knowledge-quality team (4d3eb8c);
  - the integration of R2.2–R2.4 listed in the table above;
  - the round-2 driver `experiments/p2/round2.py` and its stream worker `r2_stream_worker.py`.

  The A-ablation snapshot (dd21e40) is not reused.
- **How.**
  - `experiments/p2/r2_freeze.sh` writes the git tree hashes of `swm/src`, `swm/experiments/p2`, `swm/tests` and
    `swm/archaeology/raw/P2_env` (the AB reservation the env reads). It uses a temporary index; HEAD and the real
    index are untouched.
  - Other teams' uncommitted work in progress is not frozen. `swm/src/swm2/skills` and its tests are taken from
    HEAD, and the paths left out are listed in `SNAPSHOT.txt`. The skills team was editing those files at freeze
    time (after review 3).
  - It exports exactly those trees to `/home/user/swm_ext/p2_snapshots/r2_<src tree[:12]>/`, read-only, with
    `SNAPSHOT.txt` and `files.sha256`.
  - The coordinator commits before the first paid call. Every frozen file must be committed as frozen: for each
    path in the snapshot, the committed blob equals the snapshot's. If the skills work in progress is committed in
    the same commit, the `swm/src` tree hash differs only under `swm2/skills`.
  - A skills change made after the freeze does not enter the snapshot.
- **Runs.** `experiments/p2/round2_launch.sh SNAPSHOT CRIT CAP [args]`.
  - It refuses if the snapshot's files hash differs from `SNAPSHOT.txt`.
  - It imports the snapshot (`SWM_SRC`, `PYTHONPATH`), pins the ledger (`SWM_COST_LEDGER` = the track's
    `results/cost_ledger.jsonl`) and uses the AutomationBench venv.
  - Bundles go to `results/p2_dev/acceptance/round2/<crit>/ab_live/`, and logs to `round2/logs/`.
- **Recorded freeze.** (filled in at the freeze; see the end of this file)
- **Model.** ds-flash for executor and learner, with thinking off.
- **Run ids.** `p2acc_live_<crit>R2_<date>`: `AR2` (all three A arms), `BR2`, `ER2`, `GR2`, `HR2`, `IR2`.
  - One cap per run id.
  - The total cap of $12.00 covers every run id of that pattern and nothing else (`acceptance.in_total`).
- **Tests.** At the frozen tree the full suite has 0 failures in both venvs: the AutomationBench venv
  (`swm/tests`) and system Python (`tests`, and the knowledge, wm and sandbox tests). They are run on an export of
  exactly that tree, not on the working tree, because the working tree holds other teams' work in progress.
- **Write policy.** `--write-policy enforce` on every criterion and arm (learned, fresh, ON, OFF, small, large).
  - The exception is the plain arm, which has no knowledge in the loop: the policy is in its `repo.json`, but
    nothing reads or writes the repository.
  - The bundle records `write_policy`. A bundle that says `off` is not a round-2 result. The one exception is
    G-secondary, which is round 1's rule by definition.
- **The write policy is frozen as committed.** It is not tuned against round-1 A's entries or against round-2 output.
  Any change after the freeze needs a new pre-registration.

## Criteria, slices, arms

S is the sales dev list shuffled with `Random(0)`, as in round 1. R is the hr list and M the marketing list, both
shuffled the same way (see `PREREG_live_H2.md`). All criteria use `experiments/p2/round2.py`.

| crit | stream / probes | arms | reps | primary outcome |
|---|---|---|---|---|
| **A** | Stream `S[0:40]`, learning on (L0–L3). Probes `S[52:87]`: 35 unseen tasks, learner frozen. These are the round-1 ablation's probes, so the results can be compared across protocols. | **learned** (a copy of the stream's system), **fresh** (empty repository, fresh WM, same config) and **plain** (the executor alone; decision 3). Every probe repetition runs on its own copy. | 3 | learned − fresh probe score, cluster CI95; learned − plain and fresh − plain beside it. Also the existing A checks: kinds, provenance, authorship, predictive ablation |
| **B** | A-R2's learned system ($0): prequential on its stream's own transitions, plus 300 transitions sampled with `Random(0)` from the logged steps of A-R2's learned-arm probe episodes | world model vs frequency baseline ($0) vs **LLM predictor** (written and dry-run tested; one ds-flash call per sampled step) | 1 | accuracy and log-loss; `accuracy_gt_llm`; counterfactuals on `S[52:55]` |
| **E** | `S[0:30]` | in-task learning ON vs OFF; independent stream pairs, run in parallel | 3 | ON − OFF score, cluster CI95; chain instances with outcome (`resolved`, episode score) |
| **G-R2** | A-R2's stream and probes | deployed (A-R2's learned system) vs raw-accumulation replay of the same stream ($0 to build) | 3 (raw probes; deployed reuses A's) | size drop (entries, tokens); deployed − raw probe score, cluster CI95; recoverability |
| **H2** | hr: learn `R[0:40]`; recall `R[40:50]`; score `R[50:74]` | small vs large system | 3 (score probes) | as in `PREREG_live_H2.md` |
| **I** | marketing `M[0:10]` | one stream SIGKILLed inside the L2 session of task 5 (when that session asks for its second learner turn), then resumed | 1 | equality at restart (briefing, predictions, WM, repo content, tree and head) and stream continuity |

- **Plain baseline (decision 3: included).** The "no learning" condition of §10's comparison list.
  - Config: `use_knowledge_plugin=False`, `use_wm_plugin=False`, `wm_predict_tool=False`, `procedures=False`,
    `in_task_learning=False`, `l2=False`, `l3_every=0`, `skills=None` (`round2.plain_config`).
  - It runs under R2.0, budget line included.
  - It shares A's run id and A's probe schedule (repetition-major: learned, fresh and plain within each
    repetition).
- **Flagged tasks.** `S[0:40]` contains 2 of them (positions 22 and 33), and `S[0:30]` contains 1 (position 22).
  `S[52:87]` contains none. They stay in, and every result reports them separately.
- **Parallelism.** Probe repetitions, E's stream pairs and B's predictor calls run in threads (`--workers`). Each
  thread uses its own system copy and its own LLM clients; ledger writes are locked. Workers do not change any
  outcome definition.

## H fixtures (decision 1)

- The distractors D1 and D2 are **test fixtures, not learner writes**. They are inserted through the repository API
  (`swm2.core.fixtures.fixture_transaction`), bypassing the learner write path. The git author is `fixture:H`, and
  they keep their generated statuses.
  - For that one transaction, the enforced policy is suspended in memory; `repo.json` is unchanged.
  - Gap, listed for the knowledge layer: it has no sanctioned fixture insert under an enforced policy.
- This keeps H2's difficulty the same as round 1's.
- The authorship check counts the class `fixture` separately (`authorship_large` in the bundle). Fixture content
  never counts as human content or as learned content.
- **Secondary diagnostic only:** the conform variant (`conform_fixture`, recall on a large system whose fixture was
  conformed to the policy). On toy, 682 confirmed entries become hypotheses and 150 briefs become episode-scoped.

## G-R2 (decision 2; recorded in ARCHITECTURE_V2 §9.2)

- **Why.** R2.2–R2.4 move compression to write time: restatements are merged or refused when written. The round-1
  rule (L3 alone over a grown repository) no longer measures where the deployed system compresses. On toy, G
  passed before R2.2 (54 → 26 entries) and fails after it, under both policies and with either finder.
- **Primary (system level).** The deployed system (write policy enforced, plus L3) against a raw-accumulation
  counterfactual of the same A-R2 stream.
  - **Counterfactual, built at $0** (`round2.replay_raw`).
    - For each stream episode, in order: L0's files as logged, then every logged learner write call of that
      episode's L2 session.
    - The round-1 write path is used: the learner tools' hygiene is switched off in-process, and the repository is
      created with the policy off.
    - There is no L3 consolidation.
    - Both arms keep the deployed world model.
  - **Caveat.** The live learner saw the refusals and adapted to them, so the replayed log is not exactly what a
    learner without the policy would have written. The replay applies refused writes and the adaptations alike.
  - **Size.** Active entries and tokens (`compression_report`). A pass needs ≥ 30% fewer in the deployed
    repository on both.
  - **Probes.** Both repositories on A's probes `S[52:87]` × 3. The deployed arm reuses A-R2's learned-arm probe
    runs; only the raw arm is paid (run id `GR2`).
  - **Equivalence.** Cluster CI95 lower bound of deployed − raw > **−0.10**. The margin is set now.
  - **Recoverability.** Every item removed from the deployed repository must be recoverable from git:
    - entries no longer active at head (retired, merged or superseded) are readable at head;
    - deleted files are readable in history.

    Refused writes never entered the repository; they are logged in A's `learner_calls.jsonl`.
- **Secondary (mechanics, $0).** Round 1's rule: L3 alone over a toy repository grown with the policy off
  (`round2.py G-secondary`).

## Write-policy diagnostic (reported, not a criterion)

Every bundle carries `write_refusals` (`experiments/p2/acceptance.py:write_refusals`). It holds:
- learner write calls, each counted once even when a system was copied for probes;
- restatements merged at write time (`merged_at_write`);
- calls the policy refused, the refusal rate, and counts by tag and by tool;
- the first 12 refused calls (tool, tag, kind, brief, reason).

Every round-2 result reports them. They are not used to change the policy or to re-run anything.

- **Toy-fake check ($0, Verified).** Criteria A, B and E–I ran under `--write-policy enforce` and under the default.
  - Statuses are the same either way: B, E, H and I pass; A, F and G fail.
  - The 30-task stream logs 126 learner write calls: 7 refused (2 `[outcome]`, 5 `[duplicate]`) and 20 merged at
    write time.
  - H's synthetic distractors are fixtures, inserted with author `fixture:H` and kept as generated (decision 1,
    above). The conform variant is a secondary diagnostic only.
  - **G (round-1 rule) now fails on toy.** It passed (54 → 26 entries) before R2.2. L3 finds no duplicates, with
    either finder, because R2.2 merges or refuses restatements at write time. Hence G-R2 (decision 2).

- **Known weakness (Source: `P2_round2_knowledge.md` §5–6, their replay of round-1 A, counterfactual).**
  - Of A's 90 `kn_add` calls, the policy would refuse 29: 20 by the outcome gate and 9 for identifiers.
  - Of 25 entries the diagnosis graded, it would refuse 11. These are 2 of the 3 wrong entries, 2 unverified entries
    and **7 correct ones**.
  - The outcome detector reads domain words such as "scoring" and "rubric" as grading claims.
- **Expectation.** A live learner sees the refusal and can respond (open a question, restate). The rate we measure is
  therefore not comparable one-to-one with the replay's 29/90.
- **Round-1 reference (Verified, $0).** Live A (round 1, no policy) logged 135 learner write calls and 0 refusals.

## Scopes: task-family scopes considered, not adopted

The knowledge-quality team notes that one scope per app makes widening and "same-scope contrast" vacuous (§6, and §7 open
item 1). A task-family scope would have to come from agent-visible task metadata only.

Measured on the 87 sales dev tasks, at $0 (`experiments/p2/r2_family_scopes.py` →
`results/p2_dev/round2/family_scopes_sales_dev.json`, counts only):
- **What the agent sees per task.** There is 1 system prompt and 1 tool list (`api_search`, `api_fetch`,
  `base64_encode`) for all 87 tasks. Only the instruction varies.
- **Services named in the instructions.** Matching against the 47 services of the agent-searchable API catalog:
  - 41 of 87 instructions name no service;
  - the rest form 19 distinct service sets (15 tasks name only Salesforce).
- **Not used.** The task name and the services the task's world allows are benchmark metadata. The second is derived
  from the assertions, which are grader data.

**Decision for round 2: keep `ab/<app>`.** An instruction-derived family would be a heuristic classifier that leaves
half the tasks unassigned. It would also cut retrieval across families, and A's probes are other tasks. Widening and
contrast checks therefore stay weak on AB in round 2. This is reported as a limitation, not fixed by tuning.

## Cost estimate

Basis: `results/p2_dev/round2/cost_estimate_50turns.json`, computed from live A's ledger (off-peak).

- The executor's cost per turn is flat at about $0.00035, because of caching.
- At 20 turns: $0.0063 per task, plus $0.0043 per task for L1, L2 and L3.
- Under 50 turns, episodes that were capped run longer. The **central** estimate extends them to 40 turns; the
  **upper** estimate extends them to 50.

| unit | central | upper |
|---|---|---|
| frozen probe execution | $0.0094 | $0.0109 |
| learning-stream task (executor + learner) | $0.0137 | $0.0152 |

| crit | run id | composition | central | upper | cap (upper + 15%) |
|---|---|---|---|---|---|
| A | `AR2` | 40 learning tasks + 35 × 3 × 2 = 210 probe execs (learned, fresh) | $2.53 | $2.90 | |
| plain baseline | `AR2` | 35 × 3 = 105 probe execs | $0.99 | $1.14 | |
| **A total** | `AR2` | | $3.52 | $4.04 | **$4.65** |
| B | `BR2` | A's stream ($0) + 300 LLM predictions (revised, see below) | $0.12 | $0.23 | **$0.27** |
| E | `ER2` | 30 × 3 × 2 = 180 learning tasks | $2.47 | $2.74 | **$3.15** |
| G-R2 | `GR2` | raw arm: 35 × 3 = 105 probe execs (replay $0; deployed arm reused from A) | $0.99 | $1.14 | **$1.32** |
| H2 | `HR2` | 40 learning tasks + 24 × 2 × 3 = 144 score execs (recall $0) | $1.90 | $2.18 | **$2.51** |
| I | `IR2` | 10 learning tasks + 1 re-run L2 | $0.15 | $0.17 | **$0.20** |
| **all** | | | **$9.15** | **$10.50** | **total cap $12.00** (decision 4) |

- **B, revised.** The earlier $0.09/$0.12 was too low. Prompts were measured on round-1 live A's 1,516 logged
  steps, built exactly as the predictor builds them (20 classes, the last 12 calls with results truncated to 300
  characters):
  - mean 5,684 characters, maximum 8,395;
  - about 1,600 and 2,400 tokens;
  - at $0.30 per 1M uncached input tokens plus about 40 output tokens, that is about $0.0004 per call (central) and
    $0.0008 per call (upper, nothing cached).
- **Caps.**
  - Per criterion: the upper estimate + 15% (decision 4).
  - The **total cap is $12.00** over every `p2acc_live_*R2_*` run id. The per-criterion caps sum to $12.10, so the
    total cap can bind first.
  - A guard stops a criterion at its cap, at the total cap, or at a peak hour. Pairs or tasks that are not complete
    are reported and not imputed.
- **Risk to the estimate.** The prompt grows to about 67k tokens by turn 49 (extrapolated). That is within the
  model's context, but a cache miss would raise the per-turn cost. The guard stops the run if spend passes the cap.

## Reading rules (pre-registered now, applied unchanged)

- **A.**
  - The learned arm helps if the cluster CI95 lower bound of learned − fresh is above 0. It hurts if the upper bound
    is below 0. Otherwise the result is inconclusive.
  - The same rule is reported for learned − plain ("SWM with learning vs nothing") and fresh − plain ("SWM
    scaffolding without learning vs nothing"). Only learned − fresh is credited to learning.
  - The existing A pass conditions are unchanged, and the task-score result is reported beside them.
- **B.** The round-1 thresholds apply, and `accuracy_gt_llm` is live. An unparsed LLM answer counts as wrong and is
  reported (`llm_unparsed`). A refused or failed call is excluded and counted.
- **E.**
  - **Pass** requires ≥ 1 chain instance whose `outcome.resolved` is true. "Next action differed" alone no longer
    counts.
  - ON − OFF is reported with the cluster CI95.
- **G-R2.**
  - **Pass** requires all of:
    - entries and tokens each fall ≥ 30% (deployed vs raw);
    - the cluster CI95 lower bound of deployed − raw is > −0.10;
    - nothing removed is unrecoverable.
  - G-secondary is reported as mechanics only.
- **H2.** As in `PREREG_live_H2.md`.
- **I.** The round-1 thresholds apply.
- **Invalid run.** A criterion with > 20% of episodes ending in API errors is invalid and is not re-run without a new
  pre-registration.

## Order and timing (decision 5)

DeepSeek is double-price 01:00–04:00 and 06:00–10:00 UTC on weekdays, and 2026-12-10 is a Thursday.
- The harness refuses to start in those hours, and its guard refuses any paid call in them. A criterion that runs
  into one stops and reports what is complete.
- The A task-score ablation (04:00 to about 05:00) runs first, as pre-registered.
- **After it, before 06:00:** only a criterion that can finish by 06:00 is started. That is I-R2 (10 tasks; round-1
  live A ran about 55 s per task at 20 turns), and only if the freeze is committed.
- **Otherwise, from 10:00 UTC:**
  1. A-R2, E-R2 and H2-learn start together.
  2. When A-R2 is done: B-R2 and G-R2.
  3. When H2-learn is done: H2-label ($0). Its `gold.json` hash goes to the coordinator, and H2-measure starts once
     it is committed. `measure` refuses if `gold.json` differs from the hash recorded at labelling.
  4. I-R2, if it did not run before 06:00.

Commands (from `/home/user/agentrs/swm`, with `SN` = the recorded snapshot):

```
L=experiments/p2/round2_launch.sh
$L $SN A 4.65 --workers 8      # stream, then 3 arms x 3 reps of probes
$L $SN E 3.15 --workers 6      # 3 reps x (ON, OFF) streams in parallel
$L $SN H2-learn 2.51
$L $SN B 0.27 --workers 8      # after A
$L $SN G 1.32 --workers 6      # after A
$L $SN H2-label 2.51           # $0
$L $SN H2-measure 2.51 --workers 6   # after the gold commit
$L $SN I 0.20
```

Each runs as a background job with logs on disk. Each criterion is reported when it finishes, with its CI and its
exact ledger spend.

## Recorded freeze (2026-12-10T02:53:50Z)

- **Snapshot:** `/home/user/swm_ext/p2_snapshots/r2_940c21a3f880/` (read-only). Its base is HEAD `005e4e1` plus
  this team's working changes.
- **Git tree hashes:**
  - `swm/src` `940c21a3f880150caf4e3d46c8146cb6c8326ecb`
  - `swm/experiments/p2` `fd0f65f41587f522edea55acd07e15ddc9e3d094`
  - `swm/tests` `4db516e4fffb00e86d890fbe9e2aa4404800968a`
  - `swm/archaeology/raw/P2_env` `db94cea99e644db0abb1d3e5bb7fa34f68ee04fb`
- **Files hash** (`files.sha256`, checked by `round2_launch.sh` before every run):
  `5d9762772a2e17b5bdaa64807a0c27dd522407d993386d8014a1f32f4bae0d5d`.
- **Left out, taken from HEAD:** the skills team's work in progress under `swm/src/swm2/skills` and
  `swm/tests/swm2/skills` (14 modified source files, 2 modified test files and 2 new files at freeze time, listed in
  `SNAPSHOT.txt`).
- **Tests on exactly these trees** (an export, Verified, 02:51–02:54 UTC). 0 failures in both venvs:

  | Venv | Suite | Passed | Skipped |
  |---|---|---|---|
  | AutomationBench | `swm/tests` | 217 | 6 |
  | system Python | `tests` | 171 | 11 |
  | system Python | knowledge tests | 112 | 0 |
  | system Python | wm tests | 78 | 0 |
  | system Python | sandbox tests | 40 | 0 |

- **Dry runs at $0** (scripted fake LLMs; mechanics only, not evidence):
  - on toy and on AB dev: A (all 3 arms), B (LLM predictor path), E, G-R2, G-secondary, H2 learn, label and
    measure, and I (SIGKILL inside L2, then resume);
  - from a snapshot, through `round2_launch.sh`: I.
