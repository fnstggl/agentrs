# Pre-registration: NEO dev replication of the NeoCognition AutomationBench protocol (round 3)

Status: **final.** Drafted by Team NEO; lead decisions filled in and committed by the lead at about 04:55 UTC on
2026-12-10, before any paid call of this run. It is binding from that commit. Every live command refuses to start
unless this file's sha256 is given, the file is committed unchanged at HEAD, and it names the partition sha256
(`guards.require_prereg`, `launch_neo_ab.sh`). All costs below are estimates (`cost_model.py`; see "Caps").

## 1. Question

NeoCognition's stated AB protocol is: learn online on 100 tasks, freeze the learned model, test on 100 other tasks,
and compare executors with and without it. This run replicates that protocol on **development tasks only**. The
question: does a frozen SWM, learned online by a builder model, raise the success rate of a ds-flash executor on
other dev tasks? Which of its components carry the effect, and does a same-model builder (ds-flash) get it too?

The held-out evaluation (`AB_HO_ID`) is **not** part of this run. Its runner is behind `harness.py heldout`, which
always refuses in round 3 (`guards.heldout_guard`). No reserved task is opened, listed or run; `ABDev` refuses them.

## 2. Data: the partition

- File: `experiments/p2/neo_ab/partition.json`.
  - **sha256 `6498ad8fb0a1e2d92d03c4c372d1ab8cc1afb08728b50c9ca7defa9fcdcfc83b`**
  - seed 20261210; method `neo_ab.partition/1`.
- Source: the 444 names of `swm2.envs.ab.dev_task_names()`, split into:
  - `exclude`: 4 tasks, the 4 sales tasks of `AB_UNSATISFIABLE_DEV_TASKS` (an impossible Slack check);
  - `learn`: 100 tasks, in a seeded stream order;
  - `test_dev`: 100 tasks;
  - `practice_pool`: 240 tasks, reserved for Team SW's practice loop.
- Stratification:
  - Domain quotas use largest remainders, so `learn` and `test_dev` have identical domain counts: finance 17, hr 19,
    marketing 19, operations 15, sales 19, support 11.
  - Inside each domain, tasks are sampled systematically over (rarest app, then sha256(seed:name)) with a seeded
    start. App signatures come from `compute_allowed_services` on the agent-visible initial state; no assertion is
    read.
- Balance of learn vs test_dev:
  - total variation distance on domain 0.0;
  - total variation distance on primary app 0.14;
  - mean absolute difference in app share 0.0097.
- Overlap with round 2: `test_dev` was drawn preferring round 2's plain-baseline probe set (`round2.run_A`,
  `S[52:87]`, 35 sales tasks), within each domain quota. 19 of those 35 are in `test_dev` and 4 are in `learn`.
  Against the partition drawn with the same seed but no preference, 12 test tasks changed. The balance figures above
  include this preference; without it they are 0.12 and 0.0103.
- `partition.py summary` checks the partition: the sets are disjoint, together they cover the dev names, `exclude`
  equals the unsatisfiable list, and the file's hash recomputes.

## 3. Freeze

- **Code.** A read-only snapshot of the working tree, made like round 2's (`experiments/p2/r2_freeze.sh`: git tree
  hashes, a temporary index, other teams' work in progress taken from HEAD). It must contain this file,
  `partition.json` and the `neo_ab` package.
  - Lead decision: freeze into its own root, so that it cannot collide with round 2's `r2_<src tree>` directory:
    `R2_SNAP_ROOT=/home/user/swm_ext/p2_snapshots/neo experiments/p2/r2_freeze.sh`.
    - `swm2/skills` and `tests/swm2/skills` are taken from HEAD, the script's default exclusion.
  - The snapshot path is `/home/user/swm_ext/p2_snapshots/neo/r2_806963498841`, from src tree
    `80696349884141544579150c219f40f0664496d8`, computed before this commit.
    - The skills tests are run against the snapshot before the first paid call, and the result is recorded in the
      run directory.
- **Launcher.** `experiments/p2/neo_ab/launch_neo_ab.sh SNAPSHOT PREREG_SHA256 CMD CAP [harness args]`. It refuses
  (exit 2) unless all of these hold:
  - the snapshot's files hash equals its `SNAPSHOT.txt`;
  - this file's working copy, its HEAD copy and its snapshot copy all hash to `PREREG_SHA256`;
  - this file names the snapshot's partition sha256.

  It then pins the ledger (`SWM_COST_LEDGER`), imports the snapshot (`SWM_SRC`, `PYTHONPATH`), uses the
  AutomationBench venv, and writes to `results/p2_dev/neo_ab/`.
- **Harness guards on every live command.** Each of these refuses unless:
  - the ledger is pinned (`swm.llm` books to the existing track ledger);
  - it is off-peak (DeepSeek peak 01–04 and 06–10 UTC on weekdays is refused);
  - this PREREG checks out (`require_prereg`).

  While running, the harness enforces a per-command dollar cap (`--cap`) and a total cap over all `p2neo_live_*`
  run ids (`--total-cap 25`). A peak window that opens mid-run trips the guard at the next call.

## 4. Protocol (every arm)

- **Protocol.** `AB_PROTOCOL`: 50 turns; parallel calls in one response count as one turn; no action cap; the last
  turn's calls are not executed; a `[budget]` line follows each tool result; observation limit 6000.
- **Executor.** ds-flash, thinking off, max tokens 4096 (executor id `ds-flash|thinking=off|max_tokens=4096`).
  Optional arm (e) uses ds-pro, also thinking off.
- **Outcome.** `success` and `score` come from `dev.evaluate`, run evaluator-side as in every harness. Learning code
  never imports or calls a grader, and never reads hidden state or answers. A learning-stream task gives the
  learner only the outcome bit that the online protocol provides.
- **Test time.**
  - Each (variant, executor, repetition, task) unit runs on a fresh throwaway copy of the build's frozen snapshot.
  - Learning is off: no L1, L2 or L3 and no learner model. In-episode world-model updates stay inside the copy.
  - The copy is checked to start at the snapshot's knowledge head and is then deleted.
  - The snapshot's tree digest is checked before and after each test command (`snapshot_read_only`).

## 5. Arms

### 5.1 Shared no-memory baseline (arm a, `none`)

- **Config.** `components.plain_config()`: the executor alone, with the same executor inputs as round 2's
  `plain_config`. Protocol hash `19fa49dc977ec7c65fa1743f686bb559c21c9a13cc1cf346f13a688f9a9c2d8b`.
- **Run once, cache, reuse.**
  - Rows are cached per (protocol hash, executor, live/fake) in `<out>/baseline_cache/`. A result is keyed by
    partition sha256 and split.
  - The cache records the executor-path code digests. Reuse from other code is refused unless a reason is given;
    the reason is logged.
  - A rerun of cached tasks is refused unless `--force-baseline --reason '...'`; the reason is logged.
- **Round-2 reuse.** After round 2's A criterion has run, `harness.py import-round2 --bundle
  results/p2_dev/acceptance/round2/A/ab_live --snapshot /home/user/swm_ext/p2_snapshots/r2_940c21a3f880` imports its
  plain-arm episodes for the 19 overlapping `test_dev` tasks (3 repetitions each).
  - The import checks, for each episode, its protocol hash and that the executor is ds-flash with thinking off. It
    also checks that round 2's executor-path code equals ours. Episodes that ended in an API error are skipped,
    exactly as in our own runs.
  - **Known code difference.** `src/swm2/core/system.py` differs, because of Team MAP's wiring. The diff against
    `r2_940c21a3f880` was checked on 2026-12-10: it only adds code behind the `map_*` flags, plus one docstring.
    Every `map_*` flag is off in the plain config, and the other five executor-path files are identical. The import
    therefore runs with `--allow-code-diff "system.py: Team MAP's additive map wiring only (map flags off in the
    plain config)"`, which is logged. If any other file differs, the 19 tasks are run fresh instead (about $0.16).
- **Repetitions.** The remaining 81 tasks run once (1 repetition), unless the variance check (§8) says otherwise.
- **Per-task value.** A task's baseline value is the mean over its available repetitions: 3 for the round-2 tasks,
  1 for the rest.

### 5.2 Builds (one learning run each; frozen snapshot)

| build | builder (L1, L2, L3, skills) | learning budget per task | default |
|---|---|---|---|
| `swm_pro_1x` | ds-pro | 1x | yes (arm c) |
| `swm_flash_1x` | ds-flash | 1x | yes (arm d) |
| `swm_pro_4x` | ds-pro | 4x | optional |
| `notes_flash` | ds-flash, own Markdown notes (`swm.baselines` NOTES prompts) | one notes update per task | optional (arm b) |

- **Stream.** The online stream runs over `learn` in the partition's order. The executor attempts each task, then
  the builder learns from it: L1 in-task notes, an L2 session after the episode, and L3 consolidation every 10
  tasks and at the end. The knowledge write policy is `enforce`.
  - Skills: the `swm2.skills` component synthesizes and admits skills through the existing sandbox. Admission
    thresholds are unchanged.
- **Learning budget per task.**
  - 1x is the round-2 learner budget: L2 6 turns, 12 tool calls, 6 writes, 3000 tokens per call; L1 2 calls of
    1200 tokens; builder tokens 120,000 per task.
  - 4x multiplies the turns, calls, writes and builder tokens by 4. The ceiling is enforced per task
    (`TaskTokenBudget`).
  - Practice episodes: 0. Team SW's loop is a stub until integrated, and the stub is recorded.
- **Map** (Team MAP, `swm2.map`, `archaeology/P2_round3_map.md`). Every SWM build builds the software map:
  - `map_learn` is on: L0, no LLM, kept in the map's own repository `<root>/map`, with its head in the checkpoint
    and in `snapshot.json`;
  - `map_plugin` is on during learning, so the stream executor sees the card, as it sees every other component of
    the build;
  - the L3 summaries (`map_l3`) are off. Lead decision: off in the pilot and in the main run. L3 has never run on a
    live model, and the component under test is the L0 map.

  Because the L0 map is free, one snapshot is tested with the map card on and off.
- **Stream executor (lead decision):** the executor on the learning stream is either the builder model (default: ds-pro for
  `swm_pro_*`, as in NeoCognition's "the learner works the tasks"), or ds-flash for every build
  (`--stream-executor ds-flash`, about $3 cheaper; the SWM then learns from a ds-flash agent's episodes). Chosen:
  **the builder model** (ds-pro for `swm_pro_*`, ds-flash for `swm_flash_*`). This follows the stated NeoCognition
  setup, where the builder works the tasks it learns from.
- **Snapshot record** (`builds/<name>/snapshot.json`):
  - knowledge head, tree and content digest;
  - entry kinds;
  - skills library digest and admission status;
  - the software map: head, content digest, services and routes;
  - extras digest;
  - config, usage and learning cost;
  - the tree digest of the system directory;
  - `complete`: the whole stream ran. An incomplete build is not tested unless `--allow-incomplete '<reason>'`,
    which is recorded.

### 5.3 Test variants (executor ds-flash, `test_dev`, 1 repetition)

Components switched on at test time (`components.VARIANTS`):
- `kn`: knowledge, procedures and world model;
- `kn+map`: `kn` plus the bounded map card in the briefing (`map_plugin`, `map_tokens` 600);
- `kn+skills`: `kn` plus skills;
- `all`: knowledge, procedures, world model, map and skills.

Skills off means that skill entries are retired in the throwaway copy and the skill tools are not offered. Map off
means that no card is served; the map repository stays in the copy, unread.

| variant | role | default |
|---|---|---|
| `swm_pro_1x:all` | arm c, **primary** | yes |
| `swm_pro_1x:kn` | component contrast | yes |
| `swm_pro_1x:kn+map` | component contrast | yes |
| `swm_pro_1x:kn+skills` | component contrast | yes |
| `swm_flash_1x:all` | arm d (builder contrast) | yes |
| `swm_pro_4x:all` | budget contrast | optional |
| `notes_flash:notes` | arm b | optional |
| `ds-pro@swm_pro_1x:all` vs `ds-pro@none` | arm e | optional |

Units run repetition-major. Within a repetition, the task order and the variant order per task are seeded. A
resumed command runs only the units not yet done.

**Optional arms (lead decision):** none at commitment.
- An optional arm or build may be added only by a numbered amendment, committed before it runs, within the $25 total
  cap.
- New SWM variants come first, per the user's guidance that spend go to new SWM approaches rather than repeated
  baselines:
  - a practice-loop build, once Team SW's loop is integrated;
  - `swm_pro_4x`.
- The notes arm and the ds-pro executor arm are not planned.

## 6. Hypotheses

- **H1 (primary).** `swm_pro_1x:all` raises ds-flash success on `test_dev` over `none`.
- **H2.** `swm_flash_1x:all` raises success over `none` (a same-model builder; no small-model overclaim).
- **H3.** `swm_pro_1x:all` − `swm_flash_1x:all` > 0 (the builder model matters).
- **H4.** Component contributions: `all` − `kn` > 0; `kn+map` − `kn` > 0 (the map card); `kn+skills` − `kn` > 0
  (skills).
- **H5.** Executor cost per task under `swm_pro_1x:all` vs `none`. Two-sided; reported, not tested for a direction.
- Optional:
  - H6: `swm_pro_4x:all` − `swm_pro_1x:all` > 0;
  - H7: `swm_pro_1x:all` − `notes_flash:notes` > 0 (the brief's c − b);
  - H8: with executor ds-pro, `all` − `none` > 0.

## 7. Metrics and analysis

- **Per episode:**
  - `success` (0/1) and `score`;
  - executor cost in USD: executor calls only, as NeoCognition reports cost per task (learning cost is reported
    separately per build);
  - turns (executor responses), actions, skill calls and skill actions;
  - briefing tokens and knowledge pulls;
  - stop reason.
- **Paired difference.** For each pair of arms: the per-task mean over repetitions in each arm, the difference on
  the tasks both arms have, and a cluster bootstrap over tasks (2000 resamples, seed 0, percentile CI95;
  `acceptance.cluster_boot_ci`).
- **Reading** (`round2.reading`): "helps" if the CI95 lower bound is > 0, "hurts" if the upper bound is < 0,
  "inconclusive" otherwise.
- **Primary.** H1 is supported if and only if the CI95 lower bound of the success difference `swm_pro_1x:all` −
  `none` on `test_dev` is > 0. The primary is set by `--primary`, whose default is `swm_pro_1x:all`.
- **Secondary.** H2–H5 (and any optional arm that is included) are reported with CI95 and reading, without a
  multiplicity correction, and labelled secondary.
- **Errors.** An episode that errors (an exception, or a guard trip mid-episode) is logged with its reason and never
  imputed. Its task drops out of the pairs that need it, and the count is reported. If an arm covers fewer than 95%
  of `test_dev`'s tasks, it is flagged "incomplete" in the report, and so is every contrast with it.
- **The 4 excluded tasks** are not run in any arm.
- **Report.** `harness.py report` writes `summary.json` and `report.md` with:
  - the per-arm table;
  - the contrasts that differ in exactly one factor (builder, budget or components);
  - the build table: learning tasks, learning cost, skills admitted, entries by kind.

## 8. Variance check (decides the number of repetitions; no extra spend)

Round 2's plain arm ran 3 repetitions on 35 sales dev tasks under the same protocol. Before the main test phase:

1. Count the tasks whose 3 outcomes are not all equal ("discordant").
2. If 30% or more are discordant (at least 11 of 35; threshold confirmed by the lead), run a second repetition of
   the baseline on its 81 tasks and of the primary variant. That adds 181 episodes, about $1.58 central and $2.24
   high. The primary then runs in its own `test` command; the harness refuses any other `--reps` for the baseline
   and the primary, and anything but 1 for the other variants.
3. Otherwise run 1 repetition.

The decision and the count are recorded in `results/p2_dev/neo_ab/variance_check.json` before any test unit runs.
If round 2's A has not run when this phase starts, 1 repetition is used and the deviation is recorded.

## 9. Pilot (mechanics and cost calibration, not evidence): learning from about 05:00 UTC, tests from 10:00 UTC, about $2

- **Timing (lead decision).**
  - Both pilot learning runs start in the 04–06 UTC off-peak window.
  - A build stopped by the 06:00 peak guard resumes from its checkpoint under the same run id at 10:00 UTC, within its
    cap.
  - Test commands start only once both builds are complete, and only off-peak (10:00 UTC or later), so no test unit
    can be cut by a peak window.

- **Partition** (`--pilot`). The first 10 learning tasks of the stream (mixed domains: sales 3, hr 2, marketing 2,
  finance 1, operations 1, support 1). The 10 test tasks are taken from the 19 round-2 overlap tasks in `test_dev`
  (all sales), in sha256(seed:name) order.
  - The pilot partition's sha256 is `eca9a02c2723f934043e676bc453f627b90fc5da0915bba7736226ddc6b883d2`; its
    parent is `6498ad8f…`.
- **Builds:** `swm_pro_1x` and `swm_flash_1x`, each with the map (L0). The stream executor is the same as the main
  run's (§5.2).
- **Variants** (ds-flash, 1 repetition): `swm_pro_1x:kn`, `swm_pro_1x:kn+map`, `swm_pro_1x:kn+skills`,
  `swm_pro_1x:all` and `swm_flash_1x:all`. That is 50 test episodes.
- **Baseline:** nothing is paid. The no-memory rows are round 2's plain arm on the same 10 tasks, 3 repetitions
  each, imported with `import-round2` into the shared cache (`--baseline-root results/p2_dev/neo_ab/baseline_cache`).
  Round 2's A also starts at 10:00, so the pilot's paired comparison is computed (`report`) once A's bundle exists.
  The pilot's learn and test steps do not wait for it.
- **Where.** Output goes to `results/p2_dev/neo_ab_pilot/`, with run ids dated `<date>p` (`--date <YYYYMMDD>p`), and
  `--total-cap 2.00`.
- **Cost:**

  | stream executor | central | high | cap |
  |---|---|---|---|
  | ds-pro | $1.21 | $1.77 | $2.04 |
  | ds-flash | $0.91 | $1.34 | $1.54 |

  Per command:
  - learn `swm_pro_1x` (10 tasks): $0.63 central and $0.94 high with a ds-pro stream; $0.33 and $0.50 with a
    ds-flash stream;
  - learn `swm_flash_1x`: $0.15 and $0.22;
  - test: about $0.088 per variant ($0.44 central and $0.62 high for all five).
- **Go to the main run only if:**
  - fewer than 10% of units errored;
  - every snapshot stayed read-only;
  - each build has at least one knowledge entry and a map with at least one service;
  - the observed cost per unit is at most 1.5 times the high estimate (executor $0.0124 per ds-flash episode;
    learning task $0.094 for `swm_pro_1x` with a ds-pro stream, $0.022 for `swm_flash_1x`).

  Otherwise stop and amend this file.
- **Not evidence.** The pilot's outcomes are never pooled with the main run. Its 10 test tasks are all sales tasks.

## 10. Order of runs (main)

1. `import-round2` (after round 2's A), then the variance check (§8).
2. `learn --build swm_pro_1x`, then `learn --build swm_flash_1x`. Optional builds follow.
3. `baseline --executor ds-flash --reps 1`.
4. `test`: the default variants (and optional ones), 1 repetition.
5. `report`.

Order of learning runs does not affect the analysis: builds are independent. A build stopped by a guard is resumed
from its checkpoint under the same run id, within its cap.

## 11. Caps and stopping rules

Estimates are off-peak list prices, from the live A/E ledger rows and traces (`cost_model.py`, run 2026-12-10 about
04:40 UTC; rerunning it moves the cents as the ledger grows). The high scenario assumes every capped episode runs all
50 turns.

| item | central | high | cap (`--cap`) |
|---|---|---|---|
| pilot at 10:00 UTC, ds-pro stream (§9) | $1.21 | $1.77 | $2.04 (total cap $2.00) |
| shared baseline, 81 tasks x 1 | $0.70 | $0.99 | $1.15 |
| learn `swm_pro_1x` (ds-pro stream) | $6.30 | $9.40 | $10.80 |
| learn `swm_pro_1x` (ds-flash stream) | $3.29 | $5.04 | $5.80 |
| learn `swm_flash_1x` | $1.46 | $2.18 | $2.50 |
| each test variant, 100 x 1 (map card included where on) | $0.88 | $1.24 | $1.45 |
| default plan (2 builds, 5 variants, baseline), ds-pro stream | $12.81 | $18.74 | |
| pilot + default plan, ds-pro stream | $14.02 | $20.51 | |
| pilot + default plan, ds-flash stream | $10.71 | $15.73 | |

- **Total cap.** $25.00 over every `p2neo_live_*` run id, pilot included (`--total-cap 25`).
- **Per-command caps.** As in the table; a command stops when its cap is reached.
- **Stopping.** No interim efficacy look: the primary is analysed once, after every planned unit has run or has been
  logged as an error.
- **Stops for cause:**
  - the pilot go/no-go rule fails;
  - spend reaches the total cap;
  - more than 10% of the units of a test command error. The command is stopped and the cause recorded, and nothing
    is rerun without an amendment.
- **Deviations** are appended to this file as numbered amendments and committed before the affected command runs.

## Amendment 1 (05:07 UTC, 2026-12-10; committed before any test unit and before any main-run command)

1. **Pilot tests start now, not at 10:00.**
   - Both pilot builds completed within their caps, before the peak window: `swm_flash_1x` at 04:57 UTC
     ($0.10) and `swm_pro_1x` at 05:06 UTC ($0.50).
   - The pilot test commands therefore start now. The remaining off-peak window (to 06:00) is longer than the
     estimated wall time of the 50 test units (about 20 minutes).
   - Any command still running at 05:55 is stopped by the lead with SIGTERM before the peak guard can trip. Its
     in-flight unit then has no row, and it runs again when the command resumes at 10:00 under the same run id. No
     unit is lost as an error.
2. **Main learning may start before `import-round2`.**
   - If the pilot go/no-go (§9) passes before 05:45, main learning (`learn --build swm_pro_1x` and `learn --build
     swm_flash_1x`, without `--pilot`) may start at once. That is before `import-round2` (§10 step 1), which
     has to wait for round 2's A.
   - Builds do not depend on the import or on the variance check, which only sets test repetitions, so the reorder
     does not change the analysis.
   - Learning still running at 05:55 is stopped the same way and resumes from its checkpoint at 10:00.
3. **Recorded before any test unit: neither pilot build has a skill.**
   - Each build has 0 candidates and 0 admitted skills from 10 traces.
   - The pilot variants `kn+skills` and `all` therefore run with no skills and test mechanics only.
   - Practice episodes were 0 (§5.2), and no unit recurred across the 10 pilot learning tasks.
4. **New code snapshot for every command from now on.**
   - It is `/home/user/swm_ext/p2_snapshots/neo_a1/r2_806963498841`, a copy of `neo/r2_806963498841` in which
     only this file differs. Every other file is byte-identical, checked by comparing `files.sha256` line by line.
   - The copy exists only because the launcher requires the snapshot's copy of this file to match the committed
     one.
