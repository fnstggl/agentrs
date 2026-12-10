# P2 round 3: Team NEO, a NeoCognition-style AutomationBench protocol harness (dev replication first)

Brief: `archaeology/P2_BRIEF_port_first.md` (§0 and "Team NEO"), with two changes from the lead made while the work
was in progress:
1. the round-3 design: one shared baseline, SWM variants as the main axis, notes optional, a $25 budget;
2. Team MAP's map store is ready: every learning run builds the map, `kn+map` becomes a default variant, and the
   card is costed.

Everything ran on fakes and on ledger rows and traces already on disk, so **$0** was spent and no paid call was made.
- No reserved task was opened, listed or run. No AutomationBench task source was read: app signatures use
  `compute_allowed_services` on the agent-visible initial state, with no assertions.
- I committed nothing. The lead's WIP checkpoints (03a5b25, 07ef587) picked up the package, the tests and the
  draft PREREG.

## 1. What it does

`experiments/p2/neo_ab/` follows NeoCognition's stated protocol, on development tasks only: learn online on 100
tasks, freeze, test on 100 other tasks, and compare executors with and without the learned SWM.

- **Partition.** `partition.json` holds a seeded, stratified, hashed split of the 444 dev names:
  - `learn` 100, `test_dev` 100, `practice_pool` 240;
  - `exclude` 4 (the impossible Slack check).

  The test set prefers round 2's plain-baseline tasks, so that their no-memory episodes can be reused (§3).
- **Shared no-memory baseline: run once, cache, reuse.** Rows are cached per protocol hash, executor and live/fake.
  A result is keyed by partition hash and split.
  - A rerun of cached tasks is refused unless `--force-baseline --reason '...'`, and the reason is logged.
  - Reusing rows produced by other executor-path code is refused unless `--allow-code-diff '<reason>'`, also
    logged.
  - Round 2's plain-arm episodes are imported with checks on each episode (`import-round2`).
- **Builds and variants.**
  - A *build* is one learning run, `swm_<builder>_<budget>`:
    - builder ds-pro or ds-flash, budget 1x, 2x or 4x;
    - always with the software map (`map_learn`, L0);
    - skills bound.

    It produces a frozen snapshot: knowledge head, tree and digest; skills digest; map head and digest; and a tree
    digest of the whole system directory.
  - *Test variants* switch components off in a throwaway copy of that snapshot: `kn`, `kn+map`, `kn+skills` and
    `all`. A ds-pro builder and a ds-flash builder need two learning runs; each serves all of its variants.
  - The notes arm (`notes_flash:notes`, the Phase I prompts) and executor ds-pro (arm e) are options only.
- **Protocol and metrics.**
  - Protocol: `AB_PROTOCOL` (50 turns, parallel calls = 1 turn, no action cap, final turn not executed, `[budget]`
    line).
  - Metrics per episode: success, score, executor cost (USD), turns, actions, skill calls and actions, briefing
    tokens and map-card tokens.
  - Analysis: task-level paired differences with a cluster bootstrap (CI95) and the round-2 reading rule;
    contrasts between variants that differ in exactly one factor (builder, budget or components).
- **Guards.**
  - On every live command:
    - the pinned ledger;
    - the DeepSeek peak refusal (01–04 and 06–10 UTC on weekdays);
    - a committed, non-draft PREREG whose hash matches and that names the partition.
  - While running: per-command caps and a total cap over `p2neo_live_*`.
  - Episodes that error are logged and never imputed. A command stops when more than 10% of its units error.
  - The held-out runner (`heldout`) always refuses.
- **Parallel runs.** `--shard K/N` splits test and baseline units over N processes. A unit's shard is fixed by its
  position in the full plan, so resumed or staggered shards neither skip nor repeat a unit, and appends are atomic.

## 2. Files

All new, in `swm/experiments/p2/neo_ab/` unless noted. No existing file was edited.

| file | lines | what |
|---|---|---|
| `__init__.py` | 1 | package |
| `common.py` | 90 | paths, ledger pinning (imports `acceptance`), hashing, atomic append/write |
| `partition.py` | 337 | quotas, systematic sampling, `build`, `check`, `make_ab_partition` (with the round-2 overlap), `tiny`, `pilot`, CLI `apps / build / verify / summary` |
| `dev_apps.json` | — | service names per dev task (444), with sha256; no task text |
| `partition.json` | — | the partition, sha256 `6498ad8f…cfc83b` |
| `guards.py` | 210 | peak hours, ledger sums, `Guard` (run / total / peak caps), `TaskTokenBudget`, `require_prereg` (hash, committed, non-draft, partition named), `heldout_guard` |
| `components.py` | 337 | budgets 1x/2x/4x, `make_build`, `learn_config` (map on), `plain_config` (round 2's), `VARIANTS`, `test_config`, `NeoSystem` (extra components), notes component, `PracticeStub`, `PricedFake` |
| `baseline.py` | 215 | protocol record and hash, executor-path code digests, `BaselineCache`, `import_round2` |
| `harness.py` | 909 | CLI: `plan`, `learn`, `baseline`, `import-round2`, `variance-check`, `test`, `report`, `dryrun`, `heldout` |
| `cost_model.py` | 480 | low, central and high USD from the live A/E ledger rows and traces; runs `r2_cost_estimate.py` as a cross-check |
| `test_neo_ab.py` | 623 | 34 tests (§8) |
| `launch_neo_ab.sh` | 74 | launcher: snapshot hash, PREREG hash (working copy = HEAD = snapshot copy), non-draft, partition named |
| `PREREG_neo_ab_dev.md` | 312 | **draft** pre-registration (the lead finalises and commits it) |
| `NOTICE` | 27 | provenance (no third-party code copied) |
| `swm/archaeology/P2_round3_neo.md` | — | this report |

## 3. Ported, reused, new glue

- **Ported from third parties: nothing.** NeoCognition contributes the protocol idea only (no code or text). See
  `NOTICE`.
- **Reused by import, never edited:**
  - `experiments/p2/acceptance.py`: ledger pinning, `cluster_boot_ci`, `boot_ci`;
  - `experiments/p2/round2.py`: `reading`, `copy_system`, `task_list` and `SIZES`, used to recompute the round-2
    probe set. `components.plain_config` mirrors `round2.plain_config` field for field; a test checks that the
    configs are equal and that both give protocol hash `19fa49dc…2d8b`;
  - `experiments/p2/r2_cost_estimate.py`: run as a subprocess cross-check. At 50 turns it gives $0.0109 per
    ds-flash episode, against our high of $0.0123 and central of $0.0086;
  - `swm.baselines`: `NOTES_PROMPT` and `NOTES_REWRITE_PROMPT`;
  - `swm2`: `SWMv2`, `SWMConfig`, the runtime loop, plugins and fakes, `SkillsComponent.bind`,
    `fixture_transaction`, and Team MAP's `map_*` flags;
  - `swm.llm`: `LLMClient`, prices, ledger.
- **Patterns followed, read only:** `round2_launch.sh` for the launcher checks and `r2_freeze.sh` for the snapshot
  format.
- **New glue:**
  - the stratified, hashed partition with the round-2 preference and the pilot split;
  - the baseline cache, with its refusal, forced-reason and code-diff logs, and the round-2 importer;
  - build and variant switching on one snapshot: skill entries retired in the copy when skills are off, the map card
    on or off;
  - the per-task builder token ceiling;
  - the guard wrapper, PREREG and held-out checks, and draft refusal;
  - stable sharding;
  - the error policy;
  - the variance check;
  - the analysis and report;
  - the cost model;
  - the launcher.

## 4. Partition (no task text)

- **Basics.**
  - sha256 `6498ad8fb0a1e2d92d03c4c372d1ab8cc1afb08728b50c9ca7defa9fcdcfc83b`; seed 20261210; method
    `neo_ab.partition/1`.
  - Dev set: 444 names over 6 domains (sales 87, hr 84, marketing 84, finance 75, operations 66, support 48) and 42
    apps.
  - `exclude`: the 4 sales tasks of `AB_UNSATISFIABLE_DEV_TASKS`. By app: slack 4, salesforce 3, chatgpt 2, gmail 2,
    google_drive 2, google_sheets 2, zoom 2, and 1 each of linkedin, calendly, docusign and google_calendar.
- **By domain.** `learn` and `test_dev` are identical: finance 17, hr 19, marketing 19, operations 15, sales 19,
  support 11. `practice_pool`: 41, 46, 46, 36, 45, 26.
- **Balance, learn vs test.** Total variation distance: 0.0 on domain, 0.14 on primary app. Mean absolute
  difference in app share: 0.0097. With the same seed but no round-2 preference these would be 0.12 and 0.0103.
- **Round-2 overlap.** 19 of round 2's 35 plain-probe tasks (`S[52:87]`) are in `test_dev` and 4 are in `learn`. The
  preference changed 12 test tasks compared with the unrestricted draw.
- **Counts by app** (a task counts once for each app it uses):

| split | apps | counts |
|---|---|---|
| learn | 31 | google_drive 84, google_sheets 84, gmail 82, slack 57, salesforce 22, calendly 5, docusign 5, google_calendar 5, zoom 5, jira 4, linkedin 4, zendesk 4, asana 3, chatgpt 3, freshdesk 3, intercom 3, zoho_desk 3, airtable 2, confluence 2, google_ads 2, hubspot 2, xero 2, bamboohr 1, buffer 1, helpscout 1, monday 1, pipefy 1, reamaze 1, trello 1, twilio 1, wave 1 |
| test_dev | 35 | google_drive 87, google_sheets 87, gmail 84, slack 59, salesforce 24, google_calendar 6, calendly 5, docusign 5, jira 5, hubspot 4, zoom 4, asana 3, chatgpt 3, freshdesk 3, linkedin 3, twilio 3, zendesk 3, zoho_desk 3, airtable 2, intercom 2, mailchimp 2, bamboohr 1, basecamp3 1, canva 1, confluence 1, facebook_pages 1, google_ads 1, gorgias 1, instagram 1, quickbooks 1, reamaze 1, recruitee 1, trello 1, wave 1, xero 1 |
| practice_pool | 39 | google_drive 222, google_sheets 218, gmail 203, slack 130, salesforce 46, linkedin 14, hubspot 12, google_calendar 11, zoom 10, docusign 9, jira 9, asana 7, chatgpt 7, freshdesk 7, twilio 7, zoho_desk 7, zendesk 6, bamboohr 5, calendly 5, airtable 4, intercom 4, xero 4, google_ads 3, mailchimp 3, trello 3, basecamp3 2, buffer 2, confluence 2, notion 2, reamaze 2, wave 2, canva 1, facebook_pages 1, helpscout 1, hiver 1, monday 1, quickbooks 1, recruitee 1, twitter 1 |
| round-2 overlap (19) | 12 | salesforce 19, gmail 14, google_drive 8, google_sheets 8, slack 8, calendly 4, chatgpt 3, docusign 3, google_calendar 3, linkedin 3, zoom 3, canva 1 |

- **Pilot partition** (`--pilot`, sha256 `eca9a02c…883d2`, parent `6498ad8f…`):
  - learn: the first 10 stream tasks. Domains: sales 3, hr 2, marketing 2, finance 1, operations 1, support 1. Apps:
    gmail 8, google_drive 8, google_sheets 8, slack 4, salesforce 3, and 1 each of bamboohr, calendly, linkedin,
    asana, zendesk and docusign.
  - test: 10 of the 19 overlap tasks (sales). Apps: salesforce 10, gmail 8, google_drive 5, google_sheets 5, slack
    3, calendly 2, and 1 each of zoom, chatgpt, linkedin and docusign.

## 5. Design as changed by the lead

1. **Baseline once, cached, reused.**
   - `baseline` runs only missing tasks, at 1 repetition by default. It refuses a rerun unless forced with a reason,
     which is logged. The cache records the executor-path code and refuses reuse from other code without a logged
     reason.
   - `variance-check` ($0) reads round 2's 3 repetitions. If 30% or more of the tasks are discordant, it records a
     decision of 2 repetitions, and live `baseline`/`test` then refuse a different `--reps`.
2. **Round-2 reuse.**
   - `import-round2` takes round 2's plain episodes and checks each one: protocol hash, executor ds-flash with
     thinking off, dev task, no API error, no duplicate. It also compares the executor-path code with round 2's
     snapshot.
   - That comparison found a **known difference**: `src/swm2/core/system.py` (Team MAP's wiring). I checked the
     diff: it only adds code behind `map_*` flags, plus a docstring. Every map flag is off in the plain config, and
     the other five executor-path files are identical. The import therefore needs `--allow-code-diff "<reason>"`,
     which is logged; the PREREG fixes that reason.
   - Dry run with round 2's own driver (fake): all 70 probe episodes imported, with 0 protocol mismatches.
3. **SWM variants as the main axis.**
   - Builds: `swm_pro_1x` and `swm_flash_1x` by default; `swm_pro_4x` (and 2x) optional.
   - Variants of one snapshot: `kn`, `kn+map`, `kn+skills`, `all`.
   - Primary: `swm_pro_1x:all` − `none` (`--primary`).
4. **Notes arm** (`notes_flash`, `notes_flash:notes`): option only.
5. **Map** (Team MAP).
   - `learn_config` sets `map_learn` and `map_plugin`; `map_l3` is off, or on with `--map-l3`. The snapshot records
     the map's head, digest, services and routes.
   - `test_config` sets `map_plugin` from the variant, and the map's L0 and L3 are off at test time.
   - Rows record the map-card tokens. In the dry runs the card was served in `kn+map` and `all` and absent in `kn`
     and `kn+skills`.
6. **Cost:** the shared baseline is given once, then each build and each variant (§7).

## 6. Dry runs (fakes, $0; mechanics only, not evidence)

| run | what | result |
|---|---|---|
| toy, `dryrun --env toy --n-learn 6 --n-test 4` | 4 builds, 2 baselines, 8 variants and the ds-pro arm, report | PASS in 24 s. Skills admitted 2 per SWM build, used in `all` and `kn+skills` (1.25 calls per task), 0 in `kn` and `kn+map` (2 skill entries hidden). Map card 191 tokens in `kn+map` and `all`, 0 elsewhere. Baseline rerun refused. Snapshots read-only before and after: all true |
| AB, `dryrun --env ab --n-learn 3 --n-test 3` | the same on AutomationBench dev tasks (scripted executor) | PASS in 12 s. Map card 81 tokens where on. Read-only true. Success 0 everywhere: the scripted executor is generic |
| AB pilot walk-through | `learn` x 2, `test` with 5 variants in 3 shards, round 2's own `round2.py A --llm fake` (35 probes x 2 reps), `import-round2 --allow-code-diff`, `variance-check`, `report` | PASS. 15 of 15 units with no gaps or repeats. 70 round-2 rows imported, 0 protocol mismatches. The pilot report pairs each variant with the imported baseline |

## 7. Cost estimates (USD, off-peak list prices, from the live A/E ledger rows; `cost_model.py`)

**Method.**
- **Executor turns.** Per-turn tokens come from 1,978 `act` rows of the live A/E runs (ds-flash, thinking off, all
  off-peak; repricing the tokens reproduces the booked cost exactly). Turns 20–49 are extrapolated with an OLS fit
  on turns 1–19.
- **Turns per episode.** 82 traces. 45% were stopped by the old 20-turn/40-action cap; those continue under a
  per-turn finishing hazard h = 0.068 (42/621 on turns 10–19). Scenarios:
  - low: the Wilson upper bound of h, 0.090;
  - central: h;
  - high: h = 0 (every capped episode runs 50 turns).
- **Builder.**
  - L2: the live per-session-turn profile (100 sessions, 5.6 calls each).
  - L1: 0.99 calls per episode.
  - Skills synthesis: 0 / 0.5 / 3 calls per task.
  - k-x budget: low 1x calls, central (1+k)/2 x, high k x.
- **Map card.** 600 tokens on every response, cached after the first. An A-sized run (52 episodes) comes to 0.73M
  prompt tokens and $0.007, which matches Team MAP's figure.
- **Thinking.** Every role is priced with thinking off. With thinking on, the builder would add about $0.12 per
  learning task for ds-pro, or $0.04 for ds-flash.

**Unit costs:**
- executor episode at 50 turns:
  - ds-flash $0.0081 / $0.0086 / $0.0123 (22 / 23 / 31 responses);
  - ds-pro $0.036 / $0.038 / $0.055.
- builder per learning task:
  - ds-pro 1x $0.020 / $0.024 / $0.038; ds-pro 4x $0.020 / $0.053 / $0.124;
  - ds-flash 1x $0.005 / $0.006 / $0.009.

**Shared baseline**, run once: ds-flash, 81 tasks (100 minus the 19 reused from round 2), 1 repetition: **$0.66 /
$0.70 / $0.99**, cap $1.14.

**Per build** (100 learning tasks: the stream executor's episodes plus the builder, map L0 free):

| build | stream executor = builder | stream executor = ds-flash |
|---|---|---|
| `swm_pro_1x` | $5.65 / $6.30 / $9.40 (cap $10.81) | $2.82 / $3.29 / $5.04 (cap $5.80) |
| `swm_flash_1x` | $1.30 / $1.46 / $2.18 (cap $2.51) | same |
| `swm_pro_2x` | $5.65 / $6.98 / $11.04 | $2.82 / $3.97 / $6.69 |
| `swm_pro_4x` | $5.65 / $9.22 / $17.97 (cap $20.67) | $2.82 / $6.21 / $13.61 (cap $15.65) |
| `swm_flash_4x` | $1.30 / $2.28 / $4.61 | same |
| `notes_flash` (option) | $0.90 / $0.95 / $1.81 | same |

**Per test variant** (100 `test_dev` tasks, 1 repetition, ds-flash):
- each variant: **$0.82 / $0.88 / $1.24**, cap $1.43; the map card adds about $0.013 per 100;
- 2 repetitions: $1.75 central;
- ds-pro executor (option e): $3.89 for the variant plus $3.82 for its own no-memory baseline.

**Plans:**

| plan | low | central | high | high + 15% |
|---|---|---|---|---|
| pilot at 10:00 UTC (§9), ds-pro stream | 1.10 | **1.21** | 1.77 | 2.04 |
| pilot at 10:00 UTC, ds-flash stream | 0.82 | 0.91 | 1.34 | 1.54 |
| brief's pilot (10/10, arms a/c/d, own baseline) | 0.93 | 1.03 | 1.51 | 1.74 |
| default full plan: 2 builds, 5 variants, shared baseline; ds-pro stream | 11.70 | **12.81** | 18.74 | 21.55 |
| default full plan; ds-flash stream | 8.88 | 9.80 | 14.39 | 16.55 |
| 10:00 pilot + default full plan, ds-pro stream | 12.80 | **14.02** | 20.51 | 23.59 |
| 10:00 pilot + default full plan, ds-flash stream | 9.70 | 10.71 | 15.73 | 18.09 |
| brief's original full plan (a/c/d, 2 reps, no reuse) | 11.87 | 12.99 | 18.99 | 21.84 |

**Add-ons within $25** (central / high):
- one more test variant: $0.88 / $1.24;
- a 2nd repetition of the baseline (81 tasks) and the primary: $1.58 / $2.24;
- notes arm (learning and test): $1.81 / $3.04;
- `swm_pro_4x` (learning and its `all` variant): $7.09 / $14.85 with a ds-flash stream, $10.10 / $19.21 with a
  ds-pro stream;
- option e (ds-pro executor, with and without): $7.70 / $11.11.

**Reading.** The 10:00 pilot plus the default plan fits $25 even at high plus 15% ($23.59 with a ds-pro stream). On
top of that, only small add-ons fit with a ds-pro stream: one variant, the notes arm, or a 2nd repetition. With a
ds-flash stream ($18.09 at the cap), there is about $7 of room for, for example, the notes arm and a 2nd
repetition. `swm_pro_4x` fits only if the pilot shows that the 4x budget is barely used, which is the low scenario.

## 8. Tests

- `experiments/p2/neo_ab/test_neo_ab.py`: **34 passed** in the AB venv (35 s); **32 passed, 2 skipped** in the swm
  venv (24 s). The two skips need `automationbench`: the AB dry run and round 2's own fake driver.
- **Coverage:**
  - partition: hash, counts, disjoint, coverage, exclude list, equal domain counts, tamper refused, rebuild from
    `dev_apps.json` reproduces the hash, the round-2 probe set equals `round2.task_list(...)[52:87]`, overlap 19,
    quotas, tiny and pilot partitions;
  - guards: peak windows (weekday and weekend); run-cap, total-cap and peak trips; per-task token budget;
    `origin_of` stays "live" through our wrappers (the resynth deviation-6 class); pinned ledger;
  - `require_prereg`, in a throwaway git repository under tmp: missing, uncommitted, wrong hash, edited after
    commit, partition not named, draft refused, held-out marker missing. The held-out guard refuses even when every
    check passes. The draft PREREG names both partitions and has no held-out marker. Live commands without a PREREG
    are refused;
  - components: variants, test configs (learning off, map card on exactly in `kn+map` and `all`), budgets, builds;
    `plain_config` equals `round2.plain_config` (protocol hash `19fa49dc…`);
  - baseline cache: rerun refused, a forced rerun needs a reason (logged), missing-only, fake/live and executor
    separation, refusal on other executor code with an allow log; round-2 import of a synthetic bundle (protocol
    mismatch, error, non-dev and duplicate skipped) and of round 2's own fake bundle;
  - variance-check decision and reps enforcement (the baseline and primary follow the decision, other variants
    run 1); stable sharding; errored episodes never kept, and the 10% stop; arms covering under 95% of the tasks,
    and their contrasts, flagged "incomplete";
  - toy dry run end to end: skills used and hidden; map card on and off; read-only snapshots; refused rerun; report;
    sharded 2nd repetition with no gaps; refusals of incomplete builds, other partitions and `none` in `test`;
  - AB dry run on the pilot partition;
  - no grader, assertion, AB domain or hidden-state import in NEO code (AST scan);
  - cost model ordered low ≤ central ≤ high, pilot under $2.5, baseline $0 in the pilot, map card about $0.01 per
    A-sized run;
  - launcher: usage, not committed, wrong hash, draft refused, unknown command, a successful `plan`, PREREG edited
    after commit, snapshot tampered.
- **AB-venv swm2 suite** (`PYTHONPATH=swm/src …/automationbench/bin/python -m pytest -q swm/tests/swm2`, from
  `/home/user/agentrs`): **297 passed, 4 skipped, 0 failed** in 326 s (Team MAP's run reported 269 and 4; the
  other teams' new tests account for the difference). No file under `swm/src` or `swm/tests` was changed by NEO.

## 9. Pilot plan for 10:00 UTC (about $2)

- **Scope.** 10 learning tasks and 10 test tasks from the round-2 overlap. Builds `swm_pro_1x` and `swm_flash_1x`
  (map L0 on). Five variants: `swm_pro_1x:kn`, `:kn+map`, `:kn+skills`, `:all`, and `swm_flash_1x:all`; 1
  repetition, 50 test episodes.
- **Baseline.** None is paid. It is round 2's plain arm on the same 10 tasks, 3 repetitions each, imported into the
  shared cache after round 2's A finishes. A also starts at 10:00, so the pilot's comparison is reported then.
- **Cost:** central $1.21, high $1.77, high + 15% $2.04 with a ds-pro stream; $0.91, $1.34 and $1.54 with a ds-flash
  stream. `NEO_TOTAL_CAP=2.00`.

**Before 10:00, the lead:**
1. Finalise and commit `PREREG_neo_ab_dev.md`. Resolve every `[LEAD]` item and blank, including the status line; the
   guards refuse a draft.
2. Freeze: `R2_SNAP_ROOT=/home/user/swm_ext/p2_snapshots/neo experiments/p2/r2_freeze.sh`.

Then, with `L=experiments/p2/neo_ab/launch_neo_ab.sh`, `SN=<snapshot>` and `SHA=$(sha256sum
experiments/p2/neo_ab/PREREG_neo_ab_dev.md | cut -d' ' -f1)`:

```
export NEO_OUT=/home/user/agentrs/swm/results/p2_dev/neo_ab_pilot NEO_TOTAL_CAP=2.00
P="--pilot --date 20261210p --baseline-root /home/user/agentrs/swm/results/p2_dev/neo_ab/baseline_cache"
$L $SN $SHA learn 1.10 --build swm_pro_1x   $P      # add --stream-executor ds-flash if chosen (cap 0.60)
$L $SN $SHA learn 0.30 --build swm_flash_1x $P      # can run in parallel with the first
V="--variant swm_pro_1x:kn --variant swm_pro_1x:kn+map --variant swm_pro_1x:kn+skills --variant swm_pro_1x:all --variant swm_flash_1x:all"
for k in 0 1 2 3 4; do $L $SN $SHA test 0.75 $V --shard $k/5 $P & done; wait
# after round 2's A bundle exists ($0):
$L $SN $SHA import-round2 0 --bundle /home/user/agentrs/swm/results/p2_dev/acceptance/round2/A/ab_live \
   --snapshot /home/user/swm_ext/p2_snapshots/r2_940c21a3f880 \
   --allow-code-diff "system.py: Team MAP's additive map wiring only (map flags off in the plain config)" $P
$L $SN $SHA variance-check 0 --bundle /home/user/agentrs/swm/results/p2_dev/acceptance/round2/A/ab_live $P
$L $SN $SHA report 0 $P
```

**Go/no-go for the main run** (PREREG §9):
- fewer than 10% of units errored;
- snapshots read-only;
- each build has knowledge entries and a map;
- observed cost per unit at most 1.5 times the high estimate.

## 10. Hooks needed from other teams

None were required. One suggestion for the integration team, not needed now: if round 2's bundle summaries recorded
the snapshot path, `import-round2` could find the snapshot itself instead of taking `--snapshot`.

## 11. Open issues

1. **Stream executor (lead's decision).**
   - On the learning stream, the executor is the builder (ds-pro for `swm_pro_*`) by default; `--stream-executor
     ds-flash` changes that.
   - The ds-pro stream costs about $3 more per 100 tasks.
   - It also changes what the SWM learns from: the episodes of a stronger agent.
2. **Round-2 reuse needs a logged code-diff reason** (`system.py`, the map wiring, §5).
   - It also depends on round 2's A finishing.
   - The pilot's 10 test tasks are all sales and come from that overlap. That is fine for mechanics and cost, but the
     pilot says nothing about other domains.
3. **Practice is a stub** (`PracticeStub`, `practice_episodes` 0) until Team SW's loop is integrated. The budget
   knob exists.
4. **Learning budget 4x.**
   - The per-task builder token ceiling is enforced.
   - Whether the learner uses the extra L2 turns is unknown: the low scenario assumes it does not.
   - The fake runs cannot show this (1x and 4x fakes cost the same).
5. **Map during learning.** `map_plugin` is on while learning, so the stream executor sees the card, as with every
   other component of a build. Learning with the card off would need a separate build.
   - The map's L3 is off by default. It is untested with a live model (Team MAP's open issue 9).
6. **Skills off at test time.** Skill entries are retired in the throwaway copy with a fixture transaction, so the
   briefing and pull channel do not serve them. The snapshot itself is never touched. An `owner`/kind filter in
   serving would be cleaner; that belongs to the core and skills owners.
7. **Procedures pull channel.** `kn` includes procedures. A variant without procedures would also need the `wm`
   pull channel filtered, which is not implemented.
8. **Cost model limits.**
   - Episode-length extrapolation beyond 20 turns rests on the hazard estimated over turns 10–19.
   - The briefing size of memory variants is taken from runs that already had the knowledge briefing. The plain
     baseline is therefore slightly overpriced, by about $0.0002 per episode.
   - Ledger growth moves the cents.
   - The 50-turn `[budget]` line may change how executors pace themselves, and no 50-turn live data exists yet;
     round 2's A will give it.
9. **One repetition per arm** by default. The variance check uses round 2's 3 repetitions on 35 sales tasks, which
   is a proxy for the other domains.
10. **Sequential learning.** The stream is online and cannot be sharded. Two builds can run in parallel processes.
    One build of 100 tasks with a ds-pro stream is several hours of wall time.
11. **The draft PREREG is in the lead's WIP commits.** The guards and the launcher refuse it while any `[LEAD`,
    `__________` or `(DRAFT)` marker remains, so it cannot start a live run by accident.
