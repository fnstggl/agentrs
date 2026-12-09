# Crucible Superlearning Observatory (WS-OBS)

Governing text: docs/DISCOVERY_DIRECTIVE.md Part IV section 26, Part II (world inspector), Part III section 23.
Ownership: docs/WORKSTREAMS_D.md, row WS-OBS; R1 scope: docs/WORKSTREAMS_R.md (lane 104-105).

## 1. Run records: the one telemetry schema (`crucible6.run_record`, versions 1 and 2)

Lead decision (2026-12-08): there is one schema. Its base is WS-LI's harness record "crucible6.run_record" v1
(INTERFACE_CONTRACTS_v5 sections 6-7; benchmarks/step_accounting and benchmarks/runner). `src/crucible6/telemetry/`
holds the single definition:
* `schema.py`: constants, the per-type field table, `validate_record`, `counters()`;
* `writer.py`: `RunRecordWriter`, API-compatible with v1's;
* `loader.py`: strict `read_run_record` with v1 semantics, and the Observatory's lenient read-only `load_run`.
Version 2 is a strict superset of v1: every v1 record is a valid v2 record, and readers accept both versions.

**One file per run**, named `run_record*.jsonl` (canonical `run_record.jsonl`), on the harness / evaluator side of
the run directory, never in a path a learner reads. The Observatory finds the files by name under its roots and only
ever opens them read-only.

**Envelope (v1 = v2):** `schema`, `schema_version`, `run_id`, `seq` (0, 1, ...), `record_type`, `time_utc`, and
`prev_sha256`. `prev_sha256` is the sha256 of the previous line's bytes, and 64 zeros on the first line. Each line is
`json.dumps(record, sort_keys=True, allow_nan=False)` plus a newline, written with one O_APPEND write and fsynced.
Editing, deleting, reordering or truncating an earlier line breaks the sequence or the chain, and both readers report
it.

**v1 record types and fields (mirrored exactly):**

| record_type | v1 fields |
|---|---|
| run_start | path, architecture (learners.interface ARCHITECTURE_KEYS), learner, learner_seed, configuration, run_config (run_id, max_transitions, world_id, world_distribution, signal_mode, horizon, development, experiment_id, budgets, ...), environment, budget_targets, experience_prior, pretraining, not_measured (26.1 fields -> null), not_measured_status "NOT_MEASURED", source_commit, worktree_dirty, versions, hardware |
| progress | training_metrics, experience, compute |
| checkpoint | targets, agent_environment_transitions, lifetime_transitions, learner_updates, checkpoint_sha256, bytes, path, experience, compute |
| evaluation | checkpoint_sha256, eval_set_id, evaluation_transitions, evaluation_environment_ticks, n_steps, n_episodes, metrics, frozen, at_agent_environment_transitions, targets, experience, compute |
| schedule | measured_active_transitions_per_s, effective_max, censored_targets, reason, chunks_measured |
| run_end | termination_reason, experience, compute, steady_active_transitions_per_s, first_chunk_wall_s, chunks, censored_targets, budget_targets, unreached_targets |
| failure | error, experience, compute |
| resume | note |

`experience` is ExperienceLedger.snapshot(): {run, current_world, lifetime, prior_environmental, pretraining, worlds}
with StepCounters fields. `compute` holds cpu_seconds, cpu_seconds_children, gpu_seconds, gpu_note,
wall_clock_seconds, peak_rss_bytes, peak_rss_scope, cpu_affinity, and the training / inference / planning flops with
flops_method. `telemetry.schema.counters(record)` derives the Part III section 11 counters (names verbatim). A
quantity a record does not carry is null and shown as NOT MEASURED, never 0.

**v2 additions (all optional, backward compatible):**
* run_start: phase (development / confirmatory / diagnostic / feasibility_reference / historical / test). It defaults
  from run_config.development; a confirmatory run must name its registry_entry. Also condition (arm), track,
  world_distribution (also read from run_config, as v1 has it), and discovery_protocol. A run enters the discovery
  figures (G01, G02, G05, G08, G15) only when it sets discovery_protocol or a WS-DX registry or discovery_ref names
  it. Other runs (throughput, smoke, competence) appear in the overview and comparison views, never as discovery
  zeros. A run without an experiment_id is grouped as `UNSPECIFIED:<parent directory>`.
* evaluation:
  * kind: competence / prediction / intervention / generalization / retention / transfer / exploration / skill /
    calibration / other (default competence);
  * capability_id, condition (zero_shot, adapted:<n>), checkpoint_id;
  * per_world [{world_id, n_episodes, metrics}]: the unit of the seed x world bootstrap;
  * baselines {name: metrics}, e.g. persistence and action-blind for G12;
  * evaluation_distribution {family, split, n_worlds, seed_commitment}, evidence_paths, evaluator.
* checkpoint: checkpoint_id, parameter_count.
* failure: kind, fatal.
* run_end: status, evidence_paths. Default status: "error" -> failed, "killed" -> killed, else completed.
* progress: phase_id.
* New record types:
  * discovery_ref: discovery_id, store, level D0-D5, verification_status, mechanism_fingerprint, registry_path,
    first_observed_transition, verification_interval, parent_discovery_ids. It points to the WS-DX registry record,
    which stays in the WS-DX store.
  * skill_stats: at_agent_environment_transitions, n_validated_skills, metrics, skills.
* Non-finite floats (a NaN loss) are written as "nan" / "inf" / "-inf" instead of failing the write; v1 writers
  still refuse them.

**Rules enforced by validate_record:**
* v1 required fields per type;
* types of the v2 fields;
* a `split: "sealed"` distribution carries only a seed commitment, never seeds;
* a verified discovery_ref is never D0;
* confirmatory needs a registry entry.
Never record credential names, tokens or salts. Use `world_id` values that do not reveal sealed seeds.

```python
from crucible6.telemetry import RunRecordWriter, compute_block, experience_block, not_measured_block
w = RunRecordWriter(run_dir / "run_record.jsonl", run_id)           # resume=True continues after a restart
w.write("run_start", ..., not_measured=not_measured_block(), not_measured_status="NOT_MEASURED", phase="development")
w.write("progress", training_metrics={...}, experience=ledger.snapshot(), compute=compute_block(t0))
w.write("evaluation", ..., kind="competence", per_world=[...], experience=..., compute=...)
w.write("run_end", termination_reason="budget", experience=..., compute=...)
```

## 2. Discovery registries (WS-DX) as the Observatory reads them

The candidate and verified stores are JSON-lines files of Part III section 10 records, found by name
(`*candidate*.jsonl`, `*verified*.jsonl`) under `--registry-root` or given with `--candidates` / `--verified`.
A record counts as a verified discovery only with `verification_status == "verified"` and a level in D1-D5.
Fields used: discovery_id, learner_id (= the telemetry run_id), discovery_level, mechanism_fingerprint (deduplication:
a mechanism that progresses through levels counts once in aggregates), total_training_transitions (experience at the
first verified checkpoint; else the upper end of verification_interval), parent_discovery_ids (dependency depth, G05),
plus every other section 10 field for the timeline. Candidates are always shown apart from verified discoveries.
WS-DX's `extension` block is honoured: verification_outcome records are not candidates, calibration references never
count, `development` records are marked as such, and the {after_transitions, by_transitions} interval form is read.
Stores under a directory named vcal* / calib* / *smoke* / fixture* / test* are calibration stores and are excluded
from every count (listed as excluded). Point `--registry-root` at the production registry only.

## 3. Reports (directive 26.6)

```bash
cd crucible6
PYTHONPATH=src taskset -c 104-105 /workspace/venvs/crucible/bin/python scripts/observatory_report.py \
  --out reports --telemetry-root /workspace/crucible6-runs --registry-root /workspace/crucible6-runs/dx/registry \
  --replays /workspace/crucible6-runs/obs/replays [--snapshot] [--standalone /path/observatory.html] [--watch 60]
```

* `reports/latest/`: index.html (dashboard), summary.md, metrics.json, benchmark_curves.csv,
  discovery_registry.jsonl, retention_matrix.csv, architecture_comparison.csv, figures/ (PNG + SVG for G01-G15;
  skill_hierarchy.svg), replays/, MANIFEST.sha256.
* `--snapshot`: immutable `reports/<experiment_id>/<stamp>/` per experiment, written once (temporary directory, then
  rename) and only when the experiment's content digest changed.
* `--standalone`: one offline HTML file (plotly.js and figure images inlined).
* `--watch N`: poll every N seconds and regenerate on new milestones (section 4).
* `--phase2-replays-out DIR` (round 4): first regenerate the missing evaluator-side replay records of the Phase 2
  pilot's frozen checkpoints under DIR (idempotent; section 9.4); `--replays` directories are also searched for
  trajectory records.
* plotly.js is not committed: report pages load `reports/assets/plotly.min.js`, which the generator writes there
  (git-ignored) and the server also serves from the installed package. Without it every figure falls back to its
  static SVG.
* Determinism: the same records and `--generated-at` give byte-identical files (tested).

Honesty rules (26.7), enforced by construction and tested:
* a panel without measured data is drawn as an empty frame labelled NOT MEASURED, IN PROGRESS or ZERO VERIFIED
  DISCOVERIES with its reason, never with placeholder values;
* a run without run_end is IN PROGRESS; unmeasured counters are null and shown as NOT MEASURED;
* zero verified discoveries is shown as 0;
* every figure carries the 26.7 caption: conditions, architectures, seed counts, budgets, evaluation
  distributions, interval method, censoring or missing data, and developmental versus confirmatory;
* comparisons are faceted by experiment;
* intervals come from the hierarchical seed x world bootstrap (evalx.l1a2 streams) when per-world records exist, else
  from a seed bootstrap (stated);
* G02 treats runs without a discovery as right-censored (Kaplan-Meier);
* discovery timing is the experience at the verified checkpoint, never interpolated;
* failure classifications come from recorded rulings, else "unknown".

## 4. Dashboard and server

Views (index.html):
* Overview (26.3; Part III section 23 fields);
* Architecture comparison (x-axis: experience, wall-clock or CPU-hours; filters: experiment, world family, learner
  seed, architecture version, discovery level, metric; a warning when several experiments are overlaid);
* Discovery timeline (verified vs candidates);
* Continual learning (G03, G04, G06, G07);
* Architecture introspection (recorded numeric learner outputs only; no generated reasoning);
* Benchmark figures G01-G15;
* Historical evidence;
* Replays and world inspector;
* Data integrity (hash-chain status of every telemetry file).

`scripts/observatory_server.py` serves a reports root read-only on 127.0.0.1 (GET/HEAD only, confined paths, refuses
non-loopback binds, plotly.js served from the installed package when reports/assets lacks it).

`scripts/observatory_server.py` serves the reports read-only on loopback with token authentication (below);
`scripts/observatory_service.py` is the deployed process: that server plus the milestone watcher.

### 4.1 Deployment (R1, WS-OBS): supervisor program `crucible_observatory`

Every external port of the research instance is taken (22, 1111, 6006, 8080, 8384, 10100, 10200, 72299), so the
Observatory is NOT behind the Caddy edge and NOT in /etc/portal.yaml; it listens on 127.0.0.1 only and is reached
through an SSH local forward. No existing supervisor program, Caddy or portal entry is touched.

| item | value |
|---|---|
| supervisor program | `crucible_observatory` (one process: HTTP server + watcher thread; report generation in a child process) |
| wrapper / conf (repo) | `deploy/observatory/crucible_observatory.sh`, `deploy/observatory/crucible_observatory.conf` |
| installed as | `/opt/supervisor-scripts/crucible_observatory.sh`, `/etc/supervisor/conf.d/crucible_observatory.conf` |
| bind | `127.0.0.1:17311` (`OBS_PORT`) |
| CPUs | `taskset -c 104-105` inside the wrapper (`OBS_CPUS`); report generation at nice 10; no GPU |
| code | `OBS_C6_DIR` (default `/workspace/agentrs-wt-c6-obs-deploy/crucible6`, a detached checkout of a pushed c6/obs-2 commit; after the lead merges, point it at a feat checkout) |
| reads (read-only) | run records and Universe epoch files under `OBS_TELEMETRY_ROOTS` (default `phase2=/workspace/crucible6-runs/exp:persist=/workspace/crucible6-runs/persist:continual=/workspace/crucible6-runs/cl:skills=/workspace/crucible6-runs/sk/records`, `kind=path` entries; `skills` since round 4); WS-DX stores under `OBS_REGISTRY_ROOTS` (`phase2`, `persist`, `continual` plus `dx=/workspace/crucible6-runs/dx/registry`); the Phase 2 pilot's checkpoints and pools (round 4 replays, sha256-checked); the committed historical evidence |
| writes (only) | `OBS_HOME/reports-live/` (latest + immutable per-experiment versions), `OBS_HOME/snapshot/latest.html`, `OBS_HOME/state/` (token, service.json, matplotlib cache), and (round 4, `OBS_PHASE2_REPLAYS`, default `OBS_HOME/replays/phase2`; empty = off) the Phase 2 replay records; `OBS_HOME` = `/workspace/crucible6-runs/obs` |
| auth | token in `OBS_HOME/state/token` (0600, random, created on first start; never served, never committed) |
| logs | supervisor stdout -> `/var/log/portal/crucible_observatory.log` |

Install / update (as root; touches only this program):
```bash
cd <c6/obs-2 or feat checkout>/crucible6
install -m 0755 deploy/observatory/crucible_observatory.sh /opt/supervisor-scripts/crucible_observatory.sh
install -m 0644 deploy/observatory/crucible_observatory.conf /etc/supervisor/conf.d/crucible_observatory.conf
supervisorctl reread
supervisorctl add crucible_observatory        # first install only; NEVER `supervisorctl update` (it can touch others)
supervisorctl restart crucible_observatory    # after a code or wrapper change
supervisorctl status crucible_observatory
```
To move the service to new code: `git -C /workspace/agentrs-wt-c6-obs-deploy checkout --detach <pushed sha>` and
restart. After a recycle the two files must be installed again (they are in the repo for that reason).

Access (from your own machine; nothing is exposed publicly):
```bash
ssh -p <instance SSH port> -L 8090:127.0.0.1:17311 root@<instance host>
# then open, once, http://localhost:8090/?token=<token>   (sets an HttpOnly cookie and drops the token from the URL)
# the token: run `cat /workspace/crucible6-runs/obs/state/token` on the instance
curl -H "Authorization: Bearer <token>" http://localhost:8090/reports/latest/metrics.json   # scripted access
```
Paths: `/reports/latest/index.html` (dashboard), `/reports/<experiment>/<stamp>/` (immutable versions),
`/snapshot/latest.html` (single-file snapshot), `/status` (service state JSON), `/healthz` (no token; "ok" only).

Isolation: the process binds loopback only; jailed learners have no network (E11.C9) and cannot read
`/workspace/crucible6-runs` (Landlock), so nothing learner-side can reach the server or its files. The service
refuses to start when a path it writes overlaps a root it reads, so it never writes into a run directory or a learner
path. It passes the report generator a minimal environment (no inherited instance variables).

### 4.2 Automatic regeneration (26.5)

The watcher thread polls every `OBS_WATCH_SECONDS` (60). `visualization/watch.MilestoneWatcher` tails every
`run_record*.jsonl` under the telemetry roots, read-only, from the byte offset it reached before; only complete lines
count. The report is stale when it sees:
* a new run_start, checkpoint, evaluation, discovery_ref, skill_stats, failure or run_end record (a run started, a
  checkpoint was completed or evaluated, a run ended);
* a change to a WS-DX registry store (`*candidate*.jsonl`, `*verified*.jsonl` under the registry roots).
Progress records alone do not trigger it. A stale report is regenerated at most once per `OBS_MIN_INTERVAL` (120 s)
by `scripts/observatory_report.py --snapshot --standalone <snapshot> --standalone-max-bytes 9500000` in a child
process (timeout 30 min): `reports-live/latest` (atomic replace), the immutable per-experiment versions, and the
single-file snapshot (atomic replace; written in static mode, without plotly.js, if the interactive file would exceed
the limit). The outcome of every generation is in `/status` (`last_generation`, `generations_ok`,
`generations_failed`, `pending`). A failed generation stays pending and is retried after the interval.
Immutable per-experiment versions (`reports-live/<experiment>/<stamp>/`) are written when the experiment's content
changed AND either one of its runs ended since its newest version or that version is at least an hour old
(`--version-interval`); none is written once `reports-live` holds 600 MB (`--versions-max-bytes`; WS-OBS disk cap
1 GB). Versions are never pruned; a skipped version is reported in `last_generation.result.versions_skipped`.

The committed `reports/latest` is regenerated by hand before a push:
`PYTHONPATH=src taskset -c 104-105 python scripts/observatory_report.py --out reports --telemetry-root ... --snapshot`.

## 5. Replay and world inspector

`visualization/trajectory_replay.py`: `TrajectoryRecorder` runs evaluator-side and keeps two separate streams. The
PRIVILEGED stream holds the full world state, events and hidden laws. The LEARNER-VISIBLE stream holds observation
tensors, declared reward, actions, symbols and the learner's own outputs, built only from what the learner received or
produced. `scripts/observatory_inspect.py` records representative trajectories on a public development world: the L1-C
PPO checkpoint (read-only, sha256-checked) beside random and WAIT-only controls. The viewer (one offline HTML page)
provides:
* play / pause / step / speed / trajectory selection;
* side-by-side comparison on the same world;
* the selected agent's observation window and raw tensors with shapes;
* actions, symbols, energy and resource changes, and learner outputs (policy, value) with the value prediction's error;
* the world inspector: action ids and parameter ranges from the configuration, hidden laws, flows, artifacts,
  communication events, verification results.
There are 0 verified discoveries, so no discovery replay exists yet.

### 5.1 Discovery evidence pages, representative failures, side-by-side (R1; `visualization/discovery_replay.py`)

Built at every report generation, READ-ONLY, from the WS-DX registry records and the evaluator-side discovery
trajectory records (`discovery/trajectory.py`: `header.json` + `trajectory.npz`, found under the telemetry roots and
in each record's evidence paths):
* every verified discovery gets `replays/discoveries/<discovery_id>.html`, linked from its Discovery timeline entry,
  with three anchored parts: `#observed` (the trajectory named by `extension.timeline.first_occurrence`: run,
  checkpoint, world alias, tick, agent slot; the replay opens at that tick), `#reproduction` (the learner's evaluation
  trajectory at `first_deliberate_reproduction`'s checkpoint, plus the checkpoint interval) and `#verification` (the
  verifier verdict and per-check outcome, the independent verification, the seed commitment, the checkpoint hash, and
  each evidence path with sha256 and size). A record that cannot be found is shown as NOT FOUND with what was searched;
* representative failures: per architecture, one discovery-protocol run that ended with 0 verified discoveries,
  replayed from its latest trajectory record; classification "unknown" unless a ruling is recorded, with the run's
  recorded failure events;
* side by side: a CAM trajectory and each baseline family's trajectory on the SAME world set (equal
  `world_set.content_sha256`), synchronised by tick;
* the viewer: play / pause / step / speed, go to the recorded event, agent selection, the map with positions and a
  trail, per-agent action names (from the world configuration), alive / ok / credited / energy / delta energy / carry,
  and the world's reaction counts per tick. Discovery trajectory records are evaluator-side (PRIVILEGED); they hold no
  learner observation tensors or learner outputs, so these pages show no learner-visible view and generate no
  "reasoning". The TrajectoryRecorder viewer above remains the inspector with both streams.

## 6. Historical evidence

`visualization/historical.py` imports, labelled HISTORICAL:
* L1-C and L4-T (arm means recomputed from the committed per-(seed, world) arrays and checked against decision.json);
* L1-A2;
* the L2 development gate and L2 v2 stage 0;
* L3 (deferred; BC diagnostic);
* L1-V Phase A.
Every file read is hashed and checked against its directory's SHA256SUMS / MANIFEST.sha256. None of these entries is a
discovery under D0-D5.

## 7. R1: Phase 2 records, supplementary figures, filters, smoke exclusion

**Phase 2 (WS-EXP) records.** The pilot writes run-record v2 under `/workspace/crucible6-runs/exp/phase2/runs/<arm>-s<seed>/`
(phase development, condition = arm, discovery_protocol true, experiment `c6-phase2-dev-pilot-1`) and its WS-DX
registry under `exp/phase2/registry/`. Its evaluation metrics are nested (`headline.<set>.<metric>`,
`sets.<set>.overall.<metric>`, `sets.<set>.by_mtype.<type>.<metric>`, `capability_d1_d2.*`); the loader flattens
them to dotted names (nothing computed; the nested original stays in `raw`). Primary comparison metrics, in order:
`headline.heldout.caused`, `headline.heldout.return`, then the v5 harness's `ep_return`, `ep_chem_net`. Per-world
records `<set>|...` give the hierarchical (seed x world) interval for a `headline.<set>.<metric>` bar. Counts,
sizes, consistency checks and `sets.*.by_mtype.*` detail stay in the run records (the source) and are neither
offered as primary metrics nor written to benchmark_curves.csv (`headline.*.caused_by_mtype.*` is kept). G09 notes
every group of an experiment that has no competence evaluation yet, with its status and completed transitions.
Registry stores below a root in calibration / smoke directories are read but never counted and do not make a
registry "present" (metrics.json `excluded_registry_stores`).
G12 draws the D1/D2 capability scores a learner records (`capability_d1_d2.discrimination` / `neg_mse` with their
`control_*` references) and names the recorded status (e.g. UNAVAILABLE and why) for the others. G14 shows
survival, energy and REACT successes at the latest evaluation.

**Honest comparisons.** G09 compares groups at the largest budget target every group has evaluated (matched
experience, from the evaluation records' `targets`); when some group is further, a separate grey panel shows each
run's LATEST evaluation labelled NOT experience-matched. Every caption's budgets field states, per architecture,
the planned budget, the transitions actually completed (min-max) and the run status counts. Architectures the
directive compares but that have no run record (CAM ablations, curiosity PPO, world model, Dreamer, ...) are listed
as NOT MEASURED in G09 and in the Overview's Architecture coverage table (`architecture_coverage.csv`); no bar is
drawn for them.

**Supplementary figures S01-S05** (`visualization/extra_figures.py`; files `throughput`, `training_losses`,
`update_magnitudes`, `compute_sample_pareto`, `discovery_per_parameter`):
* S01 simulator throughput (environment ticks / wall-second), agent-environment transitions / wall-second and learner
  throughput (gradient updates / wall-second) between consecutive records in which training transitions advanced,
  plus the harness's own steady rate (run_end / schedule); end-to-end rates on the fused path, stated;
* S02 training loss components exactly as the learner recorded them in progress records (non-finite values are
  gaps and counted);
* S03 update / gradient / parameter norms when a learner records them (otherwise NOT MEASURED: never estimated) and
  model size from checkpoint parameter_count (growth) or run_start (declared, constant);
* S04 compute vs sample efficiency: CPU-hours and transitions to the first verified discovery (censored runs marked;
  with 0 discoveries the panel is ZERO with each run's censoring point) and final competence vs CPU-hours and vs
  transitions, non-dominated (Pareto) points joined;
* S05 unique verified discoveries per million parameters per architecture (0 is drawn as 0; runs without learned
  parameters, e.g. uniform random, are undefined and listed).

**Filters (section 17).** One filter bar in the Overview: experiment, architecture, version, world family, learner
seed, budget, discovery level, learning condition. It filters the run and coverage tables, the Discovery timeline,
the Architecture comparison (whose own controls are the x-axis: experience / wall-clock / CPU-hours, the metric and
HISTORICAL on/off) and the introspection chart. The benchmark figures are precomputed from all records, faceted by
experiment.

**Smoke tests never reach reports/latest.** Run records and trajectory records in a directory BELOW a telemetry root
whose name contains "smoke" or starts with "fixture" are skipped (and registry stores so named are excluded, as
before); the Data integrity view lists the excluded files. WS-OBS's own smoke test of the pipeline on real harness
records (`scripts/observatory_smoke.py`, experiment `OBS-SMOKE-<stamp>`, phase test) writes only under
`/workspace/crucible6-runs/obs/smoke/`, which the service does not read.

**Single-file snapshot.** `/workspace/crucible6-runs/obs/snapshot/latest.html` is rewritten atomically after every
generation (plotly.js and figures inlined; static mode if it would exceed 9.5 MB). It is a copy for viewing (for
example as a Claude Artifact), never the data store; it says so in a banner. Links to data files and replay pages
work only on the server.

## 8. R1 round 2: labelled roots, evidence classes, ENGINEERING EVIDENCE, G15 Universe view

**Labelled roots.** `--telemetry-root` / `--registry-root` accept `kind=path` (`visualization/evidence.parse_root`).
The deployed service reads `phase2=/workspace/crucible6-runs/exp`, `persist=/workspace/crucible6-runs/persist`
(WS-PERSIST Mode B: `<run>/telemetry/run_record.jsonl` + `<run>/telemetry/universe_epochs.jsonl`) and
`continual=/workspace/crucible6-runs/cl` (WS-CL continual streams and their analysis records). The kind is shown
with every run; it is a label, not the evidence class.

**Evidence class from the records** (`evidence.classify`, never from run names): a declared `evidence_class`, a
`label` containing ENGINEERING or `engineering: true` in run_start / run_config / run_config.extra; else an
experiment id carrying a `demo` token (PERSIST-DEMO-20261208, c6-cl-demo-1) -> engineering; else
discovery_protocol -> discovery; else development. Each run carries the field its class came from.

**ENGINEERING EVIDENCE is a separate grouping.** Engineering runs, the registry stores that belong to them (the
learner they name is an engineering run, or else the nearest directory above the store that holds run records holds
only engineering runs) and their Universe epoch files form `ObservatoryData.engineering`. They are never in the
main runs, the G01-G15 / S01-S05 figures, the Phase 2 comparisons, the headline counts, the per-experiment versions
or benchmark_curves.csv. The dashboard's "Engineering evidence" section lists them (run, experiment, root kind,
the record field the class came from, status, transitions) and draws:
* ENG-G03 acquisition cost, ENG-G06 retention curves, ENG-G07 retention heatmap from the WS-CL stream records
  (transfer evaluations with acquisition_transitions / censored; retention evaluations with competence / acquired);
* ENG-G04 forward transfer from the WS-CL analysis record (`forward_transfer.estimate`, `ci95` when estimable; the
  recorded reason when not, e.g. every unit censored);
* ENG-G15 the Universe view (below).
Files: `figures/engineering_*.png|svg`, `engineering_retention_matrix.csv`, metrics.json `engineering` block. Every
figure is titled, badged and captioned ENGINEERING EVIDENCE (mechanics only; not learning evidence).

**G15 Universe view** (`figures.universe_panels`, from `crucible6.universe.epoch/1` records, labelled with the
records' own field names): live artifacts (`artifacts.live`), record and marked cells (`inscriptions.*`), mechanism
events per epoch (`reactions.agent_catalysed`, `bond_units_made`, `excitation_firings`), spontaneous reactions per
epoch, population turnover per epoch (`population.births`, `deaths`, `alive_mean`), energy stocks
(`resources.agent_energy_total`, `heat_total`) and matter (sum of `resources.matter_cells`), over universe ticks.
Each series is classified grows / saturates / regresses from the mean of its last quarter of epochs against the
quarter before (|change| < 2% = saturates), shown in its legend or panel title and in metrics.json; the curves are
not smoothed. Verified discoveries stay 0 unless a registry the run's grouping owns holds a verified D1-D5 record.
A Universe whose run is not engineering would be drawn in the main G15 instead.

G04 (any grouping) now compares fresh learners with each other condition separately (continual, weight_only,
frozen_weights) and does not estimate a cell censored in both conditions (the ratio would be 1 by construction).
G06 shows relative retention as NOT MEASURED when no capability was acquired.

## 9. R1 round 4: the Phase 2 pilot (nested metrics, the pilot's statistics, binding labels, replays), skills root

Governing rulings: DECISION_LOG D6-101 rulings 1 and 3, D6-102; the independent review REV_PHASE2_PILOT (WS-REV,
c6/rev-1) limits what a Phase 2 figure may imply. Gate 2 asks that the first comparative experiment's graphs and replay
evidence are generated automatically; for `c6-phase2-dev-pilot-1` both now are.

### 9.1 Nested evaluation metrics with the pilot's own statistics (`visualization/phase2.py`)

An experiment is a **Phase 2 experiment** when its competence evaluations carry WS-EXP's nested set metrics
(`metrics.sets.<heldout|novel|familiar>.overall` and `.by_mtype`) and per-world records `<set>|<world>` with the
world's mechanism type. Nothing is computed differently from the pilot (`phase2_pilot.py` summarize):
* an arm is the run_start `condition` (the pilot's run group), its seeds the runs' learner seeds; the evaluation of a
  seed at a checkpoint TARGET (1e3 ... 1e6; 1e7 for PPO) is the first one whose `targets` include it;
* mean, per-seed means and CI95 from the [seed, world] matrix of the per-world records (hierarchical bootstrap of
  evalx.l1a2, 2,000 resamples, NaN cells -> the world's mean) under the pilot's OWN stream labels
  (`phase2/<arm>@<target>/<set>/<metric>[/<type>]`, `/vr` vs the random arm at target 0, `/vi` paired with the same
  seeds' initial weights); the screen (caused minus random, CI95 lower bound > 0.05) and "learns at all" (PROTOCOL 8)
  as the pilot implements them; held-out minus familiar gaps with the pilot's seeded generator;
* **equal to `results/summary.json`**: all 2,262 comparison rows of the 7 completed arms (every checkpoint, set,
  metric and type), every generalisation gap and every learns-at-all verdict match to the last bit (checked on the
  real records; `tests/test_obs_phase2.py` checks a compact extract of the real records in
  `tests/data/obs_phase2_pilot_extract.json.gz` always, and the whole run tree against an in-tree summary.json when both
  exist).

Arms in progress (cam60) are drawn with only the checkpoints that exist; an arm's "final" point is the largest target
all its seeds reached. An arm never pools CAM adapter versions (a group that mixed them would be split by version).

### 9.2 Figures and where they appear

* **P2-01** learning curves over checkpoints: held-out return [CI], familiar return beside it (ruling 3), held-out
  return minus the same seeds' initial weights (paired), held-out caused rate;
* **P2-02** held-out, familiar and novel side by side at each arm's final checkpoint (and PPO at 1e6, the budget every
  other arm reached), the held-out minus familiar gap, and the start-cell-moved condition as NOT MEASURED (the pilot
  recorded none);
* **P2-03** held-out caused rate per mechanism type (each type titled with its reward status under the declared
  signal) and a caused-minus-random heatmap with CI95 and the screen;
* **G09** for a Phase 2 experiment: held-out beside familiar and novel (caused, return) at the largest budget every
  COMPLETED arm reached with all seeds (1e6), with the pilot's numbers; arms in progress in a separate panel, NOT
  experience-matched; architectures without a run record stay NOT MEASURED;
* **G13** zero-shot generalisation (familiar / held-out / novel) of the frozen checkpoints; adaptation NOT MEASURED;
* the dashboard's **Phase 2 pilot** section: the labels, one row per arm (final checkpoint: held-out return [CI],
  vs initial weights, familiar, novel, held-out caused, learns at all, screen passes), P2-01..P2-03, the replays;
* `phase2_comparisons.csv` (every P2 value with its interval, per seed) and metrics.json `phase2` (arms, CAM
  adapter identity, final values, learns at all, screen, registry counts, labels).

### 9.3 Labels every Phase 2 figure carries

From the records where they are recorded, otherwise from the cited ruling (`phase2.labels`; notes of every P2 figure
and of every other figure whose rows, panels or caption draw the experiment, e.g. G09, G13, G14, S01-S05; the key
ones also in the caption, the legend and the axis labels, so the static PNG / SVG carries them):
* DEVELOPMENT DATA (run_start phase), not confirmatory;
* `cam` = CAM-baseline adapter 5.0 with defect C6-CAM-1 (run_start / run_config.extra learner_version, or the run
  directory's post-hoc annotations.json for cam-s0); `cam60` = adapter 6.0 (C6-CAM-1 fixed); never pooled; legends
  and axis categories read e.g. `cam [CAM 5.0, C6-CAM-1] @1M`;
* under the declared signal `intake` (evaluator.signal), thermal, ignition, mixing and catalysis are "not reward-driven
  under the declared intake signal" (D6-101 ruling 1), in the type panels' titles;
* verified discoveries shown as 0, with the experiment's registry outcome counts (e.g. 124 verification outcomes, all
  rejected); anything not run is NOT MEASURED and not drawn; an arm without run_end is IN PROGRESS;
* recorded caveats (wm_dreamer's hp_selection and amendment B; PPO's 10x planned budget) and the review's findings:
  D3 power at this design (effects below about 0.15-0.20 undetectable), 3-seed CIs somewhat too narrow, ppo_icm's
  thermal firings passive under the v1 attribution, no held-out-competence claim for wm_dreamer.

### 9.4 Replay evidence (`visualization/phase2_replays.py`, `scripts/observatory_phase2_replays.py`)

The pilot wrote no trajectory records. The generator regenerates them with the existing evaluator-side recorder
(`discovery/trajectory.py`, the records the replay viewer reads) from the pilot's frozen checkpoints, read-only and
sha256-checked against the run records' checkpoint and evaluation records:
* per run the initial checkpoint and the final one (largest target with a kept checkpoint and an evaluation; PPO also
  1e6); a run still training gets its latest kept, evaluated checkpoint and later invocations add new ones;
* the same 5 held-out worlds for every arm: the first world of each mechanism type in the pool's order (fixed before
  any behaviour is seen), so every record has the same WorldSet content hash and the side-by-side view works;
* fused arms (random, frozen, ppo, wm_dreamer, wm_dreamer_frozen, ppo_icm; all 3 seeds): the recorded evaluation is
  re-run EXACTLY (whole held-out set tiled 4x, the evaluator's policy key, detector and ticks); the per-world caused /
  return / ep_len of ALL 80 held-out worlds must equal the run record's evaluation, and the record keeps episode copy 0
  of the 5 worlds. 39 / 39 records reproduce exactly;
* CAM arms (about 6 GB RSS each): seed 0 only, one episode per chosen world, 2 torch threads, after a MemAvailable
  check (>= 16 GB); a RE-RUN of the frozen checkpoint, not the recorded episode: the page shows the recorded per-world
  values beside the replay's, never in their place;
* written to `/workspace/crucible6-runs/obs/replays/phase2/<run>/t<target>/` (Observatory-owned; never a run
  directory; temp dir + rename; `index.json`); idempotent (same checkpoint sha256 and generator version -> skipped).
  The service runs it before each report (`OBS_PHASE2_REPLAYS`, default `${OBS_HOME}/replays/phase2`; empty = off),
  so cam60's 1e6 checkpoint is replayed automatically when it appears.

Pages (built at every generation from the records found under the telemetry roots and the `--replays` directories):
`replays/phase2/phase2-world-<world>.html` (every arm's final checkpoint, seed 0, on one held-out world, synchronised
by tick; listed under "side by side") and `replays/phase2/phase2-arm-<arm>.html` (initial vs final on the 5 worlds;
the representative failure of an ended arm with 0 verified discoveries; an arm still running is IN PROGRESS, not a
failure). Every page carries the Phase 2 labels, the record's mode (exact re-run / CAM re-run), the checkpoint hashes
and the recorded-vs-replay table. Generic representative failures and CAM-vs-baseline pages are now per condition, so
two CAM adapter versions are never one "cam" family.

### 9.5 Skills records root (`visualization/skills.py`)

`skills=/workspace/crucible6-runs/sk/records` (WS-SK's skill-instrument runs, experiment `c6-sk-dev-sanity-1`) is a
telemetry root. A run is a skill-instrument run from its RECORDS (run_config.evaluated_run_id, or skill_stats without
any checkpoint / evaluation / progress record); its evidence class stays the one `evidence.classify` gives
(development). Skill-instrument runs form `ObservatoryData.skills`: they appear in G10 (validated skills: 0, drawn at
0), G11 ("0 validated skills: no hierarchy to draw"), the dashboard's Skill evidence section and metrics.json
`skills` (verified skills 0), and never in the main runs, the Phase 2 comparisons, the headline counts, the
per-experiment versions or benchmark_curves.csv.

### 9.6 Deployment (the lead; the running service is not touched by WS-OBS)

The wrapper's default roots gain `skills=${R}/sk/records`, and `OBS_PHASE2_REPLAYS` (default on) passes
`--phase2-replays-out` to the service, which checks it against the read roots (write confinement) and hands it to the
report child. Install as in section 4.1 (`install` the wrapper, `supervisorctl reread`, `supervisorctl restart
crucible_observatory`; never `supervisorctl update`).

### 9.7 Verification (2026-12-09, development data)

A full report was rendered with every root (`phase2`, `persist`, `continual`, `skills`, the `dx` registry and the
Observatory's replays) to `/workspace/crucible6-runs/obs-dev/render-obs4/` and compared with the live
`reports-live/latest/metrics.json`. To separate code from data, the deployed code (c298f5dc5), feat's base (6c7909e10)
and this round's code were also rendered on one frozen copy of the inputs (`obs-dev/inputs-snapshot/`, `snap-*`):
* **data drift** (same deployed code, live 10:59Z vs ~10:55Z): only cam60's counters (runs still training), the
  coverage table's completed transitions, G08 / S01 rows from cam60's newer progress records, two G09 rows of cam60
  and the budgets caption field;
* **code merged on feat by others** since the deployed commit: ENG-G04 (WS-CL) draws forward transfer per capability
  and position (rows 18 -> 36);
* **this round** (identical inputs): new `phase2` and `skills` blocks, P2-01..P2-03 and `phase2_comparisons.csv`;
  G09's Phase 2 panels replaced (headline caused / return at the matched 3e5 incl. cam60-s2 alone, and each run's
  latest evaluation -> held-out beside familiar and novel at 1e6 for the completed arms plus cam60 apart, IN
  PROGRESS); every old G09 value is still there (all 16 old means equal the P2-01 values at 3e5; the intervals now use
  the pilot's streams, and a 1-seed point has no interval, as in the pilot); G13 gains the Phase 2 zero-shot panel
  (HISTORICAL L4-T kept); G10 shows the 12 skill-instrument runs with 0 validated skills; the Phase 2 labels are added
  to the notes of G01, G02, G08, G12, G14, G15 and S01-S05. Unchanged on identical inputs: `headline`, `runs`,
  `architecture_coverage`, `historical`, `engineering`, `universes`, benchmark_curves.csv and every other figure's
  rows; no figure lost a value (the only panels removed are two NOT MEASURED placeholders now filled and the G09
  panels above).
