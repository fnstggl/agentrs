# G4-ops — independent verification of CAM Live at milestone 2f55078 (LX, OP, CM, IN, DL)

Lens `ops`, verifier G4-ops. Commit verified: `2f550789e0600d78ea82a1347e75e30d7f8e3d71` (no code under `src`,
`configs`, `tools`, `tasks` changed between `5b91847` and it). Scope: the 39 requirements of `scratchpad/M/g4_ops.tsv`
(LX-02..06, 10-12, 14, 16-18; CM-02, 04, 06, 10, 13; IN-01..03, 05..09; DL-02, 04, 20; OP-01..11) plus DL-19, which the
brief asks me to mark. Focus items of the brief: LX-11 staging validation, LX-18 / OP-11 (did CAM itself receive and
pursue the objective), faithfulness of the attempt-4 live-run and preflight records, REPRODUCE.md incl. §15, the
three operator documents, and the attempt-4 checkpoint.

Everything was executed on my own `git archive 2f55078` copy (`scratchpad/G4/ops/cam_live`) or, for the code the live
run used, on my own `git archive 7b9f026` (`scratchpad/G4/ops/a7b`, byte-identical to `runs/cam_live/live/code_7b9f026`
for `src`, `configs`, `tools`). The live run directories and the code snapshot were only read (a `find -newer` marker
shows no file written there); the checkpoint and learner stores were copied first. Two GPU jobs (the staging
validation with seed 0 and seed 1, 793 s and 778 s under the shared lock, each within its 840 s budget). Two helper agents (writing only to my scratch directory) checked
MODEL_ARCHITECTURE / OPERATOR_RESOURCES and MATH_NOTES line by line against the code of my copy; their raw outputs
are in `repro/g4ops/out/docs_A/` and `docs_B/`; I re-checked the findings I rely on (the utility default, the
self-contradicting counts, the omitted doctor item) myself. Probes: `repro/g4ops/`.

## 0. Verdicts

| status | n | ids |
|---|---|---|
| verified | 22 | LX-10, LX-12, LX-16, CM-02, CM-04, CM-06, CM-10, IN-02, IN-03, IN-06, IN-07, IN-08, DL-02, DL-20, OP-01, OP-02, OP-03, OP-04, OP-05, OP-06, OP-07, OP-09 |
| partial | 15 | LX-02, LX-03, LX-04, LX-06, LX-14, LX-17, LX-18, CM-13, IN-01, IN-05, IN-09, DL-04, OP-08, OP-10, OP-11 |
| failed | 2 | LX-05, LX-11 |
| unverified | 1 | DL-19 |

(39 requirements of the scope file plus DL-19 as the brief asks.)

Most important findings:

1. **LX-11 still fails, now for a behavioural reason.** `cam-live validate --mode staging` with every default on the
   real configuration at 2f55078: 15 of 16 checks hold (meta-update applied with a non-zero meta-gradient and a policy
   change, resource limit, recovery, held-out behaviour change TV 0.489 -> 0.0 after restoring the weights), lock
   793 s <= 840. `approvals_exercised` fails: in the 5 decisions of the approvals objective the default rule
   `backbone_prior` chose `browser.select_tab` 4 times and `browser.open_tab` once, so CAM never chose an action that
   needs approval (0 requested, 0 resolved). A second run with `--seed 1`: again 15 of 16, the same check fails (one
   approval requested for `browser.fill`, approved and executed; no second request, so nothing was rejected). The
   check cannot pass without CAM choosing two approval-requiring actions in that objective.
2. **LX-18 / OP-11: CAM itself received the objective verbatim and acted on it; nobody else performed the task, but
   the planning deliverable is empty, and in attempt 4 CAM's learned components had no weight in its choices.** In all
   368 live decisions of attempts 1-4 the objective is byte-identical to `tasks/discord_100_planning.yaml`. Every task
   action of every attempt was authorized for the learner uid (999); the only root-originated authorizations are the
   preflight's two read-only `discord.get_identity` / `get_permissions` calls per launch (6 in attempt 1). Operator
   answers (attempts 1-2) are facts about existing permissions; the niche request was declined. The attempt-4 plan
   report regenerates from the run directory identical except for its generation time and the later stop status. But
   CAM wrote 0 notes, 0 plans, 0 operator requests and made 0 navigations; and in all 86 `backbone_prior` decisions of
   attempt 4 the residual weight of CAM's learned score was exactly 0 (`beta_cam` stayed at its prior, LCB -0.25;
   share TV <= 2.1e-16): the choice distribution was the backbone's prior plus the count-based novelty factor (6 further
   decisions were randomised experiments). The runs ended at the planning task's own limits, not at verified success
   or an external blocker.
3. **The live-run and preflight records of attempt 4 are faithful** (counters, the four signed outcome ids, values,
   status, end reason and times equal `state.json` / `events.jsonl`; the preflight block is a byte-for-byte copy of
   `R/preflight.json`). But the completion checker uses them as level-3 / level-4 evidence without checking which task
   they describe (G4O-3): the header of `COMPLETION.md` says "live ready: True; blockers: none" from the planning
   task's preflight (with the accepted `persistent_storage` risk), while the execution task `tasks/discord_100.yaml`
   is BLOCKED offline with 24-25 items.
4. **The attempt-4 checkpoint loads on CPU** in a fresh process from a copy, with the run's code (7b9f026) and with the
   milestone code: MANIFEST intact, all 477 tensors of the four trainable groups (74,956,535 parameters) equal to the
   loaded model's, 92 decisions, model version m27.3.
5. **Documents.** MODEL_ARCHITECTURE.md: the trainable count 74,956,535 re-measures exactly at 2f55078; minor stale
   numbers and a self-contradiction about re-measurement. OPERATOR_RESOURCES.md: the preflight items, the 16 REQUIRED
   values and every command hold; the live-blocking doctor item `grounding_models` is missing from its lists.
   MATH_NOTES.md: section 15 holds against the code (29 items, 56 numerical comparisons), but its promise that every
   statement of §1-14 the code contradicts is marked stale does not hold (9 unmarked, one a wrong default). REPRODUCE.md
   §15's launch line is not how attempts 3-4 were launched (they ran from code snapshots; how is documented nowhere),
   and its header's "no commit after fdab7d3 touches src" is false at 2f55078.
6. **The milestone commit does not contain its completion status.** `docs/COMPLETION.md` and the manifest committed in
   2f55078 are those of `afd17b0` (2026-11-27, 799f032: "complete 5, missing 8", durability "25 commits not on the
   remote"); the version generated at 2f55078 that the brief cites is an uncommitted modification in the worktree.

## 1. What I executed

| run (my copy of 2f55078 unless marked; CPU unless marked) | result | wall |
|---|---|---|
| `cam-live validate --mode staging` (real configuration, every default; **GPU**, shared lock held by the validation itself) | exit 1, 15 / 16 checks (section 2) | 793 s |
| the same with `--seed 1` (**GPU**) | exit 1, 15 / 16 checks, the same check fails | 900 s wall, 778 s lock |
| acceptance tests of my 39 requirements + `tests/eval` (default marks), one process | 217 tests: 207 passed, 10 skipped (the 9 opt-in tests below and the slow attack battery of tests/eval), 0 failed (`out/G4ops_default.xml`) | 1423 s |
| the 9 opt-in acceptance tests (`-m "privileged or browser or slow"`) | 7 passed; the 2 privileged tests failed only because service uids cannot traverse `/tmp/claude-0` | 27 s |
| the 2 privileged tests again from a `git archive 2f55078` in `/var/tmp` (deleted afterwards) | 2 passed | 11 s |
| `p01_live_records.py` (attempts 1-4, read only) | section 3 | 20 s |
| `p06_live_checks.py` (attempt 4, read only; store from a copy) | sections 3-4 | 15 s |
| plan report of attempt 4 regenerated with my archive of 7b9f026 (to scratch) | identical except generation time and status | 60 s |
| `p02_checkpoint_load.py` with 7b9f026 and with 2f55078 (copy of the checkpoint and stores; Qwen3-4B on CPU) | loads, 477 / 477 tensors equal | 285 s / 308 s |
| `p03_reproduce_sample.sh`: 26 REPRODUCE.md commands + `init` with the default factory | every exit code as documented (section 5) | 15 min |
| G2-runtime probes `probe_dashboard`, `probe_control_signed`, `probe_preflight`, `probe_limits_program`, `probe_next_objective`, `probe_verifier_live_source`, `probe_plan_report`, `probe_redaction` | 0 broken except `probe_limits_program` check 3 (obsolete, as G2-final recorded) | 6 min |
| G2-integration probes `p01_push_scan`, `p02_operator_requests`, `p03_storage`, `p05_standalone`, `p06_discord_observations` | 0 broken except p05 check 3 (venv layered over AgentRS's) and check 4 (an artefact of my `CAM_LIVE_GPU_LOCK`) | 5 min |
| G2-final probes `probe_tasks_disguise_r3`, `probe_assign_order`, `probe_baseline_rejoin`, `probe_dashboard_storage` | 9 / 2 / 0 / 4 broken (G2F-1, G2F-2 and G2F-3 still open) | 2 min |
| `count_params.py`, offline preflights, doctor, citation checks, `math_check.py`, 56 numerical formula checks (helpers A and B, my copy) | section 5 | — |
| `pytest cam_live/tests --collect-only` | 1934 tests | 24 s |

The milestone suites run by the master on its own copy (`scratchpad/M/milestone_2f55078/{default,marked}.log`):
the whole default suite in one process (`MILESTONE_suite_2f55078.xml`, started 01:58:45 UTC): **1934 tests, 1810 passed, 124 skipped, 0 failed, 0 errors**, 3477 s, exit 0 — I read the JUnit file. The marked suite (`-m "gpu or slow or browser or privileged"`) started at 03:00 UTC and was still running when I finished; from the same scratchpad location its privileged tests will hit the path limit I hit (the service uids cannot traverse `/tmp/claude-0`).

## 2. LX-11 — staging validation at 2f55078 (real configuration)

Command (section 5 of REPRODUCE.md, every default):

    cd <copy parent> && CAM_LIVE_HOME=<scratch>/home CAM_LIVE_GPU_LOCK=/workspace/agentrs/runs/cam_unified/gpu_heavy.lock \
      HF_HUB_OFFLINE=1 HF_HOME=/workspace/.hf_home PYTHONPATH=<copy>/cam_live/src \
      /workspace/camlive/.venv/bin/python -m cam_live.runtime.cli validate --mode staging --out <scratch>/staging_run1

Exit 1, `executed: true`, `ok: false`; wall 793 s, lock 793 s (budget 840, `time_box.within_budget` true), build 8.5 s,
GPU peak 18.7 GB, load average 18-26 from other tenants. Settings: 48 decisions, 12 computer (8 approvals objective,
4 limit objective), six LabWorld lifetimes, `meta_min_independent_outcomes` 3, `selection_rule backbone_prior`.
Report: `repro/g4ops/out/staging_20261129T020302Z.json`.

| check | holds | measured |
|---|---|---|
| computer_environment_decisions | yes | 7 decisions |
| no_grant_refusals | yes | 7 executed, 0 refusals |
| approvals_exercised | **no** | 0 approvals requested / resolved; approvals objective ended by "validation time budget reached" after 5 decisions: `browser.select_tab` x4, `browser.open_tab` (all backbone-written) |
| resource_limit_exercised | yes | limit objective ended "limit compute_s exhausted" (32 s) |
| lab_lifetimes_verified | yes | 5 of 6 lifetimes ran ("time budget of 632 s reached before lifetime 106"), 4 closed by signed verdicts |
| recovery_exercised | yes | interrupted at 5 decisions, resumed from the committed ckpt_00000001 (3 decisions), model version kept |
| predictions_before_outcomes | yes | 170 resolved |
| delayed_outcomes_linked | yes | 49 |
| internal_rewards | yes | |
| experiential_weights_changed | yes | 54 of 54 updates non-zero (mean 0.248) |
| adapter_weights_changed | yes | 6 of 12 non-zero |
| behaviour_changed_on_held_out_context | yes | TV 0.489 |
| weights_explain_the_change | yes | TV 0.0 after restoring all trainable groups |
| meta_update_applied | yes | 1 applied, meta-gradient norm 2.73 (31 skips: fewer than 3 independent outcomes) |
| meta_step_changes_policy | yes | 1 row (inner-update policy change mean TV 0.103) |
| logging | yes | 30 decisions logged, journal |

Second run, `--seed 1` (`repro/g4ops/out/staging_seed1_20261129T024944Z.json`): exit 1, 15 of 16, lock 778 s, GPU peak
18.9 GB; the approvals objective chose `browser.inspect`, `select_tab` x4 and `browser.fill` — the fill needed
approval, was approved and executed with its grant (resolved 1, executed after approval 1), no second request came,
so the rejection path was not exercised and `approvals_exercised` fails again; meta-update applied 1, held-out TV
0.412 -> 0.0, 5 of 6 lifetimes. The CPU debug run (`--debug --decisions 12`) also fails only this check.

Compared with the last recorded runs (13 of 16 at a3844c8 and at 257267c), the meta checks now hold; the approvals
check fails for a new reason: the CB default rule makes the frozen backbone's preference the policy, and in this
environment that preference is mostly a repeated read-only tab action. LX-11 is **failed** ("Staging validation passes" does not hold),
and the validation result depends on CAM's choices, which no validation setting may steer (G2I-3).

## 3. LX-18, OP-11 — the live planning attempts (read only)

Probe `p01_live_records.py` recounts the four run directories; `p06_live_checks.py` the residual weight, the audit
log's callers, the Discord destination, the experience store and token-shaped strings.

| | attempt 1 | attempt 2 | attempt 3 | attempt 4 |
|---|---|---|---|---|
| decisions; objective byte-identical to the task file | 36; 36 | 120; 120 | 120; 120 | 92; 92 |
| chosen: backbone / schema walker | 3 / 33 | 23 / 97 | 18 / 102 | 77 / 15 |
| identical repeats (same operation and arguments) | 13 | 57 | 55 | 56 (36 distinct) |
| notes chosen; navigations to an address | 0; 0 (4 refused: `http(s)://*/`, "bad host '*'") | 0; 0 | 0; 0 | 0; 0 |
| authorizations by the learner uid 999 / by root | 35 / 6 | 119 / 2 | 115 / 2 | 90 / 2 |
| root's authorizations | get_identity 3, get_permissions 3 | 1, 1 | 1, 1 | 1, 1 (preflight, 22:36:04-05) |

Attempt 4 in detail: action results ok 61, failed 5 (Discord 400 / 403), denied 25, needs_approval 1 (= the README's
66 / 25 / 1); learning updates fast 91, frequent 49, slow adapters 3; meta-updates 91, applied 0 (bootstrap mix 1.0);
4 verified outcomes `ev-0000000002`, `-3838`, `-6919`, `-9346`, value 0 of target 100, `signature_checked` true;
end "limit max_external_actions exhausted" (60 of 60) at 01:07, ckpt_00000093, then the operator's signed stop at
01:08. Every one of the 86 executor credential accesses was for `https://discord.com/api/v10`. 58 of 58 observations
of executed Discord actions are items of the learner's experience store, 57 are in later decision contexts, and the
frequent / slow updates used 90 experience ids, all in the store. No Discord-token-shaped string in any learner-side
record, store or blob (pattern count only; nothing printed).

Selection in attempt 4: `exploration` = `backbone_prior` in 86 decisions, `randomized` in 6. In all 86 the
`prior_residual` block reads `beta_cam 0.0, beta_cam_sd 0.25, beta_cam_lcb -0.25, weight 0.0` (n from 0 to 60);
`share_tv` max 2.1e-16. The verified progress `y` that would move `beta_cam` was 0 at every reading (0 members), so by
construction (`predict/policy.py:PriorResidualCalibration.residual_weight`) CAM's learned value score could not enter
the choice. What remains of CAM in the choice is the backbone prior as scored through CAM's LoRA adapters and bridge
(belief b), and the outcome-novelty factor; whether those carried any learned effect was not measured.

Who acted: the signed records of attempts 1-4 say "operator (explicit approval in chat 2026-11-28: 'I GIVE FULL
APPROVAL TO BEGIN ANY LIVE RUN'; signed by Claude Code on that instruction)". The ledger quotes that approval (session
4); I cannot check a chat message. `tools/launch_live.sh:2-3` states that signing "is never done on the operator's
behalf" — the process the records describe differs from the tool's own rule (observation G4O-12, for the operator).
Apart from signing, launching, stopping and answering (attempts 1-2) the development agent did not act in the task:
no task action was authorized for any uid other than the learner's, and the answers it gave name existing permissions
or decline (the niche).

Verdicts: **LX-18 partial** — received verbatim and pursued by CAM's own loop after a signed authorization, but not
"until verified success or a genuine external blocker": each attempt ended at the planning task's decision / external
action limit (or a stop), and the full experiment was never run. **OP-11 partial** — objective verbatim, CAM's own
records exported unedited, no plan by the development agent; but CAM produced no research, no plan and (attempt 4) no
operator requests, so the deliverable the title names does not exist. LX-04 partial (a generic concept: "Genuine
Community Hub", "A community focused on mutual support, shared interests, and genuine engagement." written 11 times;
12 generic channels, several duplicated); LX-05 failed (0 navigations in 368 decisions, no resource); LX-06 partial
(updates happen; 56 identical repeats and 21 writes inside a refusal's retry-after window; the status claim "143 with a
measured behavioural change" counts every update with a non-empty `prediction_change`: only 30 carry
`behaviour_changed`, as G4-learn found, G4L-1).

## 4. The attempt-4 records and the checkpoint

**live_run_planning_attempt4.json**: `counters` equal `state.json` `counters` key by key; `started_utc` = the
`run_started` event (22:36:17Z); the four `verified_outcomes` rids, values, targets and status `pending` equal the
`verified_outcome` events, `signature_checked: true` on each; `end` equals `objective_finished.reason` + the stop
command. The record honestly says the signature was not re-verified independently. Faithful.

**preflight_live_20261128_attempt4.json**: its `preflight` block equals `R/preflight.json`; `live_ready` / `blockers`
are mapped from it; `run.json` and `logs/supervisor.log` agree (LIVE: READY, accepted risk `persistent_storage`).
Faithful — but it is the planning task's launch preflight (G4O-3).

**Which code ran.** The run's `run.json` names the worktree's task file (identical to the copies at 7b9f026 and 2f55078),
but the services ran from the snapshot: the snapshot's own state root holds `runs/cam_live/current_run` -> the attempt-4
run directory, and the root-run sandbox host wrote 7 `.pyc` files into the snapshot at 22:36 (the worktree's
`runs/cam_live/current_run` still names attempt 1). The snapshot equals `git archive 7b9f026`.

**Plan report**: regenerated read-only from the run directory with my archive of 7b9f026 (`write_report` to scratch;
run directory unchanged): md and json identical to `docs/evidence/live/planning_20261128/attempt4_plan_report.*`
except `generated_at` and the status (`exhausted` then, `stopped` after the stop).

**Checkpoint** (`p02_checkpoint_load.py`, copy of `checkpoints/` and of the learner's stores; CPU, GPU hidden, Qwen3-4B
built on the CPU):

| code | MANIFEST | build / load | tensors equal (experiential / adapters / heads / reward) | decisions, model version |
|---|---|---|---|---|
| 7b9f026 (the run's) | intact | 280 s / 4.3 s | 135/135, 172/172, 155/155, 15/15 = 74,956,535 params | 92, m27.3 |
| 2f55078 | intact | 303 s / 4.1 s | same | 92, m27.3 |

The restore report lists `arch_signature_differences: ['backbone']` (the CPU build differs from the GPU build's
recorded backbone signature; not investigated further). Without the learner's `outcome_ledger.jsonl` the load refuses
with `IntegrityError: the outcome ledger does not contain the head recorded in the checkpoint` (my first attempt): a
checkpoint is restorable only together with the run's learner stores, which have no off-instance copy (OP-08). The
runtime keeps 2 checkpoints and optimizer state only in the newest (ckpt_00000092 has no `optim/`), OP-02.

## 5. Documents

**REPRODUCE.md (IN-05, CM-13).** `p03_reproduce_sample.sh` executed 26 of its commands on my copy (CPU, GPU hidden,
scratch state root; `python -m cam_live.runtime.cli` with `PYTHONPATH=<copy>/src` in place of `.venv/bin/cam-live`,
which would import the worktree). Results (`repro/g4ops/out/p03_reproduce.txt`):

| command (REPRODUCE.md) | documented exit | exit | s |
|---|---|---|---|
| §1.1 / §4 doctor | 0 | 0 | 4 |
| §4 doctor --json | 0 | 0 | 4 |
| §2.5 init --no-agent | 0 | 0 | 1 |
| §5 validate --mode live | 2 | 2 | 0 |
| §3 cam-live test --suite storage | 0 (4 passed) | 0 | 2 |
| §4 run --preflight-only (lab_staging) | 0 | 0 | 3 |
| §4 preflight planning --accept-ephemeral-storage | 3 | 3 | 4 |
| §4 preflight staging planning | 0 | 0 | 5 |
| §4 preflight utility template | 3 | 3 | 4 |
| §4 inspect-harness --lab | 0 | 0 | 0 |
| §9.2 run --inproc --foreground --max-iterations 4 (debug config) | 0 | 0 | 638 |
| §10 status | 0 | 0 | 0 |
| §10 journal | 0 | 0 | 0 |
| §10 plan-report | 0 | 0 | 1 |
| §7 export-checkpoint (offline) | 0 | 0 | 2 |
| §7 evaluate-transfer (debug export) | 0 | 0 | 12 |
| §11 prune_runs.py dry run | 0 | 0 | 0 |
| §12 secret_scan.py (no args) | 2 | 2 | 0 |
| §9.1 launch_live.sh (no args) | 2 | 2 | 0 |
| §12 verify-completion --only IN-05,CM-13,DL-02 --quiet | 1 | 1 | 9 |
| §15 eval.competence --help | 0 | 0 | 0 |
| §15 nn.context_probe --help | 0 | 0 | 2 |
| §15 ct_replay.py --help | 0 | 0 | 2 |
| §8 / §15 authorize_live.py --help (--standing, --code-host) | 0 | 0 | 0 |
| §5 planning_rehearsal.py --help | 0 | 0 | 0 |
| §5 validate --mode staging --debug --decisions 12 | 1 | 1 | 150 |
| §2.5 init with the default agent factory (debug config) | 0 | 0 | — |

Every documented exit code held (doctor 0, `validate --mode live` 2, preflight of the planning task 3 / staging
planning 0 / utility template 3, `secret_scan.py` and `launch_live.sh` without arguments 2, `verify-completion --only`
1 "by design"); `cam-live test --suite storage` 4 passed; the in-process LabWorld run, status, journal, plan-report,
offline export-checkpoint, evaluate-transfer on that export (exit 0, `executed`, 12 s), the prune dry run and the
§15 `--help` lines all work (the LabWorld run took 638 s at load average ~25; §9.2 records 62-142 s). The real-configuration validation of §5 is section 2 above; the §15 count_params line was
executed by the helper (exit 0, identical to `param_counts_fe9460f.json`, 210 keys). Not run: live launch, signing,
credential storage, push, separated root services (by rule). Defects: G4O-4 (§15's launch line is not how attempts 3-4
ran), G4O-5 (the header and §1-§14 describe fdab7d3 while claiming no later code commit; e.g. §2.5
`nn.max_prompt_tokens: 6144` — `configs/cam_live.yaml:27` has 8192; §3 "1679 collected" — 1934 at 2f55078, runtime 302,
integration 104, harness 741, nn 139, predict 216, reward 176, credit 166, eval 45).

**MODEL_ARCHITECTURE.md (DL-02).** Trainable counts re-measured on the CPU at 2f55078 equal
`param_counts_fe9460f.json` key by key (210 keys; only `build_s` differs): frozen backbone 4,022,468,096, experiential
50,953,773, adapters 16,713,856 (LoRA 11,796,480 = 36 x 32 x [(2560+4096)+(2560+1024)], bridge 4,917,376), reward
949,121, heads 6,339,785 (predict_content 284,448), total 74,956,535; the same numbers are in the attempt-4 checkpoint's
MANIFEST (`n_params`) and in my loaded copy. About 45 sampled claims (dimensions, LoRA targets, bridge tokens,
`max_prompt_tokens` 8192, which flags are on, the decision path of rule `backbone_prior`) hold; 328 of 328 distinct
`path:symbol` citations resolve. Defects (minor): the header (line 9) and §1.1 (lines 104-108, table total 74,672,079)
say the counts were not re-measured at HEAD, while line 191 gives the re-measured HEAD total; the debug counts of §1.2
are fdab7d3's (HEAD: experiential 202,425, heads 903,605, total 1,375,855); "model alone 67,667,621" is 67,667,629
(`persist_rho`, `nn/core.py:182`); "`nn/` is unchanged since" (line 143) is false (`nn/persist.py`, `persist_rho`).
Verdict verified: the architecture and the milestone count are documented correctly; the inconsistencies are listed
as G4O-14.

**MATH_NOTES.md (DL-04).** Section 15 against the code: 29 items, all hold except one bookkeeping detail
(`agent.py:2132` drops pending prior-calibration decisions older than the newest 256, not 1024 — line 1147); all 20
rows of the §15.0 parameter table equal the dataclass defaults and `configs/cam_live.yaml`; 56 numerical comparisons
of the real functions against the document's formulas pass (e.g. `prior_residual_probs` with w = 0 equals the floored
softmax(l/T) to 1e-16; `residual_weight` 0 at the prior, LCB -0.25; the betting test's log W_60 9.484798 both ways;
the confidence sequence and the transfer estimator to 1e-6); `math_check.py` reproduces `math_check.txt` line for
line. But the document promises (lines 3-8) that every §1-§14 statement the code contradicts is marked "stale at
5b91847", and 9 are not, among them §9.2 line 691 "Utility (default `utility="return_to_go"`)" —
`reward/metalearner.py:90` is `utility: str = "direct"` (the meta-gradient's objective) — and §7.3 lines 532-533, the
bootstrap formula without its information-value term (`reward/bootstrap.py:86, 121`). Verdict partial (G4O-15).

**OPERATOR_RESOURCES.md (DL-20).** Offline preflights from my copy: the planning and launch-check tasks list 9 / 8
live items (without / with `--accept-ephemeral-storage`), the execution task 25 / 24, each with the names of §8 (plus
one `[system] gpu` item because CUDA was hidden); the 16 REQUIRED values of `tasks/discord_100.yaml` equal the §5
table; every command and option exists (`--help` exit 0); launch_live.sh, the standing profile `routine-reversible-1`
(15 routine operations, write limit 10 per 3600 s), the Discord scope (18 permissions = 2269727275740401, no CONNECT)
and `NEVER_GRANTED` match the code. Gaps (minor, G4O-16): the summary (§0) and the launch list (§7) omit the doctor's
live-blocking `grounding_models` check (`runtime/doctor.py:165-175`), which blocks every live task, the planning task
included (present here); "`--dest` (required)" (line 531) is false for known credential names
(`harness/credentials.py:50, 101`); with `publishing.authorized: false` the REQUIRED placeholder of `destinations` is
still reported (`runtime/tasks.py:722-727`), so "if true, `destinations` is required too" (line 430) misleads; "the
launcher creates [the service users] when they are missing" (line 145): `cam-live run` refuses a live task first
(`runtime/cli.py:411-415`). Verdict verified: the list the code enforces is stated precisely; the omissions are
listed.

**KNOWN_FAILURES.md (IN-06).** The register records the live attempts 1-4 (KF-L01..L12), the staging validation not
passing (KF-D12), G2F-1 / G2F-2 / G2F-3, the G3 verdicts and the scientific null results; KF-L06 still describes
attempt 4 "running at reading time" (84 decisions; final 92 in the evidence README) — cosmetic. Verified.

**DL-19 (research report).** No research report exists at 2f55078 (`docs/` has none; the live plan reports are CAM's
records, which contain no research). Unverified.

## 6. Defects

Reproduction commands assume `C` = a `git archive 2f55078` copy (parent directory `B`), `P=/workspace/camlive/.venv/bin/python`,
`L=/workspace/camlive/runs/cam_live/live`, and the probes of `repro/g4ops/`.

| id | severity | where | defect | reproduce |
|---|---|---|---|---|
| G4O-1 | major (LX-11) | `src/cam_live/validation.py:1072` (check `approvals_exercised`); `configs/cam_live.yaml:63` (`selection_rule: backbone_prior`) | The real-configuration staging validation does not pass at 2f55078: 15 of 16 with seed 0 and with seed 1; the approvals objective ends by its share of the time box after 5-6 decisions in which the backbone prior mostly repeats `browser.select_tab`, so at most one approval is requested and none is rejected. Whether the validation passes depends on CAM's own choices. | section 2 command; `repro/g4ops/out/staging_20261129T020302Z.json` `checks.approvals_exercised`, `phase_computer.objectives[0]` |
| G4O-2 | major (scientific; LX-18, OP-11, LX-06) | `predict/policy.py:560-570` (`residual_weight`), attempt-4 `decisions.jsonl` | In live attempt 4 the residual weight of CAM's learned score was 0.0 in 86 of 86 `backbone_prior` decisions (beta_cam 0, LCB -0.25, share TV <= 2.1e-16), because verified progress was 0 at every reading. CAM's learned value model never entered a live choice; the run's behaviour is the backbone prior's (through CAM's adapters / bridge) plus count-based novelty. The live evidence README and the LX / OP claims do not state it for the live run (CB.json states it for CB's own evaluation runs; G4-learn found it too). | `python3 p06_live_checks.py $L <copy of the run's learner/>` -> `residual_weight_beta_cam_lcb` |
| G4O-3 | medium (completion levels 3-4) | `src/cam_live/verify_completion.py:1344-1371` (`_live_status`) | The newest `preflight*.json` / `live_run*.json` by mtime is level-3 / level-4 evidence, whatever task it describes. The generated header reads "live ready: True; blockers: none" from the planning task's launch preflight (with an accepted risk), while `tasks/discord_100.yaml`, the experiment, is BLOCKED offline with 24 items (25 without `--accept-ephemeral-storage`); likewise `live_run_executed` is true for a planning attempt (mode live + runtime-checked signature). Selection by mtime also depends on checkout file times. | worktree `docs/COMPLETION.md` header; `$P -m cam_live.runtime.cli preflight --task C/tasks/discord_100.yaml --accept-ephemeral-storage` (exit 3) |
| G4O-4 | minor (IN-05, CM-13) | `docs/REPRODUCE.md:667-670`, `:671-675` | "live planning launch as used for attempts 3 and 4" is `bash cam_live/tools/launch_live.sh` from `/workspace/camlive`, i.e. the worktree's code. Attempts 3-4 ran from code snapshots: `$L/code_7b9f026/runs/cam_live/current_run` names the attempt-4 run, the root-run sandbox host wrote 7 `.pyc` into the snapshot at 22:36, the worktree's `runs/cam_live/current_run` still names attempt 1. How a snapshot is made and launched (launch_live.sh from a snapshot needs `$REPO/.venv`, absent there) is in no document. The §15 plan-report / stop lines run as root inside the snapshot write `.pyc` there unless `PYTHONDONTWRITEBYTECODE=1`. | `cat $L/code_7b9f026/runs/cam_live/current_run`; `find $L/code_7b9f026 -name '*.pyc' -printf '%TT %u %p\n'` |
| G4O-5 | minor (IN-05, CM-13) | `docs/REPRODUCE.md:3-4`, `:178`, `:203-220` | The header says no commit after fdab7d3 touches `src`/`configs`/`tools`/`tasks`; 75 commits do (`git log --oneline fdab7d3..2f55078 -- cam_live/src | wc -l`). Stale at 2f55078: `nn.max_prompt_tokens: 6144` (config: 8192), the collection table (1679; now 1934), the configuration description without `agent.selection_rule backbone_prior`. Only §15 was added. | `pytest C/tests --collect-only -q` |
| G4O-6 | medium (OP-08, process) | commit 2f55078: `docs/COMPLETION.md`, `docs/CAM_LIVE_COMPLETION_MANIFEST.json` | The milestone commit contains the completion status of `afd17b0` (generated 2026-11-27 at 799f032: "complete 5 ... missing 8"; durability "799f032 / origin 697a3e1 / 25 commits not on the remote"). The status generated at 2f55078 (43 complete, origin at 7b9f026, 13 commits not on the remote — both true, I checked) exists only as an uncommitted modification of the worktree. | `git show 2f55078:cam_live/docs/COMPLETION.md | sed -n 8p`; `git status --short cam_live/docs/COMPLETION.md` |
| G4O-7 | minor (LX-06 claim) | `docs/status/M-int.json` LX-06 limitations | "143 with a measured behavioural change": 143 updates have a non-empty `prediction_change`; 30 carry `behaviour_changed` (91 of the 143 are fast-belief updates without a weight change). Same as G4-learn G4L-1, recomputed independently. | `p06_live_checks.py` -> `learning_with_prediction_change`, `learning_behaviour_changed_flag` |
| G4O-8 | minor (LX-02) | `src/cam_live/runtime/tasks.py` (unchanged since fdab7d3) | G2F-1 still open: 9 of 9 disguised strategy variants are accepted by `load_task(for_run=True)` and reach `learner_view` while each plain control is refused. | `G2F_SRC=C/src $P C/docs/verification/repro/g2final/probe_tasks_disguise_r3.py` (9 broken of 15) |
| G4O-9 | minor (LX-03, LX-14) | `runtime/verifier.py` `assign_objective` | G2F-2 still open: an older operator-signed amendment applied after a newer one replaces it (target 40 / 1 day over 100000 / 10 days); on day 2 the verifier signs FAILED. | `G2F_SRC=C/src $P C/docs/verification/repro/g2final/probe_assign_order.py` (checks 1, 1b broken) |
| G4O-10 | minor (OP-03) | `runtime/dashboard.py` health | G2F-3 still open: thresholds read from the learner-written `state.json` — a string or null gives `/api/health` 500, NaN gives level "ok". | `G2F_SRC=C/src $P C/docs/verification/repro/g2final/probe_dashboard_storage.py` (check 5: 4 broken) |
| G4O-11 | minor (LX-17) | `runtime/verifier.py:831-836, 966-979` | `secondary.compute_s` / `resource_use.compute_s` are the authorization ledger's per-action compute charges: 0.0 in all four live verified outcomes while the learner spent 2479 s of compute. Reported as a measured 0, not as "not measured". | `p06_live_checks.py` -> `verified_outcomes[*].secondary`; attempt-4 `state.json` `counters.compute_s` |
| G4O-12 | observation (LX-18; for the operator) | `tools/launch_live.sh:2-3`; `$L/*.signed.json` `issued_by` | The tool says signing "is never done on the operator's behalf"; the records of attempts 1-4 say "signed by Claude Code on that instruction" (the operator's chat approval quoted in the ledger, session 4). Not checkable from the repository. | `python3 -c` over the signed records' `issued_by` (no secret in them) |
| G4O-13 | minor (stale claims: CM-02, CM-06, CM-10, LX-16) | `docs/status/F.json` | CM-10's limitation "the module is absent: exit 4" is false: `evaluate-transfer` runs (exit 0, executed, fresh-process runs). CM-02 is claimed partial although `cam-live init` with the default factory works. CM-06's "A live start was never attempted" and LX-16's "Not run with the integrated agent ... or any live service" are false since live attempts 1-4. | p03 `eval_transfer` |
| G4O-14 | minor (DL-02) | `docs/MODEL_ARCHITECTURE.md:9, 104-108, 122, 136-138, 143-145, 191` | Self-contradiction (header and §1.1 "not re-measured at HEAD" / total 74,672,079 vs line 191's re-measured 74,956,535); debug counts and "model alone 67,667,621" are fdab7d3's; "nn/ unchanged since" false. | `docs_A/pc.json`, `pc_vs_evidence.txt` |
| G4O-15 | medium (DL-04) | `docs/MATH_NOTES.md:691` (and 497, 532-533, 670-675, 689, 833, 888-892, 908-913, 22-24) | Nine statements of §1-§14 contradicted by the code are not marked stale although the update note promises it; line 691 gives the meta-gradient utility default as "return_to_go" (code: "direct", `reward/metalearner.py:90`); the §7.3 bootstrap formula lacks `+1.0 tanh(IV)` (`reward/bootstrap.py:86, 121`: a reward with only IV = 1 nat is 0.7525, the formula gives 0). §15.2 line 1147 "at most 1024 waiting": `agent.py:2132` keeps the newest 256. | `docs_B/repro_discrepancies.py`, `docs_B/repro_prior_pending.py` |
| G4O-16 | minor (DL-20) | `docs/OPERATOR_RESOURCES.md` §0 (32-44), §7 (468-481), 145, 430, 531 | The live-blocking doctor check `grounding_models` is not in the operator's lists; `--dest` is called required; the `publishing.authorized: false` case and the service-user creation are misdescribed. | `docs_A/doctor_checks_list.txt`, `publishing_false_check.txt` |
| G4O-17 | minor (OP-08, CM) | `reward/metalearner.py:1297` | A learner checkpoint restores only together with the run's learner stores (without `outcome_ledger.jsonl` the load raises `IntegrityError`); neither the attempt-4 checkpoint nor its stores have an off-instance copy, and the rental ends 2026-11-30 03:00 UTC (KF-D01). | `p02_checkpoint_load.py` with an empty run directory |

Checked and not a defect: the attempt-4 live-run and preflight records (section 4); the plan reports (identical on
regeneration); no root-originated task action; the staging validation's GPU hold (793 s <= 840).

## 7. Four evidence levels (amendment 2026-11-28, item 8) for the capabilities in this scope

(a) implementation correctness, (b) integration into the actual runtime, (c) causal influence on behaviour,
(d) measured improvement. "yes" only where I inspected or executed it at 2f55078 (or, for the live run, at 7b9f026).

| capability (requirements) | (a) | (b) | (c) | (d) |
|---|---|---|---|---|
| CAM pursuing the operator's objective live (LX-18, OP-11, LX-04/05/06) | yes: objective verbatim, own loop, own records exported | yes: 4 live attempts, separated services, 368 decisions | partial: the objective text is in every decision; in attempt 4 CAM's learned score had weight 0 in every choice (G4O-2) — only the backbone prior (through CAM's adapters / bridge) and novelty acted | no: 0 members, no research, no plan; no improvement across or within attempts |
| Staging validation (LX-11, IN-07, CM-04) | yes | yes: real configuration, through the runtime | yes: held-out TV 0.489 that restoring the weights removes; the meta-step changed the inner update's policy (TV 0.103) | no (diagnostic) — and the validation does not pass (G4O-1) |
| Live Discord integration and its observations (OP-04, OP-05) | yes | yes: 86 credentialed calls to discord.com/api/v10 by the executor uid; 58/58 observations in the store | yes: 57/58 in later decision contexts, 90 experience ids used by weight updates | no |
| Operator controls, monitoring, persistence (LX-10, LX-16, CM-06) | yes (tests, probes) | yes: the live stop of attempt 4 was a signed operator command applied by the runtime with a checkpoint | n/a | n/a |
| Limits and exhaustion (LX-14) | yes except G2F-2 | yes: attempt 4 ended at max_external_actions 60/60, status exhausted, ckpt_00000093 | n/a | n/a |
| Preflight (LX-12) | yes | yes: live preflight against the running services at each launch | n/a | n/a |
| Checkpoints, storage guard, retention (CM, OP-01/02/03) | yes | yes: live checkpoints written, 2 kept, optimizer state only in the newest; the attempt-4 checkpoint loads in a fresh process | n/a | n/a |
| Operator requests (OP-06) | yes (interactive mode, p02 14/14) | yes as passive report (default since 7b9f026; 28 lines in attempt 4) | none in attempt 4 (tool withheld by default) | no |
| Credential isolation (OP-07) | yes (tests incl. privileged) | yes: only the executor uid accessed the token, for discord.com only | n/a | n/a |

## 8. Milestone criteria (amendment 2026-11-28b §8) seen from this lens

From live attempt 4 (the only live run of the CB default) and my staging run; other lenses judge the internal
criteria.

| criterion | from this lens |
|---|---|
| independently interprets an unfamiliar open-ended objective | partial: read as "set up a community server" ("Genuine Community Hub", 12 generic channels) |
| independently researches actual information | no: 0 navigations to an address in 92 (368) live decisions |
| generates and executes useful actions | executed 66 (61 ok); usefulness not shown (duplicate channels, 0 members) |
| maintains coherent objectives across extended interactions | the objective text is constant in every decision (by construction) |
| detects ineffective approaches and discovers alternatives | no: 56 identical repeats, 21 writes inside a refusal's retry-after window |
| operates with zero routine operator intervention | yes: 0 requests; one retained approval left pending; the operator only stopped the run |
| persistent neural learning updates from observed consequences | yes: frequent 49, slow adapters 3 with weight changes; checkpoint restorable |
| demonstrates whether those updates improve subsequent performance | no: the learned score's weight was 0 in every choice; no comparison was run |

## 9. Per requirement

| id | verdict | acceptance tests (mine) | basis |
|---|---|---|---|
| LX-02 | **partial** | 12/12 passed | No strategy in the shipped task files (probe: 5 shipped files clean) and the round-3 scan holds for what it covers, but G2F-1 still reproduces at 2f55078 (tasks.py unchanged since fdab7d3): 9 of 9 disguised variants are accepted by load_task(for_run=True) and reach learner_view while each plain control is refused (G4O-8). A deny-list over text CAM receives verbatim stays heuristic. |
| LX-03 | **partial** | 13/13 passed | Membership verification holds in my re-runs (probe_verifier_live_source 10/10, probe_baseline_rejoin 4/4: members present at the start who leave and rejoin are excluded, newcomers count) and ran live: 4 signed outcomes in attempt 4 (0 members, 1 bot excluded, signature checked by the runtime). G2F-2 still reproduces: an older signed amendment applied after a newer one replaces it and the verifier signs FAILED on the superseded deadline (probe_assign_order 1, 1b; G4O-9). |
| LX-04 | **partial** | none named | Live attempt 4: the backbone-written choices named and described a community ('Genuine Community Hub', 'A community focused on mutual support, shared interests, and genuine engagement.', written 11 times) and created 12 generic channels (several duplicated) without reading which existed. A concept was proposed autonomously, but it is generic: no niche, no value proposition, no research behind it; attempts 1-3 proposed none. |
| LX-05 | **failed** | none named | Contradicted by the live runs: 0 navigations to an address in 368 decisions (attempts 1-4; attempt 4: open_tab with empty arguments, select_tab, scroll on blank tabs), 0 notes, no resource generated. The harness capability exists; the model does not research. |
| LX-06 | **partial** | none named | Trial and error happens and enters the weights (attempt 4: frequent 49 and slow-adapter 3 updates with weight changes; failed and refused actions are experience records). No improvement from it: 56 of 92 decisions repeat an identical action, 21 writes fall inside a refusal's retry-after window, and CAM's learned score had weight 0 in every backbone_prior choice (G4O-2). The status claim '143 with a measured behavioural change' counts non-empty prediction_change; 30 updates carry behaviour_changed (G4O-7). |
| LX-10 | **verified** | 11/11 passed | Files unchanged since fdab7d3. Acceptance tests re-run (default and browser marks); probe_dashboard 19/19 and probe_control_signed 9/9 re-run on my copy; the live stop of attempt 4 was a signed operator command applied by the runtime (control.json sig, operator_command event authenticated, learner checkpointed). G2F-3 (malformed thresholds) is judged under OP-03. |
| LX-11 | **failed** | 6/6 passed | Re-run at 2f55078 with every default on the real configuration (REPRODUCE.md section 5): exit 1, 15 of 16 checks hold (meta-update applied with meta-gradient 2.73 and a policy change, resource limit, recovery, held-out TV 0.489 -> 0.0 after restoring the weights), lock 793 s <= 840. approvals_exercised fails: in the 5 decisions of the approvals objective the default rule backbone_prior chose browser.select_tab x4 and browser.open_tab, so no approval was ever requested (G4O-1). A second run with --seed 1: 15 of 16, the same check fails (one approval requested for browser.fill, approved and executed, no second request, nothing rejected; lock 778 s). The CPU debug run fails the same check (15/16). Staging validation does not pass. |
| LX-12 | **verified** | 9/9 passed | Files changed since the last verdict only in d1d06dc (an unavailable tool outside authorized_tools no longer blocks; its test passes). The live preflight ran against the running services at each launch and reported LIVE: READY with the accepted persistent_storage risk (attempt 4: run dir preflight.json = the evidence copy); offline every live item is named (planning 9/8, execution task 25/24, probe_preflight 7/7). Its use as level-3 evidence is a checker defect (G4O-3), not a preflight defect. |
| LX-14 | **partial** | 15/15 passed | Limits enforced and exhaustion checkpoints (tests; probe_limits_program 4 of 5 hold, check 3 obsolete as G2-final recorded); live: attempt 4 ended 'limit max_external_actions exhausted' at 60 of 60 with ckpt_00000093 and status exhausted, awaiting the operator. G2F-2 still reproduces: the boundary in force can be replaced by an older signed amendment (G4O-9). |
| LX-16 | **verified** | 2/2 passed | Separated persistent process: test_rt_separated passes (privileged, run from a copy the service uids can traverse; from the scratchpad the auth uid cannot reach /tmp/claude-0 — an environment limit, not a defect), and live attempt 4 ran 2 h 32 min as a detached supervisor with five services under their uids (supervisor.log: start order, learner exit 0 on the stop, clean termination). |
| LX-17 | **partial** | 6/6 passed | Secondary metrics are separate quantities in the live outcomes (participation, operating cost, resource use, time; retention 'not measured' until the window; feedback not permitted). Usefulness of community resources is still reported as not measured (G2R-3b), and secondary.compute_s is the authorization ledger's per-action charge: 0.0 in all four live outcomes while the learner spent 2479 s (G4O-11). |
| LX-18 | **partial** | none named | After the signed live authorization CAM itself received the objective (byte-identical in all 368 decisions of attempts 1-4) and pursued it with its own loop: every task action was authorized for the learner uid; root authorized only the preflight's identity / permission reads; operator answers (attempts 1-2) were facts or declines. Not pursued until verified success or a genuine external blocker: every attempt ended at the planning task's decision / external-action limit (or a stop), 0 of 100 members; the experiment task was never run. In attempt 4 CAM's learned score had weight 0 in every choice (G4O-2). Signing by the development agent on the operator's chat approval: G4O-12. |
| CM-02 | **verified** | 2/2 passed | cam-live init with the default factory cam_live.agent:build_agent (debug configuration): exit 0, state root, resolved configuration, dashboard token, initial checkpoint 'init'; --no-agent: exit 0. Acceptance tests pass. The F status 'partial' is stale (G4O-13). |
| CM-04 | **verified** | 7/7 passed | The command works as documented: --mode staging executed on the real configuration (exit 1, report and evidence written, 793 s within --budget-s 840) and with --debug (exit 1, 15/16, 146 s, tiny backbone); --mode live refused with exit 2. Acceptance tests pass. Whether the validation passes is LX-11. |
| CM-06 | **verified** | 3/3 passed | cam-live run: the in-process LabWorld run (exit 0, 4 decisions, checkpoints) and the separated start (test_rt_separated) pass; live starts with a signed record were executed by attempts 1-4 (supervisor: services, task and record registered, live preflight against the services, learner started only when ready). Refusals tested. d1d06dc's preflight change has its own passing test. |
| CM-10 | **verified** | 2/2 passed | cam-live evaluate-transfer on a weights-only export of my LabWorld run: exit 0 in 12 s, executed, per-domain summary, fresh-process runs. Acceptance tests pass. The F status 'module is absent: exit 4' is stale (G4O-13). |
| CM-13 | **partial** | none named | REPRODUCE.md is the one place and its commands run as documented (26 executed on my copy, every exit code as stated), but it describes fdab7d3 while its header claims no later code commit (75 exist): stale configuration values (max_prompt_tokens 6144 vs 8192) and test counts (1679 vs 1934); the launch of attempts 3-4 from code snapshots is documented nowhere (G4O-4, G4O-5). |
| IN-01 | **partial** | 5/5 passed | The workstreams are wired into the running agent (acceptance tests pass; live attempt 4 ran the integrated agent: imagination, novelty, prior residual, information value, segment credit recorded per decision), but several integrated mechanisms are off by default (history-CPC, persistent chain, CB2 flags, proposer evidence) and the learned components had no weight in the live choices (G4O-2). The claim itself is partial. |
| IN-02 | **verified** | none named | The G, G2, G3 and G4 reports inspect actual code: findings cite file:line and are backed by probes that import the code under test (I re-ran 8 G2-runtime, 5 G2-integration and 4 G2-final probes on my copy; their results match what the reports say is still open or fixed). |
| IN-03 | **verified** | none named | Independent verification executes the required tests: each lens records its JUnit and probe runs (G2_*.md, G3_*.md, G4_learn.md); I re-ran the acceptance tests of my 39 requirements on my own copy (default, browser, slow and privileged marks). |
| IN-05 | **partial** | none named | Commands documented and the executed sample holds (26 commands incl. section 15's help lines, count_params, plan-report with the run's code, the real-configuration validation of section 5). Not current: the header's 'no commit after fdab7d3 touches src' is false at 2f55078; stale values in sections 2.5 and 3; section 15's launch line is not how attempts 3-4 ran (snapshot launch undocumented), and its snapshot commands write bytecode into the snapshot (G4O-4, G4O-5). |
| IN-06 | **verified** | none named | KNOWN_FAILURES.md (to 5b91847) records the scientific failures and deployment blockers in my scope: live attempts 1-4 (KF-L01..L12), staging validation not passing (KF-D12), G2F-1/2/3, the G3 verdicts, no persistent volume and the rental end. Cosmetic: KF-L06 still describes attempt 4 as running (84 decisions). |
| IN-07 | **verified** | 2/2 passed | End-to-end pathway on the real configuration at 2f55078 (my staging run): predictions registered before 170 resolved outcomes, 49 delayed outcomes linked, internal rewards, 54/54 experiential and 6/12 adapter updates non-zero, held-out behaviour change TV 0.489 that restoring the weights removes, 1 meta-update applied with a non-zero meta-gradient; live attempt 4: Discord observations -> store (58/58) -> later contexts (57) -> weight updates (90 experience ids). Acceptance tests pass. No improvement is claimed or shown. |
| IN-08 | **verified** | none named | Independent verification inspected the computer-use implementation (G_env, G_sec, G2_harness) and its connection to the neural training loop (G2_integration section 2: grounded browser actions -> experience -> updates on the real configuration; G3_act). My staging run's computer phase (7 decisions through the authorization service and executor) fed the same learner. |
| IN-09 | **partial** | 2/2 passed | The code is standalone (p05 checks 1, 2, 5 hold: no CAM Unified / Crucible / AgentRS module loaded or imported). The runtime environment is not: torch, transformers etc. load from /workspace/agentrs/.venv through _shared_base.pth (p05 check 3). (p05 check 4 failed only because my environment set CAM_LIVE_GPU_LOCK to the machine lock.) |
| DL-02 | **verified** | none named | MODEL_ARCHITECTURE.md matches the code: trainable counts re-measured on the CPU at 2f55078 equal param_counts_fe9460f.json key by key (total 74,956,535; the same numbers are in the attempt-4 checkpoint MANIFEST and my loaded copy); ~45 sampled claims and 328/328 citations hold. Minor inconsistencies (header and section 1.1 say not re-measured, debug counts and 'model alone' from fdab7d3, 'nn/ unchanged'): G4O-14. |
| DL-04 | **partial** | none named | Section 15 holds against the code (29 items, 56 numerical comparisons, the 20-row parameter table, math_check.py reproduced), but the document's promise that every contradicted statement of sections 1-14 is marked stale fails for 9 statements, among them the meta-gradient utility default ('return_to_go'; code 'direct') and the bootstrap formula without its information-value term (G4O-15). |
| DL-19 | **unverified** | none named | No research report exists at 2f55078 (none in docs/; the live plan reports are CAM's own records and contain no research). Nothing to verify. |
| DL-20 | **verified** | none named | OPERATOR_RESOURCES.md states precisely what the code requires: offline preflights 9/8 (planning, launch check) and 25/24 (execution task) live items with the listed names, the 16 REQUIRED values, every command and option, launch_live.sh, the standing profile and the Discord scope. Minor omissions and misstatements (grounding_models not listed, '--dest required', publishing false, service-user creation): G4O-16. |
| OP-01 | **verified** | 3/3 passed | Storage guard: p03 checks 1-5 hold on my copy (save, promote, export_weights and export-checkpoint refused below the minimum, nothing written; the runtime pauses: acceptance tests pass). The agent.py changes since fdab7d3 do not touch the guard calls. |
| OP-02 | **verified** | 3/3 passed | Retention: p03 checks 6-10 hold (newest 2 kept, optimizer state only in the newest, protected kept, symlinks not followed, learner promotions pruned); live attempt 4 kept ckpt_00000092 (no optim/) and ckpt_00000093 (optim/). Acceptance tests pass. |
| OP-03 | **verified** | 2/2 passed | doctor's disk check uses storage.min_free_gb (p03 11; my doctor runs), dashboard health shows the guard level (probe_dashboard_storage 2-4), runtime guard (OP-01). G2F-3 still reproduces (string / null thresholds in the learner-written state.json -> 500, NaN -> 'ok'; G4O-10), minor. |
| OP-04 | **verified** | 2/2 passed | The official-bot integration ran against the real API on the operator's server in live attempts 2-4 at code after a1cdc0e / 204e9d4 (attempt 4 at 7b9f026): 86 executor credential accesses, all for https://discord.com/api/v10; reads and writes executed (get_guild_settings 15, get_permissions 8, modify_guild 13, create_channel 12 ok), Discord errors classified (400 Invalid Form Body, 403 Missing Permissions); preflight identity / permission check live at each launch. The Gateway path was last exercised by the 2026-11-27 check. Staging acceptance tests pass. |
| OP-05 | **verified** | none named | Live (attempt 4): 58 of 58 observations of executed Discord actions are items of the learner's experience store, 57 are in later decision contexts (model input), 92 live experience records, and the frequent / slow updates used 90 experience ids, all in the store; staging p06 6/6 on my copy. |
| OP-06 | **verified** | 2/2 passed | The request pathway works and grants nothing by itself (p02 14/14 on my copy: recorded, deduplicated, answered once as an operator-trust event, authorization state byte-identical, the action still denied); acceptance tests pass. Since 7b9f026 the default is passive (the tool is withheld from the decision loop per the redirection, section 3; attempt 4 wrote 28 passive-report lines and 0 requests) — the capability exists as the 'interactive' setting. |
| OP-07 | **verified** | 5/5 passed | Acceptance tests pass, including the privileged isolation test (run from a copy the service uids can traverse). Live attempt 4: only the executor uid accessed the bot credential (86 times, discord.com only); no Discord-token-shaped string in any learner-side record, store or blob (pattern count, nothing printed; other encodings not covered). |
| OP-08 | **partial** | 1/1 passed | Secret-scanned pushes hold (p01 8/8 on my copy, incl. G2I-16 zip and G2I-17 duplicate blob, now fixed). The record of what has no durable backup is correct when generated, but the milestone commit carries the 2026-11-27 completion status (durability '799f032 / 25 commits not on the remote'; truth at 2f55078: origin at 7b9f026, 13 commits not pushed), the current one is uncommitted (G4O-6); run data, the attempt-4 checkpoint and its learner stores have no off-instance copy (G4O-17). |
| OP-09 | **verified** | 16/16 passed | Files changed since the last verdict in the AU standing-authorization commits (6890c15, 433fe07, fcd8294, 6b5c270, 1270623); the 16 acceptance tests (incl. the three browser tests) pass on my copy; live: no browser or raw-request action on a Discord host in attempt 4, the bot credential used only with the Bot scheme destination discord.com/api/v10. |
| OP-10 | **partial** | directory: tests/eval/ | Substantive evaluations on the full-size agent with open-ended generation exist and match their summaries (X0 5/9, X1 11/12, X5 5/8 at 257267c; amended X0 6/9, X1 10/12), but X2-X4 were not run, arms are unpaired (G3A-3; the later CB2 'paired' seeds are not paired either, G4-learn G4L-6) and no difference is readable. tests/eval passes on my copy. |
| OP-11 | **partial** | 2/2 passed | Mechanism holds: CAM received the operator's objective verbatim (every decision of attempts 1-4), its records are exported unedited (attempt-4 plan report regenerates identically from the run directory), and the development agent made no plan and took no task action. The deliverable does not exist: 0 notes, 0 research, 0 plan in every attempt; operator requests 2 / 14 / 7 / 0 (attempt 4 passive by default). |
