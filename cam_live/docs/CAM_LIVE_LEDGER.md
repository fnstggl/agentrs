# CAM Live 1.0 — continuation ledger

Read at the start of every session, after `CAM_LIVE_SPEC.md` (operator specification, verbatim),
`CAM_LIVE_ARCHITECTURE.md` (binding design and workstream contract) and `CAM_LIVE_COMPLETION_MANIFEST.json`
(requirement statuses). Append; do not rewrite history.

## Locations

| What | Where |
|---|---|
| Branch | `feat/cam-live`, created 2026-11-26 from `feat/cam-7.0-unified-complete` `3968583` |
| Worktree | `/workspace/camlive` (the main checkout `/workspace/agentrs` belongs to the CAM Unified session: do not touch) |
| Project | `cam_live/` (own `pyproject.toml`; package `cam_live`; nothing imports superlearner / crucible / agentrs) |
| Interpreter | `/workspace/camlive/.venv/bin/python` (layered over `/workspace/agentrs/.venv` through a `.pth`; extra packages only here) |
| Backbone | `Qwen/Qwen3-4B` snapshot `1cfa9a72` under `/workspace/.hf_home` (Apache-2.0, 4.02 B parameters) |
| Chromium | Playwright 1.65, chromium 159 in `~/.cache/ms-playwright` |
| Run state | `<worktree>/runs/cam_live/` (git-ignored, ephemeral disk) |
| Shared GPU lock | `/workspace/agentrs/runs/cam_unified/gpu_heavy.lock` (never wrap pytest in it) |

## Hardware and limits (2026-11-26)

- 1x RTX A6000 48 GB shared with the CAM Unified session (its 1B core uses 17–26 GB at times), 48 CPUs, 125 GB RAM,
  300 GB overlay disk. **No persistent volume**; the Vast rental ends 2026-11-30 03:00 UTC.
- Unprivileged container: no user namespaces, no CAP_NET_ADMIN / CAP_SYS_ADMIN. Available: setuid/setgid, Landlock,
  seccomp. Process isolation therefore uses separate uids; per-destination network filtering is policy-level only.
- **Push authorization (2026-11-26, operator: "Yes, push milestones"):** `feat/cam-live` is pushed to `origin` at each
  committed milestone with `cam_live/tools/push_milestone.sh` (secret scan of every unpushed commit, explicit sha,
  never force). First push: `d9f8dde`. Run data and checkpoints are not in git and still have no off-box copy.

## Decisions

1. Standalone project directory `cam_live/` with its own package and tests; CAM Unified / Crucible code is copied
   (with provenance) where it was already verified, never imported.
2. Backbone Qwen3-4B (fits beside the other tenant; Qwen3-8B is a config change). Experiential core preset `50m`.
3. One shared worktree for all build agents with disjoint path ownership (no merges); master-owned contracts:
   `contracts.py`, `nn/api.py`, `config.py`, `learning_api.py`, `harness/__init__.py`, `harness/rpc.py`,
   `diagnostics/`.
4. Part 16 (scientific evaluation) gets its own build workstream `S` after integration; `G` verifies independently.
5. Process isolation by uid (`camlearn`, `cambrowser`, `camsbx`, `camauth`, `camverify`) + Landlock + seccomp.

## Session log

### 2026-11-26 — session 1

- Phase 0: inspected branches / models / hardware; read CAM 7.0 and CAM Unified ledgers and the 2026-11-26 audit
  (45 recorded failures and pitfalls, folded into the architecture document as design constraints).
- Wrote the contracts, tensor API, config, LabWorld diagnostic environment, RPC layer, learning API, collector,
  architecture document and the 158-requirement manifest skeleton (`3c4442e`, `070f096`).
- Launched build wave 1 (12 agents): A model; B1/C1/D1 tensor-level parts; EB/EC/EA/ES harness; F runtime; then
  B2/C2/D2 on the real model.

### 2026-11-27 — session 1 (continued after context compaction)

- Wave 1 stage 1 finished 01:27 UTC: A, B1, C1, D1, EA, EB, EC, ES, F committed with status files and change
  requests (`docs/status/`, `docs/change_requests/`). Stage 2 (B2, C2, D2 on the real model) started 01:28 UTC.
- **Operator supplied Discord resources (2026-11-27):** application "CAM Live" (id 1575681780462129232), server
  "CAM's lab" (id 1575680989060010034), a bot token and a dedicated account. Operator instructions, verbatim scope:
  run the authorized integration tests now; do **not** launch the public-facing experiment until readiness is
  verified and the operator explicitly authorizes it; credentials stay isolated from the learner, training data and
  logs; operate only in the designated server with scoped permissions; do not choose niche / branding / strategy.
- Credentials are held root-only in `/root/.config/camlive/` (`discord_bot_token`, `discord_account.json`,
  `discord_ids.json`, operator signing key `operator_ed25519{,.pub}`); never in the repository, logs or agent prompts.
  Entry path for a run: `python -m cam_live.harness.credentials set discord_bot_token --run-dir R --from-file ...`
  (vault copy for executors + verifier's own copy).
- Read-only checks against the real API: the token authenticates as the bot user; application flags 565248 = the
  limited presence / guild-members / message-content intents are enabled in the portal; `bot_public` is true;
  **the bot was not a member of the server** (`/users/@me/guilds` = `[]`). Operator was given the OAuth2 URL
  (`scope=bot`, permissions 2269727275740401, guild pre-selected). A background watcher polls once a minute.
- Direct login with the dedicated account (operator asked to try): one attempt from Playwright Chromium stopped at
  Discord's hCaptcha challenge. Not circumvented, not retried. User-account automation stays out of CAM's action
  space (Discord Community Guidelines "no self-bots or user-bots"; spec 12.5; policy rule
  `PL-DISCORD-NO-USER-AUTOMATION`).
- Master additions: `harness/credentials.py`, `harness/discord_membership.py` (verifier-side member list),
  `harness/operator_requests.py` + tool `internal.request_operator` (CAM asks the operator for capabilities; the
  answer returns as an event), tests in `tests/integration/`.
- A separate agent is extending the Discord adapter (server settings, channels, roles, permission report + operator
  scope, membership events by snapshot diff, bounded Gateway window, staging gateway, `tools/discord_live_check.py`).
- **Push blocked by GitHub push protection**: the fake Discord-token-shaped fixture in
  `tests/runtime/test_rt_logs_journal.py` (commit `ed56d46`, local only) is flagged. Fix at the next quiescent point
  (no agent committing): build the fixture at run time and rewrite the unpushed commits `ed56d46..HEAD`, record the
  old→new commit map in `docs/evidence/commit_map.tsv`, then push. Last pushed commit: `d9f8dde`.

### 2026-11-27 — session 2 (Opus 5.5 takes over as master, 04:25 UTC)

- History rewrite d9f8dde..ebf1678 to remove a token-shaped test fixture (map: `docs/evidence/commit_map.tsv`); pushes
  now use the CAM Live GitHub credential (`/root/.config/camlive/gh_token`, helper `gh_cred_helper.sh`, root-only).
- Independent verification lenses G-sec, G-env, G-rt, G-nn, G-pr, G-cl (`docs/verification/G_*.md`) found critical
  and major defects in every workstream; fix agents EA, E, F, A, BC, D fixed them (`docs/<ws>/FIXES.md`).
- Master decision: per-member Discord events (`get_member_events`, `listen_events`) need `data_permissions.member_list`.
- **Discord live integration check on "CAM's lab": 50/50 steps ok, server restored** (`docs/evidence/discord/`).
- Integrated agent `cam_live.agent` (M-int); staging validation on Qwen3-4B + 50m: pathway works, no real-model
  meta-update yet. Round 2 (INT2) running: grant consumption (M-int-6), verifier wiring, register_objective (C-10),
  grounded candidates, checkpoint promotion/export, real-model meta-update, separated-mode staging run.
- Evaluation workstream S running (`cam_live/eval/`: baselines A–E, 16.2–16.10, transfer, scaling).
- Honest negative results so far: learned reward from scratch hurts in LabWorld (−0.35); RUDDER/COCOA fail the
  held-out selection gate (default credit = simple); fast-layer count advantage over GRU not significant.

### 2026-11-27 — session 3 (17:45 UTC resume after the disk filled)

- ~10:16 UTC the 300 GB disk filled (evaluation v2 runs: per-lifetime checkpoints with Adam state, 150m scaling);
  every agent stopped. Recovered: 300 → 134 GB used. Results archived (`docs/evidence/S/raw/`), then
  `tools/prune_runs.py` removed 132 GiB of intermediate checkpoints/optimizer states and ~33 GB of finished agents'
  scratch; new `cam_live.storage` (DiskGuard + retention) to be wired into runtime / learner / eval runner.
- Audit at resume (checker): 158 reqs — 32 complete, 23 verified with checker gaps, 65 partial (mostly pre-fix
  verdicts), 3 failed (pre-fix), 35 unverified. Discord bot re-checked read-only: in "CAM's lab", no other guild.
- **Operator evaluation redirection (verbatim in the session; binding):** synthetic envs are diagnostics only;
  substantive evaluation = full-size agent with open-ended backbone action generation, open-ended objective classes,
  intelligence-acquisition and transfer metrics, baselines A–E at full size. When ready, CAM receives the operator's
  Discord objective verbatim (`tasks/discord_100_planning.yaml`) and produces its own research, plan and operator
  requests; the operator then supplies resources. Claude Code must not make the plan.
- Running: INT2 (storage wiring, real-model meta-update pathway, near-random diagnosis, open-ended generation,
  grounded computer use, separated run, read-only live Discord observation run, planning-phase task file),
  S (protocol v3 + open-ended evaluation families on the full-size agent), MAN (manifest reconciliation + checker).

### 2026-11-27 — session 4 (23:00 UTC, after INT2 / LRN / MAN)

- MAN: manifest 198 requirements (40 added: amendments, evaluation redirection, OP-01..11), strict checker. At
  b663d5e: 6 complete, 113 implemented-needs-reverification (verdicts older than the code), 72 partial, 7 missing.
- INT2 (45a8a9b..66b4fce): covered-question fix (meta-updates were skipped: 27/29), program modality (INT2-9
  workaround), post-approval result recorded, LRN-1/LRN-6 applied; S-6 probe 16/16 valid backbone actions but the
  software objective is never attempted (the model asks the operator for a file-writing capability it has);
  real-config staging validation executed, not passed (approvals / resource limit / meta-update); whole suite
  1468 tests: 1378 passed, 90 skipped, 0 failed (per directory). Read-only live Discord observation run not
  executed (launch refused by the session permission system; needs the operator).
- LRN (8acc55f..b663d5e): selection rule thompson_policy (default), standardised reward mixing, Delta V fix,
  verified-progress fixes, promotion as non-inferiority test, INT2-8 restore fix. Debug scale: choice quality
  0.311 -> 0.375; no lifetime-to-lifetime improvement. Real model: the live update changes through R_psi only with
  mix fixed at 0.5 (default mix stays 1).
- Running from ~23:15 UTC: INT3A (S-6b complete tool list in the prompt + why the model does not write code,
  decision cost, LRN-3, INT2-9 proper, mix conclusiveness), INT3B (pending outcomes at completion, staging
  rehearsal of the planning phase, `cam-live plan-report`, real-config staging validation, one-process suite),
  HX (unclaimed harness requirements IH-13..17, CU-19/25/26/35..38, OP-04/07/09), DOC (DL-02, DL-04, DL-20,
  IN-05/CM-13, IN-06), G2-learn (re-verification of A + D at b663d5e+, nn/ and credit/ frozen).
  GPU queue gpu_queue3 (X4 CU-33 skills vs primitive, seeds 0-1) on the pre-fix snapshot 48600c4: diagnostic only.
- Plan: code freeze after INT3A/INT3B/HX (~05:00 UTC 2026-11-28); then G2 lenses for B/C (decision), F/M
  (runtime + integration), harness; Protocol v3 X0-X5 on the frozen snapshot (S); live planning phase: fill the
  operator values of tasks/discord_100_planning.yaml, sign the planning authorization (no publication
  pre-authorized), `cam-live run`, export CAM's own plan unedited with `cam-live plan-report` for the operator.

### 2026-11-28 — session 4 (continued, ~02:40 UTC): freeze for decision / learning / evaluation

- Done: INT3A (S-6b fixed: sandbox tools were unavailable in the probe root, required-marker and nested-schema
  causes; SW:rle achieved through the runtime in 2 decisions; KF-E01 credit now feeds training; info_gain key;
  LRN-3; INT2-9; G2L-8 cause), INT3B (settling of pending outcomes, GPU lease cycling 840 s, operator flag
  --accept-ephemeral-storage, plan-report, HX-5, float redaction, planning rehearsal in staging: 30 decisions,
  5 operator requests, 3 Discord writes queued none executed, 0 notes written by CAM; staging validation 15/16),
  HX rounds 1-3 (OP-09 hard constraints, IH-15 data use, X-PLATFORM-ADAPTER, root sandbox host, isolated service
  boot), DX (G2L-1..5, CL-10, INT3A-5; DX-1 agent hook not applied: flaky wiring test 5/28, selection would still
  not run), DOC (DL-02, DL-04, DL-20, IN-05, IN-06), G2-learn round 1 (24 verified / 2 partial), G2-harness rounds
  1-3 (now 44 verified / 5 partial / 0 failed; R3-M1 root write symlink race open).
- Freeze for decision, learning and evaluation: **f54d8cc**. Running: S (Protocol v3 X0-X6 on f54d8cc, results by
  2026-11-29 16:00 UTC), G2-decision (B, C, RC-01/02/08), G2-learn round 2 (DX changes), HX round 4 (R3-M1 root
  write race, audit anchor across restarts, OP-09 false refusals; may touch runtime/logs.py atomic writes,
  supervisor writes in runtime/cli.py, harness/credentials.py).
- After HX round 4: G2-harness round 4, then G2-runtime (F + CL-06) and G2-integration (M + docs) at the harness
  freeze; then the operator launches the planning phase (`tools/launch_live.sh --accept-ephemeral-storage
  tasks/discord_100_planning.yaml 8 --read 'https://*' --read 'http://*'`; signing is the operator's act — the
  permission system refused agent-signed records).
- Default config: nn.max_prompt_tokens 6144 (a7b8fa4). History rewrite of unpushed c0b408b..8172929 (fake canary
  literal, push protection); map in docs/evidence/commit_map.tsv.

### 2026-11-28 — session 4 (continued, ~05:45 UTC): FINAL FREEZE 257267c

- Fixed since f54d8cc: DX round 2 (slow-step guard measured in different units: running statistics restored after
  the slow step's loss evaluation, deterministic COCOA validation, noise-based tolerance; real configuration 11/12
  slow steps kept — was 1/13), DX-1 / DX-2 applied (experiments reach the credit store; auth hash in checkpoints),
  G2L-10 and G2D-1 (master), HX rounds 4-5 (safefs for every root write / read, audit anchor, export-checkpoint and
  plan-report as root, CAPTCHA false refusals), HX-6 (master), INT3B round 2 (membership counted from the
  experiment start, program steps counted against limits, secondary metrics, next-objective verification, task
  disguises, plan-report byte-exact + escaped, validation defaults, approval grant reuse, limit refusal class),
  INT3B-8 (master), push secret scan over every blob of every commit (master, G2I-1/2), retention symlink fix.
- Verification state: G2-learn 27/27 verified (cf46eb1); G2-harness 47 verified / 2 partial, GO for the planning
  launch (8f6c615); G2-decision 25 / 7 partial (f54d8cc; round 2 at ef0f3ff running); G2-runtime 20 / 11 partial
  (a5ab772; round 2 at 257267c running); G2-integration 9 / 18 / 1 failed LX-11 (a5ab772; round 2 running).
- Evaluation: S2 restarts Protocol v3 on 257267c (results runs/cam_live/eval/v5; the f54d8cc runs are archived as
  the pre-fix comparison); deadline 2026-11-29 16:00 UTC. Whole default suite on an archive of 257267c running.
- Planning launch (operator): `bash cam_live/tools/launch_live.sh --accept-ephemeral-storage
  cam_live/tasks/discord_100_planning.yaml 8 --read 'https://*' --read 'http://*'`; read the report with
  `cam-live plan-report --run-dir R --out <root-only dir>/plan.md`.

### 2026-11-28 — session 4 (continued, ~08:30-09:00 UTC): LIVE planning run; core-intelligence amendment

- Operator: "I GIVE FULL APPROVAL TO BEGIN ANY LIVE RUN ... CAM HAS MY FULL AUTHORIZATION TO DO ANYTHING IT NEEDS".
  Signed on that instruction: record for tasks/discord_100_planning.yaml (window 08:34-16:34 UTC; read https/http;
  writes to the operator's own server pre-authorized; everything else queued; hard constraints unchanged).
  First launch blocked by the preflight on publish.* tools the task does not authorize (fixed d1d06dc); relaunch:
  LIVE: READY, bot identity / membership / intents / permissions confirmed live; run dir
  runs/cam_live/live/discord-100-planning-20261128T083454Z (learner camlearn, shared GPU lease).
- Amendments (verbatim: docs/amendments/2026-11-28_autonomy_and_core_intelligence.md): operational autonomy
  (standing authorization for routine reversible operations, capability audit, infrastructure list) and seven core
  capabilities (learned rewards, imagination / multistep planning, persistent latent state, retrospective credit,
  strategic invention, skills, goal-free learning) with four evidence levels each.
- Agents from ~08:55 UTC (report by ~16:30): RW, IMP, PS, CR, ST (agent.py owner + integrator), SG, AU. S2 finishes X0 / X1
  on 257267c as the pre-amendment baseline, then waits for the amended snapshot.

### 2026-11-28 — live planning run, attempts 1 and 2 (09:00-10:50 UTC)

- Attempt 1 (run dir runs/cam_live/live/discord-100-planning-20261128T083454Z, code = worktree at d1d06dc): 36
  decisions, 8 external actions. ST's read-only analysis: 33 of 35 chosen actions from the schema walker, 14
  `http.request` refused (not in authorized_tools, offered anyway), 4 navigations to the pattern "https://*/" refused;
  the backbone's answer truncated in 34 of 35 decisions (256 tokens for 8 alternatives) so no note was ever proposed.
  CAM made 2 operator requests ("Access to a usable URL destination"; "Manage roles") — answered / granted with facts
  only. 3 x discord.modify_guild (default_message_notifications) executed under the operator's pre-authorization.
  Paused at 09:31:50 (ckpt_00000038), then the supervisor was stopped (SIGTERM) because a queued stop was not applied
  while paused; on restart the runtime applied that stale stop and the run became final (a stopped run is never
  restarted, by design; same-objective re-assignment is applied only by a running runtime).
- ST hotfix a0f3411 (only authorized tools offered, no wildcard values, 4 samples x 2 alternatives x 384 tokens).
- Attempt 2 (run dir runs/cam_live/live/discord-100-planning-20261128T104208Z) started ~10:50 UTC from a clean
  snapshot of a0f3411 (runs/cam_live/live/code_a0f3411), same signed record (bound to the task file; window to
  16:34 UTC). The worktree's uncommitted agent WIP never reaches it.
- Known runtime issues (to KNOWN_FAILURES): commands are applied only at step start (a pause took ~9 min under GPU
  contention); a paused runtime did not apply a queued stop within 10 min; no warm start of a new run from a stopped
  run's learner checkpoint (needed to carry learning into post-amendment re-runs).
- Load reached ~95 on 48 cores (agent diagnostics) and starved every GPU holder; CPU rule issued to all agents
  (OMP_NUM_THREADS<=4, nice 10, one heavy job each); the container does not permit negative nice values.

### 2026-11-28 — redirection (~18:00 UTC): fundamental intelligence and autonomy

- Live planning attempts 1-3 (276 decisions): 0 websites visited, 0 notes / plans, repeated discord.modify_guild, many
  operator requests (docs/evidence/live/planning_20261128/). Amendment results: RW (promotion now needs to beat 20
  untrained controls; no learned reward earns it), IMP (imagination changes decisions when properly paired, share_tv
  0.056, no outcome gain), PS (persistent state: no benefit, default off), CR (forced RUDDER result confounded; being
  wrapped up), ST (hotfix; information value ~0 on the real model), SG (skills fixed; goal-free paired -5.3 [-14.7, 5.0]),
  AU (standing profile; G3A-2 bypasses fixed, re-check pending). G3-act: same-seed runs were not paired (os.urandom
  agent id; fixed 831cc85 / b74b312); the full-size predictor ignores its context (3.3e-4 relative belief change).
- Operator redirection (docs/amendments/2026-11-28b_fundamental_intelligence_and_autonomy.md): critical path, zero
  routine intervention, competent baseline, anti-repetition, simplified process.
- Reorganised: evaluation batch (S2) stopped and written up; CR wraps up (CPU only); PS = primary research problem
  (context insensitivity), GPU priority; new CB = competent baseline (frozen backbone vs CAM vs CAM after learning),
  residual learning over a competent prior, operator requests out of the loop, generic anti-repetition, validation on
  the full-size model; G3-act re-checks AU's fix on CPU only. Few concurrent GPU users (PS, CB).

## Active jobs

| Started (UTC) | Job | Resume |
|---|---|---|
| 2026-11-26 ~21:40 | Build wave 1, run `wf_76b5e7c9-09a` | `Workflow({scriptPath: "<session>/workflows/scripts/cam-live-build-wave1-wf_76b5e7c9-09a.js", resumeFromRunId: "wf_76b5e7c9-09a"})`; script copy `docs/evidence/workflows/wave1.js`; agents commit to `feat/cam-live` as they go and write `docs/status/<Id>.json` |

## Next steps (session 2)

1. Collect INT2 and S; re-run independent verification (new G lenses on integration + evaluation + re-check of
   fixed defects); merge verdicts; `verify_completion --merge-status`.
2. Rename duplicate test basenames (`tests/predict/test_providers.py` vs `tests/credit/test_providers.py`) so the
   whole suite collects; full-suite JUnit.
3. Preflight for `tasks/discord_100.yaml` against live services; research report; operator list.

## Next steps

0. Discord: when the bot is in the server, store the token in an integration run directory, sign and register a
   live authorization for `tasks/discord_integration.yaml`, run `tools/discord_live_check.py`, save evidence under
   `docs/evidence/discord/`.
1. When wave 1 returns: apply the additive change requests to the master files; write `harness/factories.py`
   (all executors incl. Discord for the exec service), `cam_live/agent.py` (integrated `AgentAPI`),
   `validation.py` (staging), `configs/authorization.yaml`; run the whole suite.
2. Wave 2: `S` (baselines, experiments, transfer) and `G` (independent verification, three lenses), then fixes.
3. Real-backbone runs under the GPU lock; staging validation; preflight; research report; operator list.

### 2026-11-29 ~03:35 UTC — off-box backup of CAM's learning state (operator directive)

Branch `backup/cam-live` of the AgentRS repository (orphan, Git LFS for `*.pt` / `*.safetensors`, 2.4 GB):
- live attempt 4's newest learner checkpoint (weights, optimizer states, aux) and its promoted snapshot;
- experience stores and run records of attempts 1-4.

Sanitized: no credentials, keys, salts, vaults or browser profiles; 0 hits for real credentials, credential
patterns and the operator's e-mail. Restore procedure: `RESTORE.md` there. Verified from an anonymous fresh
clone: all 1803 checksums match, and the checkpoint loads with every tensor equal (`VERIFIED.txt`).

Redirection of 2026-11-29 (operator): verification and documentation are deprioritised. Workstreams:
- BB: backbone bottleneck, stronger-model comparison;
- EU: experience to understanding, prediction defects, semantic learning targets;
- AU round 5: zero human intervention as the runtime requirement, plus the G4A-1 lexer fix.

### 2026-11-29 ~15:21 UTC — live attempt 5: browser repair during the run

Live attempt 5 (runs/cam_live/live/discord-100-planning-20261129T131315Z, code_1645b75, Ornith on `.venv_ornith`,
calibrated_residual, consequence head, owned-infrastructure-1, lifetime warm start from EU's ckpt_orn_cq1o) was
launched at 13:13.

At decision 25, its first `browser.navigate` failed: no Chromium for the browser uid. `SHARED_BROWSERS_DIR` resolves
under `sys.prefix`, and the shared copy existed only in `.venv`. The doctor and preflight check as root, so they
missed it.

Repair (M): a symlink `.venv_ornith/share/cam_live/ms-playwright -> .venv/share/cam_live/ms-playwright`. Verified
that `find_chromium` resolves for cambrowser. This was an infrastructure repair, not task content. The run itself
was not touched. The permanent fix (doctor checks as the service uid with the live interpreter) is assigned to BB.

Notes CAM wrote by then (its own records):
- an assessment;
- five hypotheses;
- a resource request (publishing platforms, transparent accounts, confirmation of web research);
- the belief, which is wrong, that it "cannot browse the internet": the prompt never stated browser reach (BB
  e9c321bd, flag `agent.proposer_tool_reach`).

### 2026-11-29 ~17:12 UTC — live attempt 5 stopped; attempt 6 warm-started from it

The symlink repair at 15:21 did not reach the running browser service. It had resolved its browser path when it
started, so CAM's second `browser.navigate` (15:41) failed the same way. CAM concluded "NO internet access, EVER".
It then worked only inside Discord:
- cleaned up 10 duplicate channels;
- renamed the remaining channels for a focus and deep-work niche;
- left the server description on a makers-and-builders niche;
- lowered verification from 4 to 2.

M stopped the run at 17:11 (`cam-live stop`; learner checkpointed, `ckpt_00000064`). By then: 58 decisions, 41
external actions, 0 operator requests or responses, no money spent.

Acquired intelligence had no influence: KL ≤ 5.3e-6 nats against a 0.1 budget, no argmax change, and
`membership.confirmed` never validated. Q varied across candidates by only about 1e-4. In live runs the binding
limit is the learned signal's magnitude for the one objective measure, not only the KL cap.

Evidence: `docs/evidence/live/planning_20261129/` (plan report md + json.gz, README).

Attempt 6 (`discord-100-planning-20261129T171241Z`):
- snapshot of `2865f198`, `configs/ornith_live6.yaml`;
- tool reach on, class sharpening;
- browser Chromium verified for cambrowser under `.venv_ornith` before the launch;
- lifetime warm start from `ckpt_00000064`, 7-hour authorization window; the task's 6-hour limit governs.

Counterfactual on attempt 5's recorded selection fields, CPU, from `decisions.jsonl`:
- Even if each candidate's raw value `Q_raw` had been added unshrunk at α = 4, the argmax would have changed in 0 of
  58 decisions.
- Median `Q_raw` spread across candidates: 0.003. Median log-prior gap between the top two candidates: 0.43.
- So validating relevance (or relevance transfer) alone would not have given acquired intelligence influence here:
  CAM's learned value of its candidates for the one live objective measure is nearly flat.
- The signals that do vary by candidate are the consequence head's predictions, `cq_p_new` and `cq_p_ok`, which
  would flag duplicate creations and refusals. They enter Q only once validated against achievement.

### 2026-11-29 ~18:30 UTC — directive 2026-11-29d: continual intelligence acquisition

Directive saved verbatim: `docs/amendments/2026-11-29d_continual_intelligence_acquisition.md`. Workstreams started
by M:
- **XA**: diagnoses the experience-to-action pipeline. Read-only on code; full-size Ornith, with action-free,
  history-free, shuffled-history, untrained and trained controls; an evaluation-only oracle in a controlled
  environment. First diagnosis due 22:30.
- **LC**: builds the smallest intervention that closes the complete learning cycle (§9) on full-size Ornith:
  updates enabled vs disabled, core vs heads, weights-only transfer vs fresh. Candidate mechanisms are
  long-horizon goal-conditioned value, hindsight relabelling to verified outcomes, and an action-conditioned
  anti-collapse latent; XA's findings decide.
- **OD**: makes Ornith the default backbone (configs, launcher interpreter, docs; Qwen3-4B kept as its own config).
- **BK**: backs up the remaining non-reproducible learning state and records, then live attempt 6's final state,
  before the rental ends at 03:00; writes `UNBACKED.md`.

LA was told to finish the adapter-guard pair, drop the workshop replication seeds 3-5 (the directive deprioritises
workshop optimisation and asks for full-size Ornith), then hand off.

Live attempt 6 continues uninterrupted.

### 2026-11-29 ~18:40 UTC — OD: Ornith-1.5-9B is the default backbone

Operator instruction (directive 2026-11-29d): "Continue using Ornith as CAM Live's primary backbone. This should be
made the New default moving forward." Commits `566917f4` (configs, launcher, doctor / preflight, tests) and
`db5530f6` (docstrings), plus the documentation commit.
- `configs/cam_live.yaml` is live attempt 6's configuration written out in full (no `extends`). It resolves to exactly
  what `configs/ornith_live6.yaml` resolves to: the raw mapping and `CamLiveConfig.to_dict()` are identical.
- The Qwen3-4B default is kept as `configs/qwen3_4b.yaml` (the old file with a new header comment). It resolves exactly
  as the old default did. `configs/ornith_live.yaml` now extends it instead of `cam_live.yaml`.
- `ornith_live.yaml` (attempt 5) and `ornith_live6.yaml` (attempt 6) resolve exactly as before. This was compared on the
  same code before and after the change; the resolved mappings are pinned by hash in
  `tests/runtime/test_od_default_backbone.py`.
- Interpreter: `runtime/defaults.py` names the interpreter a configuration's backbone needs (`.venv_ornith` for
  `backbone.loader: qwen3_5`, `.venv` otherwise). `tools/launch_live.sh` uses it unless `CAM_LIVE_PYTHON` is set,
  and prints it.
- Doctor: a new check, `backbone_kernels` (needed for staging), fails for Ornith in an interpreter without `fla`. The
  preflight runs the doctor, so it refuses the same. Called without a configuration, both now fall back to
  `configs/cam_live.yaml`, as the command line does.
- Unchanged: the built-in defaults (`config.py`, `CamLiveConfig()`) are still Qwen3-4B. The gpu tests built from them
  stay on Qwen3-4B; the one that read the default file (`test_cb_prior`, cached scores) is pinned to `qwen3_4b.yaml`.
- Trainable parameters of the default: 81,182,455 measured for Ornith with LoRA option (b) (`docs/CB.md` 10.7), plus
  EU's consequence head (286,975, measured on CPU) = 81,469,430 (`docs/MODEL_ARCHITECTURE.md` 1.0).
- `.venv/bin/cam-live` runs under `.venv`: with the default configuration use
  `PYTHONPATH=cam_live/src .venv_ornith/bin/python -m cam_live.runtime.cli …`. The Backbone and Interpreter rows of
  the Locations table above are superseded by this entry.
- Live attempt 6 runs from its frozen code snapshot and is not affected.

### 2026-11-29 ~20:55 UTC — process restart recovered; live attempt 6 ended; attempt 7 started

The Claude Code process restarted, and every workstream's background jobs died:
- LC's main chain stopped at 19:34;
- XA's last outputs are from 20:10;
- LA's guard-pair scoring never ran;
- BK's waiter died.
The live run's services survived: they are detached processes.

M resumed XA, LC, LA and BK from their transcripts, with their on-disk state and revised deadlines.

Live attempt 6 reached the task's compute budget at 20:20. M stopped it with a learner checkpoint at 20:51. The
evidence README has its outcome: a self-chosen coding-challenge niche, a planned site never built, a
`sandbox.list_files` loop, and zero learned influence.

Attempt 7 (`discord-100-planning-20261129T205254Z`) continues the lifetime from attempt 6's `ckpt_00000061`, with
the same snapshot and configuration.

### 2026-11-29 ~21:10 UTC — directive 2026-11-29e: adaptive resource management

Directive saved verbatim: `docs/amendments/2026-11-29e_adaptive_resource_management.md`.

Workstream **AR** (deadline 22:30) replaces the live task's hard internal cutoffs (`compute_s`, `max_decisions`,
`duration_s`, total external actions) with initial budgets:
- they extend on measured progress: new results, low repetition, verified effects;
- persistent stalls stop the run at a checkpoint, after factual feedback to CAM and one probation extension;
- the authorization service keeps the hard bounds the learner cannot raise: money, the signed window (which
  carries the rental deadline), rate limits, and a new hourly external-action rate.

Matched budgets in controlled comparisons are unchanged. XA, LC and BK were told how the rule applies to their own
jobs.

Attempt 7 will be stopped at a checkpoint and CAM's lifetime relaunched on the adaptive task once AR lands.

### 2026-11-29 ~21:25 UTC — AR: adaptive, progress-aware resource management (directive 2026-11-29e)

Commit `883741b1`; design and thresholds in `docs/AR.md`.
- A task's `limits.adaptive` block makes `duration_s`, `compute_s`, `max_decisions` and `max_external_actions`
  initial budgets. The runtime reviews them when one is reached and every 12 decisions, from its own records: new
  result fingerprints, exact repeats (same operation, arguments and result), environment-confirmed writes, verifier
  gain. Raw activity never counts.
- Progress extends the reached budget by half its initial value (`budget_extended`). A stall gives CAM a factual
  observation and one probation (`budget_review_stalled`); a second stalled review in a row stops the objective at a
  checkpoint (`exhausted`, `stalled: ...`). The run also stops at a checkpoint 15 min before the signed window ends.
- The authorization service no longer enforces the soft totals of an adaptive task. It keeps money, the signed
  window, the existing rate limits and a new hourly external-action rate (`L-RATE-EXTERNAL`, 20/h for the planning
  task), and refuses an adaptive task without the rate or (live) the window (`L-ADAPTIVE`). The block is covered by
  the signed task hash.
- `tasks/discord_100_planning.yaml` is in the adaptive form with the same initial budgets. Tasks without the block,
  including every matched-budget comparison, behave as before.
- Tests: 17 new unit tests. From a `git archive` copy of `883741b1`, `CUDA_VISIBLE_DEVICES=`:
  - the AR tests, loop / tasks / crash / settle / int3b and `test_ea_limits` / `test_ea_fix_limits`: 260 passed;
  - `tests/harness/auth` (whole directory, privileged skipped) and the planning-task consumers
    `test_au_zero_intervention`, `test_au_operator_tools`, `test_int2_planning`: 352 passed, 10 skipped;
  - one failure, `test_int3b_round2.py::test_a_hold_is_bounded_between_learner_calls_not_only_between_cycles`: a
    wall-clock GPU-lease timing test that fails the same way on the parent commit `4d9628be` (machine load ~25).
- Relaunch: the signed record needs nothing new. Choose the window so that it ends before the rental deadline.

### 2026-11-29 ~21:30 UTC — XA's first diagnosis: the failing stage is goal-relevant consequence prediction

Full-size Ornith CAM, recomputed on identical recorded situations and candidates. Weights fresh, cq1o, cq2o and
ck64; history controls; the workshop's hidden mechanics as an evaluation-only oracle.

- **Representation works on Ornith.** No collapse: belief distance 1.04 fresh vs 0.78 trained; live 0.74 vs 0.56.
  EU's collapse was on Qwen.
- **The knowledge is in the experience and partly in z.**
  - History probes: 0.73–0.74.
  - With a fixed mechanism, a linear read-out of z trained on realised outcomes ranks held-out actions at
    0.85–0.88.
- **No head turns it into per-action goal value.**
  - Units heads rank at 0.47–0.55 for every weight set, fresh included. Counting over the same experience: 0.74.
  - Q is uninformative (0.52–0.55; within-decision slope −0.68), not mis-scaled.
  - Live Q is flat because membership never varies.
- **Selection and calibration work on what they are given.**
  - Ablating the learned predictions changes nothing (+0.050 vs +0.053).
  - Injected oracle values: +0.071 at the earned budget, +0.123 at 1 nat.
  - Calibration gives the useless predictions ρ 0.07, the oracle 0.43.
- **Candidate generation is not yet binding.** The in-set ceiling is 0.785; the rule realises 0.32.
- **Attempt 6's loop:** p_new partly separates the repeats (AUC 0.62); Q is inverted (0.20).

Smallest intervention, per XA: a goal-consequence head, built on EU's action-conditioned history readout with
values="event" plus e_a/z and trained with per-decision refresh and retention. Q reads it. Authority is raised once
ranking exceeds about 0.65. Live additionally needs hindsight or intermediate verifiable goals as the value target.

Forwarded to LC, which adapts its cycle. XA is testing the event readout on unseen mechanics.

### 2026-11-29 ~21:40 UTC — CAM's lifetime relaunched on the adaptive task

AR landed in `883741b1` (docs `65143389`, `9a364849`).

Attempt 7's first run (`…205254Z`) made no decision. Its learner got one full 868 s GPU hold but could not finish an
Ornith decision: LC's 8 experiment processes (about 2 GB each, under the lock threshold) used about 65 % of GPU
compute. LC was asked to cap concurrent GPU arms at 3 and to leave gaps between locked holds.

M stopped that run at 21:38 (`ckpt_00000002`) and relaunched the lifetime from it as
`discord-100-planning-20261129T213850Z`:
- code snapshot `code_692db1a`, the default configuration (Ornith);
- the adaptive planning task: starting budgets extend on progress; stalls get probation, then a checkpointed stop;
- hard money, window and rate bounds of 20 external actions per hour;
- the signed window ends at 02:20 UTC, and the run stops itself at about 02:05 for the final backup.

### 2026-11-29 ~21:45 UTC — XA follow-up: revised smallest intervention

The quantity readout (EU, `values="event"`) does not learn in-context value at about 100–160 runs: 0.43–0.50 on unseen
mechanics. XA withdrew it.

What does work:
- **In context:** Bayesian linear regression on z, the fast layer's own computation on z-PCA features instead of
  phi, ranks at 0.59 [0.57, 0.63] on unseen worlds, fresh and trained alike. CAM's fast layer + world head scores
  0.52. phi's collinearity defeats the designed in-context mechanism.
- **Through the weights (fixed mechanism):** a z head reaches 0.85–0.88, where the current world-model objective
  reaches 0.45–0.64.

Revised recommendation, forwarded to LC:
- the goal family's fast posterior on discriminative features (a standardised z projection, or de-collinearised
  phi);
- plus a z head trained with per-decision refresh and retention;
- both fed to LA's Q, with authority following reliability.

### 2026-11-29 ~22:00 UTC — XA addenda: prediction fix and authority fix are both needed

Rule replay over 720 decisions with matched KL budgets:
- CAM's learned predictions add nothing beyond the run-vs-read structure, at the earned budget, at 1 nat and at
  4 nats.
- At 4 nats the α ≤ 4 cap binds first.
- An in-context Bayesian linear regression on z ranks better (0.59) but earns no reliability.

Prequential z-head (a Poisson GLM refit each decision on this objective's executed outcomes):
- in-run 0.738, against counting 0.664;
- with same-mechanism lifetime weights plus in-run refresh, 0.833;
- lifetime weights from other mechanisms hurt (0.40), so this head's retention must be dominated by the current
  run.

Injected into the replay, even 0.83-accurate predictions earn LA ρ 0.19 and add at most +0.015. LA's reliability
scores per-outcome log score against a level reference, and noisy Poisson outcomes give ranking-correct predictions
little credit per observation. The oracle adds +0.052.

Combined intervention, sent to LC:
1. a goal-family z-head with in-run refresh and current-run-dominated retention;
2. an LA authority signal for that family based on prequential, off-policy-aware, anytime-valid ranking evidence
   (the calibration slope), with the KL budget tied to it.
The fast layer on z is dropped, since the z-head dominates it.

### 2026-11-29 ~22:05 UTC — LC: the learning cycle closes through experiments; the authority gate starves

Setup:
- ServiceLab: 8 worlds; a hidden prerequisite DAG; preparation actions that earn credit only later through
  verifiers.
- Full-size Ornith-embedded 52.7 M core.
- Lifetimes of 8 objectives × 20 decisions, paired by world.
- Statistics: cluster-bootstrap 95 % CIs and sign-flip p values.

**v1** (n-step goal-conditioned TD value, hindsight goals, candidate attention, authority gate):
- The value's ranking against the oracle rises from 0.45 to 0.72 over the lifetime.
- In objectives 4–7 it beats no-learning by +0.109 [0.014, 0.203] and counting by +0.149 [0.089, 0.202].
- Outcome log-loss: 0.39 vs 2.12.
- The gate never opened (β = 0 in 1279 decisions): only 10 decisions made objective progress.
- Weights-only transfer to unfamiliar objectives on the same mechanics (frozen weights) beats a fresh agent:
  ranking 0.727 vs 0.517 (+0.211 [0.064, 0.328], p 0.023); return +0.039 [0.005, 0.090].

**v2** (adds a goal-free verified-outcome head steering 30 % of decisions as experiments):
- Learning vs no learning:
  - achieved 5 vs 1 of 64 objectives;
  - return +0.070 [0.027, 0.111], p 0.031;
  - +0.123 [0.052, 0.192] in objectives 4–7;
  - chosen-action quality +0.082 [0.046, 0.122].
- It also beats counting.
- Learning curve: return 0.03 → 0.26 by objective.
- Caveat: the gain is carried by the experiments (+0.25 there; +0.019 outside, not significant), β stays small,
  and the goal value's own ranking did not learn in v2 (0.49).

Conclusion: acquired neural consequence knowledge improves verified outcomes, so the §9 cycle closes through
experiments. Gated goal value in exploit choices is not yet demonstrated.

Proposed to LC: v3, hindsight-evidence authority. The gate takes prequential evidence from a pre-declared set of
verifiable goal templates, achieved or not, instead of only the current objective's rare progress.

Integration into LA's live agent is the next step, after the rental.

### 2026-11-29 ~23:20 UTC — LC v2 / v3: transfer, where the knowledge lives, ablations

**Weights-only transfer** of v2 (memory, replay, optimizer, target, gate and calibration reset) to unfamiliar
objectives, against a fresh agent with the same backbone, tools, context and budget:
- **same mechanics:** return +0.112 [0.061, 0.170] (p 0.008), 4 vs 0 of 32 achieved. The gain again comes through the
  experiments.
- **other hidden mechanics:** no gain, and ranking −0.078 [−0.136, −0.021]. What was learned is mechanism knowledge,
  not a general strategy.

**Where the knowledge lives:** distributed. A trained network with fresh heads gives +0.057, a fresh network with
trained heads +0.047, both together +0.108 over fresh (4 worlds).

**Ablations:**
- a one-step value gives the same return as n-step TD and ranks better (0.63 vs 0.50);
- a heads-only learner gets about 85 % of the in-lifetime gain;
- the gain is carried by the goal-free verified-outcome consequence prediction steering experiments.

**v3, hindsight-evidence authority:** no more authority than v2 (β +0.001 [−0.126, 0.153]). The goal-conditioned value
does not rank intermediate verifiable goals either; the value's goal conditioning is the weak part, not the amount of
evidence. v3 against its own no-update twin replicates v2: return +0.067 [0.025, 0.108], 5 vs 1 of 64.

Final optional arm suggested: the v3 gate with the one-step value. Otherwise the next-instance plan is XA's in-run
refreshed z-head for the goal family feeding the gate.

### 2026-11-29 ~23:45 UTC — LC final report; v6 started

LC's final report is in `docs/LC.md`. Its results replicate across v2–v5 and LnoP: +0.064 to +0.095 return over the
no-update twin.

Next step started on the remaining compute:
- **v6:** XA's in-run refreshed goal-family z-head;
- feeding an evidence-aware authority: prequential, propensity-weighted, an anytime-valid betting test, with β and
  the KL cap tied to the evidence;
- arms v6 vs v2 vs NL on ServiceLab;
- commit by 01:40, with records joining BK's final records push.

### 2026-11-30 ~00:05 UTC — LC v6: clean negative (sparse goal reward); v2-long started

**v6** (XA's in-run goal-family z-head plus propensity-weighted, anytime-valid betting authority):
- the head ranks at chance on ServiceLab (0.505; frozen twin 0.499);
- the betting wealth never grew (max log W 0.04 vs 3.0 needed); β averaged 0.010;
- no change outside experiments.
Cause: ServiceLab's goal reward is too sparse (1–6 rewarded decisions per 160-decision lifetime) for an in-run
regression. XA's 0.74 came from the workshop, where every run returns units. The authority behaved as designed:
no evidence, no authority, no harm. v6 against its no-update twin again gives +0.066 [0.020, 0.110] through the
experiments.

Remaining compute (directive 2026-11-29e: extend while progress continues): **v2-long**, with 16 objectives per
lifetime on 8 worlds and matched twins. It tests whether v2's rising β (0 → 0.27 by objective 8) opens the gate
with more experience: the experience-scaling question of directive 2026-11-29d, Directive 2 §2. Records are final
by 01:35.

### 2026-11-30 ~00:45 UTC — LC v2-long: authority starts to be earned with experience

v2 extended to 16 objectives per lifetime, 8 worlds, matched arms.

Against the no-update twin:
- return +0.115 [0.078, 0.140] (p 0.016);
- 14 vs 2 of 128 objectives achieved.

Against counting: return +0.077 [0.039, 0.114].

The gate opens with experience: β averages 0.34 over objectives 8–15 and reaches 0.66 at objective 15; the
no-update twin stays at 0.04.

Choices outside experiments:
- against counting: +0.017 [0.007, 0.028] (p 0.016), the first sign of step 7 of §9 outside the experiments;
- against the no-update twin: +0.011 [−0.001, 0.023], not yet significant.

Next: v2-xl (24 objectives per lifetime) on the remaining compute, hard stop 01:45.

### 2026-11-30 ~00:50 UTC — relaunched live run, midway

60 decisions, 39 external actions, 16 failures. Four adaptive reviews so far, all showing progress.

What CAM did:
- created `#resources` and `#show-and-tell`;
- posted its first community message, a morning welcome with a small daily challenge, and edited one message;
- researched promotion channels on the web.

The new hourly cap of 20 external actions binds on browsing. CAM noticed it ("pace browser use (20/hour limit)"),
and one `modify_guild` was refused while the cap was reached.

Most failures are DuckDuckGo's search button timing out on repeated clicks. CAM diagnosed it in its own notes ("DDG
fully non-functional").

Defect: CAM's notes carry invented dates ("2025-09-11 18:05", "Hypothesis v1 (2026-08-09)"), although it had read
`date -u` minutes earlier. Its temporal grounding comes from the model, not from observation.

### 2026-11-30 ~01:30 UTC — LC v2-xl: return compounds with experience; the gate earns authority off-policy

v2 with 24 objectives per lifetime on 8 worlds, L minus the no-update twin, by objective block:

| objectives | return gain | achieved | β (L vs NL) | progress outside experiments |
|---|---|---|---|---|
| 0–7 | +0.071 | 5 vs 1 | 0.08 vs 0.08 | +0.009 [−0.009, 0.028] |
| 8–15 | +0.150 | 8 vs 1 | 0.17 vs 0.01 | +0.001 [−0.009, 0.013] |
| 16–23 | +0.187 [0.126, 0.240] (p 0.008) | 13 vs 3 | 0.45 vs 0.03 | −0.004 [−0.041, 0.032] |

- **Return compounds with experience:** 26 vs 5 of 192 objectives achieved.
- **Authority is earned:** β reaches 0.65–0.97 in objectives 15–21.
- **Exploit choices made with it are no better than π0:** outside experiments the value ranks candidates at chance
  (0.51).

Cause, an off-policy gap: the gate's evidence comes mostly from actions the experiments chose, where the
verified-outcome head is good. The authority is then used in exploit states, which that evidence does not
represent.

So step 7 of §9 outside experiments is not established, even with 480-decision lifetimes. Steps 1–6 and 8, better
verified outcomes carried by the experiments, scale with experience.

Requirement for the next instance: authority must come from propensity-weighted, anytime-valid evidence for the
policy that will act, from a head that ranks in exploit states. v6 had the valid test but an uninformative head.

### 2026-11-30 ~01:30 UTC — first live budget extension after a recovered stall

The adaptive resource management (AR) worked end to end in the relaunched live run:
- **00:49, stall:** the review flagged a DuckDuckGo click loop (2 of 9 environment actions new). The run went on
  probation, and CAM received the factual summary.
- **Recovery:** the next window's results were all new, with no repeats.
- **Decision 71, extension:** when the starting compute budget (7200 s) was reached, the runtime extended it by
  3600 s on progress (`budget_extended`, compute 7200 → 10868 s) instead of ending the run.

Under the old hard limits the lifetime would have ended here, as attempt 6's did at 20:20.

The run continues until its scheduled checkpointed stop, 900 s before the signed window ends at 02:20.

### 2026-11-30 ~02:10 UTC — attempt 7 ended at its signed window; final backup in progress

The relaunched run stopped itself at its window-end checkpoint (`ckpt_00000095`, 88 decisions). The outcome is in
`docs/evidence/live/planning_20261129/README.md`. BK is backing up its final state as CAM's newest lifetime state.

### 2026-11-30 ~07:30-08:10 UTC — new instance (4 x RTX 3090): lifetime state restored

- Restored `ckpt_00000095` (m73.6) from `backup/cam-live`: `git lfs pull` stalled, so the objects were fetched
  through the LFS batch API (`tools/lfs_fetch.py`); 695 / 695 files match the backup manifest.
- Lifetime warm start failed in `copy_records` (retention records copied out of lifetime order: "seq 13 is not after
  the lifetime head 52"); fixed (copy in lifetime order, renumber behind the head). Then: manifest intact,
  470 / 470 tensors equal after loading, 81.47 M trainable / 52.72 M experiential parameters, optimizers and 12
  retention records carried, model m73.6 (`tools/restore_check.py`, `runs/cam_live/restore/restore_check.json`).
- Environment: `.venv_ornith` on the system torch 2.11 / cu128 (driver 12.8), transformers 5.24, fla 0.6,
  causal-conv1d 1.7.0; Ornith-1.5-9B @ 489cb979 shared read-only with the CAM Reuse session on this machine (GPUs
  0-1 CAM Live, 2-3 CAM Reuse; GPU 2 lent until 13:00).

### 2026-11-30 ~08:10-10:50 UTC — LCL: LC's learning cycle integrated into the live agent (docs/LCL.md)

- Shared learned values on the decision latent (verified-change head, goal-queryable value with hindsight goals and
  n-step targets, intention usefulness), trained by the continual learner (provider `lcl` + per-decision steps);
  rule `lcl`: calibrated_residual tilted by them with policy-specific, propensity-weighted betting authority
  (restart mixture), bounded probes of the learned ordinary policy, LC's experimental policy, learned intentions in
  the proposer's digest, behaviour-support constraint; verifiable intermediate outcomes measured by the verifier
  (ServiceLab health checks; live Discord: people responding to CAM's message, joining through CAM's invite).
- Base-policy defect found and fixed: the generated prior pool counted each distinct proposal once, so one sample
  listing seven inspects outweighed three samples choosing the same install now (0.015 of the mass); the frozen
  backbone acting directly did better than CAM's base. Now each sample's first call is its vote.
- Deployment fixes: `[clock]` line from the runtime clock in every digest (invented dates); separate read-only
  research rate (`read_actions_per_hour`); navigate states that results pages load by URL (search-button timeouts);
  the request tool offered (records only); evidence waits for late live outcomes.

### 2026-11-30 ~08:42-10:10 UTC — LCL acceptance, learning phase (ServiceLab world 0, live Ornith, real runtime)

8 matched objectives (4 train features x 2), 16 decisions each, all arms from m73.6 (weights), code cc594b87:

| arm | achieved | discounted verified return | progress actions (all) | learned utility's ranking (AUC vs oracle) |
|---|---|---|---|---|
| L: LCL learning | 6 / 8 | 0.376 | 0.297 | 0.85 (0.52 -> 0.95 after one objective) |
| NL: identical, no persistent updates | 1 / 8 | 0.173 | 0.172 | 0.40 |
| A: frozen Ornith acting directly | 3 / 8 | 0.321 | 0.242 | - (Ornith's base prior: 0.63-0.69) |

L - NL: return +0.203 [0.104, 0.296] (p 0.016), progress +0.126 (p 0.016); ordinary authority earned in-run
(alpha 0 -> 2.9 of 4); ordinary decisions 0.36 vs 0.18 progress in objectives 4-7 (not significant over all 8).
L - A: achieved 6 vs 3, return +0.055 n.s. Reports: `docs/evidence/LCL/`. L's final checkpoint and all records:
release `ckpt-camlive-lcl-sl-w0-learn-20261130` (verified).

Held-out evaluation at full authority then exposed extrapolation: the trained values preferred installs that had
succeeded in training even when already installed (13 / 13 no-op repeats) and overrode Ornith's own -10 to -18
nats. Fix: the learned advantage applies only within the backbone's support (raw prior >= -12 nats, full at -6) and
never to an exact repeat whose verified change already happened (the agent's own record). Held-out, other-mechanics
and generation-probe runs restarted 10:48 on that code.

### 2026-11-30 ~11:10-13:05 UTC — LCL held-out transfer and other mechanics (final architecture)

- Held-out (world 0, unfamiliar features, same mechanics; weights only; learning / experiments / probes off):
  trained weights vs pre-learning weights 5 / 8 vs 0 / 8 achieved; return +0.192 [0.069, 0.307] (p 0.023); ordinary
  progress +0.097 [0.038, 0.161] (p 0.062); learned ranking 0.78 vs 0.41; vs frozen Ornith +0.167 (p 0.031).
  **The acquired weights themselves improve ordinary consequential decisions and verified outcomes.**
- Other mechanics (world 1): no transfer (0.194 vs 0.189). Not claimed.
- L2 (learning, final code): 6 / 8, authority 0 -> 4.0. LCL made the live default (bc9d242f).
- **Correction (2026-12-03).** The "trained weights" in the held-out and world-1 comparisons above (and the generation
  probe) were learn_L's weights after the FIRST of its 8 learning objectives (agent decisions 13 of 107): ServiceLab
  saved every objective to one immutable path and every later save failed silently (fixed 7d96c6adf). Separately, in
  the arms without learning, ServiceLab's verifier answered some component-health queries after the next action
  (eval_E 17 of 77 labels, eval_F 13 of 65; learning arms unaffected). The numbers measure about one objective of
  learning under that verifier; a re-validation from the real final weights is under way (feat/lcl-sl-revalidate; see
  docs/LCL.md).
- Backups: releases `ckpt-camlive-lcl-sl-w0-learn-20261130`, `ckpt-camlive-lcl-sl-w0-final-20261130` (verified).
- **Correction (2026-12-03, LCL re-validation; docs/LCL.md "Re-validation").** The "trained weights" of the held-out,
  other-mechanics and generation-probe runs above were the weights after the FIRST of the 8 learning objectives
  (`learn_L/agent_checkpoint`, decisions=13; every later save had failed silently), and ServiceLab's verifier
  labelled a failed install healthy when the same component was installed by the next action (17 of 77 health labels
  in eval_E, 13 of 65 in eval_F; 0 in the learning runs). The numbers above are kept as recorded; what they measure
  and the re-run with the real final weights are in LCL.md. Whether the `-final-` backup release was made from
  `agent_checkpoint` was not verified (no release access from the re-validation session).

## 2026-11-30 (evening) — live deployment: what broke, what changed

Live run `discord-100-live-20261130T185222Z` (lifetime from m73.6, signed standing authorization to 2026-12-03 18:06 UTC),
continued as `discord-100-live-20261130T205713Z` after the adaptive budget's stall review finished the objective
(12 decisions mostly re-reading notes, one repeated server read).

* **OOM in every proposal** (four ~7-16k-token samples prefilled together on a 24 GB GPU): samples one by one, then
  one prefill branched into the samples (`nn.backbone.generate_think_act`, exact: `Cache.reorder_cache` over the
  hybrid attention / DeltaNet state); Ornith's vision tower (0.9 GB, never executed) in host memory with its full
  weights (`visual_tower(device)` on demand); `expandable_segments` allocator.
* **LCL learned nothing live**: a lifetime continued on the same objective id never registered the objective with
  LCL (no samples, no matured evidence). Fixed (`LCLController._sync_objective`).
* **Slow adapter steps ran out of memory** (none succeeded live): micro-batched with accumulated gradients
  (`credit.learner.slow_micro_batch` 2; guard unchanged).
* **CAM's own notes did not continue with its lifetime**: carried (`runtime.carried_notes`, digest block
  `earlier_notes`); `internal.inspect` pages notes (offset / limit, paging first) - CAM re-read them six times when
  only the first ~4000 characters of one result reached its prompt.
* **Delayed outcomes across new runs**: unresolved queries, their records and LCL / LA pending entries carried
  (`credit.checkpoint.carry_obligations`, `adopt_obligations`); crash replay rebuilds LCL entries.
* **Latency** (per decision, live 16k-token prompt): generation ~150 s -> ~22-36 s (one prefill instead of nine,
  four rows decoded together, ~50-65 generated tokens / s); candidate evaluation 18 s, of which VOI 17 s -> torch CPU
  threads 56 -> 8 (fast-state updates 14 ms -> 2.5-5.7 ms). Telemetry in every decision (`diagnostics.timing`).
* Backups: GitHub Release assets every 2 h per run, verified by re-download (`tools/backup_loop.sh`; it now retries
  a fresh run's first checkpoint after 2 min).

## 2026-12-01 — runs 5-7: web tools, CAM's own site, the note-reading loop

* **Run 6** (`discord-100-live-20261201T034527Z`, GPUs 0 + 1, web.* tools through the self-hosted SearXNG, owned
  site `camsite`, Part B exploration): 60 decisions, 11 external actions (web.search, web.fetch and browser.navigate
  of its own site - HTTP 404, nothing published yet - server reads, sandbox), 281 learning updates (278 with a
  measured behavioural change). Stopped by its stall review: 30 of 60 decisions were `internal.inspect what=notes`.
* **Why** (Ornith's own reasoning: "Let me read note 20 in full first, then 19 and 18"): the prompt showed the 20
  carried notes (12 k characters in all) as an index of beginnings plus the newest three in full, the index named how
  to read each in full, and CAM's newest note ends "NEXT: read full notes"; each read was shown in full only until
  the next read replaced it, so the same pages were read again and again.
* **Changed** (ceb7f9160): the whole carried notebook is in the prompt when it fits (`proposer_carried_notes_chars`
  14000; otherwise the index as before); a reading memory keeps the newest 3 distinct documents CAM read in full
  (`proposer_read_docs`, `proposer_read_total_chars` 10000; a repeated read shown once; the prompt fit drops it to the
  newest read before anything else is shortened).
* **Run 7** (`discord-100-live-20261201T054306Z`): lifetime continuation of run 6 (ckpt_00000064) with these changes;
  same signed record (valid to 2026-12-04 03:38 UTC).
