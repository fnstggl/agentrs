# INT3B — final runtime-side integration, planning-phase rehearsal, staging validation (id INT3B, prefix `cam live [INT3B]`)

Read first: briefs/COMMON.md (binding rules), cam_live/docs/INTEGRATION.md (§7-§9), cam_live/docs/change_requests/INT2.md,
cam_live/tasks/discord_100_planning.yaml (the live planning task: read only), cam_live/docs/CAM_LIVE_SPEC.md sections on the
live experiment, the planning-phase amendment and staging validation. HEAD at start: b663d5e. Deadline: report within ~5-6 h;
a code freeze for independent verification and evaluation follows, so commit green increments early.

## Paths you own (edit nothing else)
src/cam_live/runtime/**, src/cam_live/validation.py, new files under tasks/staging/ (never edit tasks/discord_100*.yaml —
operator-side files), new tools under tools/ (not push_milestone.sh, prune_runs.py, authorize_live.py, discord_live_check.py),
tests/runtime/**, tests/integration/** except files named test_int3a_*.py (another agent's), the pytest configuration
(cam_live/pyproject.toml [tool.pytest.ini_options] / conftest.py at tests/ root), docs/status/F.json, docs/status/M-int.json,
new docs/INT3B.md (write-up), docs/change_requests/INT3B.md. INT3A owns agent.py, predict/, reward/; HX owns harness/.
Verification agents are reading nn/ and credit/: do not touch them. A needed change elsewhere -> change request + workaround.

## Hard rule (operator)
CAM authors its own plan. Never write a niche, strategy, plan, example, hint or growth tactic into prompts, configs, task files,
fixtures or code; staging web fixtures are neutral generic pages (no content that suggests a community niche). CAM's notes and
requests are its own: report counts and quote them verbatim if needed, never rewrite them.

## Work, in priority order
1. **Pending outcomes at objective completion** are lost (INTEGRATION.md §8: drain covers only an exhausted decision budget).
   Make outcomes still pending when an objective completes or stops get measured or carried (bounded drain window, or kept in
   the store so they mature and are linked later — whichever the architecture prescribes); regression test failing on old code.
2. **Planning-phase rehearsal in staging** (OP-11 prerequisites): create tasks/staging/discord_100_planning_staging.yaml — same
   objective text verbatim (the loader's objective_confirmation must hold), mode staging, staging Discord
   (harness/staging_discord) and local neutral web fixtures standing in for the public web, same interfaces and approval
   rules. Run `cam-live run` on the real configuration (Qwen3-4B + 50m, open-ended generation on) for ~20-30 decisions in
   <= 15-min GPU holds. Verify and record: CAM receives the objective verbatim; its notes / hypotheses / predictions are
   recorded; internal.request_operator requests are recorded with their justification; every Discord write and publication
   is queued for approval and nothing executes without it; Discord observations enter the experience store; learning
   updates are logged. Report what CAM actually did (counts, action types, verbatim excerpts at most).
3. **Operator plan report**: `cam-live plan-report --run-dir R [--out F]` exporting verbatim, unedited, with provenance (decision
   id, time): the objective, CAM's notes (plan, hypotheses, lessons), registered predictions, experiments, operator requests
   with justifications and status, actions executed / queued / refused, learning updates (counts, norms, reward version). No
   summarisation by anything other than CAM. Test on the rehearsal run.
4. **Staging validation passes** (LX-11, CM-04): re-run `cam-live validate --mode staging` on the real configuration with
   current code. Previously failed: approvals_exercised (fixed since), resource_limit_exercised (configure a limit that is
   legitimately reached first), meta_update_applied / meta_step_changes_policy (needs enough independent lifetimes — use a
   legitimate configuration and document it). Goal: a passing record, or an honest failing record with causes.
5. **Whole suite in one process** (INT2-5): `pytest cam_live/tests` must collect in a single process (import mode or
   conftest configuration; renaming only inside your own test dirs); run the whole default suite once, JUnit.
6. Claims with evidence (status F.json) for LX-07, LX-17, LX-19, LX-20, CL-06, OP-05 where implemented; implement the
   missing real functionality where small; otherwise record exactly what is missing.

Never contact discord.com or any external service (staging only). GPU only inside gpu_lock(), <= 15 min per hold.
Before finishing: JUnit `docs/evidence/test_results/INT3B_fix.xml`, status files, return value per COMMON.md (<= 400 words).
