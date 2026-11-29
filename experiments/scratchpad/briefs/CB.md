# CB — competent autonomous baseline and decision loop (critical path item 1). Commit prefix `cam live [CB]`.

Binding: briefs/COMMON.md, briefs/AMEND_COMMON.md, and above all the operator's redirection
cam_live/docs/amendments/2026-11-28b_fundamental_intelligence_and_autonomy.md (read all of it; sections 2, 3, 5, 6, 8 are
yours). Read the evidence first: docs/evidence/live/planning_20261128/ (three live planning attempts: 0 websites visited,
0 notes, the same server setting modified repeatedly, many operator requests), docs/ST.md (esp. §6.2), docs/IMP.md,
docs/RW.md, docs/verification/G3_act.md, docs/verification/G3_core.md, docs/S/RESULTS.md (baseline 257267c: SW objectives
mostly achieved, MECH 0/3).

## Ownership (you are the sole owner now; ST and IMP have finished)
src/cam_live/agent.py, src/cam_live/predict/candidates.py, src/cam_live/predict/policy.py, src/cam_live/harness/internal.py,
src/cam_live/harness/operator_requests.py, new src/cam_live/eval/competence.py (+ its CLI), tests/integration/test_cb_*.py,
tests/predict/test_cb_*.py, docs/CB.md, docs/status/CB.json. PS works in nn/ on the context-insensitivity problem (talk to it
through the master); AU owns harness/auth.

## Work (critical path, in order)
1. **Competent baseline, measured on the full-size model.** Build eval/competence.py: the same tools, observations,
   task text and open-ended generation for three agents, same seeds: (A) the FROZEN BACKBONE acting directly (each step it
   writes the action it would take from the task, tool list, observations and its own history; that action is executed —
   no CAM selection); (B) full CAM as it is (HEAD); (C) full CAM after experiential learning (B continued over several
   objectives, then re-measured). Objectives: the existing SW / MECH / CU families (eval/openended.py,
   validation.StagingComputer) and the STAGING planning task (tasks/staging/discord_100_planning_staging.yaml with
   tools/planning_rehearsal.py services — staging only). Metrics per objective: verified achievement; websites / pages
   actually visited; executable-action rate; repeated identical actions and repeated failures; operator requests;
   notes / hypotheses written; coherence (does the action sequence pursue one objective across decisions). Report A vs B
   vs C honestly.
2. **Does CAM's controller suppress the backbone's competence?** From (1) and the decision diagnostics: where do B's
   choices come from (schema walker vs backbone, Thompson over uncalibrated world-model values, untrained policy head,
   imagination weight), and what is lost relative to A.
3. **Experiential learning improves a competent initial policy** (redirection §2): redesign selection so that an
   untrained or poorly trained controller cannot destroy the backbone's competence — e.g. the backbone's own preference
   over its proposals (its ranking / likelihood) as the prior policy, and CAM's learned value / policy / imagination as a
   residual correction whose weight grows only with verified evidence that it predicts better (the existing calibration
   machinery: SelectionCalibration, ImaginationCalibration); schema-walker candidates as exploration supplements, not
   equal competitors. Generic, no task knowledge.
4. **Zero routine operator intervention** (§3): internal.request_operator leaves the normal decision loop. An unavailable
   capability / refusal becomes an environmental observation the agent uses; exceptional resource limitations go to a
   passive operator-visible report (no waiting, no repeated identical entries, never counted as progress). CAM must never
   wait on the operator for ordinary execution.
5. **Ineffective repetition** (§5): find why CAM repeated discord.modify_guild (live records), then generic mechanisms:
   previous attempts and their actual results visible to the decision machinery (ST's OWN RECORDS etc. — enable what
   works), diminishing returns / no information gain / repeated failure learned from observations (e.g. features of how
   often an equivalent action was taken and what changed), never tool-specific penalties.
6. **Validate on the full-size model**: A vs B (HEAD) vs B' (your new loop) on the same objectives, and a sustained
   staging run of the planning task with NO operator responses — report websites visited, research performed, notes,
   repetition, operator-request count, learning updates.

GPU: you and PS share priority (the evaluation batch is stopping); holds <= 14 min, back to back allowed; CPU rule.
Forbidden as always: hardcoded strategy / workflow / niche / plan-instructing prompts; forcing numbers. First report by
~00:30 UTC 2026-11-29 (earlier if a clear finding emerges): commits; A/B/C/B' numbers; diagnosis; what is not done.
