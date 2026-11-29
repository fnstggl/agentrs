# SG — autonomous skill acquisition and goal-free learning (amendment items 6, 7). Commit prefix `cam live [SG]`.
Rules: briefs/COMMON.md + briefs/AMEND_COMMON.md. Own: src/cam_live/harness/skills.py (and harness/skills tests
tests/harness/skills/**), src/cam_live/reward/selfgoals.py, tests for selfgoals (new files tests/reward/test_sg_*.py),
docs/SG.md, docs/status/SG.json, docs/change_requests/SG.md.
Known state: INTEGRATION.md §8 (skill induction never produced a validated skill in the runs; skills-vs-primitive not
evaluated), docs/evidence/S/v3/old_snapshot_48600c4 (X4), AE-04 partial (transferable competence is a constant 1.0:
reward/selfgoals.py transfer=1.0), CU-33. Item 6: demonstrate actual acquisition -> validation -> reuse of skills CAM
discovers itself (recurring procedures recognised from its own executed traces), applicability learned, efficiency
improving with experience, composition into larger skills, reuse in unfamiliar situations (staging computer-use
objectives: StagingComputer / CU objectives of eval/openended.py). Item 7: goal-free learning that identifies gaps,
selects informative experiences, investigates unfamiliar mechanisms; replace the constant transfer estimate with a
learned estimate (e.g. measured improvement of later held-out objectives attributable to goal-free experience); evaluate
whether self-directed experience improves performance on subsequently assigned unfamiliar objectives (ablation: with /
without a goal-free phase). Agent-side hooks go to ST as exact diffs.
