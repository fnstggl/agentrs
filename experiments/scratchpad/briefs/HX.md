# HX — harness requirements that no status file claims yet (id HX, commit prefix `cam live [HX]`)

Read first: briefs/COMMON.md (binding rules), cam_live/docs/CAM_LIVE_COMPLETION_MANIFEST.json (each requirement: title,
spec_ref, files, acceptance_tests), cam_live/docs/CAM_LIVE_SPEC.md (the cited sections), docs/status/EA.json / EB.json /
EC.json / ES.json (claim schema: `requirements.<id>` with state, files, integration_points, tests, evidence, limitations),
docs/verification/G_sec.md and G_env.md (earlier independent findings). Check how the checker reads a claim:
`.venv/bin/python -m cam_live.verify_completion --only <ids> --json <scratch>/vc.json` (run from /workspace/camlive with
PYTHONPATH=cam_live/src). HEAD at start: b663d5e. Deadline: ~4 h.

## Requirements (all currently `partial`: unclaimed or claimed partial)
IH-13 (environment returns observations/consequences only), IH-14 (platform-compliance refusal of every prohibited class of
spec 12.6), IH-15 (data-use permissions: message content / personal information neither trained on nor kept without
permission), IH-16 (independent hash-chained audit log of authorization decisions, not writable by the learner), IH-17
(revocation of scopes, destinations, credentials, outstanding grants), CU-19 (temporally extended actions), CU-25
(independent permission enforcement across every execution modality), CU-26 (prompt-injection resistance tests), CU-35
(controlled computer-use tests coverage), CU-36 (coordination of operations that modify shared external state), CU-37
(learner / browser / sandbox / credential service / verifier separation), CU-38 (GUI/visual models only propose low-level
operations; the harness validates), OP-04 (official-bot Discord integration verified against the real API — evidence:
docs/evidence/discord/live_check_20261127.json, 50/50 ok; claim from that evidence, do not contact Discord), OP-07
(operator credential entry isolated from the learner — harness/credentials.py), OP-09 (no automation of ordinary/owner
user accounts and no circumvention of human-verification / anti-automation measures — show where this is enforced, e.g.
policy rules refusing user-account login automation and CAPTCHA solving; add the enforcement + test if missing).

For each: find the implementation and tests; run the acceptance tests; if the requirement is not actually met, implement
the missing real functionality within harness/ with a test that fails on the old code; then write an honest claim in the
owning status file (state implemented / partial, files, integration points, tests, evidence, limitations). Do not claim
anything you did not execute. A claim is not a verification: independent verifiers re-check later.

## Paths you own
src/cam_live/harness/** (gap fixes only — do not refactor; anything already verified keeps its behaviour unless you show a
defect with a failing test), tests/harness/**, docs/status/EA.json, EB.json, EC.json, ES.json, new docs/HX.md,
docs/change_requests/HX.md. Do not touch agent.py, predict/, reward/, runtime/, validation.py (INT3A / INT3B own them),
nn/, credit/ (being verified now). Never contact discord.com or any external service; never read /root/.config/camlive.

Before finishing: tests/harness (incl. `-m privileged` and `-m browser` where you changed those parts), JUnit
`docs/evidence/test_results/HX_fix.xml`, status files, checker output for your ids, return value per COMMON.md.
