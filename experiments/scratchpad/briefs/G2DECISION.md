# G2-DECISION — independent re-verification at the code freeze (lens `g2decision`)

You are an independent verifier (workstream G). You did not write this code. Read briefs/COMMON.md (binding rules; you
edit no source and no other agent's tests), cam_live/docs/verification/README.md (verdict format and method),
cam_live/docs/CAM_LIVE_SPEC.md, cam_live/docs/CAM_LIVE_ARCHITECTURE.md, cam_live/docs/INTEGRATION.md, the claims in
docs/status/B.json, C.json, docs/INT3A.md, docs/C/LRN_S5.md, docs/change_requests/{INT2,LRN,INT3A}.md, and the earlier reports docs/verification/G_pr.md (check each defect they found is really fixed). Aim to REFUTE each claim:
inspect the actual code, run the acceptance tests yourself, write your own probes under docs/verification/repro/g2decision/
(run from /workspace/camlive).

Requirements: B — PI-01 PI-02 PI-03 PI-04 PI-05 PI-06 PI-07 PI-08 PI-09 PI-10 PI-11 SE-03 SE-04 SE-05 SE-06 AE-01 CU-12; C — MR-01 MR-02 MR-03 MR-04 MR-05 MR-06 MR-07 MR-08 MR-09 MR-10 MR-11 AE-04; D (agent-side, re-check after INT3A / DX) — RC-01 RC-02 RC-08. Manifest: cam_live/docs/CAM_LIVE_COMPLETION_MANIFEST.json (title, spec_ref, files, acceptance_tests,
commands). A requirement with no claim in any status file is judged on what the code and tests show ("unverified" if
nothing claims or demonstrates it).
Focus: prediction / world model / evaluator / calibration / VOI / selection rule thompson_policy / candidate generation and the backbone proposer (S-6b: every permitted tool listed, argument schemas, normalisation — check it adds no task-specific hint or strategy), learned reward R_psi, bootstrap and its mix / promotion, MetaLearner (meta-gradient correctness by finite differences, importance weighting / ESS rule), the policy update with trust region, and that stored credit now feeds the eligible losses (KF-E01). Run the real-model checks (Qwen3-4B + 50m) that a claim depends on, e.g. `python -m cam_live.eval.proposal_probe` and the pathway scripts named in the status files.

Verify at the freeze commit f54d8cc (check it out read-only in a scratch copy if HEAD moves: `git worktree` is not
allowed — use `git archive f54d8cc | tar -x -C <scratch>` and run from there with PYTHONPATH pointing at that copy).
Record `"commit": "f54d8cc056722f2ba373ba70627bfc52e2500332"` in every verdict. Real-model checks need the GPU lock (`cam_live.nn.gpu.gpu_lock()`,
<= 15 min per hold; an evaluation queue alternates on it).

Outputs (only these paths): docs/verification/G2_decision.md (inspected / executed, defects with file:line and a reproduction
command, per requirement the basis), docs/verification/verdicts_g2decision.json (`{id: {"status": "verified"|"partial"|
"failed"|"unverified", "by": "G2-decision", "commit": "f54d8cc056722f2ba373ba70627bfc52e2500332", "supersedes": ["all"], "notes": "...",
"evidence": [...]}}`), docs/verification/repro/g2decision/**. Commit prefix `cam live [G2-decision]`. `partial` / `failed`
must name exactly what fails. Deadline ~4 h. Return value (<= 300 words): counts per verdict, defects found, what you could
not check.
