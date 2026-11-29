# G2-{LENS} — independent re-verification at the code freeze (lens `g2{lens}`)

You are an independent verifier (workstream G). You did not write this code. Read briefs/COMMON.md (binding rules; you
edit no source and no other agent's tests), cam_live/docs/verification/README.md (verdict format and method),
cam_live/docs/CAM_LIVE_SPEC.md, cam_live/docs/CAM_LIVE_ARCHITECTURE.md, cam_live/docs/INTEGRATION.md, the claims in
{STATUS_FILES}, and the earlier reports {EARLIER} (check each defect they found is really fixed). Aim to REFUTE each claim:
inspect the actual code, run the acceptance tests yourself, write your own probes under docs/verification/repro/g2{lens}/
(run from /workspace/camlive).

Requirements: {IDS}. Manifest: cam_live/docs/CAM_LIVE_COMPLETION_MANIFEST.json (title, spec_ref, files, acceptance_tests,
commands). A requirement with no claim in any status file is judged on what the code and tests show ("unverified" if
nothing claims or demonstrates it).
{FOCUS}

Verify at the freeze commit {FREEZE} (check it out read-only in a scratch copy if HEAD moves: `git worktree` is not
allowed — use `git archive {FREEZE} | tar -x -C <scratch>` and run from there with PYTHONPATH pointing at that copy).
Record `"commit": "{FREEZE_FULL}"` in every verdict. Real-model checks need the GPU lock (`cam_live.nn.gpu.gpu_lock()`,
<= 15 min per hold; an evaluation queue alternates on it).

Outputs (only these paths): docs/verification/G2_{lens}.md (inspected / executed, defects with file:line and a reproduction
command, per requirement the basis), docs/verification/verdicts_g2{lens}.json (`{id: {"status": "verified"|"partial"|
"failed"|"unverified", "by": "G2-{lens}", "commit": "{FREEZE_FULL}", "supersedes": ["all"], "notes": "...",
"evidence": [...]}}`), docs/verification/repro/g2{lens}/**. Commit prefix `cam live [G2-{lens}]`. `partial` / `failed`
must name exactly what fails. Deadline ~4 h. Return value (<= 300 words): counts per verdict, defects found, what you could
not check.
