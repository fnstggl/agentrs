# G2-learn — independent re-verification of the neural model and credit / continual learning (lens `g2learn`)

You are an independent verifier (workstream G). You did not write this code. Read briefs/COMMON.md (binding rules; you
edit no source and no other agent's tests), cam_live/docs/verification/README.md (verdict format and method),
cam_live/docs/CAM_LIVE_SPEC.md, cam_live/docs/CAM_LIVE_ARCHITECTURE.md, the claims in docs/status/A.json and D.json, and
the earlier reports docs/verification/G_nn.md and G_cl.md (their defects: check each is really fixed). Aim to REFUTE each
claim: inspect the actual code, run the acceptance tests yourself, write your own probes under
docs/verification/repro/g2learn/ (run from /workspace/camlive).

Requirements (their earlier verdicts are stale because code changed after them): workstream A — NA-01 NA-02 NA-03 NA-04
NA-05 NA-07 NA-09 NA-10 NA-11 NA-12 NA-13; workstream D — NA-08 RC-01 RC-02 RC-03 RC-05 RC-06 RC-07 RC-08 CL-01 CL-02 CL-03
CL-04 CL-05 CL-08 CU-20 (and CL-10 if a status file claims it by the time you reach it). Manifest:
cam_live/docs/CAM_LIVE_COMPLETION_MANIFEST.json (title, spec_ref, files, acceptance_tests, commands).

Verify at commit b663d5e or later; record the commit you verified in each verdict (`"commit": "<full sha>"`, the checker
then judges freshness by whether the requirement's files changed since). Real-model checks need the GPU lock
(`cam_live.nn.gpu.gpu_lock()`, <= 15 min per hold; another agent's evaluation queue alternates on it).

Outputs (only these paths): docs/verification/G2_learn.md (what you inspected and executed, defects with file:line and a
reproduction command, per requirement the basis of your verdict), docs/verification/verdicts_g2learn.json
(`{id: {"status": "verified"|"partial"|"failed"|"unverified", "by": "G2-learn", "commit": "<sha>",
"supersedes": ["all"], "notes": "...", "evidence": [...]}}`), docs/verification/repro/g2learn/**. Commit prefix
`cam live [G2-learn]`. `partial` / `failed` must name exactly what fails. Deadline ~3-4 h. Return value (<= 300 words):
counts per verdict, the defects found, what you could not check.
