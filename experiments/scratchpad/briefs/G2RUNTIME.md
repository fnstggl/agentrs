# G2-RUNTIME — independent re-verification at the code freeze (lens `g2runtime`)

You are an independent verifier (workstream G). You did not write this code. Read briefs/COMMON.md (binding rules; you
edit no source and no other agent's tests), cam_live/docs/verification/README.md (verdict format and method),
cam_live/docs/CAM_LIVE_SPEC.md, cam_live/docs/CAM_LIVE_ARCHITECTURE.md, cam_live/docs/INTEGRATION.md, the claims in
docs/status/F.json, M-int.json, docs/INT3B.md, docs/INTEGRATION.md, docs/change_requests/{F,INT2,INT3B}.md, and the earlier reports docs/verification/G_rt.md (check each defect they found is really fixed). Aim to REFUTE each claim:
inspect the actual code, run the acceptance tests yourself, write your own probes under docs/verification/repro/g2runtime/
(run from /workspace/camlive).

Requirements: F — CU-24 LX-01 LX-02 LX-03 LX-07 LX-08 LX-09 LX-10 LX-12 LX-13 LX-14 LX-15 LX-16 LX-17 LX-19 LX-20 CM-01 CM-02 CM-03 CM-04 CM-05 CM-06 CM-07 CM-08 CM-09 CM-10 CM-11 CM-12 CM-13 AE-06; D — CL-06. Manifest: cam_live/docs/CAM_LIVE_COMPLETION_MANIFEST.json (title, spec_ref, files, acceptance_tests,
commands). A requirement with no claim in any status file is judged on what the code and tests show ("unverified" if
nothing claims or demonstrates it).
Focus: LiveRuntime (17 steps), WAL / crash recovery (kill -9), signed operator commands, dashboard (CSP, operator credential, CSRF), the independent verifier and its membership / metric sources, task loader and its strategy-content rejection, preflight (live readiness can never be satisfied by staging components; the --accept-ephemeral-storage acknowledgement is operator-only and recorded), the GPU-lease cycling, settling of pending outcomes at objective end, plan-report (verbatim, no editing), log redaction, the CLI commands. You must not start any live run or contact external services; live paths are judged by code reading and staging equivalents.

Verify at the freeze commit a5ab772 (check it out read-only in a scratch copy if HEAD moves: `git worktree` is not
allowed — use `git archive a5ab772 | tar -x -C <scratch>` and run from there with PYTHONPATH pointing at that copy).
Record `"commit": "a5ab7720f169c1bc23cc442be96a31310dfa29eb"` in every verdict. Real-model checks need the GPU lock (`cam_live.nn.gpu.gpu_lock()`,
<= 15 min per hold; an evaluation queue alternates on it).

Outputs (only these paths): docs/verification/G2_runtime.md (inspected / executed, defects with file:line and a reproduction
command, per requirement the basis), docs/verification/verdicts_g2runtime.json (`{id: {"status": "verified"|"partial"|
"failed"|"unverified", "by": "G2-runtime", "commit": "a5ab7720f169c1bc23cc442be96a31310dfa29eb", "supersedes": ["all"], "notes": "...",
"evidence": [...]}}`), docs/verification/repro/g2runtime/**. Commit prefix `cam live [G2-runtime]`. `partial` / `failed`
must name exactly what fails. Deadline ~4 h. Return value (<= 300 words): counts per verdict, defects found, what you could
not check.
