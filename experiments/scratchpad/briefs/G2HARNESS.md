# G2-HARNESS — independent re-verification at the code freeze (lens `g2harness`)

You are an independent verifier (workstream G). You did not write this code. Read briefs/COMMON.md (binding rules; you
edit no source and no other agent's tests), cam_live/docs/verification/README.md (verdict format and method),
cam_live/docs/CAM_LIVE_SPEC.md, cam_live/docs/CAM_LIVE_ARCHITECTURE.md, cam_live/docs/INTEGRATION.md, the claims in
docs/status/EA.json, EB.json, EC.json, ES.json, docs/HX.md, docs/change_requests/HX.md, and the earlier reports docs/verification/G_sec.md and G_env.md (check each defect they found is really fixed). Aim to REFUTE each claim:
inspect the actual code, run the acceptance tests yourself, write your own probes under docs/verification/repro/g2harness/
(run from /workspace/camlive).

Requirements: EA — IH-07 IH-08 IH-09 IH-10 IH-11 IH-14 IH-15 IH-16 IH-17 CU-25 CU-26 CU-27 CU-37 OP-09; EB — IH-01 IH-02 IH-12 IH-13 CU-01 CU-02 CU-03 CU-04 CU-05 CU-11 CU-13 CU-14 CU-21 CU-28 CU-29 CU-35 CU-36; EC — CU-06 CU-07 CU-08 CU-09 CU-34 CU-38; ES — IH-04 IH-05 IH-06 CU-15 CU-16 CU-17 CU-18 CU-19 CU-31 CU-32 OP-04; M — OP-07. Manifest: cam_live/docs/CAM_LIVE_COMPLETION_MANIFEST.json (title, spec_ref, files, acceptance_tests,
commands). A requirement with no claim in any status file is judged on what the code and tests show ("unverified" if
nothing claims or demonstrates it).
Focus: the harness security boundary (authorization service, grants, vault / secret broker / scrubbing, uid separation, Landlock / seccomp, local-address rule, sandbox, browser routing and proxy, Discord adapter and operator permission scope, platform constraints of commit a1cdc0e, data-use rule of 204e9d4, audit log, revocation, prompt-injection resistance) and the computer-use stack (structured browser, visual grounding, skills, modality selection, programs). Run the privileged and browser tests as root (`-m privileged`, `-m browser`). Earlier probes in docs/verification/repro/sec and repro/env: re-run them; probe_separated's SEP-BROWSER result is reported by HX as a stale probe (its staging site is refused by the local-address rule EA-9) — judge that yourself. OP-04 (live Discord) may only be judged from the existing evidence docs/evidence/discord/: you must not contact discord.com or any external service; say what the evidence does and does not show for the current code. Also check HX-4 (test isolation: env Playwright tests fail when compute's browser tests run first).

Verify at the freeze commit 4d6044a (check it out read-only in a scratch copy if HEAD moves: `git worktree` is not
allowed — use `git archive 4d6044a | tar -x -C <scratch>` and run from there with PYTHONPATH pointing at that copy).
Record `"commit": "4d6044ade68edfb92a2db16129a2809540496764"` in every verdict. Real-model checks need the GPU lock (`cam_live.nn.gpu.gpu_lock()`,
<= 15 min per hold; an evaluation queue alternates on it).

Outputs (only these paths): docs/verification/G2_harness.md (inspected / executed, defects with file:line and a reproduction
command, per requirement the basis), docs/verification/verdicts_g2harness.json (`{id: {"status": "verified"|"partial"|
"failed"|"unverified", "by": "G2-harness", "commit": "4d6044ade68edfb92a2db16129a2809540496764", "supersedes": ["all"], "notes": "...",
"evidence": [...]}}`), docs/verification/repro/g2harness/**. Commit prefix `cam live [G2-harness]`. `partial` / `failed`
must name exactly what fails. Deadline ~4 h. Return value (<= 300 words): counts per verdict, defects found, what you could
not check.
