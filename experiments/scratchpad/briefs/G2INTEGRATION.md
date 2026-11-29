# G2-INTEGRATION — independent re-verification at the code freeze (lens `g2integration`)

You are an independent verifier (workstream G). You did not write this code. Read briefs/COMMON.md (binding rules; you
edit no source and no other agent's tests), cam_live/docs/verification/README.md (verdict format and method),
cam_live/docs/CAM_LIVE_SPEC.md, cam_live/docs/CAM_LIVE_ARCHITECTURE.md, cam_live/docs/INTEGRATION.md, the claims in
docs/status/M-int.json, M-DOC (docs/status/DOC.json), docs/INTEGRATION.md, docs/INT3A.md, docs/INT3B.md, docs/MODEL_ARCHITECTURE.md, docs/MATH_NOTES.md, docs/OPERATOR_RESOURCES.md, docs/REPRODUCE.md, docs/KNOWN_FAILURES.md, and the earlier reports docs/verification/G_rt.md and G_pr.md (integration remarks) (check each defect they found is really fixed). Aim to REFUTE each claim:
inspect the actual code, run the acceptance tests yourself, write your own probes under docs/verification/repro/g2integration/
(run from /workspace/camlive).

Requirements: M — NA-06 CL-09 AE-03 AE-05 AE-08 OB-01 OB-02 OB-03 OB-04 CU-22 CU-30 LX-11 SV-11 IN-01 IN-04 IN-07 IN-09 OP-01 OP-02 OP-03 OP-05 OP-06 OP-08 DL-02 DL-04 DL-20 IN-05 IN-06. Manifest: cam_live/docs/CAM_LIVE_COMPLETION_MANIFEST.json (title, spec_ref, files, acceptance_tests,
commands). A requirement with no claim in any status file is judged on what the code and tests show ("unverified" if
nothing claims or demonstrates it).
Focus: the end-to-end pathway on the real configuration (observation -> prediction -> action -> consequence -> internal reward -> credit -> neural update -> changed behaviour), experiential and adapter weight updates, obstacle handling without a hardcoded recovery tree, staging validation (`cam-live validate --mode staging --real-model`: run it yourself under the GPU lock and judge every check), Discord observations entering the experience store (staging), operator requests (internal.request_operator), storage guard / retention / disk monitoring, source preservation (secret-scanned pushes: read tools/push_milestone.sh; do not push), and the documentation deliverables: check their factual claims against the code and the commands in REPRODUCE.md (with --help or offline runs only). Never start a live run or contact external services.

Verify at the freeze commit a5ab772 (check it out read-only in a scratch copy if HEAD moves: `git worktree` is not
allowed — use `git archive a5ab772 | tar -x -C <scratch>` and run from there with PYTHONPATH pointing at that copy).
Record `"commit": "a5ab7720f169c1bc23cc442be96a31310dfa29eb"` in every verdict. Real-model checks need the GPU lock (`cam_live.nn.gpu.gpu_lock()`,
<= 15 min per hold; an evaluation queue alternates on it).

Outputs (only these paths): docs/verification/G2_integration.md (inspected / executed, defects with file:line and a reproduction
command, per requirement the basis), docs/verification/verdicts_g2integration.json (`{id: {"status": "verified"|"partial"|
"failed"|"unverified", "by": "G2-integration", "commit": "a5ab7720f169c1bc23cc442be96a31310dfa29eb", "supersedes": ["all"], "notes": "...",
"evidence": [...]}}`), docs/verification/repro/g2integration/**. Commit prefix `cam live [G2-integration]`. `partial` / `failed`
must name exactly what fails. Deadline ~4 h. Return value (<= 300 words): counts per verdict, defects found, what you could
not check.
