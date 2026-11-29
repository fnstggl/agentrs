# G2-final — independent re-verification of every requirement the checker marks stale, at the final code fdab7d3

You are an independent verifier (workstream G). You did not write this code. Read briefs/COMMON.md (binding: you edit no
source and no other agent's tests or verdict files), cam_live/docs/verification/README.md, and the latest reports of the
lenses: docs/verification/G2_learn.md, G2_decision.md, G2_harness.md, G2_runtime.md, G2_integration.md (their last
rounds and their probes under repro/g2*/). The code is final at **fdab7d3033e98082bd213015063cfca6c35d8a12**; verify on
a `git archive` of that commit (export `CAM_LIVE_GPU_LOCK=/workspace/agentrs/runs/cam_unified/gpu_heavy.lock` for any
GPU use from the copy; privileged checks that need service uids to reach the code may run from the worktree, which has
no source changes beyond fdab7d3 — check with `git status --short cam_live/src`).

Requirements to re-judge (their verdicts are stale because their files changed after the verdict's commit): NA-01
PI-02 SE-01 SE-02 MR-01 MR-05 RC-01 CU-06 CU-09 CU-24 CU-34 CU-37 CU-38 LX-01 LX-02 LX-07 LX-08 LX-10 LX-12 LX-13
LX-14 LX-15 LX-16 LX-17 LX-19 LX-20 CM-01 CM-03 CM-05 CM-06 CM-07 CM-08 CM-09 CM-11 CM-12 OP-01 OP-02 OP-07 AE-04
OB-02 LX-03 CM-02 CM-04 CM-10 IN-01 OP-03. (Documentation ids IN-06, DL-02, DL-04, DL-20, IN-05, CM-13 come later,
after the documentation refresh — the master will tell you.)

For each: `git diff <its last verdict commit> fdab7d3 -- <its files>` (manifest cam_live/docs/CAM_LIVE_COMPLETION_MANIFEST.json
`files`), read the change, re-run the probes the earlier verdict rested on (and the lens's newer probes), run the
requirement's acceptance tests, and try to refute the claim given the change. Changes since the freeze 257267c are:
INT3B round 3 (fdab7d3 and parents: plan-report redaction, verifier follows signed changes of the running objective,
baseline members excluded incl. rejoiners, task-loader confusables / leetspeak / concatenation, single read of
assigned task files, program steps that do not fit the remaining limit are not started, dashboard storage level) and the
master's GPU-lock change (7265843: never created, read-only for service uids, fails closed) and 59807fc. Note probe
conflicts the implementers reported (probe_limits_program check 3 vs 4; probe_gpu_lease needs its scratch lock file
created first) — judge them yourself.

Outputs (only): docs/verification/G2_final.md, docs/verification/verdicts_g2final.json (`{id: {"status": ..., "by":
"G2-final", "commit": "fdab7d3033e98082bd213015063cfca6c35d8a12", "supersedes": ["all"], "notes": "...",
"evidence": [...]}}`), docs/verification/repro/g2final/** if you write new probes. Commit prefix `cam live [G2-final]`.
Deadline ~4 h. Return value (<= 300 words): counts per verdict, defects found, what you could not check.
