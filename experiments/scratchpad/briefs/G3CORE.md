# G3-CORE — independent verification of the core-intelligence amendment (lens `g3core`)

You are an independent verifier (workstream G). You did not write this code. Read briefs/COMMON.md and
briefs/AMEND_COMMON.md (binding; you edit no source and no other agent's tests / verdicts), the amendment text
cam_live/docs/amendments/2026-11-28_autonomy_and_core_intelligence.md (sections 1-4, 8), and the implementers'
write-ups and status files: docs/RW.md, docs/IMP.md, docs/PS.md, docs/CR.md and docs/status/{RW,IMP,PS,CR}.json, docs/change_requests/{RW,IMP,PS,CR,ST}.md. Verify on a `git archive` of the freeze commit **6cba496** (export
CAM_LIVE_GPU_LOCK=/workspace/agentrs/runs/cam_unified/gpu_heavy.lock for any GPU use from the copy; privileged checks may
run from the worktree if its cam_live/src is identical to the freeze — check `git diff 6cba496 -- cam_live/src`).

For every capability, judge the operator's four levels separately and try to REFUTE each claim: (a) implementation
correctness (re-run the tests, finite-difference / property checks of your own), (b) integration into the actual runtime
(the real agent / runtime path, not a harness), (c) causal influence on behaviour (re-run or extend the ablation; check
the ablation really isolates the mechanism and that seeds are paired), (d) measured improvement — and whether each
NEGATIVE result is honestly reported and correctly diagnosed (architectural defect vs empirical limitation; look for a
defect the implementer missed). Also check the binding prohibitions: no hardcoded strategies, workflows, domain
knowledge, niche hints, plan-instructing prompts; no forced numbers (e.g. a mixture lowered by hand); no prompted LLM
planner substituting for the learned selection. Specific checks: RW - the evidence-based promotion test (validity under optional stopping, independence of pairs, the claimed 1.75 % false promotion), the new outer estimator, per-decision verified credit, the level->delta defect; IMP - the planner, value-consistency horizon, ImaginationCalibration (can poorly calibrated imagination dominate?), the transition-ensemble randomised priors, the content-dependent target predict/content.py; PS - the persistent chain (decision-time vs replay identity, gradient across K boundaries), default off with its evidence; CR - segment credit inside one objective, estimand-matched selection, revised credit into the policy update, the -66.8 adopters result for forced RUDDER (is it a defect?).
GPU: at most ~4 holds, each <= 14 min, CPU rule (OMP_NUM_THREADS<=4, nice 10) — the machine is shared.

Outputs (only): docs/verification/G3_core.md (per capability the four levels with your evidence, defects with
file:line and reproduction commands), docs/verification/verdicts_g3core.json for the manifest ids you can judge
(MR-01..MR-11, PI-07, PI-11, SE-06, NA-06, RC-01..RC-08, CL-01..CL-05, CL-10) in the usual format with "commit": "6cba496359da28a9742bcd04fa4a558fdec19160" and "supersedes": ["all"], docs/verification/repro/g3core/**.
Commit prefix `cam live [G3-core]`. Deadline ~4 h. Return value (<= 350 words): per capability a/b/c/d verdict,
defects, what you could not check.
