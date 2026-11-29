# G3-ACT — independent verification of the core-intelligence amendment (lens `g3act`)

You are an independent verifier (workstream G). You did not write this code. Read briefs/COMMON.md and
briefs/AMEND_COMMON.md (binding; you edit no source and no other agent's tests / verdicts), the amendment text
cam_live/docs/amendments/2026-11-28_autonomy_and_core_intelligence.md (sections 5-7, 8, OPERATIONAL AUTONOMY), and the implementers'
write-ups and status files: docs/ST.md, docs/SG.md, docs/AUTONOMY.md (docs/AU.md), docs/status/{ST,SG,AU}.json, docs/change_requests/{ST,SG,AU}.md, docs/evidence/live/planning_20261128/. Verify on a `git archive` of the freeze commit **6cba496** (export
CAM_LIVE_GPU_LOCK=/workspace/agentrs/runs/cam_unified/gpu_heavy.lock for any GPU use from the copy; privileged checks may
run from the worktree if its cam_live/src is identical to the freeze — check `git diff 6cba496 -- cam_live/src`).

For every capability, judge the operator's four levels separately and try to REFUTE each claim: (a) implementation
correctness (re-run the tests, finite-difference / property checks of your own), (b) integration into the actual runtime
(the real agent / runtime path, not a harness), (c) causal influence on behaviour (re-run or extend the ablation; check
the ablation really isolates the mechanism and that seeds are paired), (d) measured improvement — and whether each
NEGATIVE result is honestly reported and correctly diagnosed (architectural defect vs empirical limitation; look for a
defect the implementer missed). Also check the binding prohibitions: no hardcoded strategies, workflows, domain
knowledge, niche hints, plan-instructing prompts; no forced numbers (e.g. a mixture lowered by hand); no prompted LLM
planner substituting for the learned selection. Specific checks: ST - the hotfix (only authorized tools offered, no wildcard values, no truncation), OWN RECORDS / expected / proposal learning / realised information value (is IV computed correctly; is it generic; why ~0 on the real model), the claim that nothing hardcodes a workflow or prompts a plan (read every prompt string in agent.py and predict/candidates.py); SG - skill induction / validation / applicability / composition / refinement on the real browser stack, the learned TransferEstimator, the goal-free ablation; AU - standing authorization profile (what runs without approval, what keeps approval: irreversible, new permissions, money, sensitive data, messages to people), sandbox network with declared hosts, credentials bound / expiring / generated, account and verification request kinds — try to make a routine-profile record authorize something consequential, and confirm the hard constraints still hold.
GPU: at most ~4 holds, each <= 14 min, CPU rule (OMP_NUM_THREADS<=4, nice 10) — the machine is shared.

Outputs (only): docs/verification/G3_act.md (per capability the four levels with your evidence, defects with
file:line and reproduction commands), docs/verification/verdicts_g3act.json for the manifest ids you can judge
(AE-02, AE-03, AE-04, AE-08, CU-19, CU-22, CU-30, CU-33, LX-04, LX-05, LX-06, OB-01..OB-04, OP-06, plus the autonomy items IH-08, CU-25, CU-37 as changed by AU) in the usual format with "commit": "6cba496359da28a9742bcd04fa4a558fdec19160" and "supersedes": ["all"], docs/verification/repro/g3act/**.
Commit prefix `cam live [G3-act]`. Deadline ~4 h. Return value (<= 350 words): per capability a/b/c/d verdict,
defects, what you could not check.
