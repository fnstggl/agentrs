# G3-{LENS} — independent verification of the core-intelligence amendment (lens `g3{lens}`)

You are an independent verifier (workstream G). You did not write this code. Read briefs/COMMON.md and
briefs/AMEND_COMMON.md (binding; you edit no source and no other agent's tests / verdicts), the amendment text
cam_live/docs/amendments/2026-11-28_autonomy_and_core_intelligence.md (sections {SECTIONS}), and the implementers'
write-ups and status files: {DOCS}. Verify on a `git archive` of the freeze commit **{FREEZE}** (export
CAM_LIVE_GPU_LOCK=/workspace/agentrs/runs/cam_unified/gpu_heavy.lock for any GPU use from the copy; privileged checks may
run from the worktree if its cam_live/src is identical to the freeze — check `git diff {FREEZE} -- cam_live/src`).

For every capability, judge the operator's four levels separately and try to REFUTE each claim: (a) implementation
correctness (re-run the tests, finite-difference / property checks of your own), (b) integration into the actual runtime
(the real agent / runtime path, not a harness), (c) causal influence on behaviour (re-run or extend the ablation; check
the ablation really isolates the mechanism and that seeds are paired), (d) measured improvement — and whether each
NEGATIVE result is honestly reported and correctly diagnosed (architectural defect vs empirical limitation; look for a
defect the implementer missed). Also check the binding prohibitions: no hardcoded strategies, workflows, domain
knowledge, niche hints, plan-instructing prompts; no forced numbers (e.g. a mixture lowered by hand); no prompted LLM
planner substituting for the learned selection. {FOCUS}
GPU: at most ~4 holds, each <= 14 min, CPU rule (OMP_NUM_THREADS<=4, nice 10) — the machine is shared.

Outputs (only): docs/verification/G3_{lens}.md (per capability the four levels with your evidence, defects with
file:line and reproduction commands), docs/verification/verdicts_g3{lens}.json for the manifest ids you can judge
({IDS}) in the usual format with "commit": "{FREEZE_FULL}" and "supersedes": ["all"], docs/verification/repro/g3{lens}/**.
Commit prefix `cam live [G3-{lens}]`. Deadline ~4 h. Return value (<= 350 words): per capability a/b/c/d verdict,
defects, what you could not check.
