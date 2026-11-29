# DX — fixes from the independent verifier G2-learn in nn/fast.py and credit/ (id DX, commit prefix `cam live [DX]`)

Read first: briefs/COMMON.md (binding rules), cam_live/docs/verification/G2_learn.md (defects G2L-1..8 with file:line and
probes in docs/verification/repro/g2learn/), docs/status/D.json, the spec sections cited by RC-08, CL-03, CL-10 in
cam_live/docs/CAM_LIVE_COMPLETION_MANIFEST.json, cam_live/docs/CAM_LIVE_ARCHITECTURE.md (credit and continual learning).
Deadline ~3 h. A fix counts only when the verifier's probe for it reports the property HOLDS and a regression test of
yours fails on the old code.

## Work
1. **CL-03 (G2L-4, G2L-5)**: the slow-step guard fails open when there are no held-out cells (8 of 61 integrated slow
   steps had no verdict) and judges only the average over providers (one provider's degradation hides behind another's
   gain). Make it fail closed (no held-out evidence -> the step is not accepted as safe: defer / hold, per the spec's
   retention rule) and judge every provider (per-provider non-degradation within its tolerance). Tests.
2. **RC-08 (G2L-6)**: credit-estimator selection never runs inside the agent: nothing outside credit/ calls
   compare_with_experiment / select; the agent's experiments are not in the credit store, each has one unit,
   holdout_experiments=False. Make the selection run in the integrated agent per the spec: on the credit side
   (ContinualLearner / credit API) add what is needed so experiments recorded by the agent reach the store and
   selection runs on held-out evidence when it exists (and is honestly reported as not run otherwise). agent.py is owned
   by INT3A: put the exact diff the agent needs into docs/change_requests/DX.md (as small as possible); do not edit
   agent.py. Test the credit side end to end with a test agent.
3. **G2L-1** count mode search reports "converged" at an absurd mode in 4 of 2625 extreme problems (nn/fast.py:318-354):
   fix convergence detection; test with the verifier's failing cases.
4. **G2L-2** store.update() accepts appended outcomes dated before their query (credit/replay.py:705 vs :727): refuse
   (or record as invalid) such outcomes; test. **G2L-3**: attribution amounts that overflow when summed drop the outcome:
   handle without silently dropping (scale / log-sum or explicit refusal recorded); test.
5. **CL-10** (unclaimed): checkpoints persist every 15.2 state item atomically and off the GPU. Check the implementation
   against the spec list; fix gaps within credit/ (checkpoint.py) if any; then claim it in D.json with tests and
   evidence. Also refresh D.json's stale "not integrated" statements (G2-learn says they are stale) honestly.

## Paths you own
src/cam_live/nn/fast.py (only this file in nn/), src/cam_live/credit/**, tests/credit/**, new tests/nn/test_dx_*.py,
docs/status/D.json (and A.json only for the fast.py claim if one exists), new docs/DX.md, docs/change_requests/DX.md.
Other agents own agent.py / predict / reward (INT3A), runtime / validation (INT3B), harness (HX). Never contact external
services. GPU only inside gpu_lock(), <= 15 min per hold.

Before finishing: tests/credit and tests/nn (default marks) pass; JUnit docs/evidence/test_results/DX_fix.xml; status
files; return value per COMMON.md (<= 400 words) including the exact agent.py change request.
