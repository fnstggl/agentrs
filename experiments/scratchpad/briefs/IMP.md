# IMP — predictive imagination and multistep planning (amendment item 2). Commit prefix `cam live [IMP]`.
Rules: briefs/COMMON.md + briefs/AMEND_COMMON.md. Own: src/cam_live/predict/** EXCEPT predict/candidates.py (ST's),
tests/predict/**, docs/IMP.md, docs/status/IMP.json, docs/change_requests/IMP.md.
Known state: agent.py ~1734 calls LatentPlanner.plan and only records imagined_value_* in extras ("no rule selects on
them"); KF-X10: the planning horizon never exceeds 1 step (only up to the horizon measured accurate); G2_decision.md.
Complete imagination in decision-making: multi-step rollouts of candidate sequences in the learned latent world model
(transition + value heads), comparison of alternative approaches, information value of experiments, selection on
expected long-term value AND uncertainty; calibration gating so that unsupported / poorly calibrated imagined values
cannot dominate (weight learned from verified outcomes, like the SelectionCalibration of thompson_policy; horizon grows
only as measured accuracy supports it). Show (ablation: imagination weight 0 vs learned) that imagined consequences
causally change actual decisions on the real runtime path, and measure whether decisions improve (debug diagnostics +
full-size evidence). The agent-side change (calling it in the decision, passing imagined values to the selection rule)
goes to ST as an exact diff.
