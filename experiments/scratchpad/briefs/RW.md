# RW — genuinely learned rewards (amendment item 1). Commit prefix `cam live [RW]`.
Rules: briefs/COMMON.md + briefs/AMEND_COMMON.md. Own: src/cam_live/reward/** EXCEPT reward/selfgoals.py (SG's),
tests/reward/** (except selfgoals tests), docs/RW.md, docs/status/RW.json, docs/change_requests/RW.md.
Known state: docs/C/LRN_S5.md, docs/INT3A.md (item 6: promotion test needs ~3,400 held-out groups if R_psi is only as good
as the bootstrap; 4-6 per decision), G2_decision.md (0 of 98 meta-updates applied on the real configuration: too few
independent outcomes, ESS floor), KF-X06. Investigate and resolve the causes the operator lists: scarcity of
independently verified outcome groups, dependence on completed objective lifetimes (what is the unit of independence and
can a single long objective supply many valid units — e.g. time-separated episodes / randomised experiment units /
outcome windows — without violating the estimator's assumptions?), meta-gradient effectiveness at realistic evidence
rates, the promotion / bootstrap transition criteria (an empirically grounded test of usefulness, e.g. prospective
held-out prediction of verified outcomes or off-policy value comparison with valid uncertainty — not a forced mix),
and whether learned rewards change later behaviour. Demonstrate the pathway experience -> meta-update -> promoted /
weighted R_psi -> changed live policy update -> changed decisions, on the full-size agent in one extended objective
(real model, a long staging objective), with an ablation (learned reward frozen at init) and an honest report.
