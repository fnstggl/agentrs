# CR — retrospective credit assignment (amendment item 4). Commit prefix `cam live [CR]`.
Rules: briefs/COMMON.md + briefs/AMEND_COMMON.md. Own: src/cam_live/credit/**, tests/credit/**, docs/CR.md,
docs/status/CR.json, docs/change_requests/CR.md.
Known state: KF-X15 (RUDDER mean z^2 6.61, COCOA 13.84 vs gate 3.0; learned COCOA less accurate; hindsight biased; no
variance reduction at the key decision), D's diagnostics, G2_learn.md (selection log: one unit per experiment, every
experiment lifetime trained on -> default "simple" by construction; DX docs). Investigate WHY the estimators fail
held-out selection (estimator defects vs data scarcity vs a gate that cannot pass at realistic sizes) and improve
retrospective credit: revisiting stored experiences when new outcomes arrive, revising earlier credit, and updating
weights accordingly (the hook that stored credit feeds the eligible losses exists: KF-E01). Keep scientifically justified
selection (do not force an estimator). Make the selection evidence obtainable inside a single long objective where
valid (units per experiment, held-out lifetimes / windows), and show on the integrated agent whether better credit
improves learning from delayed, uncertain consequences (ablation: simple vs selected estimator). Agent-side hooks (e.g.
how experiments are formed / reused) go to ST as an exact diff.
