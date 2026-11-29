# ST — autonomous strategic invention (amendment item 5) AND integrator of agent.py. Commit prefix `cam live [ST]`.
Rules: briefs/COMMON.md + briefs/AMEND_COMMON.md. Own: src/cam_live/agent.py (sole owner; you apply the exact diffs other
agents send through the master — RW, IMP, PS, CR, SG, AU — after checking them, and report which you applied),
src/cam_live/predict/candidates.py, src/cam_live/eval/proposal_probe.py, new tests tests/integration/test_st_*.py,
docs/ST.md, docs/status/ST.json, docs/change_requests/ST.md.
Known state: in both staging rehearsals CAM wrote 0 notes in 9-30 decisions and few operator requests
(docs/evidence/INT3B/rehearsal_*; docs/INT3B.md §10-11); INT3A's S-6b fixes (docs/INT3A.md). CAM's LIVE planning run is
running now: /workspace/camlive/runs/cam_live/live/discord-100-planning-20261128T083454Z (read-only for you; inspect its records with `cam-live plan-report --run-dir <it> --out <scratch>/x.md`
and its logs, never write there) — use its actual behaviour to find architectural weaknesses. Investigate why CAM does
not research, hypothesise, plan and compose long-horizon strategies: action generation (what the backbone sees and is
asked; conditioning on the latent state / bridge; how notes, hypotheses, experiments are representable as actions),
candidate selection (does the selection ever value a note / research step: what predicts its value?), predictive
evaluation, exploration, context management (does CAM see its own notes / results across decisions?), learning
dynamics. Fix architectural causes so that research / hypotheses / experiments / plans can emerge and be sustained and
revised through the learned architecture. FORBIDDEN: hardcoded workflows ("first research, then plan"), domain
strategies, prompts that instruct a plan, a conventional prompted planner replacing the learned selection. Evidence:
real-model proposal / sequence probes and a staging run of the planning task (tasks/staging/discord_100_planning_staging.yaml,
tools/planning_rehearsal.py) before / after, with counts of notes, hypotheses, experiments, coherent multi-decision
sequences, revisions — and an ablation showing what caused the change.
