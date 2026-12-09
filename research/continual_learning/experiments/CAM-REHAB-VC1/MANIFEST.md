# CAM-REHAB-VC1 — is mech's Level-6 advantage learned mechanism statistics or the goal parse + planner? (REHAB-C-VERIFY)

Registered by REHAB-C-VERIFY (independent reviewer) before any control arm was run. Machine-readable manifest:
`manifest.json` (canonical sha256 in `../CAM-REHAB-VC/REGISTRY.jsonl`, the reviewer's own registry, appended with
`clr.evalx.registry.append_event`).

**Question.** REHAB-C's `mech` planner reads the public typed goal vector (variable j, threshold tau, direction) and
turns it into the exact success test; it scores each proposal by particle rollouts through RES-E's MechLearner world
model. The kNN value-retrieval control and every CAM-type arm must learn the goal from verified outcomes. Does the
Level-6 advantage (mech > mech_reset and mech > kNN retrieval) come from the learned mechanism statistics, or from the
goal parse + planner, which any dynamics memory could use?

**Design.** Same evaluator, schedule and sealed episodes for every arm of a seed (REHAB-C's TaskEvaluator, read-only).
Arms: `mech` (REHAB-C MechAgent, builder code), `retrieval` (REHAB-A kNN value retrieval, builder code), and three
matched controls that are MechAgent with ONLY the world model replaced (`vc_agents.py`): `pknn` (memory-only kNN
transition store on obs_t, a_t, a_{t-1}), `pknnh` (same + the previous observed change, the evidence MechLearner's
router uses), `pridge` (one global linear ridge model). Secondary: `mech_gated` (builder code). 20 fresh seeds
100-119 (families 40-59, sealed bases never used by REHAB-C), tasks recurring and delayed; optional markov.
One evaluation after 120 learning episodes, 48 sealed episodes per policy.

**Primary contrasts** (paired over seeds, 95 % t-interval + exact sign-flip p): P1 mech - retrieval, P2 mech -
mech_reset, P3 pknn - retrieval, P4 mech - pknn. **Decision rule** per task: statistics SUPPORTED iff P1 and P4 CIs
> 0; REFUTED (goal parse + planner) iff P3 CI > 0 and P4 CI includes or is below 0; BOTH iff P3 and P4 CIs > 0;
otherwise inconclusive. Reviewer priors ([HYP], frozen): delayed REFUTED (pknn ~ mech), recurring BOTH or SUPPORTED
(pooled regimes hurt pknn).

**Deviations from REHAB-C's protocol (declared).** In-process agent behind a pickle round-trip (not a spawned
process); final evaluation only. Fidelity check run before registration on REHAB-C's own cells (recurring/mech/5,
delayed/mech/5, recurring/retrieval/5): 3/3 bitwise equal final evaluations and identical training episodes.
