# REHAB-C-VERIFY — claim 1: is mech's "Level 6" advantage learned mechanism statistics or the goal parse + planner?

REHAB-C claim (results/cam_rehab/C/REPORT.md, "Level 6 at research scale"): on recurring and delayed, `mech` /
`mech_gated` beat their own reset statistics (`mech_reset` = param_init) AND the kNN memory-only control with paired 95 %
CIs excluding 0, i.e. "learned state causally improves verified returns beyond memory-only retrieval".

## Design (registered before any control arm ran)

`experiments/CAM-REHAB-VC1/{manifest.json,MANIFEST.md}`, registry `experiments/CAM-REHAB-VC/REGISTRY.jsonl` (registered
05:50Z, manifest sha256 b75d24e4…; completed 06:26Z; one recorded scheduling deviation). Follow-up
`experiments/CAM-REHAB-VC3` registered AFTER VC1 was read (exploratory). Code: `code/REHAB-C-VERIFY/vc_agents.py`,
`vc1_run.py`, `vc3_run.py`, `vc_analyze.py`, `vc3_analyze.py` (own code; REHAB-C's agents and evaluator are imported
read-only as the system under test; none of REHAB-C's analysis code is used). Results:
`results/cam_rehab/VERIFY-C/CAM-REHAB-VC{1,3}/…/result.json`, tables `results/cam_rehab/VERIFY-C/TABLES_VC.md`.

- What mech's `mech_reset` is [CODE cam_rehab/C/rehab_c/mechagent.py:118-137 @ 2a3849285]: the planner with
  MechLearner at its initial, not-ready state predicts zero change with noise 1e-3 for every candidate, so U is
  (numerically almost) constant and the alpha = 4 tilt of the uniform prior is uniform: mech_reset is a random policy.
  "mech > mech_reset" therefore means "planner + any informative model > random".
- The kNN control (REHAB-A `RetrievalAgent`) learns a value over (obs, action, goal) from verified success + new
  [CODE camrehab/agents.py:87-116, 253-263]; mech instead hard-codes the evaluator's success predicate
  dir * (s_j - tau) >= 0 and discount 0.9 [CODE mechagent.py:119-137; camrehab/envs.py:94-99].
- Matched controls = MechAgent itself (same goal parse, scorer, particles, uniform prior, alpha 4, exploration channel,
  betting bookkeeping; `condition` stays "mech") with ONLY the world model swapped: `pknn` memory-only kNN transition
  store (no fitted parameters; REHAB-A's kernel constants k 16, h 0.6), `pknnh` the same keyed also by the previous
  observed change (the router's evidence), `pridge` one global linear ridge (lambda 0.1, no versions / parents /
  change detection). Hyperparameters fixed a priori, never tuned. Their param_init policy equals mech_reset bitwise
  (20/20 cells on recurring and delayed).
- 20 fresh seeds 100-119 (families 40-59, sealed bases never used by REHAB-C), 120 learning episodes, one evaluation
  on 48 sealed episodes per policy; every arm of a seed sees the same learning stream generator and the same sealed
  evaluation episodes (sealed hash checked per pair: 0 mismatches).
- Instrument fidelity (before registration): REHAB-C cells recurring/mech/5, delayed/mech/5, recurring/retrieval/5 rerun
  through this runner reproduce REHAB-C's last-checkpoint evaluation bitwise, 3/3
  (`results/cam_rehab/VERIFY-C/FIDELITY/fidelity_report.json`).

## Results [EMP-ours, CAM-REHAB-VC1, n = 20 fresh seeds, Δ normalised return, 95 % t-interval, sign-flip p]

| contrast | recurring | delayed | REHAB-C (seeds 0-19) |
|---|---|---|---|
| P1 mech - kNN value retrieval | **+0.25 [+0.13, +0.37]** p 0.0003 | **+0.40 [+0.23, +0.57]** p < 1e-4 | +0.18 [+0.04, +0.32] / +0.31 [+0.22, +0.41] |
| P2 mech - mech_reset | **+0.25 [+0.12, +0.38]** p 0.0009 | **+0.34 [+0.21, +0.47]** p < 1e-4 | +0.34 [+0.20, +0.48] / +0.41 [+0.25, +0.57] |
| P3 pknn (memory-only, same planner) - kNN value retrieval | +0.01 [-0.09, +0.11] p 0.86 | **+0.24 [+0.04, +0.44]** p 0.013 | — |
| P4 mech - pknn | **+0.24 [+0.12, +0.37]** p 0.0004 | **+0.16 [+0.08, +0.25]** p 0.0002 | — |
| S1 pridge (global linear ridge, same planner) - retrieval | -0.00 [-0.11, +0.10] | **+0.39 [+0.21, +0.58]** p 0.0001 | — |
| S2 mech - pridge | **+0.26 [+0.15, +0.36]** | **+0.01 [-0.06, +0.08]** p 0.77 | — |
| S3 pknnh - retrieval | +0.07 [-0.03, +0.16] | +0.15 [-0.04, +0.34] | — |
| S4 mech - pknnh | +0.19 [+0.09, +0.28] | +0.25 [+0.16, +0.35] | — |
| pknn - pknn(param_init) (REHAB-C Level-6 "vs initial state") | +0.00 [-0.07, +0.08] | **+0.17 [+0.09, +0.26]** | — |
| pridge - pridge(param_init) | -0.01 [-0.09, +0.07] | **+0.33 [+0.17, +0.48]** | — |
| mech_gated executed - retrieval / - reset | +0.18 [+0.07, +0.29] / +0.16 [+0.07, +0.25] | +0.02 [-0.16, +0.19] / +0.00 [-0.00, +0.01] | rec +0.12 [-0.02, +0.25] / +0.25 [+0.15, +0.35]; del -0.07 [-0.23, +0.10] / +0.00 |
| mech_gated full authority - retrieval / - reset | +0.19 [+0.10, +0.29] / +0.17 [+0.06, +0.29] | +0.38 [+0.20, +0.56] / +0.36 [+0.26, +0.47] | rec +0.21 [+0.06, +0.36] / +0.34 [+0.20, +0.49]; del +0.34 [+0.25, +0.42] / +0.41 [+0.26, +0.55] |

Raw discounted return gives the same signs and significance for every contrast above (TABLES_VC.md).
Registered decision rule: recurring **SUPPORTED** (P1 > 0, P4 > 0, P3 includes 0); delayed **BOTH CONTRIBUTE**
(P3 > 0, P4 > 0; share of mech's advantage over kNN value retrieval reproduced by the memory-only planner P3/P1 =
0.59 [0.26, 0.80], paired bootstrap).

Follow-up CAM-REHAB-VC3 (registered after VC1 was read; exploratory): recency-window controls (newest 150 transitions,
~one learning block) in the same planner, recurring [EMP-ours, n = 20]:

| arm | regime-mean | r0 (older regime) | r1 (regime of the last learning block) |
|---|---|---|---|
| mech | +0.31 [+0.21, +0.41] | +0.18 [+0.04, +0.32] | +0.44 [+0.31, +0.57] |
| pridgew (ridge, window) | +0.16 [+0.05, +0.26] | -0.20 [-0.33, -0.08] | +0.52 [+0.38, +0.65] |
| pknnw (kNN, window) | +0.08 [-0.01, +0.18] | -0.09 [-0.26, +0.07] | +0.26 [+0.15, +0.36] |
| mech - pridgew | +0.16 [+0.06, +0.26] | +0.39 [+0.25, +0.53] | -0.08 [-0.18, +0.03] |

Optional markov phase (stationary REHAB-A task, where REHAB-C did not run mech because C0 failed; not part of the
decision rule) [EMP-ours, n = 20]: mech - kNN value retrieval **-0.16 [-0.24, -0.07]** (retrieval +0.72 vs mech
+0.56 normalised); mech - pridge +0.09 [-0.00, +0.17]; mech - mech_reset +0.56 [+0.45, +0.68].

## Verdict: REPRODUCED-WITH-NARROWER-SCOPE

1. The numbers replicate on 20 fresh seeds [EMP-ours]: mech beats mech_reset and kNN value retrieval on recurring and
   delayed with CIs excluding 0 (P1, P2); executed mech_gated now also passes on recurring (+0.18 / +0.16) and, as in
   REHAB-C, never acts on delayed (authority not granted; only its full-authority counterfactual passes).
2. The Level-6 criterion as REHAB-C operationalised it does not isolate learned mechanism statistics [EMP-ours]:
   its "initial state" is a random policy and its memory-only control lacks the hand-coded goal parse. A memory-only
   transition store (`pknn`, no fitted parameters) passes the same criterion on delayed (+0.17 vs reset, +0.24 vs kNN
   retrieval), and so does a single global linear ridge model.
3. delayed: the advantage over kNN retrieval is the goal parse + planner over ANY adequate dynamics model — a global
   linear ridge in the same planner equals mech (+0.01 [-0.06, +0.08]); MechLearner's versions / parent search / change
   detection add nothing measurable there; the memory-only kNN store already recovers 59 % [26, 80] % and its remaining
   deficit is a function-approximation deficit (pknn < pridge), not a "statistics vs memory" effect.
4. recurring: here the goal-parse planner with regime-pooling models gains nothing over kNN retrieval (pknn +0.01,
   pridge -0.00, pknnh +0.07), and mech's +0.25 comes from handling the two silent regimes. VC3 shows the location:
   in the most recent regime a windowed linear model matches mech (r1: -0.08 [-0.18, +0.03]); mech's whole advantage
   is in the OLDER regime (r0: +0.39 [+0.25, +0.53] over pridgew), i.e. re-using stored mechanism versions with
   in-episode routing — learned (versioned) statistics, as REHAB-C claims, but only in combination with the goal parse.
5. Generality: on markov (stationary, REHAB-A's informative task) the same mech planner LOSES to kNN value retrieval
   (-0.16 [-0.24, -0.07]), so "mech beats memory-only retrieval" is task-specific, not a property of the architecture.

Correct statement (proposed): "A hand-coded goal-to-reward parse plus a particle planner over a learned dynamics model
beats outcome-value kNN retrieval on recurring and delayed (fresh seeds, +0.25 / +0.40). On delayed any learned
dynamics model suffices (global linear ridge = mech); on recurring the gain requires MechLearner's versioned,
re-activated statistics (all of it in the older regime). Neither result shows neural / parametric CAM learning, and
on markov the same planner loses to kNN retrieval."

Scope / limits: research-scale controlled tasks; 20 seeds per task; one learning length (120 episodes); one window
length in VC3 (post-hoc); no arm that learns the goal semantics from outcomes was run (REHAB-C's Q-REHABC-2 asks for it);
in-process learners behind a pickle round-trip (fidelity verified bitwise on 3 REHAB-C cells).
