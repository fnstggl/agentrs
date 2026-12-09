# REHAB-C-VERIFY — claims 2 and 3: CAM-type learners vs initial parameters and kNN; authority withheld by the gate

Independent re-derivation from REHAB-C's raw files: `code/REHAB-C-VERIFY/rederive_c1.py` (own parsing and statistics;
does not import analyze_c1 / make_report / ckit / camrehab.metrics), output `results/cam_rehab/VERIFY-C/rederive_c1.json`
(snapshot 05:51Z; DONE cells only: markov / recurring / delayed n = 20 for cam_live, cam_frozen, retrieval, rex, mech,
mech_gated; rehab n = 6-7), log `code/REHAB-C-VERIFY/logs/rederive_c1.log`. Fresh-seed test of the borderline case:
`experiments/CAM-REHAB-VC2` (registered before running), REX-CAM on seeds 100-119 paired with VC1's retrieval cells.

Checks made on every pair: both cells have the same sealed hash and identical per-regime reference returns (random,
depth-2 oracle) — 0 mismatches over all contrasts; last checkpoint = 120 learning episodes; normalisation re-done three
ways (REHAB-C's mean over regimes of per-regime norm_return; pooled (Σ return - Σ random) / (Σ oracle - Σ random);
raw-return difference divided by the across-seed mean oracle-random gap, which removes per-seed normalisation
inflation, the REHAB-VERIFY A2 issue).

## Claim 2 — verdict: REPRODUCED-WITH-NARROWER-SCOPE

| contrast (markov unless stated, n = 20) | REHAB-C | reviewer, REHAB-C's metric | task-level normalisation | raw return |
|---|---|---|---|---|
| cam_live executed (ordinary) - cam_live param_init | +0.42 [+0.29, +0.55] | +0.42 [+0.29, +0.55], p < 1e-4 | +0.46 [+0.30, +0.61] | +0.133 [+0.089, +0.177] |
| cam_live full authority - param_init | +0.47 [+0.34, +0.60] | +0.47 [+0.34, +0.60] | +0.49 [+0.34, +0.64] | +0.141 [+0.098, +0.185] |
| kNN retrieval - cam_live executed | +0.21 [+0.10, +0.31] | +0.21 [+0.10, +0.31], p 0.0001 | +0.18 [+0.09, +0.26] | +0.052 [+0.027, +0.077] |
| cam_live full authority - kNN retrieval | -0.15 [-0.26, -0.04] | -0.15 [-0.26, -0.04] | -0.15 [-0.24, -0.06] | -0.044 [-0.069, -0.018] |

Every number reproduces to the printed precision [EMP-ours]; per-seed normalisation does not inflate them (task-level
normalisation within 0.04). Pairing is correct (same sealed episodes per seed, CRN action streams).

Which policy: "ordinary" is the EXECUTED policy (tilt of the kNN context prior by U at the alpha the betting test
grants); "learned" is the full-authority counterfactual pi_L (never executed). Their relation depends on the end-of-run
alpha [EMP-ours, from diag.lcl.alpha]: on markov cam_live ends at full authority (alpha 4) in 8/20 seeds and at 0 in 4/20;
on recurring and delayed alpha ends at 0 in 19/20 and 18/20 seeds, so the executed policy gives the same evaluation return as the param_init policy
in 19/20 seeds there and "parametric knowledge vs initial state (executed)" is ~0 by construction (+0.00 / +0.04), not
because the parameters learned nothing (full authority: recurring +0.11 [-0.00, +0.21], raw +0.024 [+0.009, +0.038]).

Narrowing 1 — the verdict "no CAM-type learner beats both" is metric-sensitive at REHAB-C's seeds [EMP-ours]:
REX-CAM full-authority policy on delayed: vs readouts reset +0.088 [-0.001, +0.178] (p 0.054) and vs kNN +0.119
[+0.003, +0.234] in normalised return (fails by 0.001), but +0.026 [+0.007, +0.045] (p 0.009) and +0.031 [+0.001, +0.061]
(p 0.044) in raw return (passes). Likewise recurring cam_live full authority vs init fails in normalised return
(+0.11 [-0.00, +0.21]) and passes in raw return (+0.024 [+0.009, +0.038]) — but fails vs kNN either way.

Narrowing 1 resolved on fresh seeds [EMP-ours, CAM-REHAB-VC2, n = 20, seeds 100-119]: REX-CAM passes Level 6 on no
task / policy in either metric — delayed full authority vs reset +0.21 [+0.07, +0.35] but vs kNN +0.11 [-0.08, +0.30]
(raw +0.009 [-0.011, +0.030]); delayed executed vs kNN -0.10 [-0.24, +0.05]; recurring executed / full authority vs
kNN -0.01 / +0.02 (n.s.); markov executed vs kNN -0.17 [-0.30, -0.05], full authority -0.06 [-0.18, +0.06]. So the
claim holds for REX-CAM on fresh seeds; the REHAB-C-seed exception was noise at the CI boundary.

Narrowing 2 — scope: rehab (the rehabilitated CAM) has n = 6-7 per task, so "rehab does not pass" is low-powered (e.g.
markov full authority vs init +0.62 [+0.33, +0.91] but vs kNN -0.09 [-0.54, +0.36]); cam_live was not rerun on fresh
seeds by this reviewer (REHAB-VERIFY's A2 rerun on fresh families 5-9 agrees in direction: retrieval >= parametric).
"Learned" contrasts are counterfactual policies, not executed behaviour.

Not part of claim 2 but relevant: the only arms that pass REHAB-C's Level 6 (mech, mech_gated) are not neural
learners, and their pass is largely the goal-parse planner (REHAB-C-VERIFY_MECH.md).

## Claim 3 — authority withheld by the betting gate: REPRODUCED (numbers), interpretation narrowed

| task | REHAB-C | reviewer (normalised; n = 20) | raw return |
|---|---|---|---|
| markov | +0.05 n.s. | +0.053 [-0.021, +0.127], p 0.18 | +0.0085 [-0.0001, +0.0171], p 0.023 |
| recurring | +0.10 [-0.01, +0.21] | +0.10 [-0.01, +0.21], p 0.039 | +0.023 [+0.009, +0.038] |
| delayed | +0.13 [+0.03, +0.24] (n = 19) | +0.12 [+0.02, +0.23] (n = 20), p 0.014 | +0.011 [-0.001, +0.022], p 0.069 |

[EMP-ours] The re-derived values match (delayed now n = 20: one more cell finished after REHAB-C's report). Why the
markov value is small: in 9/20 markov seeds the executed and full-authority policies give identical evaluation returns
(8 of them end with full authority, alpha = 4), so the withheld value is 0 there by construction; where the gate withholds
(recurring, delayed: alpha 0 in 18-19/20 seeds), the full-authority policy is better by +0.10 / +0.12 (normalised),
but the significance flips between normalised and raw return on markov and delayed. Statement supported: "the betting
gate withholds a small amount of value (<= ~0.1 normalised), mostly where it grants no authority at all"; "withholds
little" should not be read as "the gate is well calibrated" — on markov it mostly withholds nothing because it grants
everything.
