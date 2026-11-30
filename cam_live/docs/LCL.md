# LCL — LC's learning cycle in the live agent (directive 2026-11-30)

Code: `src/cam_live/predict/lcl.py` (heads, provider `lcl`, evidence, selection maths), `src/cam_live/lcl_agent.py`
(the agent's side), hooks in `agent.py` (propose / evaluate / select / learn / checkpoint state),
`credit/learner.py:run_providers`, `runtime/loop.py` (verifiable queries go to the verifier); environment
`eval/servicelab.py` (family SL); experiment driver `scripts/sl_accept.sh`, report `scripts/sl_report.py`; tests
`tests/predict/test_lcl.py`. Configuration section `lcl` (`enabled`, rule `agent.selection_rule: lcl`).

## What it does (one shared acquired understanding)

All heads read the decision latent z_t(a, g) = DecisionTrunk(b_t, e(a), e(g)) + CandidateAttention(e(a), H_t) of the
existing 52.7 M experiential network (no new network; CandidateAttention is part of the experiential group):

| head | predicts | trained on |
|---|---|---|
| `lcl_verified` | P(the action yields an independently verified change) — goal-free | every matured executed decision (verified positives and verified negatives; pending is no label) |
| `lcl_value` | Q(h, a, g): discounted probability that goal g is verifiably achieved | n-step targets (n = 3) over executed trajectories, bootstrapped (no gradient) from the online network; g = the objective (its verified reward) or, by hindsight, an intermediate outcome verified later in the trajectory |
| `lcl_intent` | I(h, u \| O): the verified objective return that followed achieving u | trajectories in which u was achieved (outcomes never achieved get no label) |

Provider `lcl` (frequent timescale, the continual learner's own optimizers, clipping and log) recomputes z from the
stored windows, so gradients reach the core, trunk, encoders and attention. Mechanism-relevant replay (current and
previous objective, 60 %) is mixed with retention replay. `ContinualLearner.run_providers` adds
`steps_per_decision` steps after every decision (EU's refresh recipe) besides the learner's own frequent updates.

**Verified intermediate outcomes.** Environments attach `OutcomeQuery`s with category `verifiable` to actions that
attempt an independently checkable change; the runtime asks the independent verifier (signed). ServiceLab: a
component's health check; live Discord: "a person in the server responded to a message CAM posted" (6 h),
"a person joined the server through an invite CAM created" (24 h), answered by the membership verifier with its own
credential. Activity, novelty, tool success and self-reports are never outcomes.

## Ordinary policy, experiments, authority

Rule `lcl` takes the base rule's distribution pi_base (`calibrated_residual`: Ornith's prior pooled over operation
classes, LA's calibrated residual) and tilts it by the learned utility

    U(a) = Q(a | O) + sum_u w(u) Q(a | u) + P_verified(a),   u over CAM's repertoire not yet achieved in the objective
    pi_ord ~ pi_base exp(alpha (U - E_base U) / sigma)       sigma: historical scale of realised rewards

Each decision is ordinary, a *probe* (pi_L = the same tilt at alpha_max: bounded policy-level experimentation with
the policy that will act) or an *experiment* (LC's experimental policy: an untrusted ensemble sample of U, the
verified head and the ensemble's disagreement, mixed with pi_base). The logged behaviour probability is the exact
mixture mu = e pi_X + r pi_L + (1 - e - r) pi_ord (after the floor).

Separate anytime-valid betting tests (LA's `BettingTest`), each fed only the evidence of its own policy:
consequence prediction (prequential log loss of `lcl_verified` vs a base-rate forecaster), experimental policy vs
pi_base, **ordinary learned policy pi_L vs pi_base** with x = (pi_L(a) - pi_base(a)) / mu(a) r / B (unbiased for
(V_L - V_base) / B, |x| <= 1), learned intention selection vs no intention. alpha = alpha_max x level(ordinary):
evidence earned by experiments never confers ordinary authority; probes break the starvation loop. External
permissions, spending limits, platform rules and containment are enforced elsewhere and are unaffected.

**Learned intentions → generation.** Each decision CAM scores its repertoire with `lcl_intent`, samples an intention
from (1 - lam) delta_none + lam q_learned (lam = max(intent_probe, level(intention))), holds it for 4 decisions or
until achieved, weights it in U and gives it to Ornith's proposer as a data line of the digest
(`[intention] CAM's current intention, chosen by its learned values: ...`).

## State, checkpoints, transfer

Heads are registered at build (before any load): checkpoints carry them; older checkpoints load with them fresh.
The non-neural state (evidence, reward scale, repertoire, pending decisions, intention) is agent state `lcl`:
carried in lifetime mode (pending decisions / intention / objective list emptied), reset in weights mode.

## Results (ServiceLab, live Ornith, the real runtime; `docs/evidence/LCL/`)

Learning phase, world 0, 8 matched objectives from m73.6 (code cc594b87): learning CAM 6 / 8 achieved, return 0.376;
identical network without persistent updates 1 / 8, 0.173 (+0.203 [0.104, 0.296], p 0.016); frozen Ornith acting
directly 3 / 8, 0.321. Learned utility's within-decision ranking of goal-relevant actions 0.85 (0.52 -> 0.95 after one
objective) vs 0.40; ordinary authority earned in-run 0 -> 2.9. Final architecture (L2, code 4c5412e7): 6 / 8,
return 0.393, authority 0 -> 4.0, ranking 0.86.

**Held-out transfer through the weights alone** (unfamiliar features, same mechanics; learning, experiments and
probes off; non-neural state reset; code e66b87cb): trained weights 5 / 8 achieved vs the same agent's pre-learning
weights 0 / 8; return 0.344 vs 0.152 (+0.192 [0.069, 0.307], p 0.023); ordinary progress-action rate 0.268 vs 0.172
(+0.097 [0.038, 0.161], p 0.062); learned ranking 0.78 vs 0.41, executed policy 0.79 vs 0.64; vs frozen Ornith
+0.167 [0.071, 0.275] (p 0.031).

**Other mechanics** (world 1, 4 objectives): no transfer (return 0.194 vs 0.189, ranking 0.56 vs 0.56); the trained
weights inspect less but carry world-0 variant / prerequisite knowledge that is wrong there. Cross-domain
generalisation is not established.

Defects found by the experiment and fixed before the held-out runs: base pool ignored the backbone's sample votes;
the plain betting test froze at an early model's losses (restart mixture); at full authority the trained values
extrapolated outside the behaviour support (repeated no-op installs) - support from the backbone's raw prior
(-20 / -10 nats) plus the agent's own verified record.

**Learned intelligence in intentions and generation** (`scripts/lcl_generation_probe.py`, evidence
`generation_probe_w0.json`): 11 identical situations, same seeds, trained vs pre-learning weights. The trained
intention head values the outcomes (tls certificate 0.25, database 0.17-0.20; untrained flat 0.12) and chose a
different intention where there was a choice (tls certificate, a prerequisite of most components, vs database);
Ornith's generated actions followed it (first proposal install tls self-signed vs managed); choices differed in 7 / 11,
progress choices 6 vs 2. Caveat: after the first situation of a seed the agent's own history differs between arms.
