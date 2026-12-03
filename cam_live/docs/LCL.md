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

**Frozen Ornith with its own earlier records** (CAM Reuse's stronger in-context baseline; digest block
`past_objectives`, 6000 chars: every earlier objective's executed actions with the environment's responses and its
independently verified result; held-out world 0, code 9e4270372): trained weights + records (EH) 5 / 8 vs frozen
Ornith + records (AH) 3 / 8, return 0.431 vs 0.236 (+0.195 [0.066, 0.304], p 0.039); vs pre-learning weights + records
(FH) +0.258 [0.192, 0.325], p 0.008 (progress actions +0.198, p 0.016). Without records the trained weights' margin
over frozen Ornith *with* records is +0.108 [-0.023, 0.214] (p 0.156): in-context history closes about half the gap,
and history and acquired weights add (E 0.344 -> EH 0.431). One world; seed noise is large (CAM Reuse: 15 / 32 vs
21 / 32 for one frozen arm). Evidence `heldout_hist_*_w0.md`.

**Correction (2026-12-03).** The "trained weights" of every ServiceLab held-out arm above (E, EH; also the weights-only
5 / 8 vs 0 / 8 and return 0.152 -> 0.344 comparisons derived from them) were the weights after the FIRST of the 8
learning objectives, not after all 8: agent checkpoints are immutable and `eval/servicelab.py cmd_run` saved every
objective to the same path inside `contextlib.suppress(Exception)`, so every later save failed silently
(`runs/cam_live/sl/main/w0/learn_L`: 8 objectives over 81 min, `agent_checkpoint` written 7 min after the start).
The comparisons are real but measure ~1 objective of learning; what 8 objectives of learning give held out is not
measured. Fixed on feat/cam-live 7d96c6adf (found by the multiscale workstream); the held-out runs have not been
repeated.

## Targeted integrations (2026-11-30, second directive)

One tilt of the base distribution (Ornith's pooled prior, LA's calibrated residual) carries every learned component:

    log pi(a) = log p_base(a) + s(a) [alpha (U - E_w U) + beta_p (A_plan - E_w A_plan)] / sigma
                              + s(a) beta_r (l(a) - E_w l)                                   (predict.lcl.lcl_policies)

s: support weights (Ornith's raw prior + CAM's verified record), w: base mass on the support. Each coefficient is
its maximum x its own betting-test level x the reliability below; probes execute `learned` (alpha_max), `plan`
(+ beta_p max) and `reward` (+ beta_r max) in equal shares, so every test collects evidence and none starves.
Tests: `ordinary` (learned vs base), `plan` (plan vs learned), `reward` (reward vs learned), propensity-weighted
with the exact logged mixture mu.

* **Meta-learned intrinsic reward -> the deployed policy.** l(a) is the raw logit of the policy head that
  `reward.inner.PolicyImprovementLoss` trains on the mixed bootstrap / R_psi reward. Each LCL decision logs
  `log_pi_l`, `res_scale` (beta_r max x support) and `res_w` (centring weights); `AdaptableSubset.forward` returns
  the deployed policy softmax(log pi_L + res_scale (l - sum res_w l)) for those rows (`reward.inner.lcl_offsets`),
  so the inner update, its KL trust region and entropy, and the pooled meta-gradient (IS-weighted verified policy
  gradient through the exact unrolled inner update into psi) all act on the policy CAM executes in its `reward`
  probes. Ornith's prior, LCL's utility, support, feasibility and evidence gating are constants of that
  derivative. The verified ledger stays the only outer signal; the existing mix / validity / placebo gates stand;
  LCL's targets never see R_psi. Not claimed: the meta-gradient does not differentiate intention choice or
  Ornith's generation.
* **Imagination -> selection and intentions.** `predict.lcl.imagined_values`: the planner's transition ensemble
  (`predict_transition`, trained on observed transitions) imagines each candidate's next belief per member; LCL's
  own Q(. | O) values it (greedy over the remaining candidates, depth min(`plan_depth`, the planner's accuracy
  controller)); A_plan = max(0, gamma^k V_leaf - Q(a | O)) is only what imagination adds beyond the bootstrapped
  value (no double counting). Intentions: the imagined continuation of each intention's first action (best
  Q(a | u)) shifts its learned value, weighted by the planning evidence. Imagined values are never labels.
* **Changed mechanics.** CUSUM of the consequence head's standardised surprise (matured verified predictions);
  a persistent change sets reliability to `adapt_floor`, which multiplies alpha, beta_p, beta_r and the intention
  share, doubles the experiment rate at most, and points LCL's replay at the newest `adapt_window` decisions; it
  recovers as surprise returns to normal. Weights and retained knowledge are never reset.

Checks: `tests/predict/test_lcl_integrations.py` (deployed-policy logp exact; meta-gradient applied to psi only;
an inner update changes the deployed LCL policy; imagination reveals a preparation action; components act only
with evidence and their tests see their own targets; surprise lowers and restores influence; state round trip).
