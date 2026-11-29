# LA — learning-to-action: how acquired intelligence earns influence

Owner: workstream LA. Files: `src/cam_live/predict/trust.py` (new), `predict/policy.py` (rule `calibrated_residual`),
the selection / experiment path of `agent.py` (minimal hooks), `src/cam_live/eval/workshop.py` (new controlled
environment and runner), `tests/predict/test_la_trust.py`, `tests/integration/test_la_workshop.py`.
Binding: amendments 2026-11-29b (addendum) and 2026-11-29c §2-5.

## 1. The defect

Rule `backbone_prior` adds CAM's learned score with weight max(0, LCB(b_cam)) / b_bb from a regression on *final
verified progress* only. In live attempt 4 that was 0 in every reading, so the weight was 0 in 86 / 86 decisions:
no influence without verified evidence, no evidence without influence. The `experiment_rate` path bypassed the gate
and let an uncalibrated world model pick between near-tied arms (D-G4C-1).

## 2. Mechanism (rule `calibrated_residual`, section `la`)

1. **Local predictive calibration.** Every prediction CAM registers before acting is scored when its outcome arrives
   (prediction registry, `nll`), per outcome family f (canonical metric) x operation x latent region (signs of 3
   fixed random projections of z), against a *reference* forecaster that knows the family's running level and spread
   but nothing about the candidate — the shrinkage target the rule uses when the prediction is untrusted.
   Reliability rho = posterior probability that the model is the better forecaster in a Bayes mixture with prior
   pi0 = 0.05, with the model's evidence a mixture over restart times 1, 2, 4, ... (an improving model recovers from
   its early losses). Local reliability is shrunk to its parent context (pseudo-count 8). Hierarchical-count and
   copy-last baselines are scored alongside (diagnostic only: "does the neural prediction beat counting?").
   *Bound:* under the null "the reference is the true predictive distribution", P(exists t: rho_t >= tau) <=
   pi0 (1 - tau) / ((1 - pi0) tau) per level (Ville; tested by Monte Carlo).
2. **Goal relevance, separately.** r_f = 1 for an outcome the environment declares attributed to the objective metric
   (`goal_relevant`), else 0. A level family (the objective metric after the action) counts its predicted *change*.
   Consistency with the independent verifier: Bayesian regression of each signed reading's change on the family's
   realised outcomes in the segment; until validated the KL budget is capped at kl0; contradicted -> r_f = 0.
   An accurate prediction of an irrelevant outcome gets no authority.
3. **Bounded residual policy improvement.**
   Q(a) = sum_f r_f rho_f (mu_f(a) - m_f) (the BMA predictive mean minus the shrinkage target),
   U(a) = sqrt(sum_f (r_f rho_f sd_f(a))^2), V = clip((Q - 0.5 U) / sigma_t, +-4) with sigma_t a historical scale
   of realised goal consequences (prior pseudo-observations, never the candidate set's spread),
   pi ∝ pi0 exp(alpha V) with the largest alpha <= 4 such that KL(pi || pi0) <= delta_t (bisection; KL is
   nondecreasing in alpha: dKL/dalpha = alpha Var(V), finite-difference tested).
   delta_t = kl0 (0.1) x clip(W+, 1, 10) / max(1, W-), W+- the wealths of the off-policy tests: under the null
   "learned never better than pi0", P(exists t: delta_t >= c kl0) <= 1 / c.
4. **Explicit experimental policy** (`la.experiments`, task opt-out `data_permissions.experiments = false`). On a
   budgeted share of eligible decisions: pi_X ∝ pi0 exp(alpha_X V_X), V_X one posterior sample of the *untrusted*
   (rho = 1) goal predictions, KL <= 0.5; the action is drawn from (pi_X + pi0) / 2 (exact propensities; the
   importance weights of both policies are then <= 2). Authorized candidates only: the candidate set is what the
   proposer offered from the permitted tools, and the runtime authorizes the chosen action as for any decision.
   Budget: n_exp <= rate_max n + 1 at every n (tested); rate = clip(rate_max / max(1, W-_X), 0.02, rate_max).
5. **Off-policy evidence.** x_t = (pi_T(a_t) - pi0(a_t)) / p_b(a_t) * y~_t / B_t, B_t = max_a |pi_T - pi0| / p_b
   (predictable), y~ the realised goal consequence in historical units clipped to [-1, 1]; E[x_t | past] =
   (V_T - V_0)(s_t) / B_t. Betting test supermartingales (reward.validity.BettingTest) for "better" and "worse",
   one pair for pi_L (in force) and one for pi_X (raw knowledge, experiments).
6. **Generation** (`la.digest`): the actions whose goal consequence CAM predicts reliably are given to the proposer as
   data lines through BB's `set_digest_block("cam", ...)`.

Per-decision record: `decision.diagnostics["selection"]["la"]` (pi0, pi_learned, alpha, kl, kl_budget, share_tv,
experiment, pi_experimental, Q, U, V, reliability, relevance, sigma, wealths, propensity).

## 3. Controlled environment: the workshop (family HMX)

Five stations x four recipes, hidden per-seed mechanics (station + recipe + interaction effects, Poisson units,
some combinations jam). Every run reports its units (attributed, goal-relevant, environment-reported, unverified);
the verifier signs the objective metric (total units) only every `audit_every` runs. The mechanics are the same for
all objectives of a run; written memory and the fast layer start empty at each objective, so what carries over is
CAM's weights and calibration state. Competence measure (evaluation only): the hidden expected yield of the chosen
action / the oracle's, per decision.

## 4. Results

(pending: real-model runs)
