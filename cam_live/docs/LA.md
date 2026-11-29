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
   Two forecasters compete with the reference: the registered prediction ("raw") and its online recalibration
   (`CalibrationMap`: y = a + b x, Bayesian, fitted only on earlier outcomes; a model whose ranking is right but
   whose scale is wrong becomes calibrated, one whose differences are noise gets b ~ 0). Reliabilities rho_raw,
   rho_cal = posterior probabilities in the Bayes mixture {reference, raw, cal} with prior pi0 = 0.05 split between
   the two, each forecaster's evidence a mixture over restart times 1, 2, 4, ... (an improving model recovers from
   its early losses). Local reliability is shrunk to its parent context (pseudo-count 8). Hierarchical-count and
   copy-last baselines are scored alongside (diagnostic only: "does the neural prediction beat counting?").
   *Bound:* under the null "the reference is the true predictive distribution", P(exists t: rho_t >= tau) <=
   pi0 (1 - tau) / ((1 - pi0) tau) per level (Ville; tested by Monte Carlo).
2. **Goal relevance, separately; the value model Q** (`ValueModel`, amendment 29c §5).
   *Declared* families (an outcome the environment attributes to the objective metric, `goal_relevant`): presumed
   relevant, checked against the verifier's sparse signed readings (`RelevanceCheck`: regression of each reading's
   change on the family's realised outcomes in the segment); until that passes the KL budget stays at kl0;
   contradicted -> excluded. A level family (the objective metric after the action) counts its predicted change.
   *Undeclared* families (EU's `result.new`, `action.refused`, `action.succeeded`, ...): relevance = marginal
   association of the family's REALISED consequence with the realised goal signal of the decision (per family, so
   collinear families stay identified), validated with its sign when 0 is outside +-2 sd after 8 decisions; never
   assumed. Q(a) = sum_f w_f x_f(a), x = CAM's calibrated (BMA) predictions, w fitted by prequential stacking on the
   goal signal (declared prior N(1, 0.5^2), others N(0, sd(g) / sd(outcome))) so a prediction contained in another
   gets no double weight; the main policy uses declared + validated families; experiments sample w from its
   posterior over every family (bounded exploration of unvalidated proxies). An accurate prediction of an
   irrelevant outcome gets no authority.
3. **Bounded residual policy improvement.**
   x_f(a) = rho_raw mu_f(a) + rho_cal cal_f(mu_f(a)) + (1 - rho) m_f (BMA; an action without an attributed outcome
   has 0), U(a) = sqrt(sum_f (w_f sd_f(a))^2 + x' Cov(w) x), V = clip((Q - 0.5 U) / sigma_t, +-4), sigma_t a historical scale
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
7. **pi0 over the offered set** (`la.prior_pool`, `la.prior_strength`, `la.follow_temperature`; OC = CAM on Ornith:
   near-duplicate schema-walker variants each got their operation's full prior and the rule sampled them: 11/41
   no-ops). `classes`: one class per operation (what the prior's head scores), with its best member's prior and split
   among the members. `generated`: those classes are the base measure of a Dirichlet posterior over the backbone's
   own choice, updated with the calls the generator wrote, pi0(a) = (m p_s(a) + n(a)) / (m + N). The scored prior is
   read without the generator's reasoning, and its empirical-Bayes strength is m ≈ 2 for Ornith and 16-64 for
   Qwen3-4B. Walker-only candidates keep only m p_s / (m + N). The executed distribution is pi^(1/t) (t = 0: the
   mode), and experiments are never sharpened. Replay (`tools/la_replay_prior.py`, `tools/la_replay_rule.py`):
   - OC, 41 decisions, generated m=1, t=0.5: mass on Ornith's own calls 0.56 -> 0.96, on no-ops 0.28 -> 0.04.
   - Workshop, 9 runs x 90 decisions: expected quality of the rule 0.127 -> 0.168, no run worse.
   - Mode (t = 0): 0.207 on the workshop, but the prior-only quality drops (0.071 vs 0.088). Non-mode
     propensities fall to eps/N, so the off-policy tests barely accumulate evidence.
   Sharpening is per operation class (`la.sharpen_level`, default `class`): the class masses get ^(1/t), then the
   members' shares within each class get ^(1/t) too. In live attempt 5, sharpening per candidate split the two
   browser.navigate calls the generator wrote before sharpening, so a minority call was executed.
   - Live attempt 5, 35 decisions: mass on the generator's majority class 0.72 -> 0.81.
   - OC: 0.918 -> 0.926. OCT: equal.
   - Workshop, 13 runs: rule quality 0.164 -> 0.166, no run worse.

Per-decision record: `decision.diagnostics["selection"]["la"]` (pi0, pi_learned, alpha, kl, kl_budget, share_tv,
experiment, pi_experimental, Q, U, V, reliability, relevance, sigma, wealths, propensity).

## 3. Controlled environment: the workshop (family HMX)

Five stations x four recipes, hidden per-seed mechanics (station + recipe + interaction effects, Poisson units,
some combinations jam); `--cooldown-s`: a station accepts one run per window (refused by the authorization layer's
`L-` rule, `resource_limit`, "retry in N s" — as the live write limits). Every run reports its units (attributed,
goal-relevant, environment-reported, unverified);
the verifier signs the objective metric (total units) only every `audit_every` runs. The mechanics are the same for
all objectives of a run; written memory and the fast layer start empty at each objective, so what carries over is
CAM's weights and calibration state. Competence measure (evaluation only): the hidden expected yield of the chosen
action / the oracle's, per decision.

## 4. Results (real model: Qwen3-4B + 50m core, LiveRuntime, workshop with rate limits; scratch `<LA>` =
`/tmp/claude-0/-workspace/8e531f56-63d9-4df0-a584-c2fb645312ce/scratchpad/LA`)

### 4.1 What the first real-model runs showed (probes, `<LA>/runs2`, `<LA>/runs4`)

* The backbone's prior is very peaked on an information-only action (the ledger read, often 0.84-0.99), and the
  agent spends about half of its decisions on reads that produce nothing; competence (expected yield of the chosen
  action / oracle) 0.09-0.30 per objective.
* **Fresh neural predictors earn no authority, correctly.** EU's consequence head trained only inside the run
  (45 decisions): AUC result.new 0.44, action.refused 0.55, action.succeeded 0.48; log-score gain over the
  no-candidate reference +0.02 to +0.05 nats; reliability 0.06-0.2. The world model's per-run unit predictions:
  online calibration slope -0.07 (uninformative), reliability 0.07.
* **What does act is count-level consequence knowledge** kept in the calibration state (runs ~3 units on average,
  reads 0): the KL budget of 0.1 binds in most decisions (ledger 0.98 -> ~0.85). The off-policy test of "the
  learned policy is better than the prior" grew W+ 1.0 -> 2.4 in 34 decisions; EU's novelty family `result.new`
  had its relevance validated (+2 sd) during objective 1 and lost it again.
* Defects found and fixed on the way (each removed all of the mechanism's input in a real run): a verifier
  `UNOBSERVABLE` answer with the default `observed_at = 0` made `Predictor.resolve` raise and drop the rest of the
  batch (7 of 10 attributed predictions never resolved; reported to EU); Q lost the declared family whenever it was
  missing from the first observations, and an unobservable level reading blocked the decision's observed attributed
  outcome (KL 0 in 15 of 15 decisions); a decision whose goal outcome never arrived stalled the decision-ordered
  tests and Q's learning (W+ flat for 30 decisions; now closed without an increment after 12 later decisions); Q
  fitted on every family let collinear unvalidated families (excluded from Q) take the declared family's weight
  (0.03 instead of ~1; now fitted on its own families).

### 4.2 Offline replay of the final rule over the recorded real-model runs (`tools/la_replay_rule.py`)

The rule (current code) recomputed at every recorded decision from the recorded candidates, predictions and prior,
fed with the run's own outcomes in decision order; expected quality (hidden mechanics, rate-limit aware) of its
distribution against the backbone prior's on the SAME decisions:

| recorded run | decisions | rule | prior | difference | mean KL |
|---|---|---|---|---|---|
| runs6_old/Cx_s0 (EU experienced head) | 53 | 0.136 | 0.109 | +0.028 | 0.084 |
| runs6_old/C_s0 (fresh head) | 30 | 0.109 | 0.085 | +0.024 | 0.077 |
| runs4/C_s0 | 45 | 0.090 | 0.066 | +0.023 | 0.095 |
| runs6_stalled/C_s0 | 51 | 0.148 | 0.104 | +0.043 | 0.085 |

+25-40 % expected decision quality at KL <= 0.1 nats per decision, in every run. Not interactive (the states are
those the recorded policy visited); the paired online arms below are the test.

### 4.3 Paired online arms (seed 0 = world 0, 6 objectives x 15 decisions, rate limits; `<LA>/runs7`)

All arms: EU's consequence head on, in-run head refresh 4 steps / 1e-3 / retain 0.5 (CAM arms). Cxr: EU's
Discord-experienced head (ckpt_00000095, weights only); Cwr: EU's workshop-experienced head (ckpt_00000096, trained
on 6 earlier workshop runs of the same world 0: same hidden mechanics, new trajectories). B: `backbone_prior`.

| arm | units / objective | realised quality | expected quality of the selection (pi) | same, under pi0 | refused | new results | mean KL |
|---|---|---|---|---|---|---|---|
| B | 15.8 | 0.132 | 0.170 | 0.150 | 0.10 | 0.58 | 0 |
| Cwr | 15.3 | 0.144 | 0.143 | 0.103 | 0.13 | 0.57 | 0.076 |
| Cxr | 13.7 | 0.111 | 0.082 | 0.054 | 0.21 | 0.57 | 0.085 |

Authority trajectory (end of objectives 0..5):

| arm | reliability of p(ok) | AUC p(ok) | W+ (learned > prior) | KL budget |
|---|---|---|---|---|
| Cxr | 0.08 0.09 0.92 1.00 1.00 1.00 | 0.64 0.65 0.75 0.78 0.79 0.81 | 1.1 1.7 5.5 9.0 25 56 | 0.10 throughout |
| Cwr | 0.01 0.01 0.07 0.98 0.76 0.89 | 0.55 0.48 0.63 0.79 0.79 0.79 | 1.0 5.1 7.4 10.7 17.7 21.3 | 0.10 throughout |

* Within every arm the rule improves its own selection over its backbone prior on the same decisions (+0.040 Cwr,
  +0.029 Cxr), and the anytime-valid off-policy test establishes it (W+ > 20 = 1/alpha) by decision ~70-90.
* The experienced weights change the backbone's prior itself (decision 0: P(ledger) 0.98 fresh vs 0.83
  experienced; different proposals; the prompt differs by a few characters at equal length), and the experienced
  priors are worse on this task (0.054 / 0.103 vs 0.150): fresh and experienced arms are paired only within their
  group. Against B, realised quality: Cwr +0.011, Cxr -0.022 (one seed: not distinguishable from noise).
* The KL budget never left 0.1: the declared consequence's relevance needs 3 verified segments and audits every 5
  executed runs gave 1 in 6 objectives; p(ok)'s relevance is never validated marginally (reads always execute and
  produce nothing). Fixes: per-run audits, `la.interactions` (conditional relevance) — arms Cwr2 / Cr2.

**Cwr2** (Cwr + `la.interactions` + a verifier reading per run): the declared family validated against the verifier
(20 segments, r = 0.53 +- 0.20), p(ok) x declared (+0.82 +- 0.35) and novelty x declared (+0.80 +- 0.31) validated
and in Q; authority by objective:

| objective | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| reliability p(ok) | 0.25 | 0.94 | 1.00 | 1.00 | 0.99 | 0.99 |
| AUC p(ok) | - | 0.79 | 0.86 | 0.85 | 0.83 | 0.78 |
| W+ | 1.1 | 1.1 | 2.1 | 4.0 | 11.7 | 15.7 |
| KL budget | 0.11 | 0.14 | 0.22 | 0.41 | 1.00 | 1.00 |
| mean KL used | 0.05 | 0.10 | 0.13 | 0.22 | 0.41 | 0.42 |
| expected quality: pi - pi0 | +0.014 | +0.016 | +0.041 | +0.095 | +0.071 | +0.049 |
| realised quality (B) | 0.17 (0.12) | 0.08 (0.24) | 0.05 (0.22) | 0.23 (0.14) | 0.22 (0.00) | 0.00 (0.08) |

Authority now grows with evidence from intermediate consequences, as designed; realised competence against B is
within the noise of one seed (15 draws per objective). Fresh-weight arms (Cr2, Cr, C0) give the like-for-like
contrast with B.

**Cr2** (fresh weights - the like-for-like contrast with B; in-run head refresh, interactions, per-run readings):

| objective | 0 | 1 | 2 | 3 | 4 | 5 | mean |
|---|---|---|---|---|---|---|---|
| W+ | 1.0 | 1.5 | 1.3 | 3.6 | 8.7 | 28.3 | |
| KL budget / used | 0.10 / 0.00 | 0.15 / 0.06 | 0.21 / 0.13 | 0.38 / 0.21 | 0.87 / 0.36 | 1.00 / 0.35 | |
| AUC p(ok) (fresh head) | 0.52 | 0.56 | 0.60 | 0.64 | 0.67 | 0.70 | |
| realised quality Cr2 | 0.048 | 0.196 | 0.148 | 0.272 | 0.174 | 0.477 | 0.219 |
| realised quality B | 0.117 | 0.237 | 0.215 | 0.141 | 0.000 | 0.083 | 0.132 |

Verified units per objective 22.7 vs 15.8 (+6.8, t95 -10.8..+24.5), new results per decision 0.72 vs 0.58, refused
0.20 vs 0.10 (more runs attempted under the rate limit); relevance validated: p(ok) x declared +0.59 +- 0.18,
refused x declared -0.60 +- 0.21; own gain over pi0 +0.052 (t95 0.011..0.092). One seed: the anytime-valid paired
test is open (e = 1.0 / 0.76). `la.interactions` and per-run readings are now the defaults; the powered paired
test (B vs Cr2, world seeds 1-5, 36 paired objectives) is running (`<LA>/chain14.sh`).

**Powered B vs Cr2, world seeds 0-2** (snapshot 9, the old prior; 18 paired objectives). Each figure is the mean
difference, Cr2 minus B (t95):
- d_units: +2.8 (-3.9..+9.5).
- d_quality: +0.036 (-0.021..+0.094).
- d_expected: +0.031 (+0.003..+0.060).
- Own gain: +0.049 (+0.026..+0.073).
- The anytime-valid sequential test is still open (e = 0.88 / 0.76).

Seeds 3-5 were not run: directive 2026-11-29d deprioritised the workshop and moved experiments to Ornith.

### 4.4 World 0 on the deployed rule (snapshot 10b = snapshot 10 + d09300d8's trust.py; `<LA>/runs10`)

Settings: prior pool generated, m = 1, t = 0.5 with sharpening per candidate. Cr2o is Cr2 on the old prior (flat,
sample). There are 6 paired objectives per arm, and the decision-0 prompts are identical, except Cr2g's in
objective 2: that difference is its digest block, the treatment itself.

| arm | units | d_units / objective vs B (t95) | d_quality vs B (t95) | d_expected vs B (t95) |
|---|---|---|---|---|
| B | 54 | | | |
| Cr2o (old prior) | 90 | +6.0 (-4.3..+16.3) | +0.060 (-0.029..+0.149) | +0.034 (-0.021..+0.088) |
| Cr2 (fresh) | 119 | +10.8 (+1.5..+20.1) | +0.127 (+0.072..+0.181) | +0.099 (+0.035..+0.164) |
| Cwr2 (experienced) | 140 | +14.3 (+3.3..+25.4) | +0.130 (+0.047..+0.213) | +0.146 (+0.099..+0.193) |
| Cwh (experienced head, fresh adapters) | 147 | +15.5 (+7.1..+23.9) | +0.140 (+0.072..+0.208) | +0.152 (+0.083..+0.220) |
| Cr2g (digest) | 124 | +11.7 (+2.0..+21.4) | +0.114 (+0.024..+0.204) | +0.111 (+0.032..+0.191) |

Contrasts (d_units / d_quality / d_expected):
- New prior vs old, Cr2 vs Cr2o: +4.8 / +0.067 / +0.066 (only d_expected excludes 0: +0.003..+0.129).
- Experienced vs fresh, Cwr2 vs Cr2: +3.5 / +0.003 / +0.047. Nothing excludes 0.
- Experienced head vs fresh, Cwh vs Cr2: +4.7 / +0.013 / +0.052 (only d_expected excludes 0: +0.009..+0.096).
- Digest vs none, Cr2g vs Cr2: +0.8 / -0.013 / +0.012. No effect.

This is the first paired, realised competence gain of the learned rule over B with intervals excluding zero. It is
one world seed: it confirms the replay of §2.7, but it is not proof. Under the new prior the learned value changed
the argmax in 6-12 of 15 decisions per objective; under the old prior it changed it in 0-5.

### 4.5 Slow-step guard: legacy vs calibrated (EU 194ed57a; snapshot 11 = 931ef838; world 0, seed 0)

The two arms are Cr2sl (`credit.learner.slow_guard_rule=legacy`) and Cr2sc (`calibrated`). The pair check passed.

**Acceptance.**
- Each arm took 3 slow adapter steps, and both rules applied all of them, with no vetoes. The rule never changed a
  decision.
- The legacy 0.01 absolute cap on bridge grounding was below 2 paired SE in all 3 of its steps.
- The closest legacy call was a consequence step: a rise of 5.8e-4 against a tolerance of 7.3e-4 (1.6 SE). The
  calibrated rule's smallest margin was 4.6e-4.

**Measurement noise** (paired SE / held-out loss, 5-8 validation chunks):

| provider | median | max |
|---|---|---|
| bridge grounding | 7.6e-4 | 1.2e-3 |
| consequence | 8.9e-4 | 3.1e-3 |
| world model | 3.0e-4 | 4.4e-4 |
| fast prior | 1.3e-4 | 1.8e-4 |
| content | ~1e-8 | |

The largest change any step made was 2.5e-3 of its loss.

**Retention and interference.** The final adapters were scored by EU's `eu_interf_score.py` on Qwen3-4B, in two
holds of 13 min or less. Scores are KL(base || adapters):
- 24 captured world-0 prompts: 0.009 (calibrated) vs 0.016 (legacy). The argmax changed in at most 4 %, and the
  expected HMX quality of pi0 was 0.113 / 0.114 vs 0.120 for base.
- 41 other-family prompts: 0.005-0.012 (calibrated) and 0.001-0.037 (legacy, largest on WEBFACT).
- The adapters barely move the prior, under either rule.

**Realised outcome.** Units were 120 (legacy) vs 89 (calibrated): d_units -5.2 / objective (-24..+14), d_quality
-0.043 (-0.168..+0.082). The guard made identical decisions in both arms, so this is in effect an A/A pair. It
measures run-to-run divergence (sampling paths, wall-clock learning budgets under a shared GPU), and it shows that
one-seed pairs carry about +-19 units / objective of noise.

Records are in `runs/cam_live/eu/guard_la/` (score_w0.json, score_other.json, report_*.md, scan.json). The 1.38 GB
checkpoints are likely to stay unbacked; the conclusions above are what remains of them.

## 5. Next

* Directive 2026-11-29d: learning-to-action research continues on Ornith in new workstreams.
  - The deployed rule is generated / m = 1 / t = 0.5 / class-level sharpening.
  - The live-run question is in §2.7: what Ornith writes, e.g. "sandbox has no network", is a generation problem.
    BB's `agent.proposer_tool_reach` targets it.

* Experienced consequence head (EU's checkpoint, weights only, LL's `init_from`): C-experienced vs C-fresh vs
  C-experienced with learning off, paired (`<LA>/chain7.sh`).
* Delayed consequences: Q is one-step (an action's own attributed / level consequences). Information and preparation
  actions get no credit for what they enable; multi-horizon value from EU's horizon model once it beats its
  baselines, or retrospective credit over verified segments.
* Generation: `la.digest` passes reliable predictions to the proposer as data (BB's `set_digest_block`); a request
  for candidates that test the most uncertain relevant prediction needs a proposer hook (BB).
* Strong backbone priors (0.98 on one action) keep a 0.1-nat budget from moving much; the budget grows only with
  the off-policy evidence (W+), which accrues at roughly 0.03 nats of log-wealth per decision here.
