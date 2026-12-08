# Routing impossibility and lower bounds for latent-regime identification (THEORY-R2, session 2)

Answers DIRECTIVE Part 5 §16: "Explicitly prove that no learner can always identify incompatible latent regimes if the
available observation history contains no information that distinguishes them. Do not hide this impossibility with
privileged inputs." All results are [THM-ours] unless tagged; the probabilistic inequalities used (Le Cam's two-point
identity, Bretagnolle–Huber, Fano, Ville) are classical and are re-proved here where short, so nothing rests on an
unverified citation. Numerical companion: `reviews/R2/checks/THEORY-R2_routing_bounds.py` (+ `.out`, `.json`) [EMP-ours].

Relation to existing theory (extended, not duplicated): RETENTION_GUARANTEES Thm 4(e) (same input, different target ⇒
retention and plasticity conflict) is the special case "history = the query input" of Thm R1 below; ICL_EXTENSIONS Q7.3
(context-free excess risk π_oπ_n E(μ_o − μ_n)²) is the squared-loss, no-information case of Thm Q4; ICL Q9.1 ("old data
wrong" vs "world changed" have identical laws) is an instance of Thm R1(a); FORGETTING_THEORY Prop 1.4/1.5 isolate the
routing term of forgetting, which this document bounds from below; the proposals' identification results (X3 T3 upper
bound, X3 T4, X2 Prop 5) are matched by lower bounds in §3.

---------------------------------------------------------------------------------------------------------------------

## 1. Setting

* **Regimes.** A finite set 𝒦 of latent regimes (mechanism versions, contexts, tasks). A *regime path* κ = (κ_1, κ_2, …)
  assigns a regime to every time step; a single regime is the constant path. Under regime k, the environment's response
  to an input or action at time t has a conditional law Q_k(· | x_t, past).
* **Histories.** At decision time t the learner has the *observable history* H_t: every public event delivered so far
  (inputs, outputs, actions it took, rewards, the current query input, batch-mates' inputs if batched). Nothing else.
  Under path κ and the learner's own (possibly adaptive) behaviour, H_t has a law P_κ^{H_t}. Indistinguishability is
  always relative to the behaviour actually used (§5.5).
* **Learners and decision rules.** A learner is any family of measurable maps a_t = δ_t(H_t, U), where U is internal
  randomness independent of κ. This covers every architecture: persistent state S_t is a measurable function of
  (H_t, U), so routers, protected modules, statistics, archives, CRP forks and gradient-trained networks are all decision
  rules on H_t. Two kinds of actions: *routing* a_t ∈ 𝒦 (which module/version to use) and *prediction* a_t ∈ 𝒜 with a
  loss ℓ(a, Y_t) ≥ 0 for the query target Y_t ∼ Q_{κ_t}(· | x_t, …).
* **Risks.** Conditional risk R_k(a | h) = E_{Y∼Q_k}[ℓ(a, Y) | H = h], Bayes value R*_k(h) = inf_a R_k(a | h), excess
  e_k(a | h) = R_k(a | h) − R*_k(h) ≥ 0.
* **Incompatibility.** Regimes k ≠ k′ are *incompatible at h* with gap Δ(h) = inf_a [e_k(a | h) + e_{k′}(a | h)] > 0: no single
  action is near-optimal for both. Squared loss with conditional means μ_k(h): Δ = ½‖μ_k − μ_{k′}‖². Identification
  (0–1 loss on 𝒦) is the special case Δ = 1.
* **Privileged information.** A variable C (task id, context code, mechanism identity, generator seed, task boundary,
  task-pure batch composition) that is *not* part of H_t at deployment. A learner given C is an *oracle-routed* learner.

## 2. Exact impossibility: uninformative histories

**Theorem R1 (single query).** Let k ≠ k′ and suppose the history carries no information distinguishing them:
P_k^{H_t} = P_{k′}^{H_t}. Then for every learner (any architecture, any internal randomness, unbounded computation):
(a) *identification*: P_k(δ_t ≠ k) + P_{k′}(δ_t ≠ k′) ≥ 1; hence max_{j∈{k,k′}} P_j(δ_t ≠ j) ≥ ½, and under a prior with
weights (π_k, π_{k′}) on these two regimes the Bayes misrouting probability is ≥ min(π_k, π_{k′});
(b) *prediction*: E_k[e_k(a_t | H_t)] + E_{k′}[e_{k′}(a_t | H_t)] ≥ E[Δ(H_t)] (expectation under the common law of H_t),
so at least one regime suffers expected excess risk ≥ ½E[Δ].
Both bounds are attained (by a rule that ignores H for (a); by the pointwise minimiser of e_k + e_{k′} for (b)).

*Proof.* The pair (H_t, U) has the same law under k and k′ (U is independent of the regime), so a_t = δ_t(H_t, U) has
the same law. (a) P_k(a_t = k) = P_{k′}(a_t = k) =: p and P_{k′}(a_t = k′) =: q with p + q ≤ 1, so
P_k(a_t ≠ k) + P_{k′}(a_t ≠ k′) = 2 − p − q ≥ 1. With priors, π_k P_k(err) + π_{k′} P_{k′}(err) ≥ min(π_k, π_{k′})·1.
(b) Writing E for expectation under the common law of (H_t, U), the left side equals
E[e_k(a_t | H_t) + e_{k′}(a_t | H_t)] ≥ E[Δ(H_t)] by definition of Δ. ∎

**Corollary R1.1 (squared loss).** e_k + e_{k′} ≥ ½E‖μ_k(H) − μ_{k′}(H)‖². With mixture weights (π, 1 − π) the Bayes
excess is ≥ π(1 − π)E‖μ_k − μ_{k′}‖² (pointwise minimisation; = ICL Q7.3; X3 T7 is the least-squares instance).

**Corollary R1.2 (protected modules must be selected).** Let an architecture hold modules m_k, m_{k′} whose computations
are retained exactly (H2 Thm 1, H3 A1, X3 T2, H1 T7: integrity, family A of Part 5 §11), and output m_{δ_t(H_t,U)}(x_t).
If P_k^{H_t} = P_{k′}^{H_t} and the modules are incompatible (each has excess ≥ Δ under the other regime), then
P_k(m_k not selected) + P_{k′}(m_{k′} not selected) ≥ 1 and the summed end-to-end excess is ≥ Δ. *Exact computation
retention of both modules never implies end-to-end retention of both regimes.* Proof: Thm R1 applied to δ_t. ∎

**Corollary R1.3 (same input, different target).** With H_t = (x_t) (single-example inference, no history), two regimes
with the same input law and different conditional targets are unresolvable: this is RETENTION_GUARANTEES Thm 4(e) and
covers every fixed content-addressed router (X1 tiles, X2 cells, H1 LSH, H2 product keys) and every mixed-context batch
in which a query's batch-mates are independent of its regime.

**Corollary R1.4 (agreement on the visited support).** Suppose under the learner's behaviour π the visited inputs lie in a
set 𝒱 on which Q_k = Q_{k′}, and the regimes differ only off 𝒱. Then P_k^{H_t} = P_{k′}^{H_t} for all t: no amount of
experience under π separates them (X3 A6 "the same mechanism for that agent" is forced, not chosen), and any later query
off 𝒱 incurs Thm R1(b). The only exits are behaviour that visits distinguishing inputs (exploration; §5.5) or privileged
information. Proof: by induction over t, every conditional law of the next event given the past coincides on 𝒱. ∎

**Theorem R2 (sequences).** Let κ, κ′ be two regime paths with P_κ^{H_T} = P_{κ′}^{H_T}. Then for every online learner,
Σ_{t≤T} [P_κ(δ_t ≠ κ_t) + P_{κ′}(δ_t ≠ κ′_t)] ≥ #{t ≤ T : κ_t ≠ κ′_t},
so the worst of the two paths has expected misroutings ≥ ½#{t : κ_t ≠ κ′_t}. If the laws agree for the whole infinite
history, no learner identifies the regime consistently (its error does not vanish as t → ∞).
*Proof.* H_t is a function of H_T, so P_κ^{H_t} = P_{κ′}^{H_t} for t ≤ T; apply Thm R1(a) at each t with κ_t ≠ κ′_t and
sum. ∎ Examples of indistinguishable path pairs: a switch at time s versus at s′ > s when every observation in [s, s′)
falls where the two regimes agree; a relabelling of two regimes whose observation laws coincide on the visited support.

## 3. Quantitative bounds for partially informative histories

Write P = P_k^{H}, P′ = P_{k′}^{H} with densities p, p′, TV = sup_A |P(A) − P′(A)| = ½∫|p − p′|,
BC = ∫√(pp′) (Bhattacharyya coefficient), D_B = −log BC, KL(P‖P′) = ∫p log(p/p′).

**Lemma Q1 (two-point identity, Le Cam / Neyman–Pearson).** For every randomised rule,
P(δ = k′) + P′(δ = k) ≥ 1 − TV = ∫min(p, p′), with equality for the likelihood-ratio rule. With priors (π, π′) the Bayes
misrouting probability is ∫min(πp, π′p′) ≥ min(π, π′)(1 − TV).
*Proof.* With φ(h) = P(δ = k′ | H = h) ∈ [0,1], the sum is E_P φ + E_{P′}(1 − φ) = 1 − (E_{P′}φ − E_Pφ) ≥ 1 − TV,
and ∫min(πp, π′p′) ≥ min(π, π′)∫min(p, p′). Equality: φ = 1{p′ > p}. ∎

**Lemma Q2 (divergence bounds).** (i) ½BC² ≤ ∫min(p, p′) ≤ BC; (ii) BC² ≥ exp(−KL(P‖P′)), hence
∫min(p, p′) ≥ ½exp(−KL(P‖P′)) (Bretagnolle–Huber); (iii) for product laws BC(⊗P_i, ⊗P′_i) = ΠBC(P_i, P′_i) and KL adds;
(iv) for adaptively chosen inputs (predictable x_t, actions chosen by the learner),
KL(P_k^{H_T} ‖ P_{k′}^{H_T}) = E_k Σ_{t≤T} KL(Q_k(· | x_t, H_{t−1}) ‖ Q_{k′}(· | x_t, H_{t−1})): the learner's own choices
contribute nothing, only the regime-dependent responses at the inputs it chose do.
*Proof.* (i) min ≤ √(pp′); and (∫√(pp′))² = (∫√(min·max))² ≤ ∫min·∫max ≤ 2∫min (Cauchy–Schwarz, ∫max ≤ 2).
(ii) BC = E_P exp(½log(p′/p)) ≥ exp(½E_P log(p′/p)) = exp(−½KL) (Jensen). (iii) Fubini. (iv) chain rule for KL; the
conditional law of each action given the past is the same under both regimes (the same δ and independent U). ∎

**Theorem Q3 (window length).** If the learner's information about the current regime consists of W observations
(the time since the last switch, or a fixed window) that are i.i.d. under each regime with per-observation laws q, q′:
(a) every routing rule has P(err) + P′(err) ≥ ½BC(q, q′)^{2W} and ≥ ½exp(−W·KL(q‖q′));
(b) the likelihood-ratio rule (the Bayes rule for equal priors) achieves P(err) + P′(err) = ∫min(p, p′) ≤ BC(q, q′)^W, and each
one-sided error is ≤ BC(q, q′)^W (Chernoff at s = ½; = X3 T3's per-alternative bound);
(c) hence the window needed for worst-case misrouting ≤ ε satisfies
  log(1/(4ε))/(2D_B) ≤ W*(ε) ≤ ⌈log(1/ε)/D_B⌉   and   W*(ε) ≥ log(1/(4ε))/KL(q‖q′):
identification costs Θ(log(1/ε)/D_B) observations, tight up to a factor 2. With adaptive inputs replace W·KL by the
accumulated conditional KL of Lemma Q2(iv).
*Proof.* (a) Lemma Q1 + Q2(i,ii,iii). (b) Lemma Q1 (equality case) and Q2(i,iii); one-sided: P(LR ≥ 1) = P(√LR ≥ 1) ≤
E_P√LR = BC^W, same for P′. (c) The worst error is ≥ half the sum; rearrange. ∎
Numerical check: Gaussian regimes N(±μ, 1), μ ∈ {0.1, 0.3}, W ∈ {1, …, 256}: the exact Bayes error Φ(−μ√W) lies between
the lower bounds and the upper bound in all 10 cases (e.g. μ = 0.1, W = 64: 0.070 / 0.132 ≤ 0.212 ≤ 0.363) [EMP-ours].

**Corollary Q3.1 (misroutings per regime switch; 1,000 or 10,000 shifts).** Suppose that at each switch the new segment's
regime, given everything observed before the switch, is one of two incompatible candidates k, k′ with conditional
probabilities ≥ π_min (e.g. a recurring regime returns, or a new one appears, with genuine uncertainty), and within a
segment observations are i.i.d. with per-observation divergence KL. Then even a learner told the switch time has expected
misroutings in a segment of length L ≥ π_min(1 + ½Σ_{w=1}^{L−1}e^{−w·KL}), which tends to π_min(1 + ½/(e^{KL} − 1))
≈ π_min/(2KL) for long segments and small KL; over S such switches the total is S times this. Misrouting grows **linearly in the number of shifts**; no architecture amortises it
away. *Proof.* At w observations into a segment, Bayes error ≥ π_min(1 − TV_w) ≥ π_min·½e^{−w·KL} (w ≥ 1) and ≥ π_min
(w = 0, Thm R1); knowing the switch time can only lower Bayes risk; sum over w and segments. ∎

**Theorem Q4 (prediction under partial information).** If k, k′ are incompatible with a uniform gap Δ at the query, every
predictor has E_k e_k + E_{k′} e_{k′} ≥ Δ(1 − TV) ≥ (Δ/2)exp(−KL), and with priors the Bayes excess is ≥ min(π, π′)Δ(1 − TV).
*Proof.* E_k e_k + E_{k′} e_{k′} = ∫(p e_k + p′e_{k′}) ≥ ∫min(p, p′)(e_k + e_{k′}) ≥ Δ∫min(p, p′); Lemma Q2. ∎

**Theorem Q5 (change detection delay).** Pre-change observations i.i.d. q, post-change i.i.d. q′. Any detector with
false-alarm probability α (alarm by time s + d when there is no change) and miss probability β (no alarm by s + d when the
change occurs at s) satisfies α + β ≥ ½exp(−d·KL(q′‖q)); hence d ≥ log(1/(2(α + β)))/KL(q′‖q).
*Proof.* The laws of H_{s+d} under "no change" and "change at s" differ only in the last d observations; Lemma Q1 + Q2(ii)
with KL = d·KL(q′‖q). ∎ This is the lower-bound counterpart of X2 Prop 5's heuristic fork delay ≈ log(n_κ/α)/δ and of the
detection delays of X3's spawn rule; CUSUM operating points respect it (check (d)).

**Theorem Q6 (many regimes, Fano).** With K uniform on M regimes, every routing rule has
P(δ ≠ K) ≥ 1 − (I(K; H) + log 2)/log M, and I(K; H) ≤ (1/M²)Σ_{k,k′}KL(P_k‖P_{k′}) ≤ max_{k,k′}KL(P_k‖P_{k′}) ≤ W·max per-step KL.
So identifying one of M versions needs W ≳ (log M)/max KL observations. *Proof.* Fano's inequality
H(K | H) ≤ log 2 + P(err)log(M − 1) with H(K) = log M; I(K; H) = (1/M)Σ_k KL(P_k‖P̄) ≤ (1/M²)Σ_{k,k′}KL(P_k‖P_{k′}) by
convexity of KL in its second argument. ∎ Check (c): Fano lower bounds 0.19–0.47 below Monte-Carlo Bayes errors 0.54–0.78.

## 4. Summary of the bounds

| information in the history | identification error (sum over a pair) | prediction excess (sum over a pair) | result |
|---|---|---|---|
| none (TV = 0) | ≥ 1 | ≥ Δ | R1, R2 |
| W i.i.d. observations | ≥ ½BC^{2W}, ≥ ½e^{−W·KL}; achievable ≤ BC^W | ≥ (Δ/2)e^{−W·KL} | Q3, Q4 |
| adaptive inputs | ≥ ½exp(−accumulated conditional KL) | same with Δ | Q2(iv), Q4 |
| change at unknown time | α + β ≥ ½e^{−d·KL} | — | Q5 |
| M regimes | ≥ 1 − (I + log 2)/log M | — | Q6 |
| S switches | ≥ S·π_min(1 + ½/(e^{KL} − 1)) misroutings | ≥ S·π_min·Δ·(same) | Q3.1 |

## 5. Consequences for latent-cause routing and protected modules

1. **Fixed content-addressed routing (X1, X2 static, H1, H2).** The router sees only x (Cor R1.3). Regimes that share an
   input law and conflict in their targets are averaged (X1, X2: X3 T7) or the first one is frozen (H2 protected probes,
   H1 protected blocks: RETENTION_GUARANTEES Thm 4(e)); both pay Δ per query in at least one regime. Their bitwise region
   guarantees (H1 T7, H2 Thm 1) are integrity guarantees (family A), not task-level ones (family C).
2. **History-conditioned latent-cause routing (X3 VFML, X2 forks, H3's ridge context router).** After each switch the
   learner misroutes for ≈ log(1/ε)/D_B observations at error level ε (Thm Q3) — X3 T3's upper bound is tight up to a
   factor 2 in the exponent — and Cor Q3.1 makes the total grow linearly with the number of shifts. In X3 T2's end-to-end
   bound the term P(Aᶜ)L_max is therefore bounded below; it vanishes only for well-separated versions and long segments.
   Single-example inference and mixed-context batches remove the window (Cor R1.3).
3. **Protected modules that must be selected (H2, H3, X3, H1).** Cor R1.2: exact integrity of every module does not lift to
   end-to-end retention when their regimes are not distinguishable from the history; the end-to-end guarantee is at
   most P(route correct), as H3 C1 states, and Thms R1/Q3 bound that probability.
4. **Task-pure batches are privileged.** If a query's batch-mates share its regime, their inputs are part of H and act as a
   window of size B (Thm Q3 with W = B). Results obtained with task-pure evaluation batches are oracle-like unless
   deployment also delivers task-pure batches (DIRECTIVE §16: "avoid task-pure batch routing").
5. **Exploration and merging.** Under Cor R1.4 merging indistinguishable versions is Bayes-optimal for the current
   behaviour, but errors reappear when behaviour changes (new objectives in planning, X3 E2). Two remedies, both legitimate:
   keep merges reversible (X3's archive) and choose behaviour to visit distinguishing inputs (Lemma Q2(iv): the
   information is the conditional KL at the inputs the agent chooses).
6. **Revision versus change.** ICL Q9.1's indistinguishability (corrupted past vs changed world) is Thm R1(a) with k =
   "world changed", k′ = "past data wrong"; the evaluator, not the learner, must hold the ground truth that separates
   them (family F; FORGETTING_TAXONOMY §2.5–2.6).

## 6. What privileged inputs buy, and how to report oracle routing

**6.1 Definition (legitimate vs privileged).** A variable C is *legitimate* if, at deployment, it is available with the same
joint law with (κ, H, Y) as in evaluation; then it is part of H and every bound above applies with it included. Otherwise
it is *privileged*: hidden task labels, generator seeds, mechanism identities, boundaries or schedules not available at
deployment, evaluator-only splits, task-pure batch composition (§5.4).

**6.2 Value of privileged information (formal).** Let R*(H) and R*(H, C) be Bayes risks. (a) R*(H, C) ≤ R*(H) (more
information never hurts; the Bayes rule given (H, C) can ignore C). (b) If C = κ_t (oracle regime label), the oracle's
identification error is 0, so for every pair (k, k′) the oracle advantage in identification is ≥ min(π_k, π_{k′})(1 − TV)
and in prediction ≥ min(π_k, π_{k′})Δ(1 − TV) (Lemma Q1, Thm Q4) — i.e. **oracle results overstate end-to-end performance by
at least the lower bounds of §3, and by min(π)·Δ when the regimes are indistinguishable**. (c) A boundary signal alone
(switch times, no identities) removes the detection delay of Thm Q5 but not the identification cost of Thm Q3; boundaries
plus a known schedule are equivalent to identities (negative-control check: error 0).

**6.3 Reporting protocol (proposed for EVAL-HARDEN / BENCH).** For any routed or versioned learner report, per regime and
separately:
1. end-to-end performance R_e2e (no privileged input);
2. oracle-routed performance R_or (the evaluator supplies κ_t) — a *diagnostic*, labelled ORACLE;
3. best-module performance R_best (per query, the best existing module) — the upper bound for any router over these
   modules; R_best ≤ min(R_e2e, R_or) in risk. Note that R_or ≤ R_e2e is **not** guaranteed for a given set of modules (a
   module may serve another regime's inputs better); it is guaranteed for Bayes-optimal predictors (6.2(a));
4. routing accuracy (confusion matrix over regimes, single-example and mixed-batch) and old-to-new routing drift;
5. the information lower bound: the evaluator estimates TV or KL between regime-conditional history laws from labelled
   evaluator-side histories (plug-in or classifier two-sample estimates) and reports the minimum achievable misrouting
   min(π)(1 − TV̂); misrouting below it is a red flag;
6. the **leak detector**: include regime pairs constructed with identical history laws (agreement on the visited support,
   disagreement on query inputs, Cor R1.4). By Thm R1 every non-privileged learner has e_k + e_{k′} ≥ 1 on such a pair; a
   one-sided 95% upper confidence bound on e_k + e_{k′} below 1 is statistical evidence of privileged leakage (labels,
   boundaries + schedule, batch composition, seeds). Check (a): honest routers 0.97, 0.97, 1.02 (95% intervals
   [0.93, 1.01], [0.93, 1.01], [0.97, 1.06]); oracle task id and "count end_task() calls under an alternating schedule"
   both 0.00 and flagged [EMP-ours].

## 7. Scope and limits of these results

* They bound **what any learner can infer** from a given history; they say nothing about how far a given architecture is
  from the bound (that is an empirical question: compare routing error with min(π)(1 − TV̂)).
* Indistinguishability is relative to the learner's behaviour (Cor R1.4); an agent that can act to obtain distinguishing
  observations can beat a passive bound, within Lemma Q2(iv).
* Regime sets are finite here; for continuous regime families use Fano/Assouad-type packing arguments (Thm Q6 is the
  finite version).
* Incompatibility is defined by the loss: regimes that differ in their laws but share a Bayes action (Δ = 0) need not be
  identified at all — routing accuracy is only an instrumental metric (family A/C of the taxonomy).
