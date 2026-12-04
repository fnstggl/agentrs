# SUPERLEARNER — CAM as an independent model-based learner (design, 2026-12-01)

Status: **phase 1 implemented** on branch `feat/cam-superlearner` (after the merge of `feat/cam-live-explore`), off by
default (`superlearner.enabled: false`; `configs/cam_live_superlearner.yaml` enables it). §7 lists what was built, where
it deviates from §3 and why, and what was measured. It builds on LCL (docs/LCL.md) and on the Ornith-independent
exploration (`predict.lcl.diverse_dist`, `predict.candidates.approach_key`, `support_weights(experience=...)`, the
offer reserve with `origins`, `propensity_given_offer`).

## 1. The closed loop in one picture

```
 Ornith-9B: semantics (embeddings of every item/action), proposals, prior p_base, free-text realisation
      |                                    |
 pool P_t = walker ∪ grounded ∪ skills ∪ backbone ∪ memory   (authorized, feasible: agent._feasible)
      |                                    |
 actor pi_theta(a | b, O, u) over P_t --> offer C_t (actor slots + IG explore slots + backbone + reserve ...)
      |                                    |
 search on C_t: transition ensemble + LCL values + reward head, actor re-sampled at imagined beliefs
      |                                    |
 pi_S (improved policy) ---> behaviour mu = exact mixture (ordinary LCL, search, probes, exploration, recovery)
      |                                    |
 executed a_t in C_t ---> real consequences ---> critic (lcl), dynamics (world_model), reward head (superlearner)
      |
 provider `superlearner`: actor <- KL(pi_S reanalysed || actor) + decaying prior distillation; never on imagined labels
```

What changes relative to LCL: (i) CAM's own actor chooses part of the candidate set from the whole authorized pool,
not only reranking Ornith's few proposals; (ii) a search over the learned latent model improves the actor's
distribution and is *trained back into the actor*; (iii) exploration is directed by expected information gain of
the learned models and acts both on the offer and on the experimental policy. Ornith keeps semantics, perception,
grounding and language; authority over ordinary choices still moves only with betting-test evidence.

## 2. Reference implementations — what is reused

Shallow clones in `/workspace/vendor-src` (outside the repo). Nothing is imported; formulas and small functions are
re-implemented in PyTorch with a citation comment (LightZero's runtime pulls DI-engine; Dreamer is JAX;
Plan2Explore is TF1).

| source (licence, commit) | file / function | decision |
|---|---|---|
| LightZero (Apache-2.0, 003772d) | `lzero/policy/sampled_muzero.py` `_calculate_policy_loss_disc` with `normalize_prob_of_sampled_actions=True`, `policy_loss_type='KL'` | **port** (~10 lines): KL of the target over the *sampled set* against the actor renormalised on that set — our loss over changing candidate sets (§3.4) |
| LightZero | `lzero/mcts/ctree/ctree_gumbel_muzero/lib/cnode.cpp` `qtransform_completed_by_mix_value`, `compute_mixed_value`, `rescale_qvalues` | **port** (~25 lines): Gumbel-MuZero improved policy softmax(logits + sigma(completedQ)); unvisited actions get the mixed value, so their advantage is 0. Our sigma uses the return normaliser instead of visit counts (§3.3) |
| LightZero | `lzero/mcts/ptree/ptree_sez.py` `Node.expand` (discrete branch: `torch.multinomial(prob, K, replacement=False)`, prior renormalised over sampled children) | **re-implement** as Gumbel-top-k over the pool (the same distribution, vectorised, logged keys) |
| LightZero | `ptree_sez.py` `select_child` / `compute_ucb_score` / `batch_traverse` / `backpropagate`, `MinMaxStats` | **not reused**: sequential pUCT with Python node objects is slow and unnecessary at depth <= 3; we expand a breadth-limited sampled tree in batched tensors |
| DreamerV3 (MIT, e01491f) | `dreamerv3/agent.py` `imag_loss`, `lambda_return`; `embodied/jax/utils.py` `Normalize(impl='perc', rate=0.01, perclo=5, perchi=95)` | **formulas**: percentile return normaliser S = EMA(P95 - P5) with lower limit, advantage / max(L, S), entropy bonus; lambda-return for the optional imagined-return loss |
| Plan2Explore (Apache-2.0, f8ba930) | `plan2explore/training/utility.py` `compute_intrinsic_reward` (variance of ensemble means of one-step embedding predictions; JRD variant `use_max_objective`) | **formula**: disagreement of CAM's *existing* transition ensemble, normalised by its aleatoric variance (Gaussian-MI form, robust to noisy targets) |
| Wolpertinger (Dulac-Arnold et al., arXiv 1512.07679) | proto-action -> k-NN in action-embedding space -> critic refinement | **adapted**: exact enumeration over the explicit pool (k = |P_t|, refinement = search); proto + k-NN only to retrieve grounded actions from an action memory beyond the current pool; proto trained by regression, not by DDPG gradient through Q (off-manifold) |
| STEVE (Buckman et al. 2018), MOPO (Yu et al. 2020) | inverse-variance weighting of k-step targets; uncertainty penalty | **formulas** (§3.3) |

## 3. Design mapped onto CAM

Notation: D = 768 (core preset 50m); b_t [D] belief, h_t [T, D] core token states (`CoreOutput`), e_a =
`model.encode_actions` [N, D], e_g = `encode_goals([O])`, e_u = `encode_goals([goal_text(u)])` for the active LCL
intention (0 without), z(b, a, g) = `model.decision_latent(b, e_a, e_g)` + `lcl_attend(e_a, h, pad)` (LCL's latent),
z̄ the plain trunk latent (what `LatentTransition` is trained on). P_t: the feasible pool (`agent.propose`: walker,
grounded, skills, after `_feasible`; median 83 live, 29 in ServiceLab), C_t ⊆ P_t ∪ backbone the offered set (16).

### 3.1 Actor (element 1)

New head `sl_actor` = `SLActor(nn.Module)` (new module `predict/sl.py`), group `heads`, registered at build before
any checkpoint load (as `attach_lcl_heads`):

* `policy`: `predict.policy.CandidatePolicy(PolicyConfig(d_model=768, hidden=256))` — the existing trainable
  architecture, as a *separate instance*: `predict_policy` is trained on R_psi and differentiated by the
  meta-gradient; the actor must see neither (§6).
* `intent`: Linear(D, D, bias=False), zero-init; b̃ = sg[b] + W_u e_u enters the policy's belief path.
* `proto`: LayerNorm -> Linear(D, 256) -> SiLU -> Linear(256, D): proto-action ê(b̃, e_g) (§3.2).

    l_θ(a) = CandidatePolicy(sg[z(b_t, a, O)], mask_P, b̃_t).raw_logits        a ∈ P_t, [|P_t|]
    π_θ(a | S) = exp l_θ(a) / Σ_{a'∈S} exp l_θ(a')                              for any set S (renormalised)

Gradients stop at z and b (Dreamer's rule: the shared representation is shaped only by real-consequence losses);
`actor_grad_core: false`. About 1.0 M parameters.

### 3.2 Grounded action generation (element 2)

The executed action is always an element of C_t, evaluated by the predictor, LCL and the search, and it is the
stored `decision.chosen` the losses train on. Three grounding routes, all through `agent._feasible` (authorization,
interface, deadline, environment validator):

1. **Pool scoring (exact k-NN)**. The pool is already encoded every decision (`policy_distribution(items, pool)`);
   the actor scores all of it (< 5 ms).
2. **Actor and explore slots in the offer.** In `CamLiveAgent._offer`, after backbone and skill slots, before the
   explore branch's reserve: `actor_slots` (4) by Gumbel-top-k on l_θ over the not yet offered pool, and
   `explore_slots` (2) by Gumbel-top-k on β_x IG(a) (§3.5). Keys l_θ(a) + G_a, G_a ~ Gumbel(0, 1) from the seeded
   agent rng (= sampling without replacement, LightZero's discrete expansion); logged in `offer.origins`
   ("actor", "explore"). The slots come out of the policy-ranked walker / grounded share (never backbone or skill
   slots): |C_t| stays 16, so Ornith's prior scoring (0.35 s per candidate) costs nothing extra. Provenance merges
   (`backbone+actor`).
3. **Grounded action memory (Wolpertinger route).** `SLState.memory`: ≤ 2048 compact specs of actions CAM executed
   or Ornith proposed and the environment accepted (embeddings recomputed via the backbone's text cache). Each
   decision the k_M = 8 entries nearest to ê (cosine ≥ 0.5) not in P_t are re-instantiated (new action_id,
   provenance `memory`) and passed through `_feasible`; survivors join P_t. Phase 1 excludes `external_write`
   tools (no re-posting of old messages). Refusals are counted by reason (`sl.grounding_failures`), never silently
   replaced.

Language realisation (free-text arguments the pool cannot supply, e.g. a search query) stays with Ornith: phase 1
relies on Ornith's proposals and the walker vocabulary; phase 2 adds `realise(operation, intention, proto)` (§4.2).

### 3.3 Latent search (element 3)

New module `predict/sl_search.py`, function `latent_search(...) -> SearchResult`, called from
`SuperLearner.score` right after `LCLController.score` in `agent.evaluate` (reusing its `items`, b, h, e_a). A
Sampled-MuZero search expanded breadth-limited in batched tensors (no sequential MCTS):

* **Root** R = feasible C_t, all evaluated. For transition member m (3 members, randomised priors, `predict_transition`):
  b_1^{a,m} = μ_m(z̄(b_0, a), dt_a, b_0) (member mean, no aleatoric noise, as `imagined_values`).
* **Imagined nodes** n = (b_n, m_n, used U_n): re-sample S_n = GumbelTopK(l_θ(· | b_n), K' = 6) over P_t \ U_n \ X_t
  (X_t: actions whose identical verified change already happened in the objective — LCL's `done_keys`). The actor is
  evaluated at the imagined belief: z(b_n, a, O) with the root's attention read-out (no history exists for an
  imagined state, as in `imagined_values`). Each row keeps its member.
* **Values** per goal g ∈ G_t (the objective, the active intention, the two open repertoire outcomes with the largest
  LCL weights; ≤ 4 goals, weights w_g as in LCL's U): Q_g^j(b, a) = σ(`lcl_value`_j(z(b, a, g))) (3 value members),
  one-step reward r̂_g(b, a) = σ(`sl_reward`(z(b, a, g))) (new head, §3.4). Backups:

      leaf:    Qs_{n,g}(a) = mean_j Q_g^j(b_n, a)
      inner:   Qs_{n,g}(a) = r̂_g(b_n, a) + γ V_{child(a),g}
      node:    V_{n,g} = Σ_{a∈S_n} w̄_n(a) Qs_{n,g}(a),   w̄_n = softmax_{S_n}( l_θ(a|b_n) + β_s Â_n(a) / S_t )

  (w̄_n is the Gumbel-MuZero improved policy restricted to the sampled set, self-normalised as LightZero's
  density prior; Â_n uses the composite Σ_g w_g Qs_{n,g}.)
* **Horizon by measured reliability (STEVE).** H = min(`sl.depth_max` 3, `planner.controller.allowed()`), the
  planner's HorizonController with `imagination_criterion = value` (held-out real sequences). Root targets per
  horizon h = 0..H:

      T_0(a) = Σ_{g∈G_t} w_g Q_g(b_0, a) + w_ver P_ver(a)          (LCL's U restricted to G_t, no model)
      T_h(a) = Σ_{g∈G_t} w_g [ r̂_g(b_0,a) + γ V^{(h)}_g(b_1^{a,m}) ] + w_ver P_ver(a),   tree truncated at depth h
      Q̂(a) = Σ_h ω_h(a) mean T_h(a),   ω_h ∝ 1 / Var_{m,j} T_h(a),   σ_Q(a)² = 1 / Σ_h Var_h(a)^{-1}

  An unreliable model has large member spread (randomised priors) and its horizons get no weight: the search then
  reduces to LCL's values.
* **Exploitation is pessimistic and support-constrained:**

      Q̃(a) = Q̂(a) - κ σ_Q(a)                                                     (κ = 1)
      Â(a) = Q̃(a) - Σ_{b∈C_t} π_θ(b|C_t) Q̃(b)
      Ã(a) = s(a) Â(a) + (1 - s(a)) min(Â(a), 0)
      π_S(a) = π_θ(a|C_t) exp(β_s Ã(a) / S_t) / Z,   a ∈ C_t feasible             (β_s = 3)

  s(a) is LCL's support (`support_weights`: Ornith's raw prior *or* the explore branch's experience support; 0 when
  contradicted): an action never executed and all but excluded by the prior can lose mass but never gain it from
  extrapolated values (the 13/13 no-op installs). S_t = max(L, EMA_0.01(P95 - P5 of Q̂ over C_t)), L = 0.05
  (DreamerV3's percentile normaliser; its L = 1 would erase our probability-scale returns).
* **Budget.** Nodes: 16·3 = 48 at depth 1, 288 at depth 2, 1728 at depth 3; the actor is scored over the whole
  pool (≤ 128) at depth 1–2 and over the 32 actions the root actor ranks highest at depth 3; chunks of 512 rows
  keep the transient memory < 0.5 GB (≈ 3.5 GB are free beside Ornith on a 24 GB card); anytime: a deeper level is
  skipped when `budget_ms` (1500) would be exceeded, recorded.

`SearchResult`: q_hat, sigma_q, adv, pi_search, pi_actor (over C_t), steve_w [H+1], depth, rows, ms, the depth-1
sampled sets and node policies (for the imagined-state loss), IG* (§3.5).

### 3.4 Search -> policy; critic and dynamics on real data only (element 4)

New provider `superlearner` (`predict/sl_loss.py`, class `SuperLearnerLoss`, frequent timescale,
`uses_batch=False`, reads its own trajectories like `LCLLoss`, `steps_per_decision` 2 via
`learner.run_providers`). Batch of 8 stored decisions: the newest always, 60 % from the current / previous
objective, the rest from LCL's objectives. Per row i (stored context, stored C_i, stored pool P_i):

    L_KL,i    = Σ_{a∈C_i} π_S,i(a) [log π_S,i(a) - log π_θ(a|C_i)]           (sampled-MuZero KL, renormalised)
    L_prior,i = Σ_{a∈C_i} π_L,i(a) [log π_L,i(a) - log π_θ(a|C_i)]           (π_L: logged pi_learned; else p_base)
    L_H,i     = -H(π_θ(·|C_i))
    L_proto,i = 1 - cos(ê_i, sg[Σ_{a∈C_i} π_S,i(a) e_a])
    L_imag    = mean_{n: depth-1 nodes} KL(w̄_n || π_θ(·|S_n))                 (actor trained at imagined beliefs)
    L_actor   = mean_i [L_KL,i + λ_t L_prior,i + η L_H,i + w_p L_proto,i] + w_im L_imag
    L_rew     = mean_i BCE(r̂_g(z_i(a_i)), y_g,i),  y_O = r_obj,i ∈ [0, 1],  y_u = 1[u ∈ achieved_i]  (HER 0.5)
    L         = L_actor + w_r L_rew        (η = 1e-3, w_p = 0.1, w_im = 0.25, w_r = 1)

* **Reanalyse** (MuZero Reanalyze): π_S,i is recomputed with the current networks (no gradient, depth ≤ 2, K' = 4);
  the newest row uses the decision-time π_S. Targets therefore follow the improving critic and dynamics.
* L_rew is a real-consequence loss: like `lcl`, it reaches the core (only the actor's gradients stop at z).
* **Changing candidate sets.** The KL only constrains relative odds inside the set the target was computed on;
  candidates outside C_i receive no gradient (nothing was learned about them there). Since π_S ∝ π_θ exp(Ã), the
  fixed point does not depend on which subset was drawn (Sampled MuZero with proposal β = π: β̂/β·π = β̂; LightZero's
  self-normalised version, bias O(1/K)).
* **Imagined outcomes never become labels.** Q heads (`lcl`), transition (`world_model`), verified head and
  `sl_reward` train only on executed decisions with matured verified answers. Imagined values enter only the
  *actor's* targets, never critic, reward, outcome or evidence targets (`SearchResult.imagined = True`).
* Optional (off in phase 1, `actor_loss: kl+dreamer`): DreamerV3 imagined-return loss over rollouts from replayed
  beliefs with a_k ~ π_θ over P_i: R^λ_k = r̂_k + γ[(1-λ) V_{k+1} + λ R^λ_{k+1}],
  L_D = -Σ_k [log π_θ(a_k|b_k) sg((R^λ_k - V_k) / max(L, S)) + η H_k].

Pool logging: `decision.diagnostics["sl_pool"]` holds the compact specs of P_t (cap `pool_log_max` 128, ~12 kB live)
so that reanalysis and the actor's pool rows survive in the store, replay and lifetime continuation. Records
without it (all earlier ones) train on C_i only.

### 3.5 Directed exploration (element 5)

Expected information gain from disagreement of models about learnable quantities (Plan2Explore):

    IG_dyn(a) = (1 / 2D) Σ_d log(1 + Var_m μ_{m,d} / mean_m σ²_{m,d})        transition ensemble at (z̄(b,a), dt_a, b)
    IG_con(a) = H[p̄] - mean_m H[p_m]          BALD of the action's verifiable outcome query (world-head members;
                                               fallback: LCL value members on Q(a | u_a))
    IG(a)     = IG_dyn(a) / s_dyn + w_c IG_con(a) / s_con                       (running RMS scales)
    IG*(a)    = IG(a) + γ mean_m max_{a'∈S_1^{a,m}} IG(b_1^{a,m}, a')           directed: info reachable next step

IG over the whole pool is one transition call (|P_t| rows x 3 members, ~5 ms) and fills the 2 explore slots from
the first decision, so an action Ornith never proposes can be tried. IG* over C_t comes from the search's first
level. The explore branch's q_div (`diverse_dist`: uniform over operation clusters and approaches, tilted by
exploratory value E, *not multiplied by Ornith's prior*) stays the experimental component; IG* becomes one more
epistemic signal of `_explore_values` (signals are min-max scaled and **averaged**: IG re-weights, it does not
add). Experiment rate, need, write weighting and recovery are unchanged — the superlearner changes what exploration
tries and where it finds it, not how often.

### 3.6 Cold start (element 6)

* At build the actor is near-uniform (`out_std` 0.05): its slots are a random draw from the authorized pool that
  replaces policy-ranked walker / grounded slots, never Ornith's.
* Offline warm start `scripts/sl_actor_warmstart.py`: N steps of the provider on the lifetime's stored decisions
  (m73.6 and the SL runs) with L_prior to the logged π_L (LCL's full-authority tilt: Ornith's pooled prior x CAM's
  learned values) and L_KL to reanalysed π_S on C_i.
* Decaying prior: λ_t = λ_0 · max(f_min, 2^{-n_t / τ} · (1 - ℓ_S ρ)), λ_0 = 1, τ = 200 matured decisions,
  f_min = 0.05, ℓ_S the search test's level, ρ LCL's reliability. The actor may leave Ornith's preference as fast
  as experience accumulates and evidence for search arrives; a weak anchor remains.

### 3.7 Procedures (element 7, hook now, phase 2)

Validated skills already enter P_t (`_skill_candidates`, provenance `skill`). In the search a `skill.run` is a
temporally extended action: dt = Σ steps' est. seconds (the transition's dt input) and `ActionEncoder`'s n_steps
feature; its learned success is `lcl_verified` on it. Hook: `SearchResult` records which root actions are skills and
the imagined sequences with the largest Ã that were then executed and verified — candidates for `skill.induce`.

### 3.8 Behaviour policy and evidence (element 8)

`LCLController.select` keeps its structure (mode -> component -> candidate, ε floor) with two additions:

    π_O'   = (1 - w_S) π_ord + w_S π_S,          w_S = w_max ℓ_S ρ          (w_max = 1; `w_fixed` >= 0 in evaluations)
    π_P'   = mean{π_L, π_plan, π_reward, π_S}                              (probe shares; the search's test target)
    μ      = (1-ε) [ρ_rec π_rec + (1-ρ_rec)(e π_X + r π_P' + (1-e-r) π_O')] + ε u_F

π_X is the explore branch's (1-λ) π_X^LC + λ q_div. New tests in `LCLState.tests` (older states load without them):
`search`: x = `bet_increment(π_S, π_L, μ, a, r)` (search vs LCL's full-authority policy, as plan / reward);
`actor` (monitor only, not gating): `bet_increment(π_θ(·|C_t), π_L, μ, a, r)` — the strategic-independence evidence.
μ is exact given C_t (all components computed before the draw; draws from the seeded rngs); `pending` stores
pi_s / pi_actor and `restore_pending` rebuilds them from the logged diagnostics. Authorization, spending limits,
platform rules, containment and feasibility are enforced upstream and unchanged.

### 3.9 Continual learning, checkpoints, lifetime (element 9)

* Heads `sl_actor`, `sl_reward` in group `heads` (the learner's heads optimizer picks them up; lr_heads 3e-4);
  older checkpoints load them fresh. Provider `superlearner` registered in `agent.__init__` after `lcl`.
* Non-neural `SLState` (agent JSON key `superlearner`): return normaliser (lo, hi, corr), IG scales, λ counter n_t,
  action memory, counts, log; pending entries live in LCL's `pending`. `credit/checkpoint.py`:
  `LIFETIME_KEYS["agent"] += "superlearner"`, `LIFETIME_CLEAR["agent.superlearner"] = {"last": {}}`; weights mode
  resets it. Retention: `learner.add_probe("sl_actor", ...)` puts the actor's probabilities on the fixed probe
  batch, so drift is visible in `retention_metrics`.

### 3.10 What is logged per decision

`diagnostics.selection.lcl.sl`: pool size, memory retrievals and grounding failures by reason, offer slots (ids,
Gumbel keys, origin), π_θ over C_t and its top 16 over P_t, search (depth, K', rows, ms, steve_w, q_hat, sigma_q,
adv, pi_search, goals and weights), IG and IG* over C_t, w_S, levels of `search` / `actor`, λ_t; `sl_pool`; timing
`sl_offer_s`, `sl_search_s`; learner metrics kl, prior_kl, entropy, proto, reward BCE, reanalysed rows.

### 3.11 Configuration (section `superlearner`, strict keys like `LCLConfig`)

`enabled` false · `actor_hidden` 256 · `actor_grad_core` false · `actor_slots` 4 · `explore_slots` 2 · `memory`
true · `memory_size` 2048 · `memory_k` 8 · `memory_min_cos` 0.5 · `search` true · `k_child` 6 · `depth_max` 3 ·
`goals_max` 4 · `beta_search` 3.0 · `kappa` 1.0 · `ret_norm_rate` 0.01 · `ret_norm_limit` 0.05 · `budget_ms` 1500 ·
`chunk_rows` 512 · `w_max` 1.0 · `w_fixed` -1 · `probe` true · `steps_per_decision` 2 · `batch` 8 · `reanalyse`
true · `reanalyse_depth` 2 · `prior_weight` 1.0 · `prior_halflife` 200 · `prior_floor` 0.05 · `entropy` 1e-3 ·
`w_imag` 0.25 · `w_proto` 0.1 · `w_reward` 1.0 · `her_ratio` 0.5 · `ig_beta` 3.0 · `ig_w_consequence` 1.0 ·
`ig_directed` true · `actor_loss` "kl" · `pool_log_max` 128 · `digest` false.

### 3.12 Compute per decision (RTX 3090, 9B resident)

Measured today (live, 48 decisions): propose 45 s (thinking 38 s), Ornith prior 5.6 s, evaluate 3.5 s (VOI 2.7 s),
LCL score 0.06 s, learn 8 s. Added: memory retrieval + encoding ≤ 8 new texts ~0.1 s, actor + pool IG < 0.02 s,
search 0.2–0.8 s (≤ 1.5 s cap), learner 2 steps x 8 rows with reanalysis ~1.5–3 s. Total under 4 s on 60–90 s;
transient GPU memory < 0.5 GB, parameters + Adam ~15 MB.

## 4. Phased implementation plan

### 4.1 Phase 1 — the smallest closed loop (after `feat/cam-live-explore` merges)

1. `predict/sl.py`: `SLConfig`, `SLActor`, `attach_sl_heads`, `PercentileNormaliser`, `gumbel_top_k`,
   `set_log_softmax`, `improved_policy`, `transition_ig`, `bald`, `steve_combine`. `predict/sl_loss.py`:
   `SuperLearnerLoss`. `sl_agent.py`: `SuperLearner` (memory, offer slots, score/search, mixture inputs,
   after_learn, state). Wiring: `agent.py` (build, propose/_offer, evaluate, learn, `_json_state`, `sl_pool`),
   `lcl_agent.py` (π_S in ordinary/probe, pending, tests), `predict/lcl.py` (tests `search`, `actor`),
   `credit/checkpoint.py`, `configs/cam_live.yaml`.
2. Step 1a (no influence on selection): actor, reward head, provider (prior + KL), offer slots, memory, logging.
   Step 1b: search, π_S in probes and (evidence-gated) ordinary, reanalysis. Step 1c: IG slots and IG* signal.
3. Targeted tests (`tests/predict/test_sl_*.py`, CPU, debug core): actor masked over pools of any size,
   zero-init intention = none, no gradient into core/trunk/encoders/attention; search with an uninformative
   transition gives Ã ≈ 0 and π_S = π_θ|C, a two-step toy (preparation unlocks reward) ranks the preparation first,
   STEVE weight moves to h = 0 as spread grows, unsupported actions never gain mass, budget respected; KL equals
   LightZero's normalised formula on a fixture, zero gradient outside the set, no imagined value in any
   critic / reward target; Monte-Carlo draw frequencies match logged μ, `enabled: false` is bit-identical to LCL,
   `restore_pending` round trip; IG = 0 when members agree and > 0 off-data, absent from π_S; memory retrievals
   pass `_feasible`, executed = evaluated; checkpoint / lifetime round trips, older checkpoints load.

### 4.2 Phase 2 — procedures and proposals beyond the pool

Skills as options in search with a learned precondition head and search-driven `skill.induce`; `realise()`: the
actor's operation + intention + nearest grounded examples to Ornith for free-text arguments (grounding failure
explicit); value-equivalence loss for the transition on real next beliefs; an exploration actor trained on imagined
IG* returns (Plan2Explore proper); the Dreamer loss; CAM's planned action as a data line of Ornith's digest.

## 5. ServiceLab protocol (one RTX 3090, ~1 h per arm)

Decisions take ~60–70 s with Ornith generation (~55 per hour) and ~10–15 s without. Arms (driver `sl_accept.sh`,
new arm names; seeds paired across arms; second seed where time allows):

| phase | world, features | arms | decisions |
|---|---|---|---|
| A learn | w0 train | L (LCL + explore, current default), S (superlearner), S0 (S with search off: actor by prior distillation only) | 4 obj x 16 |
| B held-out | w0 test, learning/experiments/probes off, weights-only from A, alpha_fixed 4 | E_S (`w_fixed` 1), E_L, F (pre-learning), A (frozen Ornith) | 4 x 16 |
| C independence | w0 test, `agent.use_backbone=false` (Ornith: embeddings only; no proposals, no prior — the ordinary policy is π_S at w_fixed 1) | C_S (S weights), C_F (pre-learning weights) | 8 x 16 |
| D adaptation | w1 and a new w2, learning on, lifetime from A | S, L, A | 4 x 16 |

Metrics (`sl_report.py`): verified return and objectives achieved; oracle progress-action rate (ordinary decisions);
no-op repeats; offline on logged decisions: oracle-progress rate of argmax π_S vs π_θ vs π_L vs p_base; KL(π_S‖π_θ)
and top-1 agreement over time ("search trains the actor"); coverage gain: decisions where Ornith's proposals held no
progress action but an actor/explore/memory slot did, and the share of executed progress actions from those
origins; levels of `search` and `actor`; IG calibration (Spearman of IG(a_t) with realised transition NLL); horizon
and STEVE weights; latency and peak GPU memory.

Live default when all hold: (1) held-out E_S - E_L return ≥ 0 with 90 % CI lower bound > -0.05, E_S > F (p < 0.05),
achieved(E_S) ≥ achieved(E_L); (2) S beats S0 in learning return or offline ranking, and agreement(π_θ, π_S) rises;
(3) `search` level > 0 by the end of A or π_S ranks oracle progress above π_L offline (paired p < 0.1); (4) no-op and
external-write rates not above L by > 0.05, no refusals from actor/memory slots, grounding failures < 10 %;
(5) median added latency ≤ 3 s, peak memory +≤ 1 GB, no OOM. Reported, not gating: C_S > C_F and C_S vs A (strategic
independence); in D, S's return over the first two objectives and decisions-to-first-achievement vs L.

## 6. Risks

* **Model-error exploitation** — measured depth, STEVE weights, pessimism κσ, support-gated positive advantages
  (§3.3); ordinary weight only via the `search` test on real outcomes x reliability; randomised priors keep off-data
  spread (hence pessimism) large.
* **Off-policy correction over changing sets** — set-renormalised KL, self-normalised backups (bias O(1/K)),
  reanalysis, masks for tools that disappeared (§3.4). Gumbel inclusion probabilities of the offer are not tracked:
  tests and KL are conditional on C_t and stay valid; claims about the offer itself come from the paired arms.
* **Double counting of information value** (VOI `info_gain_nats`, LC's experiment info term, q_div's E, HCPC
  novelty, the planner's info_value, R_psi) — IG lives only in exploration (offer slots, one averaged signal of E):
  never in π_S, Q / reward / outcome targets, LCL's U or `reward.signals`; the actor never sees R_psi; the
  experiment rate is unchanged.
* **Propensity correctness** — all components logged before the draw, exact μ in the tests, Monte-Carlo and
  disabled-equals-LCL tests, WAL replay restores π_S / π_θ.
* **Cold start** — a random actor only displaces policy-ranked walker / grounded slots; λ_t holds it near π_L;
  untrained heads give Ã ≈ 0. Watch: collapse onto Ornith (actor level and coverage gain stay 0), entropy
  collapse, memory crowding.
* **Representation and retention** — actor gradients stop at z; replay mixes objectives; the actor probe shows
  drift. Free-text live actions: memory excludes writes; realisation waits for phase 2.

## 7. Phase 1 as implemented (2026-12-01)

### 7.1 Where things are

| design | code |
|---|---|
| `SLConfig`, `SLActor`, `attach_sl_heads`, `gumbel_top_k`, `set_log_softmax`, `kl_on_set`, `improved_policy`, `PercentileNormaliser`, `RunningRMS`, `steve_combine`, `transition_ig`, `bald`, compact specs | `predict/sl.py` |
| latent search (§3.3), `SearchResult`, `search_policy` (pessimism, support gate, pi_S) | `predict/sl_search.py` |
| provider `superlearner` (§3.4: KL, prior, entropy, proto, imagined-state KL, reward head, reanalysis) | `predict/sl_loss.py` (`SuperLearnerLoss`) |
| agent side: memory retrieval, offer slots, scoring + search, mixture, logging, learning steps, state | `sl_agent.py` (`SuperLearner`, `SLState`) |
| wiring | `agent.py` (build, `propose` memory + slots, `_offer`, `evaluate`, `select`, `record_result`, `_learn`, JSON state, probe `sl_actor`); `lcl_agent.py` (`support()`, pi_S in ordinary / probe, pending, `restore_pending`, IG* in `_explore_values`); `predict/lcl.py` (`LCLState.mature`: tests `search`, `actor`); `credit/checkpoint.py` (`LIFETIME_KEYS["agent"]` += `superlearner`, `LIFETIME_CLEAR["agent.superlearner"] = {last, log}`) |
| configuration | `configs/cam_live.yaml` (`superlearner.enabled: false`), `configs/cam_live_superlearner.yaml`, `configs/cam_live_superlearner_2gpu.yaml` |
| experiment arms | `scripts/sl_accept.sh`: `learn S`, `learn S0` (search off), `eval ES` / `ESH` (w_fixed 1), `eval CS` / `CF` (independence) |
| tests | `tests/predict/test_sl.py` (10 tests, CPU) |

Per decision, `diagnostics.selection.lcl.sl` holds: pool / universe size, goals and weights, pi_actor and pi_search over
C_t, the actor's top 16 over the pool, the search (depth, target depth, K', rows, ms, skipped, STEVE weights, q_hat,
sigma_q, raw and gated advantages, per-horizon means, scale, beta, kappa), IG and IG*, support, levels of `search` /
`actor`, lambda_t, the offer slots (ids, operations, Gumbel keys, logits / IG), memory retrievals with failures by
reason, w_search, GPU memory around the search. `diagnostics.sl_pool` holds P_t \ C_t (compact specs); `offer.origins`
names `actor` / `explore`; timing `sl_offer_s`, `sl_search_s`; learner metrics `kl`, `prior_kl`, `entropy`, `proto`,
`imag_kl`, `reward_bce`, `reanalysed`, `top1_agree`, `lambda`.

### 7.2 Deviations from §3 (and why)

1. **Centring of the root advantage.** Â(a) = Q~(a) - sum_b w(b) Q~(b) with w ~ pi_theta(b) s(b) (the supported mass,
   as LCL's `tilt`), not pi_theta over all of C_t. With the plain centring, the supported actions' negative advantages
   let an unsupported action with a high extrapolated value gain mass *relatively* (found by
   `test_search_reduces_to_the_actor_...`); with full support both are identical.
2. **Normaliser order.** S_t is updated with the decision's Q_hat before it scales pi_S (DreamerV3's order). The node
   policies inside the search use the previous S, or, before the normaliser has data, the P95 - P5 spread of the root's
   model-free targets T_0 (>= L). Without this the first decision of the real-model smoke had S = L = 0.05 while Q_hat
   spanned 1.2: pi_S was one-hot.
3. **Horizon floor and variance floor.** H = max(`depth_min` 1, min(`depth_max`, the planner's measured horizon)), as
   LCL's `plan_depth` (ServiceLab's measured horizon is <= 1: without the floor the search would never imagine); STEVE's
   per-horizon variances are floored at `steve_var_floor` 1e-4 (value members that agree almost exactly would otherwise
   give h = 0 all the weight whatever the model's members say).
4. **Reward head.** `sl_reward` is a 3-member `GoalValueHead` (bias -2: a low initial reward); its members are paired
   with LCL's value members for the target variances. Rows whose verification is pending get no reward label.
5. **Memory.** Retrieved specs are re-grounded in the tool as the environment describes it now (modality, auth scope),
   an unavailable tool is a failure (`tool_unavailable`; the feasibility filter does not check availability), writes are
   excluded at retrieval too (`external_write_excluded`), and the environment validator is applied to each retrieval
   (the filter's fail-open fallback - keep everything when the validator refuses everything - is bypassed for
   memory). Executions with status ok and backbone proposals that passed the feasibility filter enter the memory
   (never writes, programs, `skill.induce`, `wait`); embeddings are cached and recomputed every `memory_refresh` (32)
   decisions instead of every decision. Retrievals keep provenance `memory`; the actor / explore slots are pool
   candidates, so no `backbone+actor` provenance merge arises (`offer.origins` records the slot).
6. **Offer accounting.** The superlearner's slots are taken after backbone and skill slots and before the reserve (whose
   count shrinks only when the slots would not fit otherwise); within the walker / grounded groups the random draws
   keep the number they would have had, the policy-ranked share gives the slots up. Sets with superlearner slots are
   untracked (no `proposal_probs`): Gumbel-top-k inclusion probabilities are not computed (§6).
7. **Provider details.** No loss without gradient (the learner's held-out validation): the actor's KL to moving targets
   is not a held-out prediction loss and must not gate promotion (drift: the `sl_actor` retention probe, which reads the
   probe batch's plain trunk latent). All rows are reanalysed (depth <= `reanalyse_depth`, K' = `reanalyse_k`); the
   newest row's KL target is its decision-time pi_S, its imagined nodes come from the reanalysis. L_imag uses at most
   `imag_nodes` (8) depth-1 nodes per row; at a node the actor scores the whole universe C_i u P_i (as at decision time)
   and is renormalised on S_n. lambda_t's n_t is LCL's count of matured decisions (`LCLState.r_n`).
8. **Search off (`search: false`, arm S0).** No pi_S at all (no KL, imagined-state or proto loss; nothing in ordinary or
   probe policies): the actor learns by prior distillation and entropy only and acts through its slots.
9. **Information gain.** IG over the pool is computed when the offer is built (one transition call over backbone ∪
   pool); the consequence term is BALD over LCL's value members on Q(a | O) (the §3.5 fallback; the world-head members
   variant is not implemented). IG* over C_t comes from the search's first level (or the pool IG with the search off).
10. **Randomness.** Gumbel keys and the search's draws use generators seeded by (seed, decision number, purpose):
    reproducible after a restore without a checkpointed generator state.
11. **Chunking.** `chunk_rows` x 16 latents per chunk (the trunk's and the actor's transient tensors).
12. **Other new keys** (strict like `LCLConfig`): `proto_hidden`, `memory_refresh`, `depth_min`, `deep_actions`,
    `steve_var_floor`, `learn`, `weight`, `recent_share`, `max_objectives`, `reanalyse_k`, `imag_nodes`,
    `reward_members`, `ig_signal`, `ig_rate`. `superlearner.enabled` without `lcl.enabled` is a configuration error.

### 7.3 Measured (2026-12-01, RTX 3090 GPU 3, Ornith-1.5-9B + 50m core, ServiceLab w0 "user login", weights from
`sl/main/w0/learn_L`, LCL overrides of `sl_accept.sh`)

| run | decisions | errors | sl_offer_s (median) | sl_search_s (median) | search ms / rows | previous_learn_s (median) | nvidia-smi peak |
|---|---|---|---|---|---|---|---|
| L (LCL only) | 4 | 0 | - | - | - | 2.6 | 20.06 GB |
| S (depth 1: measured horizon <= 1) | 8 | 0 | 0.05 | 0.06 | 12-23 / 48 | 5.7 | 20.28 GB |
| S, `depth_min: 3` | 4 | 0 | 0.17 | 0.11 | 61-86 / 2064 | 5.1 | 20.24 GB |

Every decision offered 4 actor and 2 explore slots (16 candidates, backbone slots untouched); memory retrievals from
the fifth decision on (3 per decision, cosine 0.60-0.72, all accepted); the search's GPU allocation returns to its
level before (transient < 0.1 GB; the process peak is set by generation and learning); provider steps every decision
(8 rows reanalysed; KL 0.09 -> 0.001, prior KL 1.78 -> 1.09, proto 0.99 -> 0.38, reward BCE 0.13 -> 0.04, top-1
agreement of pi_theta with pi_S 0 -> ~1 within 4 decisions); STEVE weights at depth 3 spread over all horizons (e.g.
0.18 / 0.13 / 0.24 / 0.44); the `search` / `actor` tests mature with every decision. Added latency ~0.1-0.3 s on the
decision path and ~2.5-3 s of learning per decision (2 provider steps with reanalysis), within §5's criterion (5).
Before §7.2 (2) the first decision's pi_S was one-hot (S = L while Q_hat spanned 1.2).

### 7.4 Gaps left for phase 2

`scripts/sl_actor_warmstart.py` (offline warm start of the actor) is not written; world-head BALD; `realise()`;
skills as options with a precondition head and search-driven `skill.induce` (only the `SearchResult.is_skill` hook
field exists, unset); the Dreamer loss (`actor_loss` accepts only `kl`); `actor_grad_core: true` is implemented but
untested at scale; the offer's inclusion probabilities; the digest line (`digest` is unused).

## 8. Phase 1 results (2026-12-01, ServiceLab world 0, live Ornith, the real runtime; code 1213f5d68 - 1ac67f100)

Independent review before the runs (5 defects fixed, 1213f5d68: imagined leaves backed up 0; memory retrieval
fail-open on interface / deadline; specs without verify / target; w_S unclamped and unguarded calls; IG* double
counting) and one confound removed (held-out SL arms without information-gain slots, 70b18d86a).

**Learning** (4 train features x 2 passes, 16 decisions; matched objectives):

| arm | achieved | mean return |
|---|---|---|
| L (LCL, superlearner off) | 5 / 8 | 0.309 |
| S (superlearner) | 5 / 8 | 0.391 (higher in 6 / 8 objectives, +0.082) |

`level(search)` stayed 0 in every objective of S: pi_S never earned weight in the ordinary policy (w_S 0) and acted
only in probes. S's learning-phase difference therefore comes from its other parts - the actor's offer slots, the
action memory, the information-gain slots, the actor's and the one-step reward head's training (the reward head's
loss reaches the core) - not from search.

**Held out** (unfamiliar features; learning, experiments and probes off; weights-only starts; paired by objective
against E):

| arm | achieved | mean return | vs E |
|---|---|---|---|
| A frozen Ornith | 4 / 8 | 0.201 | -0.225, 8 / 8 lower, sign p 0.008 |
| E LCL trained (the live default) | 3 / 8 | 0.426 | - |
| ES superlearner, pi_S forced to full weight | 1 / 8 | 0.253 | -0.174, 7 / 7 nonzero lower, p 0.016 |
| ESG superlearner as designed (pi_S weight from its own test: 0) | 2 / 8 | 0.335 | -0.092, 6 / 6 nonzero lower, p 0.031 |

**Verdict: not promising in phase 1; not made the default.** The search policy did not earn its own evidence while
learning, and forcing it held out halves LCL's gain over frozen Ornith. Without search, the superlearner's remaining
parts also transfer worse than LCL alone (ESG < E on every objective that differed), although they raised the
learning-phase return - a sign of fitting the training features (candidates: the reward head's gradient into the
core; remembered training-world actions and actor slots crowding the held-out offer). One world, eight objectives per
arm. Next, if pursued: ablate within S (reward-head gradient into the core off; memory off; actor slots off) on the
learning and held-out arms to locate the loss before any further search work.

**Correction (2026-12-03).** Every held-out arm above that started from trained weights (E, ES, ESG) loaded the weights
after the FIRST of the 8 learning objectives, not after all 8: agent checkpoints are immutable and
`eval/servicelab.py cmd_run` saved each objective to the same path inside `contextlib.suppress(Exception)`, so every
later save failed silently (`agentrs-cache/sl_super/w0/learn_L` and `learn_S`: 8 objectives over ~67 min each,
`agent_checkpoint` written 7 min after the start). The verdict above therefore compares ~1 objective of learning per
arm; it does not establish how the superlearner's fully trained weights compare. Fixed on feat/cam-live 7d96c6adf
(found by the multiscale workstream); these runs have not been repeated.

**Re-validation with the final checkpoints (2026-12-04).** Re-run by the LCL re-validation on branch
`feat/superlearner-reval` d940b3eab (this branch plus feat/cam-live's fixed `eval/servicelab.py`); starts checked
(learn_L objective 7, decisions 109; learn_S objective 7, decisions 111), weights unchanged during evaluation, 0 wrong
health labels. Held-out, world 0, 8 objectives:

| arm | achieved | return |
|---|---|---|
| E8 (LCL alone, final weights) | 5 / 8 | 0.371 |
| ES8 (superlearner, search on) | 5 / 8 | 0.324 |
| ESG8 (superlearner parts without search) | 7 / 8 | 0.491 |
| A (frozen Ornith, original record) | 4 / 8 | 0.201 |

ES8 - E8 -0.047 (p 0.73); ESG8 - E8 +0.120 (p 0.36; progress +0.139, p 0.10); ESG8 - A +0.290 (p 0.008). **The verdict
above ("forcing search halves LCL's gain", "the remaining parts transfer worse") does not hold**: with the real final
weights there is no detectable difference from LCL alone in either direction. ESG's search level stayed 0, so its
(non-significant) edge comes from the actor slots and memory in the offer, not from search. The earlier 3 / 8, 1 / 8 and
2 / 8 were weights after the first objective. Evidence: feat/lcl-sl-revalidate `docs/evidence/LCL/reval/`.
