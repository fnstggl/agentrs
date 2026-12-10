# Claims (append-only; see SCHEMA.md)
- [C-RETG-1] 12-nines retention cannot be established from benchmark accuracy: with 0 failures the 95% upper bound needs n ≥ 2.996·10¹² independent distinct queries per model state (34.7 days at 10⁶/s); a benchmark with N distinct inputs can certify at best ≈3/N; every update, clustering (design effect 1+(m−1)ICC) and common-mode causes (env change flips ~all outputs) make trials non-independent — [THM-ours] theory/RETENTION_GUARANTEES.md §2; numbers results/retention/examples.json E0
- [C-RETG-2] Thm 1 (closure invariance): immutable dependency closure + deterministic evaluation ⇒ bit-identical outputs on the whole domain D for unboundedly many later updates; retention invariant for immutable pathways = write-set(every learning operator) ∩ closure(P) = ∅ — [THM-ours] theory/RETENTION_GUARANTEES.md §3.1
- [C-RETG-3] Projected gradient + Adam does NOT preserve protected outputs (drift 1.30 after 50 steps) while projecting the final Adam displacement does (≤4.3·10⁻¹⁵ after 200 steps, new-task loss 1.1·10⁻⁹) — [EMP-ours] results/retention/examples.json E5
- [C-RETG-4] Dense null-space updates are tolerance-exact, not bitwise, in float64 (0/12 probes bitwise; drift 3.6·10⁻¹⁶ → 2.1·10⁻¹⁵ over 200 updates); support-disjoint updates (weights multiplying exact zeros) stay bitwise for 200 updates (Lemma Z) at lower plasticity — [THM-ours] §3.2 + [EMP-ours] E5, tests/test_verify.py
- [C-RETG-5] Exact analytic (ridge) learners are joint-equivalent but not output/score-retentive with shared capacity: incompatible tasks task-1 R² 1.0 → −26.1 with ‖W−W_joint‖=1.7·10⁻¹⁶ (E1); random facts beyond capacity task-0 R² 1.0 → 0.195, identical to joint ridge (E2); exact output retention iff Z₁A'⁻¹Z₂ᵀ=0 — [THM-ours] §3.3 + [EMP-ours] E1–E3
- [C-RETG-6] Disjoint-support ridge features retain old outputs bitwise in floating point (100/100 probes over 5 further tasks); one shared bias feature destroys it (0/100, max change 12.2) — [THM-ours] Thm 3c + [EMP-ours] E4
- [C-RETG-7] A bit-frozen expert is not retained end-to-end if the router is re-fitted: 39.5% / 30.8% / 15.6% / 2.5% / 0.02% of task-1 inputs re-routed at separations 0.5/1/2/4/8; refinement routing (frozen old router keeps every input it accepts) is bitwise on the whole acceptance region but captures 99.1%…0% of task-2 inputs — [THM-ours] Thm 4 + [EMP-ours] E6, test_thm4
- [C-RETG-8] Softmax gating is never exactly retentive in exact arithmetic when an expert is added; in float the old gates are bit-identical only when the new logit is ≲ −36.7 (f64) / −16.6 (f32) below the max (measured: f64 differs at −30, equal at −37; f32 differs at −10, equal at −20) — [THM-ours] Thm 4c + [EMP-ours] E7
- [C-RETG-9] On this machine, with the environment fixed, 26 tested numpy/scipy/torch/AnalyticLearner computations were bit-identical within and across fresh processes; thread count 1→2, OpenBLAS kernel path, MKL CNR branch, ATen ISA, numpy SIMD dispatch, FTZ set by torch, batch composition and library each changed bits of some computation — [EMP-ours] results/retention/DETERMINISM.md
- [C-RETG-10] Batch composition changes bits: row i of a batched product equals the single-row result in 0/256 cases (numpy f64/f32, torch Linear/MLP); the evaluation protocol must be part of a protected computation's closure — [EMP-ours] results/retention/DETERMINISM.md
- [C-RETG-11] AnalyticLearner predictions re-solved from (S,B) change with thread count (1,276/1,280 probes, ≤6.1·10⁻¹⁵), predictions from a materialised readout W do not (only the OpenBLAS kernel path changes them): frozen analytic modules should persist W — [EMP-ours] results/retention/DETERMINISM.md
- [C-RETG-12] Honest claim available to the lab: zero retention failures of protected computations BY CONSTRUCTION under conditions C1–C7 (complete closure, write-set disjointness, pinned environment incl. threads/ISA/batch protocol, checksummed persistence, ECC + re-hashing, protected routing, governed revision); a numeric 1−10⁻¹² rate is a hardware-reliability claim the lab cannot currently substantiate — [THM-ours] theory/RETENTION_GUARANTEES.md §6
- [C-RETG-13] Hardware residual: this host has ECC SECDED; 22 corrected, 0 uncorrected DRAM errors in 214.4 days on 512 GiB, all on 1 of 16 DIMMs (fleet literature: 25,000–70,000 errors/10⁹ h/Mbit, >8% DIMMs/yr, Schroeder et al. SIGMETRICS 2009 [PR]; "a few mercurial cores per several thousand machines", Hochschild et al. HotOS 2021 [PR]) — [EMP-ours] EDAC counters, theory §4
- [C-AUD1-1] CAM Live (c8db8c48a) trainable state = 85.6 M params: experiential 55.1 M (core 36.6 M, tokenizer 6.0 M incl. a detached/frozen 5.0 M semantic projection, trunk 4.7 M, feature map 3.3 M, lcl_attend 2.4 M), heads 8.4 M, LoRA 13.9 M + latent bridge 7.3 M, intrinsic reward R_psi 0.95 M; backbone Ornith-1.5-9B frozen — [CODE nn/model.py:53-80, nn/backbone.py:218-273] + [EMP-ours] audit/CAM_LIVE_AUDIT.md §1 (run-22 ckpt_00000266 headers)
- [C-AUD1-2] Over the whole live lineage (run-1 init m73.6 → run-22 last m4597.13, 23 verified warm-start links) relative weight change ||Δθ||/||θ|| = 5.8 % experiential, 18.8 % heads, 0.40 % LoRA+bridge, exactly 0 for R_psi — [EMP-ours] audit/cam_live_param_changes.json (audit/scripts/cam_param_changes.py)
- [C-AUD1-3] Runs 18→22: cumulative experiential displacement 2.63 % ≈ root-sum-square of the five per-run displacements (2.66 %): per-run weight changes are nearly uncorrelated (random-walk drift, not accumulation) — [EMP-ours] audit/cam_live_param_changes.json
- [C-AUD1-4] In live run 22, 656/717 frequent updates were LCL per-decision steps on targets that are almost all zero (verified positives 0/717 batches, mean target 1.9e-4); median grad norm 1.2e-4 yet median ||Δθ_exp|| 0.10 (Δ/||g|| ≈ 700 vs 0.05 for matured-outcome steps, AdamW scale invariance); they make 84 % of the summed core step length and 83 % of the summed belief probe drift, and exclude the retention penalty — [EMP-ours] run-22 learner/learner_updates.jsonl; [CODE credit/learner.py:380-400, predict/lcl.py:343-430]
- [C-AUD1-5] Learned weights had no decision authority in live run 22: LCL alpha = 0.0 in 218/218 decisions, max learned U per decision ≤ 0.0062; LA residual TV ≈ 0; ~70 % of executed actions decided by the frozen LLM's in-context generation — [EMP-ours] run-22 decisions.jsonl; sub-auditor 1c [CODE agent.py:3582-3615, lcl_agent.py:401-548]
- [C-AUD1-6] CAM's own promotion gate detected forgetting (retention drop > 0.1) and rolled back 3 times within runs, but is blind across warm starts (first promotion of a run has no baseline); decision agreement with frozen reference policies on 3 old task families fell 1.0 → 0.25 / 0.125 / 0.0 by run 22 and was promoted (24-record sets) — [EMP-ours] learner/promoted/promotions.jsonl of all live runs; [CODE credit/checkpoint.py:948, 972-990]
- [C-AUD1-7] A rollback restores weights but clears all optimizer moments (promoted checkpoints keep no optimizer state): run-22 Adam step counts 1-94 after rollback vs 2740 at its init; frequent updates have no held-out guard — [CODE credit/checkpoint.py:1190-1206, credit/learner.py:1408-1493] + [EMP-ours] audit/cam_live_optimizer_state.json
- [C-AUD1-8] Semantic adapters (LoRA + bridge) are effectively frozen in live: 0/6 slow steps accepted in run 22 (guard reverts), adapter lr at its 1/16 backoff floor (3.125e-6), no optimizer state; R_psi never updates (0/217 meta-updates; constant zero verified utility) — [EMP-ours] run-22 learner_updates / meta_updates; audit/cam_live_optimizer_state.json
- [C-AUD1-9] Every learned readout (heads, Bayesian fast layer on phi with forgetting 0.999 and reset at warm start, anchors, predictor cache) reads a trunk changed by every frequent step; replay re-encodes raw items through the current network; nothing is protected except the frozen backbone and the detached semantic projection; retention regularises only b and z_chosen on 8 anchors in 61/717 run-22 updates — [CODE learning_api.py:58-94, credit/retention.py:47-49,160-183, nn/fast.py:704-730, agent.py:4668] + [EMP-ours]
- [C-AUD1-10] LCL n-step value targets are bootstrapped from the online network (no target network) and the world model's latent transition regresses a stop-gradient b_next of the same network (self-predictive, collapse-prone) — [CODE predict/lcl.py:388-404, predict/providers.py:54-66,220-226]
- [C-AUD1-11] No previous CAM experiment measured retention on genuinely held-out tasks or a performance matrix R[t,i]; LCL's held-out "transfer" (E8 7/8 vs F 0/8, n=1 run/arm, fixed full authority) uses held-out goals in the same ServiceLab world (TRAIN/TEST feature split) and is negative on other mechanics (0/4 vs 1/4); no matched evidence that memory/carried context improves task performance — [CODE eval/servicelab.py:64-65] + sub-auditor 1b [RUN agentrs-lclreval-runs/cur; DOC docs/LCL.md:237-268]
- [C-AUD1-12] A standalone "existing CAM" baseline runs on CPU from cam_live/src without the backbone: ExperientialCore(64,2,4,64,4)+DecisionTrunk+FeatureMap+CandidateAttention+GoalValueHead+FastBeliefState with CAM's AdamW recipe (one forward/backward/step OK, 0.4 s); the full CamLiveModel API also runs with CamLiveConfig.debug() (TinyBackbone) — [EMP-ours] audit/scripts/cam_baseline_probe.py → audit/cam_baseline_probe.json
- [C-LITC-1] The ICML 2025 Online Agent (OA; Liu, Fu, Du, Lee, Lin; arXiv 2507.09177) learns the world model s'-s = phi([s,a])^T W with W the ridge (FTL) minimiser over ALL past transitions, stored as sufficient statistics A=Phi^T Phi (DxD), B=Phi^T Y; only the dense solve equals the joint ridge solution exactly; the per-step sparse rule W_s <- (A_ss + I/lambda)^{-1}(B_s - A_{s,sbar} W_sbar) is an exact block-coordinate minimiser (Lemma 1), so W can lag the joint solution when active sets overlap — [THM-src] arXiv 2507.09177 Eq. 3-4, Lemma 1; lag size [HYP]
- [C-LITC-2] OA's O(sqrt(K^2 D log T)) regret (Thm 1) is for one-step dynamics regression and assumes (A1) every new feature outer product lies within 1/(lambda t) of the running mean, (A2) y_{t,i} >= 0, (A3) K large enough (possibly K=D); A1 is violated by first visits to new state regions (exactly what task switches cause), so the theorem does not certify non-forgetting under task shift — [THM-src] App. E + [HYP] LIT-C reading
- [C-LITC-3] OA on Continual Bench (6 tasks x 100 episodes, 7 seeds): final average success 72.93% vs deep-model planners Perfect Memory 73.09, Coreset(10K) 61.83, SI 39.96, Fine-tuning 24.86; regret 27.62% (lowest); model-free SAC+PackNet 41.72 — [EMP-src] arXiv 2507.09177 Table 1
- [C-LITC-4] OA hyper-parameters (300 two-dimensional Losse grids, 9 bins/axis) imply D = 24,300 features, <= 1,200 active per input, and a dense A of ~4.7 GB in float64 (2.4 GB float32); per-step cost ~ one K x K solve (K<=1,200) + a K x D x S product — [HYP] arithmetic from App. A.3 (storage format of the unreleased code unknown)
- [C-LITC-5] sail-sg/ContinualBench@a4fdb3b contains ONLY the environment (no OA agent, no baselines); undeclared deps (mujoco, old gym 4-tuple API, dm-tree, torch); object positions and per-task start positions are fixed constants; step() returns rewards for all 6 tasks; planner reward fns receive per-task goal data — [CODE kb/repos_C.jsonl ContinualBench record]
- [C-LITC-6] Continual World results (PackNet 0.80 avg success on CW20, etc.) are task-aware: per-task heads selected by a one-hot task id appended to observations — [CODE continual_world envs.py:148-175@73f63bb] + [EMP-src] arXiv 2105.10919 Table 1
- [C-LITC-7] Released L2P configs use task information: train_mask sets other tasks' logits to -inf during training, and batchwise_prompt=True picks prompts by majority vote over test batches that come from a single task — [CODE l2p train_continual.py:272-282, models/prompt.py:211-216@dd8836e]
- [C-LITC-8] LMC: on 30/100-task streams LMC spawns far fewer modules than an oracle-based baseline but reaches lower accuracy; the official README S-long/S-long30/OOD numbers are run with --task_agnostic_test=0 (task id at test) — [EMP-src] arXiv 2111.07736 abstract/Sec. 4 + [CODE LMC@7b84bb6]
- [C-LITC-9] loss-of-plasticity@3138c55: slowly-changing-regression CBP runs use maturity threshold 10, not the configured 100 (expr.py reads key 'mt', cfg sets 'maturity_threshold'); the repo's "stable rank" is srank_0.01 (Kumar et al. ICLR 2021), not ||A||_F^2/||A||_2^2 — [CODE lop/slowly_changing_regression/expr.py:47-51@3138c55; kb/repos_C.jsonl]
- [C-LITC-10] "CoPE" in the directive is ambiguous: Continual Probe-guided Expansion (Wang et al., ICML 2026, PMLR 306; preprint LLaVA-CMoE arXiv 2503.21227) vs Continual Prototype Evolution (De Lange & Tuytelaars, ICCV 2021). Probe-guided CoPE adds experts only in layers where fresh probe experts are recruited (0.5-0.84 of every-layer expansion) but still adds a router + VAE + experts per task and needs task boundaries; reported CoIN Last mean 59.23 / BWT -3.58 over 8 tasks — [EMP-src] PMLR v306 wang26le Tables 1-3
- [C-LITC-11] For MoE continual learning of tasks drawn from N fixed linear models, the gating network must stop updating after O(M) rounds for convergence; experts then specialise per task (M>N) or per cluster (M<N) — [THM-src] Li, Lin, Duan ICLR 2025 (arXiv 2406.16437)
- [C-LITC-12] In the CRL/modular literature reviewed, growth sub-linear in the number of tasks is achieved only with task identity at test (CSP, MNTDP) or with known compositional structure (Mendez et al. 2022); the task-agnostic local-routing method (LMC) loses accuracy relative to oracle routing on long streams — [EMP-src] arXiv 2211.10445, 2012.12631, 2207.00429, 2111.07736 (LIT-C synthesis)
- [C-LITC-13] No single plasticity metric suffices: dead units / weight magnitude / effective rank (Dohare 2024), tau-dormant fraction (Sokar 2023), srank (Kumar 2021), gradient norms + activation footprint (Abbas 2023) and preactivation/parameter-norm/target-magnitude/NTK statistics (Lyle 2024) each miss cases; Lyle 2023 shows plasticity loss without saturated units — [EMP-src] see kb/papers_C.jsonl plasticity_metrics fields
- [C-LITC-14] Continual-Dreamer (Kessler et al. CoLLAs 2023) retains through a persistent reservoir replay buffer (1-2M transitions), not through the world model itself, and shows interference when only the reward/goal changes on the same states — [EMP-src] arXiv 2211.15944 Sec. 4-6, App. D.6
- [C-LITC-15] OA's agent receives the current task's exact reward function (and in the released env, per-task goal data via get_init_state) while world-model learning gets no boundary; OA results are therefore "task-boundary-free for the model, reward-oracle for the planner" — [EMP-src] arXiv 2507.09177 Sec. 6.1 + [CODE ContinualBench reward_fns.py:32-63, sawyer_bench.py:905-916@a4fdb3b]
- [C-THEORY-1] At an old-task optimum (g_old=0) forgetting from a new-task step is second order and curvature-driven (½ΔᵀH_oldΔ), not gradient interference; at a zero-residual optimum this equals the mean squared output drift on old inputs (Gauss–Newton) — [THM-ours] theory/FORGETTING_THEORY.md Cor 1.2, Prop 1.3; [EMP-ours] theory/checks c01
- [C-THEORY-2] Jacobian/OGD null-space constraints preserve old outputs only to first order: leakage ≤ ½β‖θ−θ*‖² (tight); explicit 2-parameter example where every step satisfies J_oldΔ=0 exactly and the old output goes 1→0; tanh MLPs with complete OGD bases lost the old task (drift 1.11–1.97) while J·Δ≈10⁻¹⁵ — [THM-ours] FORGETTING_THEORY Prop 2.4, Ex 2.6; [EMP-ours] checks c05, c07
- [C-THEORY-3] Re-linearised projection (current Jacobian on STORED old inputs) preserves old outputs up to ½βηG·pathlength = O(η), exact in the gradient-flow limit; the zero-forgetting set on finitely many stored inputs is a curved (P−rank J)-manifold — [THM-ours] FORGETTING_THEORY Thm 2.5, 2.7; [EMP-ours] c05 (error halves with η)
- [C-THEORY-4] Real-analytic networks (tanh/sigmoid/GELU/softmax/LayerNorm ε>0) cannot exactly preserve outputs on any open input region while changing the function anywhere (identity theorem); ReLU nets with certified-inactive new units and hard gates with certified margins can (bitwise). The analytic result has no useful quantitative robustness (10⁻⁷ change on [−1,1] coexists with 8.8 change at x=3) — [THM-ours] Thm 2.8, Prop 2.9; [EMP-ours] c06
- [C-THEORY-5] Layer-wise input-space projection (GPM with COMPLETE bases, frozen normalisation, constraint on the FINAL displacement) is exactly retentive on stored inputs for any number of steps (drift 2·10⁻¹⁴ over 3000 SGD steps vs 1.11 for OGD on the same run), but its feasible set is strictly smaller than null(J) (1006 vs 1646 free dims) and layer 1 saturates after d_0+1 generic inputs; energy-threshold truncation (0.97) or Adam-with-projected-gradient break exactness — [THM-ours] Thm 3.4, Prop 3.5 (independently also RET-G Thm 2); [EMP-ours] c07
- [C-THEORY-6] Zero-forgetting learning of a new task in a linear model is possible iff the stacked system (old predictions, new targets) is consistent (ICL shared-multitask assumption); otherwise the minimal number of added features (vanishing on old inputs) equals rank((I−Π_C)R) of the unexplained residual ≤ min(n_new,k) — [THM-ours] Thm 3.3; [THM-src] Peng et al. ICML 2023 Assumption 1/Prop 1; [EMP-ours] c03
- [C-THEORY-7] A preconditioned step keeps projected gradients in the allowed subspace iff the preconditioner commutes with the projector; for Adam's diagonal preconditioner that means coordinate masks only. Stale momentum leaks exactly −ημ/(1−μ)·UUᵀm; coupled L2 (torch adam.py:428) and decoupled decay (adam.py:419) leak; projecting the final displacement restores the invariant for every optimizer (drift <2·10⁻¹⁵) and −ΠDΠg remains a descent direction — [THM-ours] Thm 6.1–6.4; [CODE] torch 2.14.1 optim/adam.py; [EMP-ours] c13
- [C-THEORY-8] Logistic loss is determined by the unsigned multiset {±a_i} plus Σa_i (L=Σlog2cosh(θᵀa/2)−θᵀΣa/2): no continuous statistic of dimension <n·d reproduces joint logistic training; datasets with identical first and second moments gave minimisers differing by 2.6 — exact analytic continual learning is confined to quadratic/conjugate objectives — [THM-ours] Prop 4.5; [EMP-ours] c09
- [C-THEORY-9] Naive inverse (P-form, Sherman–Morrison) RLS error is governed by P_0=I/λ, not κ(A): 1.7·10⁻⁶ at κ=10² in float64 with λ=10⁻¹², 2·10⁻²…23 in float32; stats+Cholesky, Cholesky rank-1 update and QR/square-root stay ≤100·d·κ·u up to κ≈10¹⁰; float32 accumulation over 10⁶ updates drifts to 4.5·10⁻⁴ relative (Kahan: 2·10⁻⁸) — [EMP-ours] c08; bound [THM-ours] Prop 4.7
- [C-THEORY-10] Unlearning by subtracting statistics (or hyperbolic Cholesky downdate) amplifies error by ‖A_before‖/‖A_after‖: at κ_after=3.3·10¹⁰ errors 4·10⁻⁵ (subtract) / 2.7·10⁻⁴ (downdate) vs 1.5·10⁻¹⁰ refactoring from retained data — [THM-ours] Prop 4.8; [EMP-ours] c16
- [C-THEORY-11] With b bits of TOTAL persistent state (params, optimizer state, buffers, statistics) a learner recalls at most (b+N)/κ of N independent κ-bit facts in expectation (Fano curve sharper); a 64×8 least-squares associative memory stored ≤1.0 bit per real parameter — representable states ≠ durable information — [THM-ours] Thm 5.1; [EMP-ours] c10
- [C-THEORY-12] Width-1 ReLU net, task 1 {(−1,0),(0,1)} then task 2 {(1,0)}: every parameter vector has SSE ≥ ½ and max error ≥ ½ on the union (tight; width 2 fits exactly) — explicit forced-forgetting sequence for a fixed-size nonlinear net; generally a P-parameter locally Lipschitz net cannot interpolate nk>P generic targets — [THM-ours] Thm 5.3, Prop 5.4; [EMP-ours] c11
- [C-THEORY-13] Zero forgetting of predictions is the wrong objective under contradiction/drift: EWMA/EW-RLS MSE(ρ)=r(1−ρ)/(1+ρ)+qρ²/(1−ρ²); optimum ρ*=1 iff q=0 and ρ*=1−K_ss (steady-state Kalman) otherwise; retain evidence (statistics/posterior), revise predictions, and measure forgetting against the joint/Bayes reference; discount data not the prior (wind-up) — [THM-ours] Thm 5.6, Prop 5.7; [EMP-ours] c12, c08
- [C-THEORY-14] Expanding analytic features: zero-padding = exact joint ridge on a counterfactual history (φ_new:=0 before t0), equals true joint iff new features vanish on history, and can damage old predictions (explicit example: 2→3); exact alternatives: archive backfill + block-Cholesky/Schur extension (cost O(d1²d2+d1d2²+d2³)), or new features inside a pre-declared tracked reservoir (O(D²), no archive); with unrestricted future features exactness provably requires the archive — [THM-ours] Thm 7.1–7.5; [EMP-ours] c14
- [C-THEORY-15] Under stationary dynamics and reward-only task changes, the world-model objective has the true kernel as common minimiser for every visitation mixture (ICL assumption holds automatically) and is exactly accumulable by statistics; values conflict (best shared Q is ½‖Q*_1−Q*_2‖ from each); misspecified global models suffer dilution (task-1 error ×49 after task-2 data) while local features do not — [THM-ours] Thm 8.1, Prop 8.2; [EMP-ours] c15
- [C-THEORY-16] Answer to Q-RETG-4: ICL maintains the set of common GLOBAL MINIMISERS K_t=∩argmin L_i under Assumption 1 (Def 1, Prop 1, Prop 4 of Peng et al. 2023) — solution-set/objective retention, not output retention; it coincides with output retention only when old fits interpolate (our Thm 3.3 constrains predictions instead) — [THM-src] Peng, Giampouras, Vidal ICML 2023 (ar5iv HTML read); FORGETTING_THEORY §3
- [C-AUD1-4a] Correction/addition to C-AUD1-4: CAM Live has four weight-writing paths (learner AdamW; consequence-head refresh AdamW, not checkpointed; the meta-learner's intrinsic-reward policy update writing predict_policy AND exp.trunk directly, 53 updates in run 22, Σ||Δθ_exp|| 3.6; R_psi Adam, never applied). Including the meta path, LCL near-zero-target steps make 81 % (not 84 %) of the summed core step length in run 22 — [CODE reward/metalearner.py:600-645, reward/inner.py:111-158, predict/consequence.py:383-445] + [EMP-ours] run-22 learning_updates.jsonl
# X2 claims, open questions and disagreements (kb/SCHEMA.md format; for the coordinator to merge — X2 was told to write only in proposals/X2/)

## claims
- [C-X2-1] A learner whose persistent state is a commutative-monoid fold of the data multiset has order-invariant, shard-mergeable state and zero forgetting relative to joint training under every task order; if the state is a group, single experiences can be retracted exactly. — [THM-ours] proposals/X2/PROPOSAL.md App. A.1
- [C-X2-2] Zero-padding historical statistics when a feature is added is exact iff that feature vanished on every past input; a fixed (data-independent) sparse dictionary instantiated on first activation satisfies this by construction (ridge over an infinite dictionary = ridge over instantiated features, zero weight elsewhere). — [THM-ours] App. A.3; numerically 3.7e-15 max deviation, weights on unvisited features exactly 0 [EMP-ours] proposals/X2/proto/results/check_exact.json
- [C-X2-3] For a conditional probability table on parent set S, the (x_S, y) count table is an exact sufficient statistic (so a Bayesian average over parent sets needs only per-group tables); a readout that adds contributions of several groups additionally needs their cross-co-occurrence statistics (order up to 2k in x). — [THM-ours] App. A.2(b,c)
- [C-X2-4] LACE (integer counts over all <=3-variable conjunctions, Dirichlet evidence, BMA) is bitwise order-invariant, shard-mergeable across OS processes, restart-identical and exactly retractable on a 40-task stream, 3 seeds; an MLP trained on the same tasks in two orders disagrees on 23-24% of predictions. — [EMP-ours] proposals/X2/proto/check_exact.py -> results/check_exact.json
- [C-X2-5] On a 100-task factored causal stream with order-3 mechanisms (94.7% of held-out inputs are unseen joint configurations), LACE reaches held-out accuracy 0.889 / 0.981 / 1.000 after 5 / 10 / 100 tasks vs exact ridge on 4096 frozen random ReLU features 0.749 / 0.845 / 0.990 and re-trained joint MLP 0.696 / 0.848 / 0.997; LACE stores 0.15 M integers vs 17.0 M (RF ridge) and 25.0 M (ridge on the same dictionary); 3 seeds. Toy world designed by the proposing team, matched to LACE's inductive bias. — [EMP-ours] proposals/X2/proto/results/SUMMARY.md (Exp A)
- [C-X2-6] In the same stream, sequential MLP fine-tuning forgets 3.4 pp mean / 8.6 pp worst, MLP with a 10% reservoir replay 0.7 / 3.1 pp; additive learners 0.0. — [EMP-ours] SUMMARY.md (Exp A)
- [C-X2-7] LACE's active model is exactly 81*d numbers (one 27-cell table x 3 values per mechanism), constant from 10 to 100 tasks for d = 6, 10, 14; its candidate statistics saturate in tasks but grow ~d^3 (20.8 k, 150 k, 558 k). — [EMP-ours] SUMMARY.md (Growth)
- [C-X2-8] Exact joint-equivalence does not imply low measured forgetting under misspecification: with order-4 mechanisms and an order-3 dictionary LACE plateaus at 0.669 held-out and shows 1.5 pp mean / 13.7 pp worst forgetting (structure posterior oscillation); ridge on the same dictionary reaches 0.946, joint MLP 0.981. — [EMP-ours] SUMMARY.md (Exp A2)
- [C-X2-9] One greedy evidence-driven promotion step with exact backfill from an append-only ledger (every 5 tasks, >=3 nats) promotes the true order-4 parent set for 10/10 outputs at the first sleep and reaches 1.000 held-out by 30 tasks with +1.0 pp backward transfer; it made 0 promotions in the order-3 world. Cost: 210 k-integer ledger, 7-8 M sample-reads of backfill per 100-task run. — [EMP-ours] SUMMARY.md (A, A2: lace_p)
- [C-X2-10] Block-wise latent-context forking on additive statistics (CRP prior, closed-form block evidence, no task boundaries) detected all 18 regime switches in the first 10-sample block, recalled recurring regimes at 0.973 accuracy in the first 50 samples (exponential-decay counts 0.32-0.38, static averaging fails), and left unaffected mechanisms at 1.000; 4 spurious single-block assignments in 14,400 decisions. — [EMP-ours] SUMMARY.md (Exp B)
- [C-X2-11] Under an equal budget of 40,960 stored numbers and 10,000 random facts, an additive hashed count memory recalls 0.476 uniformly across task index (first/last 10 tasks 0.468/0.478, identical under reversed order), an equal-size MLP 0.186 with strong recency (0.117/0.359), MLP + replay buffer 0.306 (0.257/0.477). — [EMP-ours] SUMMARY.md (Exp C)
- [C-X2-12] Recalling n independent random bits with average error eps requires at least n(1-h(eps)) bits of persistent state (Fano); fixed-size perfect continual learning is impossible for incompressible streams. — [THM-ours] App. A.7

## open questions
- [Q-X2-1] Do CAM's state/action/effect variables admit low-order (<=3) mechanisms? (E9: run LACE structure evidence on audited CAM transition data.)
- [Q-X2-2] Is there a bounded readout that matches single-group BMA's sample efficiency when the structure is right and additive ridge's robustness when it is wrong (top-m additive layer with backfilled cross-statistics)?
- [Q-X2-3] Can candidate statistics avoid O(V^k) growth (count-min sketches, hashing, pairwise screening) while keeping evidence comparisons calibrated?
- [Q-X2-4] How should forks inherit unchanged cells from the parent context, and how should gradual drift be handled without fork proliferation?
- [Q-X2-5] Can derived variables (frozen snapshots of learned predictors / versioned encoder releases) be promoted with backfill at a cost sub-linear in history?

## disagreements
- [D-X2-1] DIRECTIVE §9 central hypothesis (growing learned neural features + analytic weights) vs X2 (keep the persistent dictionary data-independent and lazily instantiated; learn structure by evidence from statistics; promote new groups/derived variables only with ledger backfill; keep gradient training out of the retention path) — open, needs a matched experiment.
- [D-X2-2] "Preserve old functions" (null-space / functional-preservation framing) vs X2 "exact joint re-optimisation from sufficient statistics" (old outputs may change, but only to what joint training on all evidence implies; allows correction) — open.
- [C-LITD-1] Titans/ATLAS/Miras/TTT-layer/TTT-E2E/In-Place-TTT "test-time learning" writes only a per-sequence fast-weight state reset to a trained initialisation (M_0/W_0) for each sequence; all slow weights are frozen at deployment; no paper evaluates retention across sequences or process restarts, so under DIRECTIVE §16 they show no parametric learning beyond pre-training — [EMP-src] arXiv 2501.00663 §3.3, 2407.04620 §2, 2512.23675 §2; [CODE titans_pytorch/neural_memory.py:553-561,605-607@35a549f] (unofficial impl.); lit/D_llm_ttl_unconventional.md §2
- [C-LITD-2] Nested Learning/Hope has no forgetting guarantee: the CMS argument (knowledge forgotten in fast blocks persists in slower blocks and "circles back") is informal; its continual-learning experiments are in-context (CLINC/Banking/DBpedia following InCA; two-language in-context translation); persistence of the slowest level across documents is unspecified; no official code exists (Google blog 2025-11-07 links none) — [PR] NeurIPS 2025 version / arXiv 2512.24695 §7.1, §9.1 (full text read)
- [C-LITD-3] Sparse memory finetuning (top-t=500 of 1M product-key slots chosen by TF-IDF vs pretraining access counts, SGD) cut held-out NaturalQuestions F1 loss to 11% vs 89% (full FT) and 71% (LoRA) at equal acquisition on a 1000-fact TriviaQA stream (1.3B model); naive memory-layer finetuning without the selection still forgets catastrophically — [PP] arXiv 2510.15103 (full text read); partial replication [PP] arXiv 2604.05248 (abstract)
- [C-LITD-4] Sparse writes are not independent writes: rows read by every input grow 4-12x in norm and cause ~33% general-input drift in a forward-only N-gram patch store (zeroing 8 rows removes >98% of layer-2 drift); SDMLP continual learning breaks with an output bias or hidden bias and fails when its encoder is trained jointly (manifold drift) — [PP] arXiv 2610.31125; [PR] Bricken et al. ICLR 2023 ablations + limitations (arXiv 2303.11934, full text read)
- [C-LITD-5] SEAL learns passages into weights (no-context SQuAD 47.0% vs 46.3% GPT-4.1 synthetic, 33.5% raw passage, Qwen2.5-7B) but forgets under sequential self-edits (merged LoRA, no retention mechanism); each reward evaluation costs 30-45 s — [PP] arXiv 2506.10943 Table 2, Fig. 6, §5; [CODE general-knowledge/src/continual/continual_self_edits.py:158-170,294@6d9c9f9]
- [C-LITD-6] Exact local knowledge edits (ROME/MEMIT) collapse under sequential application (gradual then abrupt), but null-space projection onto preserved keys (AlphaEdit, exact for sampled K0 up to eigenvalue threshold 1e-2, 2,000 edits) and norm-constrained regularisation (10,000 edits) extend the regime; this is a deployed instance of layer-wise exact input-space constraints — [PR] arXiv 2401.07453, 2402.09656, 2410.02355 (full text read); [PP] 2502.01636
- [C-LITD-7] Four independent lines converge on one interference-limiting structure — stable/frozen encoder -> sparse key addressing -> local value writes (Kanerva SDM/SDMLP, fruit-fly mushroom body model, Discrete Key-Value Bottleneck, product-key/sparse memory finetuning, GRACE codebooks); none has a retention theorem for learned addresses, and all reported successes use fixed or frozen input spaces — [PR] 2303.11934, Neural Comput. 2023 (10.1162/neco_a_01615), 2207.11240, 2211.11031; [PP] 2510.15103; synthesis lit/D_llm_ttl_unconventional.md §4
- [C-LITD-8] HDC/VSA continual-learning claims found in the literature are prototype/bundle accumulation on fixed encodings (e.g. C-FSCIL: 423 novel on 1200 base classes, <1.6% drop) and weight superposition with task keys; no HDC result learning new nonlinear features without interference was found — [PR] Kleyko et al. ACM CSUR Part II (text searched), Hersche et al. CVPR 2022; [PP] Cheung et al. 2019
- [C-LITD-9] Local learning rules do not by themselves remove forgetting: EqProp-trained RNNs suffer catastrophic forgetting and need sleep-like replay; prospective configuration (predictive coding) reduced interference only in a 2-task alternating FashionMNIST setting; Hebbian/anti-Hebbian circuits help when they implement orthogonal projection (HLOP) — [PP] arXiv 2508.14081 (abstract); [PR] Song et al. Nat Neurosci 2024 (Europe PMC full text); [PR] ICLR 2024 2402.11984 (abstract)
- [C-LITD-10] Whether continual learning "requires learning" depends on the change regime: on Qwen3-8B, prompt methods fit fast but overwrite stable knowledge, context compression (Cartridges, In-Place TTT) preserves stable facts but barely learns, distillation (SDFT/SDPO) accumulates but resists fact revision and degraded stable F1, online RL (GRPO) adapts best to fact changes but is reward-noise sensitive — [PP] Harrington et al. arXiv 2607.07847 (full text read)
- [C-LITD-11] Multi-timescale synapses with fast-to-slow transfer and bidirectional coupling give memory capacity scaling almost linearly in the number of synapses (vs square root for simpler bounded synapses), with graceful (power-law) rather than zero forgetting — the only multi-timescale scheme in this set with a capacity analysis — [THM-src] Benna & Fusi, Nat Neurosci 2016 (abstract of arXiv 1507.07580)
- [C-ICLMATH-1] Peng, Giampouras & Vidal (ICML 2023, PMLR 202:27585-27610) Props 1-10 and Thms 1-3 re-derived. Sufficiency, the bilevel/inequality/gradient forms and ICL = multitask learner are correct under Assumption 1. Thms 1-3 and Prop 7 absorb factor-2/3 constants into O(.). The relaxed learner needs slack 2*zeta for guaranteed feasibility, and zeta is not computable as written — [THM-ours] theory/ICL/ICL_PAPER_NOTES.md §3-7
- [C-ICLMATH-2] With noise that has a density, the ICL intersection of task solution sets is non-empty a.s. iff rank(stacked X) = sum of task ranks (row spaces in direct sum). Any recurrence, or generic tasks with sum of ranks > n, makes it empty a.s. So Assumption 1 plus small uniform-convergence error are incompatible under noise for T>=2 — [THM-ours] ICL_EXTENSIONS.md Thm Q2.1; [EMP-ours] theory/ICL/checks C04a
- [C-ICLMATH-3] Literal ICL-dagger is statistically inconsistent under task recurrence: error stays sigma^2 tr((X^TX)^-1), while pooled RLS gives /T (0.33 vs 0.0054 at T=64). Protect sufficient statistics (A,b), not solution sets or estimates — [THM-ours] Thm Q2.2, Q9.2; [EMP-ours] C04b
- [C-ICLMATH-4] Layer-wise input-null-space projection of the FINAL parameter displacement preserves all activations and outputs on protected samples exactly, for any step size, in any per-sample architecture of linear and fixed maps (biases augmented, residual, LayerNorm, attention with every token position protected, recurrence/tying, top-k routing with margins). Projecting gradients before Adam/AdamW, or carrying momentum across a projector change, leaks (6e-1, 6e-1, 1e-2 relative) — [THM-ours] ICL_EXTENSIONS.md Thm E1, E1.a; [EMP-ours] C03 A1-A6, B1, C1
- [C-ICLMATH-5] Layer-wise null-space protection guarantees nothing off the protected set: closure = inputs whose activations stay in protected spans (affine hull for affine nets; fails at convex combinations after ReLU). Exact ICL with min-norm selection can increase an old task's population error — [THM-ours] Thm E2; [EMP-ours] C03 A7, C01h
- [C-ICLMATH-6] Layer-wise protection is a sound but incomplete inner approximation of the ICL set for depth>=2: explicit 2-unit ReLU counterexample with zero reachable progress although a shared solution exists. Jacobian (function-level) null-space protection is only first order (|df| ~ eta^2) — [THM-ours] Thm E3; [EMP-ours] C03 G1, H1, H2
- [C-ICLMATH-7] ReLU-aware polyhedral protection (equalities on active protected samples, inequalities on inactive ones) is exact for finite steps. Per-unit DOF = d+1-rank(active rows), so activation sparsity p multiplies exact capacity by ~1/p (saturation at N=50/110/250 for p=0.5/0.25/0.1, d+1=21) — [THM-ours] Thm E4; [EMP-ours] C03 F1-F2
- [C-ICLMATH-8] Exact retention is not bit-exact in floating point: round-off is amplified by updated downstream weight norms (8.5e-14 at unit step, 8e-5 at 1e3; float32 3.7e-6 after 1000 updates). Disjoint-slot memory is bit-exact (0.0). Claims of 12-nines retention via null spaces must state a numerical tolerance — [THM-ours] Thm E5; [EMP-ours] C03 A1, E1, E2
- [C-ICLMATH-9] Rank-driven expansion (paper Sec 3.2) grows by exactly the Grassmann increment; total = linear rank of the mechanism dictionary, independent of experience count and order (300 experiences from 12 mechanisms -> 12). It fails under unthresholded noise (->n), drift along a curve (->n) and non-linear manifolds (circle in 50 Fourier features ->50). Thresholds must exceed noise + leakage of the frozen basis — [THM-ours] Thms Q4.1-Q4.3; [EMP-ours] C02
- [C-ICLMATH-10] The literal single-projection CMF update (paper App. F claims no numerical issue) loses orthogonality when residuals approach the rank tolerance: 399 "orthonormal" columns in R^50. Two-pass Gram-Schmidt fixes it. Rank decisions in CLR must use a tolerance tied to ||X_t||, not to ||X_t K|| — [EMP-ours] C02f', C01g
- [C-ICLMATH-11] Sufficient statistics of old features cannot backfill new non-linear features: two datasets with identical (A,B,y^Ty) give different joint solutions with feature x1*x2. Zero-padding old statistics equals joint training iff new features are zero on all old data. Known invertible linear re-featurisation migrates statistics exactly (ridge is not invariant under non-orthogonal maps) — [THM-ours] Thms Q5.2-Q5.4; [EMP-ours] C06
- [C-ICLMATH-12] The conflict statistic Delta = RSS_pool - RSS_old - RSS_new is computable from RLS statistics (A,b) alone. Under H0 it is sigma^2 chi2_q with q = dim(row X_old cap row X_new) = the plasticity overlap; under H1 it is noncentral. Delta = ||X_o(w_pool-w_o)||^2 + ||X_n(w_pool-w_n)||^2, so pooling at Delta<=tau moves old fitted outputs by <= sqrt(tau). Empirical size 0.055/0.045/0.050 at alpha=0.05 — [THM-ours] Thm Q7.1-Q7.2; [EMP-ours] C05
- [C-ICLMATH-13] World models of stationary, realizable mechanisms satisfy the population shared-model assumption under ANY visitation sequence (strictly proper losses). Values/policies under different rewards, misspecified models under changing visitation, and bootstrapped targets do not: ICL over fitted value iteration freezes V=1 vs V*=10 — [THM-ours] Thms Q8.1-Q8.3; [EMP-ours] C07
- [C-ICLMATH-14] The paper's minimality argument is exact for set-valued learners or learners that must detect Assumption-1 violations. Point-valued learners under the promise of Assumption 1 can merge histories with nested K-sets: minimal memory = C(n,n/2) vs 2^n-1 states (n=3: 3 vs 7; n=4: 6 vs 15), i.e. correct up to O(log n) bits — [THM-ours] ICL_PAPER_NOTES.md Thm P1; [EMP-ours] C08
- [C-ICLMATH-15] Under Assumption 1, exact ICL never loses plasticity, even when the protected set is a single point (C09d: compatible task loss 3e-25, conflicting 3.33). Units whose protected activation column is in the span of the others can be exactly freed and re-initialised: H - rank(A(P)) units per layer (44 of 64 freed, protected change 1e-15) — [THM-ours] Thms Q10.1, Q10.4; [EMP-ours] C09a, C09d
- [C-ICLMATH-16] Exact storage of a k-dim affine solution set needs >= (n-k)(k+1) reals (affine-Grassmannian dimension), so Theta(n^2) for generic mid-rank protection. Sub-quadratic exact storage requires low/co-low rank or block/sparse/coordinate alignment created by architecture (routing, slots, layer factorisation) — [THM-ours] Thms Q6.1-Q6.2
- [C-B-1] Parameter-regularisation methods (EWC, SI; also online EWC) are near fine-tuning in class-incremental learning: Split CIFAR-100 Class-IL EWC 8.24, SI 8.10 vs none 7.71, joint 49.78 (Task-IL EWC 76.34 vs joint 78.78) — [EMP-src] vandeven2022threetypes (NMI tables via PMC9771807); [PP] lesort2019regshort gives the argument
- [C-B-2] At equal memory (100 ex./class), plain experience replay beats A-GEM, DGR, BI-R, FROMP and all regularisers in Class-IL (Split CIFAR-100: ER 37.57, A-GEM 20.38, BI-R 25.81, DGR 9.67) — [EMP-src] vandeven2022threetypes
- [C-B-3] Under per-step compute budgets, no traditional CL method outperforms uniform sampling from memory (ImageNet2K, CGLM; 20-200 steps) — [EMP-src] prabhu2023budget
- [C-B-4] LR re-warm + re-decay + replay (5% weak shift, 25% strong shift) matches re-training on the union of data at 405M and (weak shift) 10B; single seeds — [EMP-src] ibrahim2024simple (TMLR 2024)
- [C-B-5] Cheap MER (Reptile interpolation every k=500 steps, eps=0.1) on top of replay lowers forgetting in 99M-6B Llama-type CPT over 3-5 languages x 100B tokens; 560M 25% replay+Reptile downstream 67.5 vs joint 67.33 — [EMP-src] abbes2025revisiting (CoLLAs 2025)
- [C-B-6] Layer-wise null-space constraint gives EXACT preservation of outputs on old (spanned) inputs in networks of linear layers + fixed nonlinearities (Adam-NSCL Lemma 1/2); conditions: exact null space, frozen biases/normalisation, projected realised step; unseen old inputs only approximately — [THM-src] wang2021adamnscl; conditions [HYP] (agrees with D-ICLMATH-4)
- [C-B-7] Official GPM projects raw .grad then calls plain SGD (momentum flag unused); BN track_running_stats=False (test-batch statistics); multi-head; basis from ~125 samples with energy threshold 0.97+0.003t — [CODE] sahagobinda/GPM main_cifar100.py:133-159,188-277,325@1a238ec9
- [C-B-8] Official Adam-NSCL projects the final Adam displacement (moments from raw gradient), but with T=BB^T/||BB^T||_F (scaled projector), covariance from per-batch mean features, BN running stats updating and only EWC on BN params — [CODE] ShipengWang/Adam-NSCL optim/adam_svd.py:57-114, svd_agent/svd_based.py:11-36, svd_agent/svd_agent.py:30-57@a2f39b42
- [C-B-9] Several reference implementations project/modify the raw gradient before an Adam or momentum step, so the realised update does not satisfy the method's constraint: GMvandeVen A-GEM/OWM (Adam default), Avalanche baselines GEM split-CIFAR100 (SGD momentum 0.9), SGP RL without --custom_adam — [CODE] kb/repos_B.jsonl (classifier.py:307-417@e6d795aa; split_cifar100/gem.py:34@4900462f; ppo_gpm.py:161-172@a80e5eac)
- [C-B-10] O-LoRA enforces orthogonality only as a soft penalty on LoRA A matrices (code: L1 of A_old A_new^T, paper: squared) with AdamW and no projection; orthogonality of adapter subspaces does not imply unchanged old-task outputs; 15-task benchmark 69.6 vs PerTaskFT 78.1 — [CODE] cmnfriend/O-LoRA src/uie_trainer_lora.py:90-109@07117e1f; [EMP-src] wang2023olora Table 2
- [C-B-11] OGD's preservation is first-order around the previous optimum; robustness is proven only in the NTK regime; authors report large LRs violate the locality assumption; no official code exists — [PR] farajtabar2020ogd; [THM-src] bennani2020ogdgen (preprint)
- [C-B-12] Stability gap: ER, GEM, EWC, SI, LwF all show transient forgetting after task switches in class-, task- and domain-IL; it persists even with exact incremental joint training — [EMP-src] delange2023stabilitygap; hess2023twoperspectives
- [C-B-13] CPLUS ("Continual Learning via Self-Probe Gradients", arXiv 2609.32771) masks the AdamW-proposed update coordinate-wise by the sign of blended anchor/self-probe gradients (EMA-smoothed); guarantee only first-order on a cached gradient and relaxed by the EMA (authors); +7.73 retention points with 4-8 anchors, 78.87% vs 69.73% (replay) on a 4-task LM sequence — [PP] cho2026cplus
- [C-B-14] EWC/SI reference implementations disagree on the importance estimate (true Fisher batch-1 vs squared minibatch-mean gradient vs p(y)-weighted empirical Fisher; total-loss vs task-loss gradient for SI), and Avalanche reports EWC/SI permuted-MNIST as not reproduced (0.83 vs 0.94/0.95) — [CODE] kb/repos_B.jsonl
- [C-B-15] Complex-synapse theory (bounded synapses, random uncorrelated memories, ideal observer) gives power-law decay: lifetime ~log N (fast binary), ~sqrt N up to logs (cascade), ~N/log N (Benna-Fusi); never zero forgetting — [THM-src] fusi2005cascade, benna2016synaptic
- [C-B-16] XdG context-dependent gating + SI/EWC reaches 95.4% mean accuracy after 100 permuted-MNIST tasks but requires task identity at train and test (EWC 70.8, SI 82.3, XdG alone 61.4) — [EMP-src] masse2018xdg
- [C-IMPLN-1] Projecting the RAW gradient (published OGD/GPM) and stepping with Adam, or with SGD+momentum across a boundary, does not preserve protected outputs: linear model, task-0 inputs in a 3-d subspace, threshold 1, float64, 3 seeds: protected-output drift 2.0–7.1 and, at the worst step, 41–91% of the applied displacement's norm inside the protected subspace; projecting the optimiser's DISPLACEMENT gives drift ≤ 4.6e-14 and component ≤ 1.3e-14; plain SGD (no momentum) is exact either way — [EMP-ours] results/baselines_sanity/projection_check.py → projection_check.json; tests/test_neural.py::test_displacement_projection_is_exact_on_linear_model
- [C-IMPLN-2] GPM with displacement projection is exact on the protected SAMPLES of a nonlinear MLP (64 ReLU, th=1: drift ≤ 2.8e-13) because ΔW_l x = 0 holds layer by layer, but NOT on other inputs of the same task (held-out task-0 inputs drift 0.23–0.77): the guarantee covers span of stored representations only. OGD with displacement projection is exact only for a linear model; on the MLP protected outputs drift 2.9–8.5 although the applied displacement is orthogonal to the stored output gradients to ≤ 6e-16 (first-order/linearisation guarantee only) — [EMP-ours] results/baselines_sanity/projection_check.json
- [C-IMPLN-3] In the official CBP code the next-layer bias correction for replaced units is a no-op: test_features() sets mean_feature_act[replaced]=0 before gen_new_features() multiplies by it — [CODE loss-of-plasticity/lop/algos/gnt.py:test_features+gen_new_features@3138c55]
- [C-IMPLN-4] GPM official first-task basis size r = sum(cumsum(σ²)/Σσ² < th) (with "+1" commented out) is one less than the paper's minimal-k criterion, so th=1 would drop the last direction; clr.neural follows the paper — [CODE sahagobinda/GPM/main_pmnist.py:update_GPM@main fetched 2026-12-08]
- [C-IMPLN-5] On the shared research lane (load 90–140 on 16 logical CPUs) 2 OpenMP threads made a small-MLP training run ~5x slower than 1 thread (Joint, 6 tasks: 120–132 s vs 27 s; Adam sqrt 4 ms/call); also every fresh process recompiles torch (PYTHONDONTWRITEBYTECODE=1, no __pycache__ in the venv): set PYTHONPYCACHEPREFIX to a scratch dir — [EMP-ours] results/baselines_sanity/REPORT.md §Environment
- [C-ICLMATH-8a] Correction to C-ICLMATH-8: the final recorded float32 drift after 1000 projected updates is 3.1e-6 (theory/ICL/checks/RESULTS.md, run 2026-12-08T10:47Z); 3.7e-6 came from a pre-final development run — [EMP-ours] C03 E1
- [C-A-1] Every "exact"/"absolute memorization" analytic CL method reviewed (ACIL, GACL, GKEAL, DS-AL main stream, AIR, F-OAL, AFL, RanPAC, Losse/OA dense solve) is exact only as equivalence to ridge on a FROZEN feature map (backbone frozen after base/first session, fixed random expansion, fixed lambda); none covers representation learning, and joint-equivalence is not zero old-task accuracy loss (ACIL itself reports forgetting F=2.75% on ImageNet-1k 5-phase) — [THM-src] zhuang2022acil Thm 1 + §III; mcdonnell2023ranpac Alg. 1; liu2025onlinewm Eq. 3-4; [EMP-src] zhuang2022acil Table I; lit/A_foundations_theory_analytic.md §5.2
- [C-A-2] Knoblauch et al.'s NP-hardness for "polytopes" rests on Tiwary 2008, whose abstract proves NP-hardness of COMPUTING facets/vertices of P1∩P2 (mixed or V-representations), not of deciding emptiness; for two H-polytopes (their Example 1) emptiness is LP feasibility (weakly polynomial). The perfect-memory theorem (Thm 2) is unaffected; the tropical-hypersurface branch (Theobald 2006) was not checked — [THM-src] tiwary2008hardness abstract; knoblauch2020optimal App. A.4; LP polynomiality [HYP: standard result, source not fetched]
- [C-A-3] Single-pass continual learning needs Omega(k d b / eps) bits of memory even for improper learners (realisable PAC, VC dim 2d, k+1 tasks); with c passes (k/eps)^{2/c} d b poly memory suffices; proper learners need ~k d b/(c^3 eps) — [THM-src] chen2022memorybounds Thms 1.1-1.3 (FOCS 2022)
- [C-A-4] Multi-head deep networks under a weight-perturbation penalty have a phase (1 < alpha=P/N < alpha_c ~ gamma_sim^-2) with ZERO forgetting, because representation changes are confined to the null space of the old readout, but diverging new-task generalisation error ("catastrophic anterograde interference") — [THM-src] shan2026orderparams (PNAS 123(6) e2501899123, 2026) §4.2, Gibbs formulation, T=2, L=1, thermodynamic limit
- [C-A-5] Without stored statistics, sequential fitting of jointly realisable linear tasks forgets arbitrarily badly when each task is seen once (1 - sup F(k) <= O(1/sqrt k)); forgetting vanishes only with recurrence or random order: cyclic <= min{T^2/sqrt k, T^2(d-r_max)/(2k)}, random with replacement E F <= 5||w*||^2 R^2/(k-1)^{1/4}, increasing ridge-to-previous schedule O(1/k) (optimal, horizon-dependent) — [THM-src] evron2022linreg Thms 7, 11, 13; evron2025sgd Thm 10; levinstein2025optimalrates Thm 4.6
- [C-A-6] Official ACIL/G-ACIL code updates R -= R X^T (I + X R X^T)^{-1} X R; W += R X^T (Y - X W) (covariance-form block RLS, explicit inverse, no re-symmetrisation, float64 default): algebraically equal to ACIL Eqs. 9-10 incl. zero-padded new-class columns. Base training selects/saves the best backbone by phase-0 TEST accuracy (reused if backbone.pth is reloaded) — [CODE analytic/AnalyticLinear.py:97-128, analytic/ACIL.py:181-188, main.py:121-141 @0afd6bf]
- [C-A-7] DS-AL's compensation stream fits residuals Y - main(X) computed with the main stream as updated so far (old-class columns zeroed), so only the main stream is provably joint-equivalent; the paper's "phase-invariant" claim for the full model is supported empirically (up to 500 phases), not by its Thm 1 — [CODE analytic/DSAL.py:61-78@0afd6bf] + [THM-src] zhuang2024dsal Thm 1; overall-model claim [HYP]
- [C-A-8] RanPAC accumulates G=sum h h^T (M x M, M=10^4) and C in float32 and re-selects lambda after every task from an 80:20 split of the CURRENT task only; G, C are order-invariant but the final head depends on stream order through lambda; G alone is 400 MB (fp32) — [CODE RanPAC.py:122-125, 138-150, 259-260 @cf4b301] + [THM-src] mcdonnell2023ranpac App. C.1
- [C-A-9] Storage arithmetic: a d x d statistic costs d^2 numbers (537 MB fp64 at d=8192; ~4.7 GB at OA's d=24,300); storing N raw p-dim inputs costs N p, so for expanded features (d >> p) a raw archive is smaller until N ~ d^2/(2p) (~5*10^5 for p=64, d=8192) and, unlike the statistic, supports exact backfill under a changed phi — [HYP] arithmetic, lit/A_foundations_theory_analytic.md §5.4
- [C-A-10] Accumulated random-feature Gram matrices become highly ill-conditioned as tasks accumulate (smallest singular values collapse), making min-norm/ridge heads numerically unstable and RanPAC lambda-sensitive; continual SVD truncation (LoRanPAC) is stable with error bounds but not joint-equivalent — [EMP-src] + [THM-src] peng2025loranpac Fig. 1, Thms 1-2 (ICLR 2025)
- [C-A-11] Exact replay-free Bayesian/analytic updating exists only for linear-Gaussian or conjugate exponential-family models: Kalman with no drift = exact Bayesian linear regression = ridge; one unit-lr natural-gradient step = exact Bayes only for conjugate exponential families; EKF/Laplace/VCL/LoFi/BGD are approximations; the correct online Laplace keeps ONE penalty with summed precision (EWC per-task penalties double-count) — [THM-src] titsias2024kalmanocl App. A; jones2024bong Prop. 4.1; ollivier2018ngkalman Thm 2; ritter2018kfaclaplace Eqs. 5-7; [PR] huszar2018ewcnote; koopman1936sufficient via secondary sources
- [C-A-12] For square loss the VAW forecaster has regret <= (lambda/2)||u||^2 + (d Y^2/2) ln(1 + R^2 T/(lambda d)) without bounded predictions (constant d optimal); plain online ridge is ~4x worse and needs predictions bounded/clipped by a known Y (otherwise L_T = 4T + o(T) vs comparator T + O(1)); FTL is Omega(T) on linear losses — [THM-src] orabona2019modern Thm 7.44, vovk1997aar Thms 2-3, azoury2001relative Thms 4.6/5.6
- [C-A-13] Kernel RLS with ALD sparsification is exact only up to novelty threshold nu and its dictionary grows as N <= C nu^{-d} (Lipschitz kernel, compact X in R^d), O(m^2) memory/time per step — [THM-src] engel2004krls Thm 2.1, Prop 2.2-2.3 (tech-report version)
- [C-A-14] In an unregistered LIT-A scratch check (synthetic ReLU random features, d=1024, N=12,800, gamma=0.1, cond(A)~2e5), the ACIL-repo RLS update matched batch ridge to 1e-11 relative error in float64 but only 4e-3 in float32 (R asymmetry 5e-4), worse than float32 accumulate-then-solve (7e-4) — [HYP] (must be re-run as a registered experiment; consistent with C-THEORY-9)
- [C-AUD2-1] No learner in the repo other than cam_live (13 lines audited: original Pythia platform, continual orchestrator, live temporal WM, CAM v1/v2/hybrid, CAM 2.0, AR/sl, Superlearner CAM, Meta-Researcher, CAM 6.1/7.0, CAM Unified, Crucible 4/5, Crucible 6) has measured retention on genuinely held-out tasks; all retention numbers are on new instances of trained task families — [CODE/EMP-src] audit/OTHER_LEARNERS_AUDIT.md §2, §5
- [C-AUD2-2] Superlearner CAM rehearsal lifetimes retain 92%/94% (2 seeds) vs naive 66%/65% (3 seeds) on a 112-task in-distribution check; the setting is task-aware (replay/rehearsal sampled by arm label; arm-constant goal text) and 4/112 "untouched" check tasks coincide with the meta post-selection test — [EMP-src superlearner/docs/experiments/continual_lifetime.json; CODE superlearner/src/superlearner/algo/continual.py:221-234@c8db8c48a] audit/OTHER_LEARNERS_AUDIT.md §3.8
- [C-AUD2-3] Superlearner CAM loses plasticity under unprotected training: 40-step probe loss 2.45→3.09 (chance 4.98) and state effective rank 4.14→2.89 over 6 phases (naive); rehearsal keeps rank 3.97→4.56; docs nevertheless claim "no loss of plasticity" — [EMP-src superlearner/docs/experiments/continual_lifetime.json conditions.*.plasticity; DOC superlearner/docs/CONTINUAL.md:27]
- [C-AUD2-4] The Superlearner "uniform reservoir" is not uniform: once an arm's list is full a new success replaces an existing entry with probability cap/(cap+1) (n is reset to len(lst)=cap) — [CODE superlearner/src/superlearner/algo/continual.py:211-218@c8db8c48a]
- [C-AUD2-5] Superlearner env hub returns every episode summary (success, progress, return) — including eval tasks, only the task id masked — to the learner process — [CODE superlearner/src/superlearner/world/core.py:259-276@c8db8c48a]
- [C-AUD2-6] Fine-tuning a fully shared Pythia-14M policy on content tasks raised MiniWeb imitation NLL 2.114→3.50–3.63 (s0) and 2.474→3.02–3.20 (s1) despite MiniWeb rehearsal; the prior MiniWeb BC stage had left general-text perplexity at 78k/503k — the clearest in-repo measurement of catastrophic interference — [EMP-src results/content/content_{B..E}_s{0,1}.json]
- [C-AUD2-7] The original platform's 6-cycle continual run never changed the greedy policy on its 15 gate tasks (identical by_family each cycle), had an empty regression suite (curriculum stage 0), and its "forgetting 0" is 0 by construction — [CODE src/agentrs/training/continual.py:104,242-254@c8db8c48a; EMP-src results/continual/continual_report.json]
- [C-AUD2-8] Episodic retrieval beats parametric learners only where the latter fail: C6 L2 dev gate P_e kNN −0.855 > persistence −0.886 > learners −1.35…−1.47 (uniform −1.386); Superlearner eval-time memory +7/+6 pts but training with memory −25.4 [−41.5,−10.3]; CAM Unified memory accuracy 0.0 (chance 0.25); CAM 2.0 memory never ablated — [EMP-src crucible6/evidence/raw/L2-EL-dev-20261208/score/gate.json@8004e13fb; superlearner/docs/experiments/continual_lifetime.json; superlearner/docs/evidence/wave2_recovery/Y/exp/memory_*_s0.json]
- [C-AUD2-9] C6 L2 curriculum prediction heads degraded after further training (P_e −1.037/−1.044 at end of stage 1 → −1.471/−1.459 after the L2 stage): an incidental forgetting signal in Crucible 6 — [EMP-src crucible6/evidence/raw/L2-EL-dev-20261208/score/gate.json@8004e13fb]
- [C-AUD2-10] C6 L4-T (level 0→1 transfer) scored PASS (PT-FT 45.94 vs scratch 0.10, Δ45.8 [31.2,63.4], 5/5 seeds, 128 sealed worlds; review pending) but contains no source-level re-evaluation, so backward transfer/forgetting is unmeasured although contract v4 §7.4 requires it — [EMP-src crucible6/evidence/raw/L4-T-20261208/score/decision.json@8004e13fb; DOC crucible6/docs/INTERFACE_CONTRACTS_v4.md:619]
- [C-AUD2-11] CAM Unified never trains its retrieval query (q.detach(); usefulness_loss called only in tests) and never updates its world-model EMA target (update_target only called from capabilities/stack.py) — [CODE superlearner/src/superlearner/cam_unified/memory/retrieval.py:359,417; capabilities/stack.py:135-153@c8db8c48a]
- [C-AUD2-12] CAM 2.0 episodic memory stores detached core features from the weights at write time and recomputes keys from them with the current mem_key: unversioned representation drift; memory contribution never ablated — [CODE src/agentrs/cam2/model.py:76-118,200-244; src/agentrs/cam2/trainer.py:269-280@c8db8c48a]
- [C-AUD2-13] Crucible 4/5 MechExperienceEnv publishes task.id ("family:seed") in a public rig.episode event; the hidden mechanism (incl. regime switch) is a pure function of it, so canary-based leakage tests cannot detect the leak — [CODE crucible/src/crucible/experience/tier1.py:120@c8db8c48a; EMP-ours audit/aud2_scripts/c5/leak.py (sub-audit)]
- [C-AUD2-14] Crucible 6 worlds can be generated from (config, seed) on numpy only outside the C6 worktree (pinned git archive e44b251e; crucible6/src unchanged at 8004e13fb); an end-to-end run (M4-thermal seed 1: params_hash 80943834c5dfac0f, 147-tick random episode, replay+invariants verified, 448 exact L2 queries) was reproduced by the lead — [EMP-ours audit/aud2_scripts/c6_stage8/recipe.py]
- [C-AUD2-15] C6 M4 cost on the research lane: generate 9–26 ms/world, step 0.7–1.3 ms + observe 0.3–0.8 ms (threads do not help), M4 admission 12–53 CPU-s per admitted world; a 100-task mechanism stream (new / exact recurrence / held-out NOVEL-SKELETON, 0 skeleton overlap) builds in 130 s on one core — [EMP-ours audit/aud2_scripts/c6_stage8/outputs/*.jsonl (sub-audit)]
- [C-AUD2-16] An in-process learner can reach C6 hidden params (rx_cond, seed, species_mu) via the call stack, while env.observe itself carries no law information (swap test: identical observations until consequences diverge); Stage 8 must run simulator/evaluator out of process (crucible6_client frames, ~2.8 ms/world-step) — [EMP-ours audit/aud2_scripts/c6_stage8/{leak_check,boundary_demo}.py (sub-audit)]
- [C-AUD2-17] Neither the repository root nor crucible6/ nor crucible/ contains a LICENSE/COPYING file (checked at c8db8c48a, e44b251e, 8004e13fb): Crucible code is internal/all-rights-reserved and must not be vendored into clr/ — [CODE git ls-tree]
- [C-AUD2-18] Strongest in-repo CPU model-based baselines are non-gradient within-episode inference: Crucible 4/5 model_based (exact Bayesian linear effect model + Thompson + coordinate search; untrained ties the scripted experimenter on held-out families, +0.019 [−0.062,0.097]; cross-episode training adds nothing, −0.014) and CAM 7.0's NIG posterior — [EMP-src crucible ow_learners_heldout.json; CODE crucible/src/crucible/research/learners/model_based.py@c8db8c48a]
- [C-AUD2-19] No raw results are committed for CAM v1/v2/hybrid, CAM 2.0, CAM 6.1, CAM 7.0 or AR/sl (runs/ gitignored; runs/cam2 absent on disk), so their documented headline numbers are unverifiable — [CODE .gitignore:6; EMP-src absence]
- [C-AUD2-20] Correction to C-AUD2-10: contract v4 §7.4 reads "Forgetting of the training split is reported (L6 later)", i.e. the forgetting report is deferred to the not-started L6; L4-T's lack of source-level re-evaluation is a deferral, not a contract violation — the substantive point (no retention measured in C6) stands — [DOC crucible6/docs/INTERFACE_CONTRACTS_v4.md:619@8004e13fb]
- [C-LITE-1] Representable states and durable storage differ exponentially. ε-near-orthogonal directions in d dims number exp(Θ(ε²d)): a random projection to k ≥ 4(ε²/2−ε³/3)⁻¹ ln n dims suffices, and Ω(ε⁻² log n) is necessary for any embedding. Durable, retrievable information in parameters is O(1)–5 bits per parameter. — [THM-src] Dasgupta & Gupta 2003 Thm 2.1; Larsen & Nelson FOCS 2017; [EMP-src] Collins et al. ICLR 2017 (~5 bits/param), Allen-Zhu & Li 2024 (2 bits/param), Morris et al. 2025 (3.6 bits/param); lit/E_superposition_highdim_memory.md §0–2
- [C-LITE-2] Stored information in associative memories is proportional to the number of connections, with the same constant for SDM, Hopfield and higher-order models. Exponential "capacity" results (dense or modern Hopfield) store every pattern explicitly. — [THM-src] Keeler 1988 (abstract); Demircigil et al. 2017; Ramsauer et al. ICLR 2021 Thm 3; Krotov & Hopfield 2016
- [C-LITE-3] Superposed retrieval from one N-dim random-code vector needs N ≈ 4M ln((D−1)/2ε) for M items from an alphabet of D at per-item error ε. That is at most ~0.4–0.5 bits per dimension, versus 1 bit/dim without superposition. Going from ε=10⁻² to ε=10⁻¹² (D=10⁶) raises N/M only from ≈71 to ≈163. — [THM-src approx.] Frady, Kleyko & Sommer 2018 Eq. 24, 38; arithmetic [HYP-arith] in lit/E_superposition_highdim_memory.md §2.2
- [C-LITE-4] Worst-case exact decoding of every bundled set of size ≤ s needs a 1/(2s)-incoherent code, i.e. d = O(s² ln m) for random codes. A typical (fixed random) set needs only d = O(s ln m). Twelve-nines claims must state whether they are average-case or worst-case. — [THM-src] Thomas, Dasgupta & Rosing JAIR 2021 Thms 2, 7; Clarkson, Ubaru & Yang 2023 Thm 16
- [C-LITE-5] Product-key memory decouples parameters (N·d_v) from active compute (O((√N + k²)d_q) lookup plus H·k value rows per token), and factual QA improves predictably with memory size up to 64M keys / 128B parameters. — [THM-src] Lample et al. NeurIPS 2019 §3.2; [EMP-src] Berges et al. ICML 2025 Fig. 1, Tables 1–2
- [C-LITE-6] In the released facebookresearch/memory training code, untouched memory slots have no structural protection. Gradients of non-retrieved rows are exactly zero, but AdamW decoupled weight decay 0.1 applies to all rows every step, Adam momentum keeps moving recently touched rows, and the dense query/key/readout parameters shared by all inputs keep training. — [CODE] lingua/product_key/xformer_embeddingbag.py:302-343,378; lingua/optim.py:18,104-121; lingua/product_key/memory.py:245-257 @7f85280cee4a4696f5e0444d5657dc09282408ff (kb/repos_E.jsonl)
- [C-LITE-7] Sparse memory finetuning trains only the values of the top-t TF-IDF-ranked slots, with SGD and the rest frozen. On 1000 sequential TriviaQA facts it reduces held-out NaturalQuestions F1 loss to 11%, versus 89% for full finetuning and 71% for LoRA, at matched learning. Forgetting is reduced, not eliminated. — [PP][EMP-src] Lin et al. arXiv 2510.15103 (Abstract, §5–6)
- [C-LITE-8] No paper citing ICL (59 rows / ~54 works through 2026-12-08) gives: (a) exact ICL with persistent plasticity for trainable deep networks; (b) sub-quadratic storage with exact zero forgetting for many tasks; (c) rank-driven expansion for nonlinear models; (d) a zero-forgetting guarantee for conflicting tasks. PMF-CL removes the shared-minimizer assumption only for quadratic or QUB losses, giving Pareto-minimal rather than zero forgetting. — [EMP-src literature census] lit/ICL_citations.md §2–3
- [C-LITE-9] Layer-wise gradient projection keeps every layer's features on past samples exactly invariant, but stops updating once past inputs span a layer's input space. This is the exact form of the exactness-vs-plasticity ceiling. — [THM-src] Peng & Vidal, Mathematics of Continual Learning (arXiv 2504.17963) Thm 6 and following remark
- [C-LITE-10] With bounded-precision synapses and unprotected online learning, a network of N neurons retains only O(log N) memories. Multi-timescale or cascade synaptic models raise this to √N and then almost linear in synapse count, but they remain palimpsests (graded forgetting). — [THM-src] Amit & Fusi 1994 (abstract); Benna & Fusi 2016 (abstract)
- [C-LITE-11] Superposing K models in one M-dim keyed weight set gives zero-mean crosstalk with relative variance ≈ (K−1)/M. The key (task identity) is required at test time. Reported result: 97.6% mean accuracy on the last 10 of 50 permuted-MNIST tasks, with binary keys. — [THM-src/heuristic + EMP-src] Cheung et al. NeurIPS 2019 Props. 1–2, App. A
- [C-LITE-12] The quantity of information actually stored by a trained model is measurable as prequential code length minus the final model's log-loss. This is a candidate metric for "growth tracks novel information". — [EMP-src] Blier & Ollivier NeurIPS 2018 Def. 3 and discussion
- [C-COORD-1] Incremental float64 ridge sufficient statistics + Cholesky reproduce joint ridge within 10·κ·u·log2 n over 2e5 updates, κ(A) ≤ 2e7, d ∈ {64,256} (0/84 violations) — [EMP-ours] experiments/E-A1, results/E-A1/RESULTS.md
- [C-COORD-2] Exact joint-equivalence of an analytic learner does not imply per-task score retention under shared capacity (smoke run: S3 compositional, relu-512 features, max per-task forgetting 0.09 R² while W matched joint to 1.5e-12) — [EMP-ours, unregistered smoke; consistent with THM RET-G Thm 3, THEORY, ICL-MATH E2, LIT-A C-A-1]
- [C-AUD1-13] Over CAM Live's lineage (m73.6 → m4597.13, ~4.5 k applied updates) weight norms (experiential 643.3 → 643.6), RMSNorm gains (≈1.000) and a SwiGLU weight-dead proxy (0/1024 per block) are flat, but the stable rank ||W||_F²/σ_max² of nearly every trained matrix falls monotonically (core-block mean 163 → 48; residual output projections 67-83 → 8-15) while entropy effective rank falls only 0.890 → 0.858: learned change concentrates in a few growing directions; functional plasticity untested — [EMP-ours] audit/cam_live_plasticity.json (audit/scripts/cam_param_changes.py, plasticity pass)
- [C-ICL-1] Peng, Giampouras & Vidal (ICML 2023) contains no numerical experiments; its CLR (Prop. 5, Eqs. 7-8) and CMF (§3.2.2) algorithms, Prop. 4, Prop. 6 (OGD) and Example 1 are reproduced numerically in src/clr/icl/paper.py — [EMP-ours] results/icl/E1.md, E2.md; tests/test_icl_paper.py
- [C-ICL-2] Under Assumption 1 the paper's CLR recursion with min-norm steps returns exactly pinv(X_{1:t}) y_{1:t} = lim_{lam->0+} cumulative ridge; its span (primal) form only appends new basis vectors and fits only their coefficients (old ones frozen) — [THM-ours] results/icl/DERIVATIONS.md §D1-D2
- [C-ICL-3] With drift-aware rank thresholds the CLR implementation matches joint min-norm least squares over 1,000 tasks: float64 rel. error <= 5.2e-12, retention residual <= 6.5e-12, err/(u(D_T+kappa_joint)) <= 1.7; float32 <= 8e-5 unless a weak direction falls below threshold (float32, cond 1e3: missed directions, retention residual up to 0.16) — [EMP-ours] results/icl/E1.md
- [C-ICL-4] The paper-literal rank rule ("zero singular values" with the matrix_rank threshold) accepts rounding noise as constraints in 33-100% of 1,000-task runs (r* in {16,32}), giving parameter error up to 0.53 vs joint and permanent nullity loss while in-distribution predictions stay at rounding level — [EMP-ours] results/icl/E1.md
- [C-ICL-5] The paper-literal single-projection CMF update (§3.2.2) collapses at r*=64, n=128 (rank 128, ||K^T K - I|| = 64, 3/3 seeds, f64 and f32); a second projection plus drift-aware threshold is exact (sin to joint 1.6e-14) — contradicts App. F's claim that the approach has no orthogonality issue — [EMP-ours] results/icl/E2.md
- [C-ICL-6] A sequentially grown orthonormal basis (ICL span/null forms, CMF) drifts out of the true span multiplicatively, theta_t ~ (1 + c kappa_t) theta_{t-1}, when novelty arrives as small fractions of the input energy: 12/12 late-novelty runs accepted spurious directions and reached angle 1.0 from the true span by t=700-1000 (float64); fit log(angle) = -35 + 0.10 sum log(1+kappa), corr 0.85 — [EMP-ours] results/icl/E1b.md; [THM-ours, first-order] DERIVATIONS §D3b
- [C-ICL-7] Re-anchoring the basis on the O(d^2) Gram statistic after each expansion removes that drift in float64 (0/6 spurious, err <= 2.8e-7, retention <= 1.7e-6) but fails in float32 (err up to 2.5): long-horizon exact ICL needs O(d^2) float64 state in this regime — [EMP-ours] results/icl/E1b.md, E4.md
- [C-ICL-8] On compatible streams the ICL width equals the intrinsic rank of the inputs (r*+1 with bias) independent of the number of tasks (T=1000; 603/1139/2211 floats for r*=8/16/32 vs 4355 for ridge (S,B) and 8.4 MB raw data), and task 1000 is still learned exactly when it carries new directions — [EMP-ours] results/icl/E4.md
- [C-ICL-9] Hard ICL saturates under target noise or encoder approximation error (K={0} after ~d/rank-per-task tasks), after which no task can be learned (random facts: late plasticity 0 vs fresh learner; exact retention only of the first ~d facts) — [EMP-ours] results/icl/E7.md, E5.md; [THM-ours] DERIVATIONS §D6
- [C-ICL-10] For realizable linear-Gaussian tasks the paper's relaxed learner (Def. 3) admits an exact anytime slack eps_i = sigma^2(rho_i k + 2 sqrt(rho_i k x_i) + 2 x_i), x_i = log(i(i+1)/delta), making W* feasible for all tasks w.p. >= 1-delta and giving a per-task guarantee L_i(w_t) - c_i <= eps_i; it requires per-task constraint storage (linear in T) — [THM-ours] DERIVATIONS §D4; [EMP-ours] results/icl/E5.md
- [C-ICL-11] The ICL gap certificate L_t(w_t) - min L_t detects violations of the shared-multitask-model assumption at the step they occur (Example 1 gap = 1.000 exactly); a context (x) feature product encoder turns the incompatible mechanism_regression stream into a compatible one on which ICL is exact — [EMP-ours] results/icl/E6.md, tests/test_icl_learners.py
- [C-IMPLW-1] Causal-world benchmark (stages 5-6 + stage-9 option) implemented: factored state, 4 recurring mechanism types (linear/saturating/gated/threshold) in a library, fixed known parent sets, do()-interventions, hidden confounders, obs noise, action delays, contradictory labels, silent mechanism shifts, recurrence, objectives (goal/max/band pairs, 20% held-out combinations), streams of any length (100 and 1,000 run); ground truth evaluator-only; 21 tests pass (determinism, true model depends exactly on recorded parents, held-out objectives are unseen combinations of seen primitives, planner with true model >= 0.9 of oracle, agents see only objective+context) — [CODE src/clr/worlds.py, src/clr/planning.py, tests/test_worlds.py] (uncommitted)
- [C-IMPLW-2] Supervised transition stream (T=100 variants of 20, mechanism codes observed, 3 seeds): exact cumulative ridge (RFF1000) forgetting 0.003 [−0.000,0.006] mean / 0.022 max, final R2 0.892; MLP sequential fine-tuning forgetting 0.235 [0.014,0.456] mean / 0.555 max, final R2 0.651; MLP + 1,000-sample reservoir 0.010 / final 0.930 (best accuracy) — [EMP-ours] results/worlds/supervised/T100_V20_codes (run_worlds.py supervised)
- [C-IMPLW-3] Monolithic models (RFF-FTL, Losse-FTL, MLP+replay) fail to generalise to held-out variants (new combinations of seen mechanisms): R2 −0.19, −0.96, 0.43; a factored mechanism library routed by each variable's observed mechanism code reaches 0.854 [0.716,0.992] with forgetting 0.000 (task-agnostic routing; the learner is told which inputs are each variable's code — a structural prior) — [EMP-ours] results/worlds/supervised/T100_V20_codes/MechLib-codeRouted_s*.json
- [C-IMPLW-4] Growth tracks mechanisms only in a factored architecture: function-novelty module allocation gives modules = distinct (variable, mechanism) pairs (Pearson r = 0.998; r with #variants = 0.56; purity 0.94-1.0; e.g. M=2: 28 variants -> 12 modules); a monolithic fixed-feature ridge model's error grows with BOTH M and V (OLS log(1-R2) = 0.87 log M + 0.25 log V at d=400, 3 seeds) — [EMP-ours] results/worlds/growth/{mechlib,growth}_s*.json
- [C-IMPLW-5] Identification: with a hidden confounder and a state-feedback behaviour policy, observational data does not identify parents (edge AUROC 0.74 linear / 0.71 RFF at n=8000, no gain from n=500 to 8000; R2 of predicted effects under do() 0.33 / 0.29) while randomised interventions do (AUROC 0.99 / 0.96, SHD 3.3 / 4.7, R2 under do() 0.80 / 0.82); 3 seeds — [EMP-ours] results/worlds/ident/ident_s*.json
- [C-IMPLW-6] Silent sparse mechanism shifts (no context, 3 seeds): exact FTL (gamma=1) retains unchanged mechanisms (R2 0.96) but cannot revise changed ones (R2 0.32; Losse-FTL −0.12); discounted FTL gamma=0.995 revises (0.85) at retention 0.945; MLP fine-tuning 0.93 / 0.96 — "never forgets" == "never revises" for FTL without context — [EMP-ours] results/worlds/revision/revision_s*.json
- [C-ICL-12] Under i.i.d. target noise hard ICL is not merely inefficient but unstable: each new direction's coefficient is fitted to a residual containing earlier noisy fits, amplified by 1/s (the statistical analogue of C-ICL-6). linear_subspaces T=100: parameter error vs W* 0.40 (noise 0.05) and 1.6 (noise 0.2) for hard ICL vs 0.0056 / 0.022 for joint = cumulative ridge; relaxed ICL (Def. 3, chi^2 slack) 0.024 / 0.094 with per-task guarantee ratio <= 0.98 (no slack inflation) but 3.8 MB of per-task constraints vs 35.9 KB for ridge — [EMP-ours] results/icl/E5.md
- [C-ICL-13] Fixed nonlinear encoder + hard ICL layer on compositional_nonlinear (T=100, 20 unseen combinations): R^2 at the floor (-1) on trained and unseen tasks (min-norm interpolation of encoder approximation error); energy-threshold ICL reaches 0.73 / 0.71 (product encoder, rel=0.1) vs cumulative ridge 0.858 / 0.843; the context(x)feature product encoder beats a generic relu-512 encoder on unseen combinations (0.843 vs 0.729, ridge) — [EMP-ours] results/icl/E8.md
- [C-ICL-14] On conflicting streams (mechanism_regression, no usable context) hard ICL never forgets because it never learns: learning_acc -0.46 (stuck on the first mechanism), gap certificate fires from task 2 on 88% of tasks; relaxed ICL needs slack inflation x1024 and then forgets (max 1.87 R^2); ridge compromises (acc 0.16) — [EMP-ours] results/icl/E6.md
- [C-IMPLW-7] OA (Liu et al., ICML 2025) reproduced on CPU as Losse features + FTL sparse block update (Eq. 4, every env step) + CEM-MPC with the given reward; on a 20-task objective-shift stream with unified dynamics (3 seeds) its final normalised return is 0.915 [0.783,1.047] with forgetting 0.020 mean / 0.145 max and positive backward transfer (tasks 0-4: 0.80 -> 0.92); MLP fine-tuning 0.915 / 0.036 / 0.300; MLP + 2,000 reservoir 0.942 / 0.015; AnalyticRFF500 0.933 / 0.015; 100-shift stream (1 seed): OA 0.927 / 0.013, MLP-ft 0.941 / 0.025, replay 0.965 / 0.016 — [EMP-ours] results/worlds/control/objective_T{20,100}_V4_none
- [C-IMPLW-8] Model vs policy forgetting gap reproduced: model-free FQI policy fine-tuning ends at −0.13 (unified dynamics) / −0.24 (variant shifts) normalised return with forgetting 0.38 / 0.61 mean (3 seeds) vs 0.84-0.94 for all model-based agents that keep data or statistics — [EMP-ours] results/worlds/control/*/fqi_s*.json
- [C-IMPLW-9] The deep-model forgetting gap reported for OA depends on state-visitation shift: with unified dynamics and broad visitation MLP fine-tuning barely forgets (0.036 mean); with variant shifts + context (C2, 3 seeds) it forgets (0.241 mean, worst task −1.66 final) while OA (0.841 final, 0.029 mean) and RFF-FTL (0.859, 0.012) do not; MLP + reservoir replay matches or beats the FTL models in every control and supervised stream tested here (0.906 on C2) at 0.6-0.9 MB vs 2-26 MB of FTL statistics — [EMP-ours] results/worlds/control/variant_T20_V4_codes
- [C-IMPLW-1-corr] correction to C-IMPLW-1: tests/test_worlds.py has 20 tests (all pass), not 21 — [CODE tests/test_worlds.py]
- [C-X3-1] Within a mechanism version, VFML's streaming updates are exactly the batch NIG posterior on the committed transitions: additive sufficient statistics, independent of order and batching — [THM-ours] proposals/X3/PROPOSAL.md App. A T1; numerical check proposals/X3/proto/results/fml_s0_v2_persistence_check.json [EMP-ours]
- [C-X3-2] Context-conditional retention invariant: a mechanism version that receives no commits or merges predicts identically (bitwise, with fixed numerics) at any later time; end-to-end retention error ≤ old error + P(misidentification)·L_max — [THM-ours] PROPOSAL.md T2
- [C-X3-3] Factored identification: misidentification probability ≤ Σ_j (M_j−1)·e^{−η} given per-alternative accumulated Bhattacharyya evidence η, independent of whether the joint mechanism combination was seen before (requires correct version predictives) — [THM-ours] PROPOSAL.md T3
- [C-X3-4] Under Bayesian well-specification, spawning a new version when the change-point Bayes factor of a fresh model against the active version exceeds e^τ has false-spawn probability ≤ e^{−τ} per start time and ≤ N·e^{−τ} expected false spawns over N steps (Ville) — [THM-ours] PROPOSAL.md T4; well-specified empirical check proposals/X3/proto/results/check_T4_v2.json [EMP-ours]
- [C-X3-5] Averaging lemma: a single (perfect-memory) least-squares learner trained on two mechanism regimes converges to their weighted average and keeps error (1−π)²‖f1−f2‖² on regime 1; exact equivalence to joint training on all history is therefore the wrong target under mechanism shift — [THM-ours] PROPOSAL.md T7
- [C-X3-6] Successor features / values are densely invalidated by a single mechanism change (every feature downstream of it changes) and should be derived caches, not the canonical store — [THM-ours] PROPOSAL.md T8
- [C-X3-7] Lower bound: re-predicting Σ_j M_j adversarially chosen mechanism versions to accuracy ε needs ≥ Σ_j M_j log2 P_ε bits; per-mechanism versioning is order-optimal in module count, while task-level mixtures need up to ∏_j M_j modules — [THM-ours] PROPOSAL.md T5/T5b
- [C-X3-8] In the toy MechWorld (6 variables x 3 recurring mechanism versions, 100 sparse task shifts, 3 seeds), VFML (rule v2) retains old contexts (median past-context model NMSE 0.025 vs 0.188 MLP+replay, 0.285 exact JointRidge, 0.377 ForgetRidge, 0.080 task-level mixture) — [EMP-ours] proposals/X3/proto/results/main_tables_v2.md
- [C-X3-9] VFML predicts never-visited combinations of known mechanism versions as well as visited ones (unseen-combo NMSE 0.028 vs past 0.025), while a task-level mixture with the same model class does not (0.297 vs 0.080) — [EMP-ours] main_tables_v2.md
- [C-X3-10] Module growth tracks mechanisms, not tasks: VFML v2 ends with 23.3 ± 3.9 modules (exactly 18 = true count on seed 0) vs 83.3 ± 8.7 for the task-level mixture after 90–92 distinct contexts; residual growth in 2/3 seeds is misspecification-driven — [EMP-ours] main_tables_v2.md, main_curves_v2.png
- [C-X3-11] In a well-specified world (versions drawn from the learner's own model class), VFML v2 allocates exactly one version per mechanism (18/18, 0 duplicate and 0 null spawns for tau in {3,6,10}, 3 seeds) — [EMP-ours] proposals/X3/proto/results/check_T4_v2.json
- [C-X3-12] Expansion tests that compare a sharp old hypothesis with a flexible new one are biased towards growth under change-point (segmentation) error; whole-window tests produced ~55 duplicate versions per run and a step-2 change-point grid ~10-12; exact change-point maximisation removed them — [EMP-ours] PROPOSAL.md 6.3 (check_T4_v1_partial.log, aborted_v2_grid2/)
- [C-X3-13] Zero-shot planning through composed mechanisms (30 unlabelled transitions of the new world) reaches 0.93 ± 0.05 of oracle-MPC return on unseen objective x unseen mechanism-combination tasks at the end of the stream, vs 0.62 for a model-free FQI learner given 3000 reward-labelled transitions of the test task and 0.45 for an MLP world model with replay — [EMP-ours] main_tables_v2.md (18 tasks per checkpoint; 0.73 ± 0.20 at checkpoint 25)
- [C-X3-14] VFML's learned state survives a process restart bit-exactly (max prediction difference 0.0 in a fresh process) and its incremental statistics equal batch statistics to 2.5e-15 relative error — [EMP-ours] proposals/X3/proto/results/fml_s0_v2_persistence_check.json
- [C-X3-15] Predicted failures observed: with a hidden parent, the child's version count explodes (10.7 vs 3 true, v2; 19 in v1) and purity falls to 0.87; with 2-step temporal coarse-graining, unseen-combination error rises ~10x (0.266 vs 0.028); a slow continuous drift did NOT cause runaway growth — [EMP-ours] proposals/X3/proto/results/stress_tables_v2.md, stress_tables_v1.md
- [C-IMPLN-6] Sanity comparison, 3 seeds, BOUNDARIES, single head: on gaussian_class_incremental(20) AnalyticLearner (1024 ReLU RF ridge, 0 stored samples) 0.990±0.005 final acc ≥ Joint MLP 0.969±0.012, and a frozen random-feature kNN storing all samples 0.976±0.013, so this stream does not separate learning from memorisation; best shared-MLP rehearsal 0.646±0.065 (replay, 200 samples), EWC/SI ≤0.33, fine-tuning 0.06–0.11 — [EMP-ours] results/baselines_sanity/REPORT.md §6–7
- [C-IMPLN-7] On compositional_nonlinear(50) (stationary target) AnalyticLearner 0.772±0.023 R² (held-out combos 0.723) matches Joint 0.782±0.031 (0.711) with no stored samples; replay/GEM/MIR/DER++ with 500 samples 0.74–0.76; OGD with gradient+displacement projection 0.732±0.038 with no samples but a 152 MB basis; EWC 0.601, SI 0.570; per-task Experts have zero forgetting but held-out 0.05 (no composition) — [EMP-ours] results/baselines_sanity/REPORT.md
- [C-IMPLN-8] With Adam, projecting only the realised displacement (raw gradients feed the moments) stalls learning (GPM-disp just-trained 0.05 cls / 0.07 comp); projecting gradient AND displacement ("both") keeps the exact guarantee and recovers training (comp GPM 0.029→0.407, OGD 0.616→0.732). Published raw-gradient projection under Adam puts 21–41% (mean per step) of the applied update into the protected subspace in these streams — [EMP-ours] results/baselines_sanity/REPORT.md §7; exactness of disp/both: tests/test_neural.py
- [C-IMPLN-9] Adam fine-tuning loses plasticity on class-incremental Gaussians (just-trained acc first/last 20% of tasks 0.98/0.32±0.30) while SGD does not (1.00/1.00); resetting Adam's state at each boundary restores most of it (0.99/0.80±0.20) although the dormant fraction rises; ReDo scored on 16-sample current-task batches recycled most of layer 2 at every event and destroyed old knowledge (comp final −0.46) — [EMP-ours] results/baselines_sanity/REPORT.md §7
- [C-H3-1] Projecting the COMMITTED displacement of any optimiser onto the annihilator of each linear site's protected inputs (biases absorbed) keeps every protected output and intermediate activation exact at any step size along any sequence of commits (induction over layers); compatible with residuals, per-token attention, argmax routing with a projected router; broken by free biases (0.40 rel. dev), learned LayerNorm affine (0.47), BatchNorm statistics (0.72), pooled-only attention protection (1.2), free positional tables (0.82), capacity-dropping routers (2.1 in a mixed batch) — [THM-ours] proposals/H3/PROPOSAL.md Thm A1 + [EMP-ours] proposals/H3/results/exact.json
- [C-H3-2] Raw-gradient projection is exact only for plain SGD: max rel. dev on protected samples 0.66 (momentum; only samples protected after the moments accumulated), 5.2 (Adam), 4.6 (AdamW) vs ≤ 8.0e-13 with committed-displacement projection (3 seeds, 25 tasks of large steps); first-order OGD drifts 7e-3 / 1.3 / 2.6 at lr 1e-3 / 1e-2 / 1e-1 where layer-wise projection stays ≤ 4.7e-13 (but learns slower) — [THM-ours] Prop A2 + [EMP-ours] proposals/H3/results/exact.json
- [C-H3-3] Exact layer-wise protection capacity is set by site width, not depth or parameter count: on random facts 2×128 and 4×128 MLPs learned 100–110 facts before plasticity collapsed (≈ width+1), 1×512 only ≈ 180 (≈ 0.35 × width: residual energy decays faster than nullity), while a parameter-free-LSH-routed 16×64 mixture with per-expert protection learned 720–820 at similar parameter count, all with probes exact ≤ 2e-11 — [THM-ours] Thm A4 + [EMP-ours] proposals/H3/results/capacity/
- [C-H3-4] Plasticity–retention duality: exact subspace protection bounds the change of ANY input by its residual outside the protected span, so new inputs that look old cannot be learned: without keys nsp-probe lost plasticity on permuted digits / class-incremental Gaussians within 0–4 tasks with > 60% of the null space still free (new-task head-input residual 0.06 / 0.11 at task 10); binding keys raise it to 0.64–0.93 — [THM-ours] Thm A3 + [EMP-ours] proposals/H3/results/streams/
- [C-H3-5] Axis-aligned (slot) protection with k-WTA codes is bitwise invariant (40/40 probes over 2000 Adam commits in float64 and float32; every audited probe of the 100-task slot stream runs), at ≈ 8.5 frozen columns per protected sample (k=16, width 512); dense float64 projection is tolerance-exact only (6.5e-16 → 4.8e-15), float32 dense drifts to 2.8e-6 — [THM-ours] Prop A5 + [EMP-ours] proposals/H3/results/exact.json, results/streams/*nsp-slot*
- [C-H3-6] Keyed-superposition interference law: for iid Rademacher keys independent of the stored models, E eps^2 = sum_{s!=k} sum_i w_{s,i}^2 x_i^2 with Hoeffding tails (measured E eps^2/sigma^2 0.94–1.12, all CIs contain 1, D 256–16384, K 2–1024); relative interference = sqrt((K-1)/D)/|cos(w_k,x)|, so D gives nothing to incoherent models (measured sqrt(1.75(K-1)) at every D) — [THM-ours] Thm B1 + [EMP-ours] proposals/H3/results/superpos.json
- [C-H3-7] Exactly interference-free superposition <=> linearly independent bound data subspaces => sum_s r_s <= D (diagonal keys: disjoint supports); mutually orthogonal ±1 (Hadamard) keys are not interference-free (rms 8.3 vs 7.4 random); keys add no exact capacity beyond the null-space budget, they make conflicting tasks on a shared input subspace storable — [THM-ours] Thm B2 + [EMP-ours] superpos.json
- [C-H3-8] 12-nines for keyed superposition: P(flip) <= 1e-12 needs K <= 1 + D/(2·ratio·ln((C-1)·1e12)) (≈ D/240 for coherent prototype classifiers, ratio 4); at D=2048 the exact per-query Hoeffding union bound certified 1.7e-13 at K=8 and upper-bounded every measured flip rate; an exact partition (D/K coordinates per context) was at least as accurate as random-key superposition at every K (K=128: 0.929 vs 0.874) — [THM-ours] Thm B1 + [EMP-ours] superpos.json
- [C-H3-9] On conflicting regression tasks the keyed joint ridge (exact cumulative objective on bound features) ≈ disjoint masks and both far exceed summation-stored superposition, whose R² follows the Thm B1 prediction (D=1024, K=64: -4.14 measured vs -4.13 predicted) — [EMP-ours] superpos.json
- [C-H3-10] Keys + 2 exact anchors per task + task-agnostic exact-ridge router (kns-ridge-m2) stayed plastic for 100 tasks with anchors exact ≤ 1.3e-14: permuted digits ACC 0.741 ± 0.038 (replay at matched memory, analytic ridge, keys-only all lower), class-incremental 0.891 ± 0.012 (keys-only 0.953 and analytic 0.99 higher); worst-task forgetting 0.35 / 0.13 (anchors ≠ task retention); keyed learners had the worst held-out compositional transfer — [EMP-ours] proposals/H3/results/streams/ (3 seeds)
- [C-H3-11] Evolve-and-repair (free body + exact equality-constrained head solve on stored probes at each commit) is exact only while the evolving probe representation keeps full rank: it became infeasible at 120 / 350 / 620 probes of a 1025-wide head (facts / cig / perm, seed 0) and old-task scores collapsed — [THM-ours] Prop A6 + [EMP-ours] proposals/H3/results/streams/*evo-repair*
- [C-H2-1] A product-key slot memory gives bit-identical outputs for protected probes BY CONSTRUCTION when its update
- [C-H2-2] Training the query map and keys of a product-key memory re-routes ~99.5% of old probes: the top-k set
- [C-H2-3] OpenBLAS GEMM (numpy 2.5.4, scipy-openblas 0.3.34) is not batch-invariant: a query at batch size 1 differs
- [C-H2-4] With value-only training, AdamW with wd=0.1 (as in facebookresearch/memory lingua/optim.py@7f85280) changes
- [C-H2-5] Null-space-projected slot-value updates keep protected outputs within ~1e-13 to 1e-10, but bit-identical
- [C-H2-6] In a bitwise-protected slot bank a new fact is learnable iff its footprint has ≥ 1 unlocked slot (blocked ==
- [C-H2-7] Protection and generalisation conflict structurally in slot memories. With random addressing, PSM loses to
- [C-H2-8] On recurring jittered facts, written and locked slots grow ×1.36–1.46 for 20× more experience.
- [C-H2-9] Output-probe audits are weaker than state audits. A 1-ulp change of one locked value went undetected by
- [C-X1-1] A learner with an additive state S=Σ w_i s(d_i) of dimension m reproduces the joint objective (mod constants) for all non-negatively weighted datasets iff the per-sample losses span a function space of dimension ≤ m; with integer multiplicities and no regularity a 1-D state can encode everything (Hamel-basis counterexample), so a weighting/regularity condition is necessary — [THM-ours] proposals/X1/APPENDIX_PROOFS.md Thm 1
- [C-X1-2] For squared loss (y free) a finite exact additive state exists iff h(x;θ)=<φ(x),g(θ)> (finite separation rank); then (A=Σφφᵀ, b=Σφy) suffice for ANY parametrisation g of the head (low-rank, factored, constrained) — [THM-ours] proposals/X1/APPENDIX_PROOFS.md Cor 1
- [C-X1-3] Already one trainable tanh hidden unit gives infinite separation rank, so learners with trainable hidden features have no finite exact additive state: exact representation learning requires stored data (or a growing state) — [THM-ours] proposals/X1/APPENDIX_PROOFS.md Cor 2
- [C-X1-4] Admitting a new feature without the raw history is exact for all histories iff it lies in the linear span of the existing features; for a given history iff its restriction does (e.g. it is silent on the history); zero-padding is exact only in that case — [THM-ours] proposals/X1/APPENDIX_PROOFS.md Prop 2-3
- [C-X1-5] For linear-in-parameter models, forgetting relative to joint ridge equals the error of replacing the RLS gain (A+λI)^{-1} by ηI; the idealised OGD/GPM projector is the λ→0 limit λ(A+λI)^{-1}→Π_null(A); OWM uses the RLS correlation-inverse (verified in the Zeng et al. 2019 full text) — [THM-ours] proposals/X1/APPENDIX_PROOFS.md Prop 1; [PR] Zeng et al. 2019 Nat. Mach. Intell. 1(8)
- [C-X1-6] Removing features from an analytic head and linearly re-mixing features (z=Tᵀφ) are exact operations on the evidence (sub-blocks / TᵀAT) — [THM-ours] proposals/X1/APPENDIX_PROOFS.md Prop 4
- [C-X1-7] On identical features (dense RFF or sparse tiles), replacing sequential SGD/Adam with the exact evidence
- [C-X1-8] AEN-0 predictions equal an independent batch joint-ridge solve (LSQR), a permuted-order run and a
- [C-X1-9] An exact learner on an inadequate fixed basis still shows large forgetting by capacity competition (AEN with
- [C-X1-10] Residual-AGOP view discovery with exact log backfill closed 90/98/96% of the random-view→oracle-view gap
- [C-X1-11] Reservoir-estimated backfill of a new feature family is exact while the reservoir holds the whole history and
- [C-X1-12] In d=4 the sparse tile evidence grew 2.37× from 100 to 1000 recurrent task shifts (experience ×10) but stayed
- [C-X1-13] On a smooth well-specified target, piecewise-constant tiles lost to dense RFF ridge at matched memory (nMSE
- [C-X1-14] Commutative evidence (and full replay) average contradictory regimes (changed-half MSE 0.85 / 0.51); global
- [C-H1-1] Exact cumulative ridge over a fixed feature map (dense primal, dual, primal/dual hybrid, one-hot-block routed, arrowhead global+routed, exact sparse statistic) reproduces joint ridge on all data to <= 5e-11 and is order/chunk invariant; exactness guarantees joint-optimality, not non-interference — [THM-ours]+[EMP-ours] proposals/H1/PROPOSAL.md T1, E0
- [C-H1-2] Storage lower bound: an exactly joint-equivalent learner over features whose outer products span Sym(D) (or the full symmetric block-diagonal algebra V of a fixed partition, which is inverse-closed and contains I) must keep >= log2 C(N+K-1, K-1) bits, K = dim V (= D(D+1)/2 for dense random features, measured 300/300 at D = 24); a raw-data -> primal switch attains min(N(d+m), D(D+1)/2+Dm) reals (optimal up to logs); one-hot-block routed features give K <= D(b+1)/2 — the wall is set by the co-activation structure, not by sparsity — [THM-ours] H1 T2, [EMP-ours] E1-span
- [C-H1-3] Capacity of a fixed-feature linear readout = rank(Z) <= D facts per output = trainable parameters / m; past saturation the mean retrieval error is (1 - D/N) (D = 4,096: 0.0913 ± 0.0085 at 1.1 D vs 0.0908) and per-fact 1e-2 retention collapses to P(|g| <= sqrt(0.01 N/(N-D))) (0.267 vs 0.260 at 1.1 D): graceful in the mean, a phase transition per fact — [THM-ours]+[EMP-ours] H1 T3, E2
- [C-H1-4] Routed one-hot-block analytic memory (fixed orthogonal LSH router): mean error follows balls-in-bins (D = 65,536, b = 64: 0.0504 ± 0.0012 vs 0.050), eps-capacity predicted 0.73 D (b = 64) / 0.86 D (b = 256) and measured on the E2 grid (99% of facts within 1e-2, 3 seeds) at 0.75 D (b = 64; 0.5 D at D = 16,384, one seed 98.6% at 0.75 D) and 0.75-0.9 D (b = 256) from D = 1k to 65k, with persistent bytes 8 D (b+1)/2; adding g global features (arrowhead, exact by Schur complement) raises eps-capacity to 0.9 (D+g) — [THM-ours]+[EMP-ours] H1 T3(c), E2
- [C-H1-5] k-of-D winner-take-all codes reduce capacity at fixed D (mean error at N = D: 0.001 / 0.05 / 0.26-0.37 for k = 128 / 32 / 8) because rarely-winning units cap rank(Z); disjoint supports do NOT give zero interference in exact ridge (0% of disjoint-support facts unchanged) because A^{-1} couples a connected co-activation graph — [EMP-ours]+[THM-ours] H1 E2-wta, E3, T4(ii)
- [C-H1-6] Interference of a new fact on stored fact i is exactly z_i^T A^{-1} z_n e_n / (1 + z_n^T A^{-1} z_n); below capacity it is O(lam / ||z_perp||^2) (measured: scales 1:1 with lam over 5 decades), at N >= D it is O(1) (~1e-2 rms per fact per new fact); raw cosine overlap predicts it poorly (Spearman <= 0.19) — [THM-ours]+[EMP-ours] H1 T4, E3
- [C-H1-7] In the routed memory, facts in blocks that receive no update (or are protected) keep BIT-IDENTICAL predictions (program invariant + floating-point determinism; 0 mismatches in 760,900 bit comparisons while 10^6 new facts per seed were streamed, 3 seeds) — the only "forgetting impossible" guarantee found here; it requires a canonical query path because batch composition changes the last bits of predictions for every learner tested (<= 2.3e-14 float64 except 8.2e-12 for the exact kernel learner; 6e-7 fp32 MLP) — [THM-ours]+[EMP-ours] H1 T7, E6, E9
- [C-H1-8] Frequent-Directions sketch + exact cross-moment: ||W' - W*|| <= delta ||B|| / (lam (lam + delta)) with delta <= ||Z - Z_k||_F^2/(ell-k) [THM-src Ghashami et al. 2016 Thm 1.1]; outside the sketch the memory degenerates to a Hebbian readout; eps-capacity on random facts = ell — [THM-ours]+[EMP-ours] H1 T5, E2-approx
- [C-H1-9] compositional_nonlinear (100 tasks, 20 never-trained combinations), 3 seeds: exact RFF ridge held-out R^2 rises with D only up to the Gaussian-kernel limit (0.59 / 0.81 / 0.86 / 0.89 / 0.90 / 0.905 for D = 256 / 1k / 4k / 16k / 65k / inf; 65k - 4k = +0.037 ± 0.004, inf - 65k = +0.004 ± 0.003); a tensor-product map phi(x) (x) [c,1] (D ~ 4.6k) beats the D = inf limit by +0.013 ± 0.001 and a tuned MLP + full reservoir replay at matched persistent memory by +0.068 ± 0.030 — structure, not dimension — [EMP-ours] proposals/H1 E4
- [C-H1-10] Routed one-hot-block analytic memories generalise badly because cells share nothing: comp held-out 0.56 / 0.25 / -0.11 for B = 16 / 64 / 256 (b = 256, 3 seeds; routed B = 64 minus dense D = 16k: -0.645 ± 0.153), class-incremental Gaussian 0.51-0.78 vs 0.999 dense; a lam sweep on the tuning seed shows it is not a regularisation artefact; a shared global block (g = 1,024) recovers digits (0.971 vs 0.991) and most of comp (held-out 0.75 vs 0.25 routed, still below dense D = 1k: -0.061 ± 0.027) but not the Gaussian stream (0.74) — [EMP-ours] H1 E4/E5
- [C-H1-11] Exact analytic learners (D >= 1k) on class-incremental Gaussian (100 classes) / split digits: 0.996-0.999 / 0.989-0.991 final accuracy, forgetting_max <= 0.03, vs MLP + full replay 0.948 / 0.930 (forgetting_max 0.17 / 0.145) and 0.54 / 0.87 with a 10% buffer — [EMP-ours] H1 E5
- [C-H1-12] All nine H1 learners (dense, dual, primal, kernel, routed, arrowhead, sparse-CG, FD, MLP + replay) give bit-identical predictions after state_dict -> fresh process -> load and after resumed training; caches rebuilt on load must replay the original BLAS blocking (a one-shot Gram rebuild broke bit identity) — [EMP-ours] H1 E6
- [C-H1-13] Measured practicality (2 BLAS threads, shared CPUs, m = 10, 1,024-sample updates): dense exact D = 4,096: 0.13 GB statistic, 1.3 s solve + predict; D = 16,384: 2.1 GB, 29 s (only with a blocked Cholesky, C-H1-16); D = 65,536 not runnable under a 16 GB cap (S alone 34.4 GB); routed b = 256 at D = 65,536 / 262,144: 0.14 / 0.56 GB, 0.12 / 0.29 s per update; arrowhead D = 66,560 (g = 1,024): 0.68 GB — [EMP-ours] H1 E1 (proposals/H1/results/E1_storage_measured.json)
- [C-H1-14] Frequent-Directions sketch (exact cross-moment, shifted solve) on D = 4,096 RFF features, structured streams, 3 seeds: ell = 1,024 (34-37 MB) is within 0.01 of the exact primal (134-137 MB) on digits / Gaussian CI / comp held-out (0.991 vs 0.991, 0.998 vs 0.999, 0.862 vs 0.867); ell = 64 collapses on comp (held-out 0.28); sketches help where the spectrum decays and fail at memorisation (C-H1-8) — [EMP-ours] H1 E7
- [C-H1-15] *Post hoc*: with low-dimensional keys (d = 8 instead of 64) dense exact memories still reach eps-capacity 0.9-1.0 D at lam <= 1e-3 but only 0-0.25 D at lam = 0.1 (d = 64: 0.5-0.9 D): storable facts per D depend on key geometry and on the regularisation one can afford — [EMP-ours] H1 E2-d8, P14
- [C-H1-16] On this numpy 2.5.4 / scipy-openblas 0.3.34 build a single float64 matrix >= 2^31 bytes (D = 16,384) made BLAS `Z.T @ Z` and LAPACK `potrf` segfault; 4,096-blocked accumulation, Cholesky and triangular solves avoid it (the authors' D = 12,288 control and 2e-11 agreement with LAPACK are not recorded in results/ or logs/) — [EMP-ours] H1 F13, logs/queue.log; [CODE proposals/H1/proto/hdam.py:41@2399e4f61]
- [C-H1-17] Retention vs D (H1.f): every exact RFF/kernel learner with D >= 1k has forgetting_max <= 0.03 on comp / Gaussian CI / digits (D = 256: 0.12 / 0.16 / 0.015), with no resolvable trend above 1k (E5 streams at ceiling; D >= 16k evaluated at checkpoints only); for exact learners this forgetting is the joint optimum moving, not interference — [EMP-ours] H1 E4/E5 + [THM-ours] T1
- [C-R2PROT-1] PSM's `locked_digest()` does not cover the dependency closure of protected reads. Each of these
  mutations changed protected outputs with the digest unchanged (out of 1,495 probes):
  - unlocked values of sealed banks (read by probes protected in later banks): 10 changed;
  - gate type (`sig`→`mask`): 54; (`sig`→`sigwm`): 934;
  - signature-hash constants `_SIG_C` (generated at import from numpy's Generator, not stored): 1,193;
  - `sigwm` gate with written bitmaps cleared: 541.
- [C-R2PROT-2] A softmax-weighted PSM state loaded in a fresh process under numpy AVX2 dispatch
  (`NPY_DISABLE_CPU_FEATURES="X86_V4 AVX512_ICL AVX512_SPR"`) changed 51/797 protected probe outputs (≤ 64 ulp,
  4.4e-16 abs). The load succeeded and the digest was unchanged. Uniform weights: 0/797. Thread count 1→2: 0/797.
  `clr.verify` fresh-process verification reported FAIL and named `numpy_dispatch` — [EMP-ours]
  reviews/R2/checks/R2-PROT_on_H2_env.json
- [C-R2PROT-3] The H2 total of 895,063 bitwise probe re-evaluations comprises ≤ 419,697 distinct synthetic probe inputs
  (≈ 2.1 evaluations each) in 72 runs, on one host, one numpy build and one SIMD dispatch target. No operating condition
  was varied, so it is a regression test of the implementation, not a per-query reliability estimate (DIRECTIVE §11 H)
  — [EMP-ours] reviews/R2/checks/R2-PROT_on_H2_count.out
- [C-R2PROT-4] PSM Theorem 1 survived adversarial *authorized* operation sequences and arbitrary batch composition:
  - authorized operations: contradictory, 1e300, NaN and inf targets on protected inputs; 40 consolidation rounds;
  - batch composition: permuted order, chunks, singletons, NaN, huge and random rows in the batch;
  - thread count 1 vs 2.
- [C-R2PROT-5] PSM state files carry no checksum, and cfg and read-path code are unverified. Each of these loads
  without error:
  - an edited cfg (`gate: mask`): 54/1,495 probes changed;
  - float32-cast values: 299/1,495;
  - a reversed signature array: 417/1,495;
  - a load override under `python -O`, because the config check is an `assert`: 54/1,495.
- [C-R2PROT-6] Committed-displacement projection does not cover secondary write paths. With Adam + committed
  projection on the live weights, a deployed EMA copy (β = 0.99) drifted 0.024–0.033 relative on protected probes
  over 5 tasks, while the live weights stayed ≤ 3.4e-14. Projecting the EMA increment with a protector built from
  the EMA copy's own activations: ≤ 2.1e-15 — [EMP-ours] reviews/R2/checks/R2-PROT_on_H3_breakers.json (B1)
- [C-R2PROT-7] Dense null-space protection in float64 is not step-size or horizon independent.
  - Protected drift grows linearly with lr for one SGD commit: 1e-7 at lr 1e6.
  - It also grows linearly with the number of futile Adam commits on a new input just outside the protected span:
    1.1e-9 relative after 5,000 commits, with zero learning progress. That exceeds H3's 1e-9 failure threshold.
- [C-R2PROT-8] Argmax/top-1 routing on a projected router is retention-compatible in floating point only with a
  margin certificate. Probes with relative router margin ≤ 1e-15 switched expert at the first projected Adam update
  in 9–20 of 20 trials; margins ≥ 1e-14 did not switch in 200 steps — [EMP-ours] R2-PROT_on_H3_breakers.json (B3)
- [C-R2PROT-9] H3 learner persistence does not cover the learning operator's closure:
  - a saved state loads silently into `proj="grad"`, with 0.29 anchor drift after 2 tasks;
  - binding keys are regenerated from the seed, neither stored nor hashed (seed + 1 ⇒ 1.11 drift on load);
  - `RoutedNSPLearner` persists no protectors (0.28 drift after a restart and 2 tasks, vs 1.4e-15).
- [C-R2PROT-10] With Adam, projecting gradient *and* committed displacement (`both`) is as exact as committed-only
  projection (`disp`) — ≤ 1.3e-15 vs ≤ 2.6e-14 — and far more plastic:
- [C-R2PROT-11] For every operator, including unconstrained Adam, the fraction of new-task gradient energy outside
  the span of 10 anchors/task at hidden sites fell to 4–9% (task 10) and 1.6–2.5% (task 19) on cig, with 157 and 67
  of 257 null dimensions still free: plasticity is bounded by residual energy, not nullity (independent confirmation
  of H3 Thm A3 / C-H3-4's mechanism) — [EMP-ours] R2-PROT_on_H3_plasticity.json
- [C-R2PROT-12] (supporting H3) `kns-ridge-m2` on 100-task class-incremental Gaussians, 3 seeds. Over all 200
  anchors and 10 checkpoints:
  - 0 anchors misrouted and 0 route changes;
  - end-to-end anchor drift ≤ 3.7e-15, growing with tasks from ≈ 5e-16 to ≈ 3e-15;
  - test routing 0.970–0.978, final accuracy 0.888–0.897, worst-task drop 0.12–0.14 — reproduces H3 C-H3-10.
- [C-LITSYNTH-1] Tiwary 2008 (DCG 40:469-479) proves NP-hardness only of representation problems — enumerating facets of Minkowski sums and deciding P1∩P2 ≠ Q for V/V, H/V and H/V-with-V-output inputs (Thms 1, 5, 6, 8) — and states that the H-representation of an intersection of H-polytopes is computable by LP; it contains no hardness result for deciding emptiness, which for any finite family of H-, V- or mixed polytopes is LP feasibility. Hence Knoblauch et al. 2020 Example 1 (linear model, per-sample ε-absolute-error criterion) is solvable by one LP per task over the stored constraints, and the polytope branch of their Thm 1 (and Peng et al. 2023 §2.1's sentence) is unsupported — [THM-src] tiwary2008hardness (body text), knoblauch2020optimal Prop 3 + Example 1 (ar5iv 2006.05188), peng2023icl §2.1; lit/CONSOLIDATED_REVIEW.md §4.2
- [C-LITSYNTH-2] The tropical branch of Knoblauch et al. Thm 1 is valid but conditional: deciding nonemptiness of an intersection of m tropical hypersurfaces is NP-complete when m is part of the input, even at degree ≤ 2 (Theobald 2006 Thm 3.1), and polynomial for fixed m (Thm 3.2(i)); an optimal CL algorithm fed one hypersurface per task therefore solves an NP-hard problem over the stream only if every such hypersurface can be a task's satisfying set, which no model/criterion in the paper produces. The perfect-memory theorem is unaffected — [THM-src] theobald2006tropical (arXiv math/0411012v2), knoblauch2020optimal; lit/CONSOLIDATED_REVIEW.md §4.2
- [C-LITSYNTH-3] An independent reproduction of AlphaEdit with the official code reproduces the 2,000-edit CounterFact/ZsRE metrics (fluency 8-15 % and consistency 3-10× lower than reported) but finds efficacy ≈ 48-49 % (near chance) at 5,000 sequential edits on Llama3-8B, GPT2-XL, GPT-J and Llama3.2-3B, non-monotone behaviour at 10,000, GLUE/BoolQ decline after ~5,000, and failure on Phi3 (fused projections) and Gemma2 (post-FFN RMSNorm): protected-key null-space projection gives bounded, architecture-dependent protection at LLM scale — [EMP-src][PP] suresh2026alphaeditrepro (arXiv 2606.26783, HTML read)
- [C-LITSYNTH-4] Lifelong editors that reach 10^4-10^6 sequential edits do so by norm/whitening control or isolation, not exact protection: UltraEdit reports up to 2M edits with lifelong normalisation (TMLR 2026), StableEdit proves LN + ridge regression yields asymptotically orthogonal, norm-bounded updates (ICML 2026), HoReN reaches 50K ZsRE edits with a frozen base and growing Hopfield codebook — [EMP-src/THM-src, abstract level][PR/PP] gu2026ultraedit, ma2026stableedit, fang2026horen
- [C-LITSYNTH-5] No paper among the 60 OpenAlex citers of Nested Learning (to 2026-12-03) evaluates CMS/Hope memory across contexts, documents or process restarts, and no official code exists (GitHub: unofficial reproductions only); the authors' 2026 follow-up consolidates by distillation into a larger network plus RL rehearsal — [EMP-src absence; search log lit/SYNTH_GAPS.md G3] behrouz2025nested, behrouz2026sleep, mcdermott2026lifelongicl
- [C-LITSYNTH-6] Online Bayesian change-point and nonparametric-mixture CL methods route and grow per discovered regime without labels (MOCA: BOCPD run-length posterior around a meta-learner; Jerfel DP mixture; LLIRL CRP mixture with online EM; CN-DPM; H-IBP / IBP factor dictionaries), but their retention is "one stored model per regime" (isolation) and BOCPD alone has no memory of recurring regimes; only the Forget-me-not process (NeurIPS 2016) states a guarantee (log-loss regret for recurring piecewise-stationary sources) — [EMP-src/THM-src, abstract level] harrison2020moca, jerfel2019onlinemixtures, wang2021llirl, kessler2021hibp, mehta2021ibpdict, milan2016forgetmenot
- [C-LITSYNTH-7] Writing invented facts one at a time into Qwen3 with write-and-merge (SFT/distillation, LoRA or full FT) leaves 1 % recall of earlier facts after 20 writes with repeated-statement data vs 46 % with 24 varied restatements; retention depends on the data of later writes regardless of method, and behavioural forgetting does not erase log-probability traces — [EMP-src][PP, abstract] oneill2026factsweights
- [C-LITSYNTH-8] End-to-end learned modular architectures do not reliably discover known modular structure (Mittal et al. NeurIPS 2022), standard networks do not reuse submodules (Csordás et al. ICLR 2021), routers and modules co-adapt badly (Rosenbaum et al. 2019), and seq2seq networks fail systematic composition (Lake & Baroni ICML 2018); compositional generalisation is provable when the architecture matches the generator's compositional structure and the training support suffices (Wiedemer et al. NeurIPS 2023) — [EMP-src/THM-src, abstract level][PR] mittal2022modular, csordas2021modular, rosenbaum2019challenges, lake2018scan, wiedemer2023compgen
- [C-LITSYNTH-9] Venue facts resolving LIT-MATRIX conflicts: Memory Layers at Scale is ICML 2025, PMLR 267:3831-3842 (PMLR page fetched); "Lifelong Knowledge Editing requires Better Regularization" is Findings of EMNLP 2025, DOI 10.18653/v1/2025.findings-emnlp.1234 (Crossref); Cheung et al. superposition is NeurIPS 2019 and Ramsauer et al. is ICLR 2021 (OpenAlex locations) — [PR] berges2025memorylayers, gupta2025lifelongediting (kb/papers_SYNTH.jsonl)
- [C-LITSYNTH-10] Consolidated answers to DIRECTIVE Part 5 §9's seven questions with evidence grades (E/S/U/X) and privileged-information qualifiers — lit/CONSOLIDATED_REVIEW.md §1 table and §5
- [C-R2NUM-1] X1 Theorem 1 is correct for objective-exactness: real non-negative weights, the whole data universe, s
  unrestricted. "For every future dataset" is implied by the case E = ∅. X1 F7 ("non-quadratic losses have no finite
  additive statistic") contradicts it: the Gaussian linear model with unknown noise variance (state A, b, Σy², n) and
  the quartic loss (moment tensors) are exactly additive (1.1e-15 / 5.2e-15) — [THM-ours] reviews/R2/R2-NUM_on_X1.md
  O2; [EMP-ours] reviews/R2/checks/R2-NUM_on_X1_theorem_scope.json A1, A2
- [C-R2NUM-2] Objective-exactness is strictly stronger than reproducing the joint ERM solution: cosh(xθ) − 1 losses
  have infinite span, yet every weighted dataset's minimiser is 0 (a 0-dim state is ERM-exact) — [THM-ours]
  R2-NUM_on_X1.md O2(b); [EMP-ours] R2-NUM_on_X1_theorem_scope.json D
- [C-R2NUM-3] X1 Cor 2 (trainable hidden units ⇒ no finite exact additive state) needs exact arithmetic and a
  continuum of inputs. A 49-parameter tanh MLP over a 12-letter input alphabet has an exact 25-number additive state
  (4.3e-16). A tanh unit over a bounded parameter region has a 25-number ε-additive state reproducing joint objectives
  of fresh datasets to 4.5e-9 — [EMP-ours] R2-NUM_on_X1_theorem_scope.json E, F
- [C-R2NUM-4] AEN in float64: under a task permutation, tile A (integer counts) is bitwise invariant but b differs in
  1,646 / 10,682 entries; hat A differs in 222,135 / 1,114,881. Merge is not associative. Cold vs warm solves differ by
  ≤ 8e-10. The weights differ in every entry. With canonical key order + exactly rounded accumulation + cold solve +
  canonical dot order, A, b, w and predictions become bitwise identical across orders (both bases, 1 thread) —
  [EMP-ours] reviews/R2/checks/R2-NUM_on_X1_float_order.json
- [C-R2NUM-5] Exact pruning (X1 Prop 4) composed with lazy materialisation (Prop 2) is inexact unless pruned keys are
  tombstoned. Without tombstones, 489 / 610 pruned keys were re-materialised with zero history and predictions
  deviated from joint ridge on the resulting ledger by up to 1.68 (scale 3.97); with tombstones, ≤ 1.4e-11 —
  [EMP-ours] R2-NUM_on_X1_lazy_prune_admit.json b
- [C-R2NUM-6] Reservoir (`res`) and `zero`-then-`log` admission make AEN's evidence indefinite (λ_min(A) = −175.5 and
  −3,043; A + λI not PD), while Jacobi-PCG still reports info = 0 and relative residual ≤ 2e-12 — [EMP-ours]
  R2-NUM_on_X1_lazy_prune_admit.json c
- [C-R2NUM-7] AEN's joint-ridge equality is a CG-tolerance equality. With rtol 1e-12 the prediction error vs a
  long-double-refined reference scales with κ(A + λI) = (λ_max(A) + λ)/λ, where λ_max ≈ 1.4·n (A is singular, so
  λ_min = λ): ≈ 1e-10 at λ = 1 (X1's setting), 5e-9 to 1e-8 at λ = 1e-2, 8.9e-7 at λ = 1e-4, with "converged" solves.
  At 20,000 samples and λ = 1e-4 the PCG hit maxiter (residual 2.2e-8 instead of 1e-12), and `AEN.solve` uses the
  result without checking `info`. Solve time grew 12–19× from 2,000 to 20,000 samples — [EMP-ours] R2-NUM_on_X1_solver.json
- [C-R2NUM-8] Retraction by subtraction in AEN is algebraically exact but not bitwise: tile b 31 entries differ, hat A
  22,003, and weights differ in almost every entry (≤ 1.6e-12). Features active only in the retracted task return
  exactly to 0 — [EMP-ours] R2-NUM_on_X1_lazy_prune_admit.json d
- [C-R2NUM-9] H1 T2(b)–(c) is valid as stated. The Sherman–Morrison slope q/(1+q) of the post-update prediction
  identifies zᵀA⁻¹z on a spanning set of V, so an exactly joint-equivalent learner's state determines (S, B) when V is
  Sym(D) or an inverse-closed block algebra. Multisets of K inputs with y = 0 then force ≥ log₂ C(N+K−1, K−1) bits.
  The bound is in bits for an exact-arithmetic learner; no float learner meets its premise exactly — [THM-ours]
  reviews/R2/R2-NUM_on_H1.md §1, N3
- [C-R2NUM-10] H1's routed memory does not persist the solved block weights: `load_state_dict` re-solves every block,
  protected ones included, with LAPACK [CODE proposals/H1/proto/hdam.py:515-533]. Bitwise protection across restarts
  therefore depends on solver and thread-count determinism (RET-G: thread count changes LAPACK solves by ≤ 6.1e-15).
  Persisting protected W removes the dependency — [CODE] + [EMP-ours, RET-G]
- [C-R2NUM-11] H1 T1/§0/C-H1-1 count the Jacobi-PCG solve (rtol 1e-12) among the "exact" variants. It is
  certified-approximate (H1 §2, T6), and E0's loosest agreement (4.9e-11) is that tolerance. E0's order/chunk
  invariance (≤ 1.3e-11) is a tolerance equality, not bitwise — [CODE proposals/H1/proto/exp_exactness.py:63-72] +
  results/E0_exactness.json
- [C-R2NUM-12] HDAM dual and primal forms are equal only in exact arithmetic. With H1's `HybridExact` (RFF D = 256), the
  dual's prediction error vs a long-double reference grows ∝ 1/λ once N > D: at N = 4D, 1.5e-12 (λ = 1e-2) up to
  1.9e-6 (λ = 1e-8). The primal stays ≤ 1e-13, and the reverse holds for N < D. H1's byte-based switch keeps the dual
  up to N ≈ D²/(2(d+m)) ≫ D — [EMP-ours] reviews/R2/checks/R2-NUM_on_H1_solvers.json a
- [C-R2NUM-13] In H1's routed memory, inputs within rounding distance of an LSH hyperplane are routed to different
  blocks depending on query batching: 1,077 / 4,096 such inputs, prediction change up to 21.7 (scale 29), versus
  0 / 4,096 for Gaussian or lattice inputs. T7's "canonical query path" must include the router — [EMP-ours]
  reviews/R2/checks/R2-NUM_on_H1_routing_flip.json
- [C-R2NUM-14] The span K = dim span{φφᵀ} that sets H1's exact storage wall is below D(D+1)/2 for low-dimensional
  inputs. At D = 40 the numerical ranks were: relu d = 1: 71; d = 2: 693; d ≥ 8: 820. RFF d = 1: 27; d = 2: 205.
  For 1-D relu features, K ≤ 2D + 1 (continuous piecewise quadratics), and an exact 121-number state reproduced
  S (861 numbers) to 1.4e-11 — [THM-ours] + [EMP-ours] R2-NUM_on_H1_solvers.json c,
  R2-NUM_on_H1_compressed_state.json
- [C-R2NUM-15] H1's CG certificate ‖W − W*‖_F ≤ ‖R‖_F/λ held in 6/6 settings (WTA D = 512), with float64 and
  long-double residuals agreeing to ~1e-6. It was loose by 10⁴–10⁸ (bound 0.11 vs actual 9e-10 at λ = 1e-6). The CG
  variant's actual relative weight error was ≈ 7 × rtol — [EMP-ours] R2-NUM_on_H1_solvers.json b
- [C-BENCH-1] `clr.bench` implements the 12 decisive families E-B1…E-B12 against PROTOCOL §3 (contract
  `src/clr/bench/contract.py`, adopted as canonical by evalx CHANGELOG v1.1/v1.2): every `make(config, seed)` is
  deterministic (bitwise-identical fingerprint), training events carry only `x`, `y`, every evaluation split is
  row-disjoint from training (except the declared `protected` splits of E-B2/E-B3), dev seeds [0, 2^31) and sealed
  seeds [2^32, 2^62) are disjoint, and the privileged oracle beats the trivial predictor by > 0.5 on every family —
  [CODE src/clr/bench/*.py, tests/test_bench.py: 66 tests pass]
- [C-BENCH-2] On E-B1 (compatible linear stream, noise 0) exact cumulative RF ridge keeps ordinary tasks at R^2 = 1.000
  but loses late low-energy (variance 1e-6) independent directions (R^2 -0.32) for every lam in {1e-3, 0.1, 10}, while
  minimum-norm least squares on the same data recovers them (R^2 > 0.999): exact joint-objective equivalence with
  shrinkage is not plasticity for low-energy novelty — [EMP-ours dev, CALIBRATION.md §2; minimum-norm check in
  tests/test_bench.py::test_joint_least_squares_is_exact_on_eb1_span]
- [C-BENCH-3] On E-B7 both simple learners lose the phase-1 (inner-box, linear) capabilities after learning the
  phase-2 nonlinear relationships: RF ridge phase-1 R^2 0.97 just after training -> -0.44 at the end (MLP+replay
  0.89 -> -0.85), although the target function is stationary and the ridge solution is the exact joint optimum on its
  features: capacity-induced interference, consistent with RET-G Thm 3 — [EMP-ours dev, CALIBRATION.md §2]
- [C-BENCH-4] On E-B8 at 10,000 task shifts (stationary target f(x, e), growing mechanism library) exact RF ridge
  acquisition falls from 0.76 (first third) to 0.55 (last third) and is -0.05 on tasks with newly introduced
  mechanisms, while MLP + reservoir replay (4 steps/event) stays at 0.90 -> 0.91: in this regime the loss of
  plasticity is in the fixed-capacity exact learner, not in the replayed network — [EMP-ours dev, CALIBRATION.md §2]
- [C-BENCH-5] On E-B9 few-shot adaptation to novel causal compositions (2 events = 40 transitions), cumulative RF ridge
  is WORSE than a fresh RF ridge on the same events (0.42 vs 0.84): accumulated sufficient statistics resist
  re-fitting (negative transfer), while MLP + replay benefits from its history (0.63 vs 0.18 fresh) —
  [EMP-ours dev, CALIBRATION.md §2]
- [C-BENCH-6] On E-B6 (A->B->C->A->B, silent switches) exact cumulative ridge (gamma = 1) does not revise: current-regime
  R^2 0.23 vs 0.73 for MLP + replay, which in turn shows almost no recurrence savings (0.03) — [EMP-ours dev]
- [C-BENCH-7] The E-B5 indistinguishable control works as designed: both learners stay at or below the prior-mixture
  Bayes predictor (0.216 / 0.205 vs Bayes 0.229, oracle 0.997), and a quadratic probe decodes the regime from the
  public input at chance (|acc - 0.5| < 0.05) — [EMP-ours dev; tests/test_bench.py::
  test_indistinguishable_control_carries_no_regime_information]
- [C-BENCH-8] If the observation history carries no information about the latent regime (p(public history | r)
  independent of r), the posterior over r equals the prior for every learner, so no predictor beats the prior-mixture
  Bayes predictor sum_r pi_r f_r(x) in expected squared error; E-B5 'indistinguishable' instantiates this — [THM-ours,
  two-line argument in src/clr/bench/eb05_context_conflict.py docstring; the general statement is the subject of
  THEORY-R2's routing-impossibility result]
- [C-BENCH-9] E-B2 bounds: for N facts with Gaussian values independent of the keys, a linear readout on D fixed
  generic features explains in expectation D/N of the stored-fact sum of squares (projection onto a D-dimensional
  column space); Fano bounds accuracy by h(1-a) + (1-a) log2(C-1) >= log2 C - B/N for B persistent bits —
  [THM-ours, src/clr/bench/eb02_capacity.py docstring; numeric checks in tests/test_bench.py::test_eb2_bounds]
- [C-BENCH-10] Save -> fresh interpreter -> load reproduces both simple learners' predictions bitwise (6/6 runs,
  same thread count, max abs diff 0) on E-B11/E-B4 — [EMP-ours dev, CALIBRATION.md §3]
- [C-BENCH-11] E-B12 on base E-B4 with strict accounting (every persistent array, incl. Adam moments, preallocated
  replay buffer and the random-feature matrix): MLP + replay is at or above dense-statistics RF ridge at every budget
  from 16 KiB to 4 MiB (largest gap at small budgets) — dense O(D^2) statistics are expensive per byte —
  [EMP-ours dev, CALIBRATION.md §4]
- [C-BENCH-12] Difficulty calibration: no E-B family is trivially solved (both normalised scores >= 0.95) or
  impossible (both <= 0.05) for the two simple learners; the only "trivial" preset is the deliberately easy entry level
  E-B5 'observable' — [EMP-ours dev, CALIBRATION.md §1]
- [C-R2ROUTE-1] X3's online learner receives no task ids, boundaries, mechanism ids or context codes; ground-truth labels reach `observe()` only to fill bookkeeping counters used by the purity and identification-accuracy metrics. All past-context, unseen-combination and planning numbers in X3 §6 are nevertheless **oracle-segmented**: `identify()` is given an evaluator-made, context-pure 30-transition window drawn with the probes' exploration law. Only the current-context NMSE, growth and purity are end-to-end online — [CODE X3 proto fml.py:189-194,199-228,493-505; run_main.py:41-54,152-169,187-197]
- [C-R2ROUTE-2] End-to-end online routing in X3's own main run (seed 0, rule v2, reconstructed from its complete 179-event log and provenance): per-variable accuracy 0.99 except variable 3 at 0.65. All 6 variables are jointly correct on 63% of steps. Accuracy is 0.44 in the first 5 steps after a variable's switch, 0.79 at 5–10 and 0.90 at 10–20. In 34 of 99 segments all 6 variables are never correctly routed together — [EMP-ours] reviews/R2/checks/R2-ROUTE_on_X3_online.py/.out
- [C-R2ROUTE-3] On X3's saved v2 library, identification depends on window purity. With 15 of 30 window transitions from the previous context, identification accuracy on the changed variables falls from 0.95 to 0.48 (5 of 30: 0.14). An interleaved two-context batch gets all six variables right in 1.3% of cases. A single transition (n = 1) identifies 0.86 of variables, with all six right in 40% of cases. Actions held at 0 cost nothing — [EMP-ours] reviews/R2/checks/R2-ROUTE_on_X3_window.py/.out
- [C-R2ROUTE-4] Seed 0's "exactly 18 modules = true mechanism count" (X3 §6.6; C-X3-10) consists of 17 correct versions plus 1 duplicate (variable 5). Variable 3's true mechanisms v0 and v1 share one version (3400/4070 transitions), although their means differ by an rms of 11 noise sd. At v1's first appearance (t = 903) the rule switched into v0's version instead of spawning, and the contamination persisted for the rest of the run. No merge was involved — [EMP-ours] reviews/R2/checks/R2-ROUTE_on_X3_window.out, R2-ROUTE_on_X3_online.py; [EMP-X3] proto/results/main_s0_v2.json, fml_s0_v2_prov.json
- [C-R2ROUTE-5] When two mechanism versions coincide on the identification window's support (TV = 0 on the window), every learner is at identification accuracy 1/2. VFML is systematically biased and miscalibrated there: it puts mean posterior 0.99 on the wrong version for one of the two (picked 1% of the time at n = 200), giving 700× higher squared error on the region where the versions differ — [THM-ours] (Le Cam two-point bound) + [EMP-ours] reviews/R2/checks/R2-ROUTE_on_X3_indist.py/.out
- [C-R2ROUTE-6] X3's T4 false-spawn control does not survive mild heavy tails. Under no change at all, Student-t(3) noise gave 20 false spawns in 8 runs (every run > 0), against a summed T4 bound on the expectation of 5.45 and 0 with Gaussian noise. Heteroscedastic noise and a 3× prior-scale mismatch did not violate it. In X3's misspecified MechWorld with no change, VFML made 192 version switches in 6 × 3000 steps and 317 in 10 000 steps (routing churn) — [EMP-ours] reviews/R2/checks/R2-ROUTE_on_X3_T4null.py/.out
- [C-R2ROUTE-7] In X3's well-specified world, change-and-return without labels (A→B→C→A*→B→A) works online: re-activation, segment routing accuracy ≥ 0.97 and recovery within 0–18 steps (2 seeds). A return perturbed by 5% of the A–B distance is absorbed into A and permanently raises A's error 3–4×, so a sub-threshold change of the returning mechanism is a silent revision. A return with 4× sensor noise allocates a new version — [EMP-ours] reviews/R2/checks/R2-ROUTE_on_X3_return.py/.out
- [C-R2ROUTE-8] VFML's persistent state per mechanism version is nP·(F²+F+2) floats with nP = Σ_{i≤k} C(J,i) candidate parent sets, i.e. Θ(J^k F²) per version and Θ(Σ_j M_j J^k F²) in total; at k = 2, F = 37 the code's formula gives 15.9 GiB for J = 100 variables × 3 versions. Measured on CPU 48 (1 thread): per-step cost 3.3 → 116 ms (J = 6 → 24) without changes, 24 → 990 ms (J = 6 → 18) with switching, and single steps of 33–59 s at J = 18–24 — [CODE X3 proto fml.py:37-42,486-491] + [EMP-ours] reviews/R2/checks/R2-ROUTE_on_X3_scaling.py/.out, _part1a.out
- [C-R2ROUTE-9] In a well-specified world, VFML's per-variable identification scales in the number of versions: with M = 3…24 versions of one variable it allocated M modules and kept online routing at 0.96–0.98, with purity ≥ 0.997. The costs were transient duplicates (up to 114 spawns and 90 merges for 24 mechanisms) and, at M = 24 with nearby versions, one mechanism absorbed into another — [EMP-ours] reviews/R2/checks/R2-ROUTE_on_X3_scaling.out (part 2, 1 seed)
- [C-R2ROUTE-10] H3's "task-agnostic" router is a boundary-supervised task-ID classifier. Its training target and the binding-key index are the learner's boundary counter, which `end_task()` (called by the harness at every true boundary) increments. In non-recurrent streams the counter equals the stream's task index, and H3's routing-accuracy metric relies on that identity. Training batches are task-pure; at test, routing is per example from x only — [CODE H3 proto learners.py:73-74,81-92,120-159,207-213; src/clr/core.py:236-238]
- [C-R2ROUTE-11] On contexts that conflict on identical inputs (sklearn digits with 5 label maps, H3's own kns-ridge-m2 configuration), oracle keys reach ACC 0.94–0.95. The x-only ridge router reaches 0.26–0.29, with routing at chance (0.20); ABCAB recurrence: 0.41. A history-conditioned key selector on the same trained net, using 4 labelled examples of the current context, recovers oracle ACC with functional routing 1.00 (n = 1: 0.78–0.86) — [EMP-ours] reviews/R2/checks/R2-ROUTE_on_H3_conflict.py/.out (2 seeds) + [THM-ours] any x-only router averages 1/K routing accuracy between contexts with identical input law
- [C-R2ROUTE-12] H3's per-example routing is batch-invariant. A shuffled mixed batch of all contexts' test inputs gave outputs identical (max |Δ| = 0.0) to per-task prediction; single-example prediction differed by ≤ 5.3e-15 (batch-shape rounding) — [EMP-ours] reviews/R2/checks/R2-ROUTE_on_H3_conflict.out
- [C-R2ROUTE-13] H3's ridge router is not retention-safe and has no unknown-context output. Re-implemented with H3's classes and seeds (perm routing reproduces H3's 0.99991 / 0.99978 exactly), on class-incremental Gaussians the worst-task routing accuracy fell 0.98 → 0.77–0.79 between 10 and 100 contexts (3 tasks < 0.9), while mean routing stayed 0.97. Every input from 20 never-seen contexts is routed to an old context, although the max ridge score separates them with AUROC 0.94 (cig) and 0.999 (perm) — [EMP-ours] reviews/R2/checks/R2-ROUTE_on_H3_router.py/.out (2 seeds)
- [C-R2ROUTE-14] H3's "replay at matched memory" was matched to the protector's bytes (1.77 MB total), not to kns-ridge-m2's 12.04 MB persistent footprint (router 10.50 MB). With a replay buffer of equal total bytes (21 846 samples), H3's own replay learner on H3's perm stream reached ACC 0.756 vs kns-ridge-m2 0.741 (paired +0.015, 95% CI [+0.005, +0.026], replay ahead in 3 of 3 seeds) and a better worst task (0.595–0.600 vs 0.52–0.56) — [EMP-ours] reviews/R2/checks/R2-ROUTE_on_H3_replay12MB.py/.out; [EMP-H3] results/streams/perm__kns-ridge-m2__{0,1,2}.json
- [C-R2ROUTE-15] H3's A3 "duality" is an alignment statement, not a plasticity barrier. The minimum-norm admissible update that moves a new input with residual r_new by t changes an old input by exactly t⟨r_new, r_old⟩/‖r_new‖² (measured: 1e-14 orthogonal, 6.0 aligned, at ‖r_new‖ = 0.05). On H3's class-incremental stream, an exact closed-form admissible head update (frozen random body, head-input width 257, same probe spans) learned every new task at ≥ 0.99 with 2 probes per task, and at ≥ 0.93 for the first 19 tasks with 10 probes. Its residual energy at task 10 (0.11–0.14) matched H3's figure. Projected Adam with H3's step budget learned nothing after task 0. The price was off-probe forgetting of 0.68–0.69 (unprotected: 0.97; joint ridge: 0.02–0.04) — [THM-ours] + [EMP-ours] reviews/R2/checks/R2-ROUTE_on_H3_duality.py/.out, _duality_pertask.out (2 seeds, head-only)
- [C-R2ROUTE-16] kns-ridge-m2 cannot run 1,000+ context shifts as implemented: contexts are capped at n_ctx_max = 256 (router targets and key table are indexed by the counter). At 2 anchors per context, the nullity budget fills the 65-dimensional perm input site after ≈ 33 contexts and the 257-dimensional hidden sites after ≈ 128 — [CODE H3 proto learners.py:33,58,89-91; nsp.py:27-44] + [THM-src H3 Thm A4]
- [C-THEORYR2-1] X3 T4 (time-uniform false-spawn bound e^-τ) holds under Bayesian well-specification only; under A5 as stated in X3 §2.1 (frequentist) it fails: with X3's prior and τ = 10, a true noise scale 2–8× the prior's and 1–20 committed samples, the per-start false-spawn probability is 16×–11,800× e^-10 (Bayesian control 0/100,000). Corrected bound: P ≤ e^{-(τ-ρ)} + P(sup Reg ≥ ρ), with an explicit Gaussian regret term — [EMP-ours] checks/THEORY-R2_x3_spawn_window_sf; [THM-ours] R §7.3
- [C-THEORYR2-2] X3 T3's identification bound holds for a fixed window start (Ville for any stopping end); with the start chosen from the data the misidentification probability reached 0.55–0.97 vs e^-η = 0.05–0.14; a union bound over candidate starts is required — [EMP-ours] checks/THEORY-R2_x3_spawn_window_sf; [THM-ours] R §7.4
- [C-THEORYR2-3] H2 Corollary 1(ii) (per-query certificate "frozen from now on") is wrong for the default `gate="sig"` once a bank is sealed and a new one appended: 247 of 271 certified inputs with unregistered footprints changed (max |Δ| 3.67) using H2's own SlotMemLearner; 0 of 5,060 with `gate="mask"`. H2 Theorem 1 (registered probes) is correct — [EMP-ours] checks/THEORY-R2_h2_certificate_capacity; R §7.7
- [C-THEORYR2-4] Durable exact capacity is not "set by exclusively owned parameters": with shared footprints and global null-space writes a slot bank stores N exactly fitted facts (vs (H_m/m)N ≈ 0.34N with exclusive locks, m = 8; tolerance 1e-13, not bitwise), and for decision retention a linear unit with N weights realised random labels on 1.5N inputs in 10/10 seeds. Correct general statement: ≤ P/out generic real facts, ~2P dichotomies, ≤ total persistent bits / b for b-bit facts — [EMP-ours] checks/THEORY-R2_h2_certificate_capacity; [THM-ours] R §7.8
- [C-THEORYR2-5] X1 Cor 2's title ("networks with trainable hidden units admit no finite exact additive state") is overbroad: a one-hidden-layer network with polynomial activation and trainable weights and biases has a finite exact additive state (degree-≤p monomial statistics); for p = 2 continual training from the statistics matched joint training on raw data to 2.6e-15 while the hidden layer moved by 1.76. With biases, finite ⇔ polynomial activation (necessity sketched) — [THM-ours] R §7.1; [EMP-ours] checks/THEORY-R2_x1_additive_scope
- [C-THEORYR2-6] X1 F7 ("non-quadratic losses have no finite additive statistic") is wrong: Gaussian regression with unknown variance, Poisson rate and quartic losses have finite loss span and exact additive states (rel. err ≤ 3.5e-15); the obstruction is an infinite-dimensional loss span (logistic/softmax with continuous covariates, Huber, hinge) — [EMP-ours] checks/THEORY-R2_x1_additive_scope
- [C-THEORYR2-7] For conditional log-linear models p(y|x;θ) ∝ exp(θᵀT(x,y) − A(θ;x)), a finite objective-exact real-linear additive state exists iff span{A(·;x)} is finite-dimensional modulo affine functions; "log-linear in a fixed statistic" is neither sufficient (logistic: identical (n, Σyx), MLEs 0.28 apart) nor, for general commutative monoids, necessary (Uniform(0,θ) with (n, max y)). X2 §0/Q2's PKD statement is wrong as stated; X2 App. A.2(a) is correctly hedged — [THM-ours] R §7.2; [EMP-ours] checks/THEORY-R2_x2_monoid_pkd
- [C-THEORYR2-8] Bounded exact additive states support much more than ordinary linear regression: exponential families without covariates, Normal-Gamma/NIG regression with unknown variance (the statistic X2 and X3 use), multivariate Gaussians, losses polynomial in θ, polynomial-activation networks, finite-input conditional models, finite Bayesian model averages of these, and idempotent (max/min) folds for support/version-space objectives — [THM-ours] R §7.1–7.2
- [C-THEORYR2-9] On bounded domains, analytic (tanh) networks have rapidly decaying loss-span spectra (ε-rank 22/45/68/91 at ε = 1e-3/1e-6/1e-9/1e-12 for θ ∼ N(0,1)), so ε-approximate additive states of moderate size exist; X1 Thm 1's exact dichotomy says nothing about approximate continual learning — [EMP-ours] checks/THEORY-R2_x1_additive_scope
- [C-THEORYR2-10] LACE's fork layer is not a commutative fold: the same 200 samples in two orders gave different context counts (2 vs 2/3/4) and prediction differences 0.51–0.93 with X2's own ForkLACE; X2 A.1's "forgetting relative to joint training ≡ 0 for any order" applies to the static fold only — [EMP-ours] checks/THEORY-R2_x2_monoid_pkd
- [C-THEORYR2-11] H3 Prop A7 is wrong for ReLU/k-WTA units: silence is an inequality, so a new unit silent on all protected inputs exists even when the protected span is full; it fitted a new input exactly with protected outputs bitwise identical (2-3-1 ReLU net, 6 protected inputs, layer-1 rank 3). Exact growth is per novel region, not linear in the protected count — [EMP-ours] checks/THEORY-R2_h3_growth_duality; [THM-ours] R §7.6
- [C-THEORYR2-12] H3 A3's "plasticity–retention duality" does not follow from its upper bound; the correct statement is a leverage lower bound E_old‖Δr‖² ≥ ‖Δr_new‖²/(r_newᵀΣ⁺r_new) when r_new ∈ range Σ (tight), and no old-task cost otherwise — [THM-ours] R §7.5; [EMP-ours] checks/THEORY-R2_h3_growth_duality
- [C-THEORYR2-13] H3 A5's slot capacity is ≈ (D/k)·ln k protected random k-supports (86.8/354.6/133.4 measured vs (D/k)ln k = 88.7/354.9/133.1), not D/k — [EMP-ours] checks/THEORY-R2_h3_growth_duality
- [C-THEORYR2-14] H1 T4(iv)'s saturation limit omits "1 +" in the denominator: the stated formula is off by 1.1×–85× (N = 1.2D–100D); the corrected limit z_iᵀ(ZᵀZ)⁺z_n/(1 + z_nᵀ(ZᵀZ)⁺z_n)·e_n matches to ≤ 2.6e-11; per-fact interference is O(√D/N)|e_n| at N ≫ D for isotropic features — [EMP-ours] checks/THEORY-R2_h1_interference_storage
- [C-THEORYR2-15] H1's "exactness needs Θ(min(Nd, D²)) state": the proven bound is in bits (Ω(N log(K/N)) for N ≪ K); a min(Nd, K)-real lower bound follows by invariance of domain for continuous state maps when (x_1..x_N) ↦ S is a generic immersion, and the measured Jacobian rank equals min(Nd, K) for RFF (d = 3, D = 12, N = 2…40) — [THM-ours, conditional] R §7.10; [EMP-ours] checks/THEORY-R2_h1_interference_storage
- [C-THEORYR2-16] No learner (any architecture, any internal randomness) can identify two incompatible latent regimes whose observable-history laws coincide: P_k(err) + P_k'(err) ≥ 1, Bayes misrouting ≥ min(π_k, π_k'), summed excess risk ≥ the incompatibility gap; for paths, summed misroutings ≥ the number of disagreement times. Exact integrity of protected modules does not lift to end-to-end retention — [THM-ours] RI Thm R1, R2, Cor R1.2
- [C-THEORYR2-17] With W i.i.d. informative observations, misrouting sum ≥ ½BC^{2W} and ≥ ½e^{-W·KL}, while the likelihood-ratio rule achieves ≤ BC^W: identification costs Θ(log(1/ε)/D_B) observations within a factor 2 (X3 T3's bound is tight to that factor). Misroutings grow linearly with the number of regime switches (≥ π_min(1 + ½/(e^{KL} − 1)) per switch); change detection needs d ≥ log(1/(2(α+β)))/KL — [THM-ours] RI Thm Q3, Cor Q3.1, Thm Q5; [EMP-ours] checks/THEORY-R2_routing_bounds
- [C-THEORYR2-18] Oracle routing overstates end-to-end performance by at least min(π)·Δ·(1 − TV) per regime pair; task-pure batches act as a window of size B and boundaries plus a known schedule are equivalent to task identities, so both are privileged unless available at deployment — [THM-ours] RI §5.4, §6.2; [EMP-ours] checks/THEORY-R2_routing_bounds (a)
- [C-THEORYR2-19] Leak detector: on regime pairs built with identical history laws every non-privileged learner has e_k + e_k' ≥ 1; honest routers measured 0.97/0.97/1.02 (95% intervals include 1), an oracle and a boundary-count leak 0.00 (flagged) — [THM-ours] RI §6.3; [EMP-ours] checks/THEORY-R2_routing_bounds
- [C-THEORYR2-20] Forgetting of a valid capability decomposes exactly as reference change + capacity term (R^J_{c+} − R^J_c) + optimisation term (R^J_c − R^or, containing representation drift) + routing term (R^or − R), each split orthogonally into retrieval failure vs irreversible destruction by recoverability within a declared budget; environmental change is a validity gate, not a term — [THM-ours] TX §2.9, §4.1
- [C-THEORYR2-21] X3 T2's end-to-end bound holds as E[loss] ≤ E[ℓ(m_v)] + L_max P(Aᶜ) for a bounded non-negative loss without conditioning on A (the intermediate E[loss | A] = loss_t1(v) is wrong in general); P(Aᶜ) is bounded below by RI Thm R1/Q3 — [THM-ours] R §7.11
- [C-THEORYR2-22] X3 T8 (dense SF invalidation) holds only generically: a mechanism change outside the policy's visitation leaves ψ unchanged bitwise on visited states, a law-preserving change leaves it unchanged to 1.8e-15, and magnitudes decay ≈ γ^d — [EMP-ours] checks/THEORY-R2_x3_spawn_window_sf
- [C-OBS-1] The raw per-run result files behind the IMPL-N baseline report (`results/baselines_sanity/runs/`, 165 JSON
  files with full R matrices, learning curves and resources) are excluded from the repository by the top-level
  `.gitignore` rule `runs/`; only `summary.json`/`TABLES.md` are committed, so the baseline numbers cannot be
  re-derived from a clone — [CODE .gitignore:6 at HEAD of research/cam-continual-learning; `git check-ignore -v`]
- [C-OBS-2] The observatory's independent implementation of PROTOCOL v1 metric C (forgetting from R.npz) agrees
  exactly (max |Δ| = 0) with the evaluator's `metrics.json` on all 12 completed EVALX-VALIDATION cells (final mean,
  mean, worst and worst-transient forgetting) — [EMP-ours tests/test_observatory.py::test_forgetting_matches_independent_evaluator;
  results/EVALX-VALIDATION/*/metrics.json]
- [C-OBS-3] No legacy Round-1 artefact records an intentional-revision mask; X1 stores MSE (lower is better), X2 stores
  ragged triangular R rows, H2 fact streams store only the final R row, and the clr-based streams score not-yet-trained
  tasks zero-shot — [CODE observatory/SOURCES.md inventory; files listed there]
- [C-OBS-4] In H2's long fact streams, protected probes are bit-identical at every logged evaluation for the
  bitwise-protected PSM configurations, while the unprotected ablations (PSM without protection, null-space PSM,
  analytic and MLP baselines) are not; the observatory counts only the former as claimed guarantees — [EMP-src H2
  proposals/H2/proto/results/facts_*.json probe_log; rendered at observatory/site/exp/R1-H2-facts.html]
- [C-R2CAP-1] LACE's persistent candidate statistic grows with experience unless the dictionary saturates
  (Σ_{|S|≤k} Π card ≪ n): on X2's ternary 11-variable world it is constant (149,520 counts) after 3k samples, but with 8
  continuous variables quantised at 3 resolutions it reaches 667 M numbers at n = 3·10^5 (69× the raw data, log-log slope
  still 0.28) and with one Zipf identifier variable 133 M (20× the raw data, slope ≈ 0.8). — [EMP-ours]
  reviews/R2/checks/R2-CAP_on_X2_growth_vs_experience.{py,out,json}
- [C-R2CAP-2] LACE's candidate statistics are d_out·K·Σ_{r≤k}C(V,r)c^r = Θ(V^{k+1}) when d_out ∝ V (measured slope 4.1
  for k = 3; X2's own d = 6/10/14 table has slope 3.88, not "~d³"); the prototype's per-task update and first
  query after an update scale as V^4.8 and V^4.9 (3.7 s per query at V = 41); V = 100 needs 1.31·10^9 counts (10.5 GB
  int64) and 1.65·10^7 counter increments per sample while the active model is 8,019 numbers. — [EMP-ours]
  reviews/R2/checks/R2-CAP_on_X2_candidate_scaling.{py,out,json}
- [C-R2CAP-3] X2's ledger-backfilled promotion (lace_p, A2 world) is history-proportional: its persistent state exceeds
  the order-4 dictionary (lace4, 951,420 ints) after 381 tasks and is 6.8× larger at 3,000 tasks; cumulative sleep CPU
  grows super-quadratically (357 s vs 13.7 s fast path at 3,000 tasks; ≥ 6,400 s extrapolated at 10,000); correctness
  holds (held-out 1.000, 10 promotions, none spurious, through 3,000 tasks). — [EMP-ours]
  reviews/R2/checks/R2-CAP_on_X2_ledger_promotion_scaling.py → *_T1000_s0, *_T3000_s0 (.out/.json)
- [C-R2CAP-4] At X2's Exp C budget (40,960 stored numbers, 10k random facts) the additive hashed count memory recalls
  0.476 while a plain dict and an order-invariant, mergeable bottom-m exact store recall 1.000 and a 1-label-per-slot
  min-hash table 0.900; hashmem is dominated at every load from 2.5k to 80k facts (0.11–0.18 bits recalled per stored
  number vs up to 1.6). Time-symmetric aliasing is not specific to additive counts. — [EMP-ours]
  reviews/R2/checks/R2-CAP_on_X2_hashmap_budget.{py,out,json}
- [C-R2CAP-5] ForkLACE over 1,000 tasks (d = 6, 10% noise): a stationary stream opens 1 spurious context; 99 A/B
  alternations end with 3/2 contexts on the affected outputs (recurrence recognised, accuracy 1.000); 99 never-recurring
  regimes freeze the context count at 7 per affected output by task 100 and the current regime is predicted at 0.437
  (chance 0.33) after 1,000 samples; with seeds 1–2 the current-regime accuracy falls from 0.94 to 0.37–0.63 as contexts
  freeze at 4–8, while X2's decay baseline stays at 0.95–1.00 — the bound on contexts is obtained by losing plasticity.
  — [EMP-ours] reviews/R2/checks/R2-CAP_on_X2_fork_growth.py → *_{stationary,recurring,fresh}_T1000_s0;
  R2-CAP_on_X2_fork_fresh_eval.py → *_{fork_s1,fork_s2,decay_s1} (.log/.json)
- [C-R2CAP-6] At LACE's own persistent budget (≈ 150 k numbers) on X2's Exp A world, LACE beats MLP + reservoir replay
  (3,205-sample buffer), exact RF ridge (D = 357), reservoir kNN and a full-input hash map at every checkpoint (held-out
  after 10 tasks 0.981 vs 0.834 / 0.742 / 0.683 / 0.333; 3 seeds). — [EMP-ours]
  reviews/R2/checks/R2-CAP_on_X2_equal_budget_baselines.{py,out,json}
- [C-R2CAP-7] T1's order invariance does not extend to ForkLACE: the same blocks fed forward vs reversed give different
  context partitions in 3/3 seeds (plain LACE bitwise identical). — [EMP-ours]
  reviews/R2/checks/R2-CAP_on_X2_fork_order.{py,log,json} (independently of R2-CAUSAL §3.6)
- [C-R2CAP-8] In H1's routed block memory (E9 configuration: D = 65,536, b = 256, 32 of 256 blocks protected, 20k
  stored facts) protected facts stay bit-identical while 2·10^5 new facts stream in, but the unprotected old facts go
  from relative error 0.000 to 0.70–0.71 (9.3–9.6% within 10^-2) and 12.3–13.0% of all new data is rejected; with
  task-level protection (protect the blocks a task touched; D = 16,384, b = 64, 500 facts per task) new tasks lose
  84–88% of their samples at task 2 and 100% from task 5 on. — [EMP-ours]
  reviews/R2/checks/R2-CAP_on_H1_protect_capacity.{py,log,json}
- [C-R2CAP-9] At H1's own persistent bytes, random-fact memorisation (d = 64, ε = 10^-2): a plain dict with float64 keys
  stores 4.4–63× more facts than HDAM (dense D = 1,024 / 4,096, routed D = 4,096 b = 256), a dict with 64-bit key
  fingerprints 143–2,048× more, and a 1-NN buffer retrieves 100% of facts under key noise σ ≤ 0.2 per coordinate where
  HDAM retrieves ≤ 0.76 (at half load) and 0.01–0.18 (at its capacity). — [EMP-ours]
  reviews/R2/checks/R2-CAP_on_H1_hashmap_equal_bytes.{py,out,json}
- [C-R2CAP-10] H1's capacity drop with WTA sparsity is caused by unbalanced winners (random thresholds leave 26–28% of
  units winning < 10% of the mean rate at k = 8; rank 721–739 < N = 921), not by sparsity: balanced WTA and uniformly
  random k-subsets reach eps-capacity 1.0 D at k = 8, 32, 128 (D = 1,024, λ = 10^-6, 3 seeds). — [EMP-ours]
  reviews/R2/checks/R2-CAP_on_H1_wta_balance.{py,out,json}
- [C-R2CAP-11] H1's HybridExact dual form keeps non-persistent caches of size N² + N·D; measured at D = 4,096 the update
  cost scales as N^1.9 and the restart (bit-identical replay) as N^3.0 (94 s at N = 8,192); extrapolated to 1,000 comp
  tasks (N = 64k) the Cholesky alone is 32.8 GB and a restart ≈ 13 h, and H1's switch-to-primal rule (raw bytes >
  primal bytes) fires only at N = 466,603 (D = 4,096) / 1.2·10^8 (D = 65,536). — [EMP-ours]
  reviews/R2/checks/R2-CAP_on_H1_dual_growth.{py,log,json}
- [C-R2CAP-12] At equal persistent bytes (the raw data), a tuned kNN memory scores 0.242 held-out R² on H1's
  compositional stream vs 0.905 for H1's exact Gaussian-kernel ridge and 0.864 for RFF D = 4,096, but on H1's two
  class-incremental streams kNN is within 0.4–0.9 points of the dense exact learners (0.995 / 0.982 vs 0.999 / 0.991)
  and beats MLP + replay and routed blocks. — [EMP-ours] reviews/R2/checks/R2-CAP_on_H1_knn_generalization.{py,out,json}
- [C-R2CAP-13] For discrete facts decoded by sign / argmax, H1's dense exact memory (D = 1,024) decodes all facts
  correctly up to 1.05–1.25 D and 1.7–2.9 D facts correctly at 2–4 D load; information recalled ≈ 0.5–1 bit per float64
  readout parameter. — [EMP-ours] reviews/R2/checks/R2-CAP_on_H1_label_capacity.{py,log,json}
- [C-REPRO1-1] Independent reproduction of ICL compatible learning (Peng et al. 2023 §3.1.2): over 1,000 compatible noise-free tasks (n=64, r* in {16,32,64}, cond 1 and 1e3) the null-space and span recursions with a conservative rank rule match joint min-norm least squares to <= 3.4e-11 relative (retention residual <= 3.4e-11, held-out <= 6.5e-13) in an independent numpy implementation (6 seeds), and the builder's E1 rerun is bitwise identical (19,367/19,367 fields); exactness is tolerance-level, bitwise only for tasks learned after the width saturated (state frozen when rho=0) — [EMP-ours] reviews/repro/REPRO-1_ICL.md §3.2
- [C-REPRO1-2] ICL width equals the intrinsic input rank (r*, r*+1 with a bias column) in 48/48 independent runs including late novelty, and directions arriving in the last 2% of the stream are learned (residual after <= 4.2e-8); the builder's own late-novelty E4 run ends at r*+2 (one spurious direction) in 6/6 seeds, so "width = intrinsic rank" holds only without spurious acceptance — [EMP-ours] reviews/repro/REPRO-1_ICL.md §3.3
- [C-REPRO1-3] The ICL failure modes reproduce in an independent implementation: literal machine-threshold rank rule accepts rounding noise (null 20/24, span 8/24 runs for r* in {16,32}; parameter error up to 3.8 with in-distribution error at rounding level); single-projection CMF collapses at r*=64 (9/12 runs: 128 columns, ||K^T K - I||_2 = 64.0); sequentially grown bases drift multiplicatively (angles grow 1e-16 -> 1e-10..1e-8 before any spurious acceptance; every machine-threshold variant eventually accepts a spurious direction); Gram re-anchoring fixes float64 (0/24 spurious across two codes) but not float32. The growth constant c (0.04-0.14) is not stable across seeds/implementations — [EMP-ours] reviews/repro/REPRO-1_ICL.md §3.4-3.6
- [C-REPRO1-4] ICL float32 accuracy is implementation-dependent: with no rank error, an independent float32 span recursion reached 2.9e-2 relative parameter error (r*=64, cond 1e3) vs the builder's <= 8e-5; the committed results/icl/E1b.md float32 span-gram rows are stale (src/clr/icl/paper.py modified 11:19:10 UTC after E1b.json 11:06:28; the committed code gives err 0.037/0.84, retention 0.12/4.9 instead of 0.65/2.5, 2.1/9.5) — [EMP-ours] reviews/repro/REPRO-1_ICL.md §3.1
- [C-REPRO1-5] BLAS thread count changes the bits of ICL experiment outputs: E1b rerun with 1 thread differs from the builder's (2 threads) in 37-48 fields per variant; with 2 threads all non-span-gram fields are bitwise identical — [EMP-ours] reviews/repro/REPRO-1_ICL.md §3.1
- [C-REPRO1-6] Layer-wise committed-displacement projection preserves protected outputs EXACTLY in exact rational arithmetic (Fraction; ReLU net, projector I - H^T(HH^T)^-1 H) for proposals from SGD, momentum, Adam and AdamW (20/20 runs, 13/13 protected rows equal with ==), while raw-gradient projection leaves deviations of 2.9 / 8.7 / 5.2 (momentum / Adam / AdamW) — [EMP-ours] reviews/repro/REPRO-1_PROJECTION.md §3.3
- [C-REPRO1-7] In float64 the committed-displacement projection is tolerance-exact on the stored protected set (<= 1.0e-12 relative over two codes, 10 seeds; never bitwise except for samples that received no later update), raw-gradient projection fails for momentum (0.61-0.76, only on samples protected after the moments accumulated), Adam (4.0-5.2) and AdamW (3.3-4.6); off-probe inputs 0.05 away from probes drift 0.15-0.84 and held-out task inputs 0.28-0.77: no guarantee beyond the stored samples. H3 exp_exact part 1/1b, projection_check and theory checks c07/c13 rerun bitwise identical — [EMP-ours] reviews/repro/REPRO-1_PROJECTION.md §3.1-3.2
- [C-REPRO1-8] X1 AEN-0 exactness reproduces: the builder's exp1 AEN0_hat seed 0 reruns bitwise identical (10,432/10,432 fields incl. R[t,i] and the LSQR / permuted-order / fresh-process checks, <= 2.6e-10 absolute at scale 3.4 through CG tol 1e-12), new seed 7 <= 1.2e-10; an independent dense-Cholesky implementation matches an SVD joint-ridge reference (never forming A) to <= 7.2e-13 over 4 seeds x {tile, hat} — [EMP-ours] reviews/repro/REPRO-1_X1.md §3
- [C-REPRO1-9] Additive-evidence order invariance is bitwise only for integer-valued evidence (tile A = counts, 4/4); b and hat evidence differ in the last bits under reordering (<= 1.2e-11) and predictions agree only to <= 1e-12; per-entry compensated summation (math.fsum) makes A and b bitwise order-invariant (8/8); a fresh-process restart is bitwise when the same direct solver and thread count re-derive w (8/8), tolerance-exact with the builder's cold CG — [EMP-ours] reviews/repro/REPRO-1_X1.md §3.2
- [C-REPRO1-10] Feature-family admission behaves exactly as X1 Prop. 3 states, in both the builder's library and an independent implementation: log-mode back-fill equals a from-the-start model (<= 6.3e-11 builder CG, <= 1.5e-13 independent, evidence bitwise equal); zero-padding a family active on the past is wrong by 0.13-1.45 (prediction scale 1.5-3.4); zero-padding a family silent on the past is exact (bitwise) — [EMP-ours] reviews/repro/REPRO-1_X1.md §3
- [C-REPRO1-11] H2 PSM bitwise integrity reproduces: builder-code rerun subset (E1 10^4 facts seeds 0/7, E2 saturation seeds 0/5, E4 persistence seed 0) gives 0 failures in 99,811 protected-probe re-evaluations with result files identical to the builder's; an independent PSM written from the spec (frozen product-key maps, write-masked value updates, signature-gated sealed banks, row-local read) gives 0 failures in 7,098,881 re-evaluations (every probe after every task, rotating batch compositions, fresh process + continued learning, 4 seeds x 2 weightings); in the independent code a BLAS query (184-189/200 rows), a 1e-3 address-map change (100%), and null-space writes (86-87% of re-evaluations) each break bit identity, and output probes detect only 5-8/20 one-ulp tampers vs 20/20 for a state digest. Scope: registered verified probes only, same binary/CPU — [EMP-ours] reviews/repro/REPRO-1_H2.md §3
- [C-REPRO1-12] H1 claims reproduce in builder-code reruns and an independent implementation: exact variants equal joint ridge to tolerance (builder E0 <= 4.9e-11 on its seeds, <= 3.3e-11 on new seeds; independent primal/routed <= 1.9e-11, never bitwise under reordering); rank Z = min(N, D) and per-fact eps-retention collapses at N = D (fraction e <= 1e-2: 1.000 at N = D, 0.27-0.28 at 1.1 D vs predicted 0.26, 0.11 at 2 D vs 0.11; mean error vs (1-D/N)_+ within 0.02); one-fact interference ~1e-9 below capacity (lam 1e-6) and ~1e-2 at N >= D; storage figures (34.36 GB dense S at D = 65,536; routed 0.139 / 0.558 GB; arrowhead 0.685 GB) recomputed; routed D = 65,536 protected blocks 0 mismatches in 101,620 (builder code, 200k streamed facts/seed) + 190,280 (independent) bit comparisons — [EMP-ours] reviews/repro/REPRO-1_H1.md §3
- [C-R2CAUSAL-1] X2 ForkLACE on a hidden 3-version-per-variable recurring stream (E-B4 style; d = 4, 60 tasks, versions
  partially overlapping):
  - aligned switches, noise 0.1: 3.17 contexts per affected output (truth 3), purity 0.82, recurrence accuracy 0.82
    in the first 20 samples;
  - misaligned switches: 4.67 contexts, 0.83 duplicates, recurrence 0.76;
  - noise 0.3: 4.17 contexts, never-changing outputs fork to 2–5 contexts, recurrence 0.70.
- [C-R2CAUSAL-2] X2's greedy "MAP group + one variable" promotion cannot find synergistic mechanisms: for
  y = (sum of 4 inputs) mod 3 with full-support inputs, lace and lace_p stay at chance (0.335, 0 promotions; the MAP
  group is empty), while an order-4 dictionary on the same data reaches 1.000. For a derived count variable,
  LACE / lace_p reach 0.707 / 0.756 against 1.000 for order-1 one-hot ridge.
  — [EMP-ours] reviews/R2/checks/R2-CAUSAL_on_X2_structure_limits.{py,json,out}
- [C-R2CAUSAL-3] (supports X2) With a correlated proxy of a true parent (copy prob ρ = 0.8 / 0.95), LACE's Dirichlet
  evidence selects the true parents in 7 of 7 affected outputs × 3 seeds (do-accuracy 1.000). With a perfect proxy
  (ρ = 1, unidentifiable) do-accuracy drops to 0.76–0.80. Ten decorrelated tasks correct the structure
  retroactively (do-accuracy 1.000), and ForkLACE does not fork on the input-distribution shift.
  — [EMP-ours] reviews/R2/checks/R2-CAUSAL_on_X2_confound.{py,json,out}
- [C-R2CAUSAL-4] X2 ForkLACE treats observation-reliability changes as mechanism changes and averages partial
  changes. Stationary mechanisms with a noise jump 0.02 → 0.35 give 2–4 contexts on every output (truth 1) and
  accuracy 0.963 vs 1.000 for static. One corrupted block every 4th task gives 2–6 contexts. A change of 15% of one
  output's cells is not versioned: changed-cell accuracy 0.28 for fork, 0.29 for static, 0.91 for γ = 0.95 decay.
  For a 40% partial change and for gradual drift, decay also beats fork (var0 0.953 vs 0.868; 0.920 vs 0.795).
  — [EMP-ours] reviews/R2/checks/R2-CAUSAL_on_X2_change_detection.{py,json,out}
- [C-R2CAUSAL-5] On the same multiset of blocks in forward, reversed and shuffled order, plain LACE's counts are
  bitwise identical. ForkLACE's partition into contexts differs in 9 of 24 (output × order) comparisons (spurious
  1–3-block contexts), while the two true regimes are recovered in every order. X2's T1 does not extend to the
  forking learner's mechanisms.
  — [EMP-ours] reviews/R2/checks/R2-CAUSAL_on_X2_order.{py,json,out}
- [C-R2CAUSAL-6] X3 VFML (and JointRidge) on IMPL-W's causal world with one hidden AR(1) common cause, stationary
  mechanisms, 2,000 transitions, 2 seeds:
  - without the confounder: 0 spurious parent edges and do-R² ≈ 0.99, which supports X3 in its own conditions;
  - with the confounder and X3's exogenous OU exploration: 1 spurious edge per seed; the confounded children lose
    0.1–0.2 do-R²;
  - with a state-dependent behaviour policy (an acting agent's own data): 2–3 of 6 variables get spurious parents,
    13–17% of model sensitivity sits on non-parents, and do-R² is 0.14–0.21 below predictive R² (confounded
    children 0.03–0.41);
  - interventional data remove all spurious edges;
  - the stationary hidden process also produced 1–2 spurious versions, all on the confounded children.
  — [EMP-ours] reviews/R2/checks/R2-CAUSAL_on_X3_confounder.{py,json,out}
- [C-R2CAUSAL-7] X3 VFML change detection in X3's own well-specified generator (J = 4, 3 seeds):
  - abrupt A → B → A: detected in 2 steps, re-identified in 1 step, exactly 2 versions (supports X3 T3/T4 and the
    v2 rule);
  - Student-t₃ noise: no false spawns (supports X3);
  - a noise-scale jump (σ × 3) with an unchanged mechanism spawns a duplicate "noise version" in 3 of 3 seeds;
  - linear drift A → B over 500 or 2,000 steps is versioned as a chain of 2–4 extra versions, with tracking NMSE 3–10×
    that of RLS with forgetting 0.98.
  — [EMP-ours] reviews/R2/checks/R2-CAUSAL_on_X3_change_detection.{py,json,out}
- [C-R2CAUSAL-8] X3's zero-shot planning result reproduces exactly: seed 0 from the saved library, seed 1 by
  retraining with X3's protocol (same 27 versions, identical returns). Only the identification information was
  changed; score A, seed 0 (16 tasks) / seed 1 (14 tasks):
  - X3 protocol (clean 30-transition exploratory window): 0.965 / 0.836;
  - no window, known episode start, own transitions: 0.927 / 0.682;
  - no window and no boundary, with X3's own online inference (`observe`) running while acting: 0.851 / 0.582;
  - 5-transition window: 0.783 / 0.544;
  - zero-action window: 0.813 / 0.536;
  - no identification: 0.257 / 0.193.
- [C-R2CAUSAL-9] X3's headline "exactly 18 of 18 versions for 18 true mechanisms" (seed 0, rule v2) is a cancellation
  of errors. X3's own provenance shows:
  - version 3:1 holds two mechanisms of variable 3 (3,400 + 4,070 transitions, purity 0.545);
  - variable 5 has a duplicate version;
  - only 17 of 18 mechanisms have their own version;
  - the merged pair differs by NMSE 0.155 on the visited inputs, more than pairs VFML separated correctly
    (0.077–0.079).
- [C-REPRO2-1] X2 LACE compositional toy (Exp A) reproduced: builder-code rerun bitwise identical on seeds 0-2 (R rows, R[i,i], held-out curve, sizes, structure); 5 fresh seeds give final seen accuracy 1.000, held-out 1.000, forgetting 0.0 / 0.0 pp, held-out @5 / @10 tasks 0.866 [0.817, 0.914] / 0.986 [0.976, 0.995]; an independent implementation (own world + own count/evidence code, full 100x100 R matrix) gives held-out @5 0.880 [0.826, 0.935], @10 0.975 [0.946, 1.004], @100 1.000 and 0 of 25,250 R cells more than 1 pp below the task's running max (5 seeds). Conditions: discrete world, order-3 table mechanisms, order-3 dictionary, exactly well-specified Dirichlet-categorical model, accuracy on 200 noise-free test samples per task; zero measured forgetting coincides with final accuracy 1.000 on every task (exact identification of all generating tables) — [EMP-ours] reviews/repro/REPRO-2_X2_LACE.md §4-5; code reviews/repro/code/REPRO-2/x2/
- [C-REPRO2-2] LACE E1 exactness (order invariance, 4-process shard merge, fresh-process restart, exact retraction, DictRidge incremental = batch; lazy vs full-dictionary ridge ≤ 9.4e-15) holds bitwise on seeds 0-4 (3-4 fresh); an equal MLP trained in forward vs reverse order disagrees on 23-27% of outputs — [EMP-ours] reviews/repro/code/REPRO-2/x2/check_exact.json
- [C-REPRO2-3] Removing LACE's matched-dictionary-order privilege breaks zero forgetting although the learner stays exactly joint-equivalent: independent implementation, k = 2 on order-3 mechanisms: forgetting 2.41 [0.88, 3.95] pp mean / 10.9 [3.7, 18.1] pp max, held-out 0.695; k = 3 on order-4 mechanisms: 2.87 [1.65, 4.08] / 12.8 [5.5, 20.0] pp (builder A2 rerun, fresh seeds 3-5: 1.74 [0.95, 2.53] / 12.2 [8.8, 15.5]); 64-78% of R cells fall > 1 pp below their running max. Within-task input correlation 0.7 (k = 3) leaves zero forgetting intact — [EMP-ours] reviews/repro/REPRO-2_X2_LACE.md §5
- [C-REPRO2-4] X3 VFML builder-code rerun (rule v2) is bitwise identical on seeds 0-2 (FML and MLP+replay per-segment, checkpoint and planning values; oracle/random/FQI returns); over 5 seeds (3-4 fresh) zero-shot planning on unseen objective x unseen mechanism combination reaches score A 0.920 [0.845, 0.995] at checkpoint 100 (6 tasks/seed; 0.883 [0.825, 0.942] on 20 tasks/seed), vs MLP+replay 0.445 [0.281, 0.609] and per-task FQI with 3000 labelled transitions 0.658 [0.365, 0.950]; an independent random-shooting planner gives 0.863 [0.772, 0.953]. All these use the evaluator's clean 30-transition identification window of the target context — [EMP-ours] reviews/repro/REPRO-2_X3_VFML.md §4, §6
- [C-REPRO2-5] VFML's planning result without the evaluator's identification window: re-identifying online from the episode's own transitions gives score A 0.814 [0.694, 0.935] (20 tasks x 5 seeds); a 30-transition window whose first half comes from a different context gives 0.149 [−0.036, 0.335] (past-context NMSE median 1.02 vs 0.023), and no identification 0.145 — retention and composition are conditional on correct segmentation of the identification data — [EMP-ours] reviews/repro/code/REPRO-2/x3/posthoc/
- [C-REPRO2-6] VFML module growth over 100 shifts ends at 23.0 [18.3, 27.7] modules for 18 true mechanisms (18, 27, 25, 20, 25 on seeds 0-4); exactly the true count on 1 of 5 seeds; worst past-context NMSE up to 1.374 (fresh seed 4). The ground-truth context passed to observe() is unused by learning (bitwise-identical library with truth=None) — [EMP-ours] reviews/repro/REPRO-2_X3_VFML.md §3-4
- [C-REPRO2-7] IMPL-W supervised held-out-variant result reproduced bitwise (seeds 0-2) and on fresh seeds 3-4: code-routed mechanism library 0.845 [0.790, 0.899] mean R2 on 10 held-out variants (5 seeds) vs MLP+replay 0.394 [0.304, 0.485], ridge RFF1000 −0.293 [−0.619, 0.032], OA-Losse-FTL −0.957 (3 seeds); growth r(modules, (variable, mechanism) pairs) = 0.998 and r(modules, variants) = 0.562 reproduced bitwise — [EMP-ours] reviews/repro/REPRO-2_WORLDS.md §3
- [C-REPRO2-8] The mechanism library's held-out-variant advantage does not need mechanism codes but does need some per-variable identification signal: routing by 5 / 20 labelled transitions of the target variant (no codes) gives 0.852 [0.790, 0.913] / 0.884 [0.834, 0.934]; with no routing information (largest module per variable) it gives 0.031 [−0.178, 0.241]; without task boundaries (allocation every 64 samples) held-out stays 0.856 [0.831, 0.881] (window-20 routing) but modules grow to 83.2 [71.7, 94.7] for 44.4 true pairs (1.9x) — growth tracks mechanisms only when boundaries are given — [EMP-ours] reviews/repro/REPRO-2_WORLDS.md §4
- [C-REPRO2-11] Independent implementation of the factored-vs-monolithic held-out-variant comparison (own RFF ridge, own allocation; builder's feature scaling): factored library 0.849 [0.762, 0.937] (code routing) / 0.883 [0.833, 0.934] (20 labelled transitions, no codes) vs monolithic −0.163 [−0.366, 0.041], and 0.486 [0.389, 0.582] when the monolithic model gets the same 20 labelled transitions; with rougher features (lengthscale 1) 0.59-0.65 vs −0.36 — the ordering is robust, the level depends on features — [EMP-ours] reviews/repro/REPRO-2_WORLDS.md §5
- [C-REPRO2-12] IMPL-W control streams: C1 seed 0 rerun bitwise identical; fresh seed 3: MLP+2000 replay 0.914, OA 0.920, model-free FQI 0.202, random 0.060 final normalised return; unseen objectives 0.959 / 0.768 / 0.088. In the variant stream C2, removing the mechanism codes drops MLP+replay from 0.916 to 0.449 and OA from 0.780 to 0.448 (seed 0; forgetting mean 0.016 -> 0.248 for MLP+replay) — [EMP-ours] reviews/repro/REPRO-2_WORLDS.md §3
- [C-REPRO2-9] IMPL-N sanity baselines: builder-code reruns of 15 top learners (cls: analytic-rf1024, frozen-knn, joint, experts, replay, gem, mir; comp: joint, analytic-rf1024, replay, mir, derpp, gem, ogd-both, experts) are bitwise identical on seeds 0-2; over 5 seeds cls analytic 0.989 [0.984, 0.994], frozen-kNN 0.976 [0.969, 0.983], joint 0.972 [0.965, 0.978], experts 0.710 [0.690, 0.730]; comp joint 0.789 [0.772, 0.805], analytic 0.780 [0.764, 0.795] (gap 0.009 [−0.011, 0.028]), replay 0.769 [0.745, 0.792], OGD-both 0.741 [0.717, 0.764]; an independent ridge-on-random-ReLU-features implementation gives cls 0.996, comp 0.789 (held-out 0.722) — [EMP-ours] reviews/repro/REPRO-2_BASELINES.md §3, §5
- [C-REPRO2-10] Every comp result in results/baselines_sanity depends on the task descriptor (mechanism-coefficient context code) in the input: with descriptor=False, final R2 is joint −0.216, analytic −0.730, replay −0.453, experts −0.903 (builder code, seeds 0-2; independent analytic −0.645, replay −0.413) — [EMP-ours] reviews/repro/REPRO-2_BASELINES.md §4
- [C-EVALX-1] The CLR evaluator (`clr.evalx`) runs every learner in a separate interpreter that receives only public
  training events (x, y, declared public fields), `end_task` when the setting declares boundaries, and evaluation
  inputs, over a pickle-free JSON+raw-array channel; as root it drops the learner to uid/gid 65534, and a learner
  that tries to read the sealed salt (root, 0700) gets PermissionError and sees no CLR_* / token environment
  variables. Scope: OS permission barrier only — no seccomp / namespaces in this unprivileged container; not a
  defence against kernel exploits. — [CODE src/clr/evalx/learner_proc.py] [EMP-ours tests/test_evalx.py::test_learner_process_isolation]
- [C-EVALX-2] Every negative control of DIRECTIVE Part 5 §28 is detected by the evaluator's flags on a 4-task
  class-incremental episode: random function (no_acquisition), frozen-after-first-segment (plasticity_below_fresh,
  with zero forgetting), shuffled outcomes (no_acquisition), corrupted routing newest/random (forgetting_above_L3,
  worst > 0.5), no weight updates (no_persistent_state_change + no_acquisition), learning kept outside the persisted
  state (learning_outside_persistent_state + persistence_mismatch), destructive re-initialisation
  (forgetting_above_L3), answer peeking through an opened leak channel (canary_leak), query-adaptive learner
  (eval_impurity), protected-state tampering (integrity_violation; integrity_false_report when the learner lies),
  flaky predictions (explicit failure records, NaN cells, nothing substituted). The honest analytic reference raises
  none of these flags. — [EMP-ours tests/test_evalx.py, 19 tests, ~35 s on one CPU]
- [C-EVALX-3] Static leak audit: an undeclared event field and a private generator value inside a public field are
  hard errors; a declared public field that is constant within hidden segments and changes across them (the C5
  `task.id = family:seed` pattern that canaries cannot see) is reported as a task-identity surrogate; input columns
  constant within segments are reported as privileged context in x (the S3 compositional stream's task descriptor
  c_t is flagged, as designed). — [CODE src/clr/evalx/leakage.py] [EMP-ours tests/test_evalx.py::test_leakage_audit]
- [C-EVALX-4] Float64 AnalyticLearner predictions are NOT batch-invariant bitwise on this machine (OpenBLAS
  scipy-openblas 0.3.34, 1 thread): the same input predicted alone vs inside a 64-row mixed batch differs by up to
  ~3e-15 (0 of 20 rows bitwise on CI-gauss seed 0); classification labels never changed. Any bit-exact retention
  claim on probes must fix the evaluation batch layout (as clr.verify's protocol digest does) or use batch-invariant
  kernels (H2's condition). — [EMP-ours results/EVALX-VALIDATION/cls-analytic-rf1024__s0/checks.json rows[*].single_vs_mixed]
- [C-EVALX-5] Separate-process evaluation reproduces in-process `clr.core.run_stream` BITWISE: for analytic-rf1024,
  replay (M=200/500) and finetune-adam on CI-gauss (20 tasks) and S3-comp (50 trained + 20 held-out), seeds 0-2,
  every R[t,i] cell (18 cells; 400 or 2,500 per cell) and every held-out score equals both a fresh in-process rerun
  and the session-1 stored runs (max |diff| = 0.0); acc_final, forgetting_max, BWT and learning accuracy agree exactly;
  the session-1 baseline numbers are therefore reproduced bit-for-bit by an independent code path for evaluation
  (training code shared — a reproducibility check, not an independent reimplementation of the learners). Mixed-
  context batches of 64 vs run_stream's per-task batches of 100/128 gave identical outputs; single-sample queries
  never did (0 of 840 rows bitwise across 24 cells; max 3.4e-15 analytic float64, 5.7e-6 MLP float32 logits; labels
  identical) — row-count-1 BLAS paths differ. — [EMP-ours results/EVALX-VALIDATION/COMPARISON.md, comparison.json]
- [C-EVALX-6] Kill-and-restart persistence (save -> SIGKILL -> fresh process -> load_state_dict -> identical query
  layout) is bitwise for analytic-rf1024, replay and finetune-adam: 48/48 checks (mid-run and final, 24 cells incl.
  sealed seeds), and the R matrices of runs that were restarted mid-run equal uninterrupted in-process runs bitwise,
  so these learners' state_dicts are complete (weights, optimiser, buffers, RNG). Scope: same machine, same
  library versions, 1 thread. — [EMP-ours results/EVALX-VALIDATION/*/checks.json persistence]
- [C-EVALX-8] Under the evaluator (§11 C over rows, 4 seeds = 3 dev + 1 sealed, mean [95% t-interval]):
  analytic-rf1024 (exact cumulative ridge) on CI-gauss: forgetting mean 0.0074 [0.0036, 0.0112], worst 0.030,
  worst transient 0.053 — above the Level-3 milestones (0.005 / 0.02) despite joint-ridge exactness
  (capacity-induced interference, consistent with RET-G Thm 3); on S3-comp: mean 0.0037 [0.0019, 0.0055], BWT
  +0.070, but worst TRANSIENT forgetting 0.48 [0.25, 0.71] R^2 (old tasks dip and recover) — final-row metrics hide it.
  replay: CI-gauss mean 0.26, worst 0.56; S3-comp mean 0.038, worst 0.18. finetune-adam: CI-gauss mean 0.67, worst
  0.99; S3-comp mean 0.31, worst 1.11 (R^2 scale). — [EMP-ours results/EVALX-VALIDATION/SUMMARY.md]
- [C-EVALX-7] `clr.metrics` definitional notes (not changed, other teams depend on them): (a) `max_previous` and
  `bwt` use the within-task curve end measured BEFORE `end_task`, while DIRECTIVE §11 C defines F over evaluation
  rows R[k,i], k ∈ [i,t]; identical for learners whose end_task does not change predictions, different otherwise;
  (b) the ratio metrics `retention_vs_best_mean`, `adaptation_ratio_vs_fresh`, `auc_ratio_vs_fresh`,
  `plasticity_late_vs_fresh` divide signed R^2 scores and are meaningless (can invert) when the denominator is ≤ 0;
  (c) `mean_ci` returns a zero-width interval (m, m, m) for n = 1 instead of an undefined interval;
  (d) `clr.verify.flatten_tree` joins keys with '.' and '[i]', so `{"a.b": x}` and `{"a": {"b": x}}` get the same
  `tree_digest` (structural ambiguity; harmless for current learners, exploitable by a hostile state layout);
  (e) DEFECT, FIXED 2026-12-08: `summarize()["forgetting_mean"/"forgetting_p95"]` averaged UNCLIPPED best-minus-final
  values (best excludes the final row), so later improvements entered as negative forgetting; this underestimated
  forgetting_mean by up to 0.022 (factor 2.3 on comp-analytic s1); clipped now, old value kept as
  `forgetting_mean_signed`; numbers previously reported by H2/H3/IMPL-N via summarize() are low by that amount;
  (f) `clr.planning.control_summary` takes the max over ALL rows incl. rows before a task was trained (not fixed).
  evalx computes C over rows only, reports differences next to ratios and treats n = 1 intervals as undefined. —
  [CODE src/clr/metrics.py:31-41,50,58-61,85-113@45a31158] [CODE src/clr/verify.py:149-168@45a31158]
  [CODE src/clr/planning.py:810-823@45a31158] [EMP-ours results/EVALX-VALIDATION/comparison.json]
- [C-SYNVCEN-1] Byte break-even of exact evidence vs raw data: a dense per-version statistic over D features costs
  ≈ 4D² bytes. It is cheaper than the raw rows it summarises only after n* ≈ D(D+1)/(2(d+k+2)) rows: 53 at D = 52,
  1,492 at D = 278, 4,529 at D = 512. On E-B4 calib (2,560 samples, 492 KB raw):
  - 18 schema-free per-channel versions at D = 278 cost 5.86 MB;
  - 18 declared per-slot versions at D = 52 cost 246 KB.
- [C-SYNVCEN-2] Any learner that admits feature families active on its past with exact (Case-2) backfill must retain
  the past, so its persistent memory is linear in experiences. Bounded memory together with representational
  expansion is possible only through families certified zero on the historical support (new-region knowledge) or
  through explicitly labelled approximate backfill — [THM-ours, from X1 Prop 3 / C-REPRO1-10] DESIGN.md §3.2, G3.4
- [C-SYNVCEN-3] Region guarantee for new nonlinear knowledge: a family certified zero on the historical envelope box,
  attached as a gated residual to a frozen base, leaves outputs bitwise unchanged (up to the sign of exact zeros) on
  every input in the box, not only on stored samples. In a fixed registry, new learning inside the historical support
  and bitwise retention there are mutually exclusive unless separated by legitimate context. Three outcomes are
  possible per expansion: joint re-solve (revision, no retention guarantee), copy-on-write (old version kept), or
  gated residual (region guarantee, no learning inside the box) — [THM-ours, from RG Lemma Z + Thm 1, Thm 4(e),
  THEORY-R2 C11] DESIGN.md G3.3/G3.4
- [C-SYNVCEN-4] "Do not version what you cannot route": a version that no legitimate inference channel can select
  (query cue separation or stream-history identification within a small fraction of a segment) cannot yield
  end-to-end retention and only fragments evidence. Version admission should require routability — [THM-ours,
  corollary of RI Cor R1.2/R1.3, Thm Q3] DESIGN.md §0, §1.3
- [C-SYNVCEN-5] The NIG log marginal likelihood depends only on the sufficient statistics (S, B, Σy², n). Per-family
  prior precisions (ridge λ) can therefore be re-selected exactly from the statistics at any time, without data. The
  selection inherits the statistics' order invariance: bitwise in canonical/exact-accumulation mode, to tolerance in
  float64 (last-bit grid ties can flip) — [THM-ours, standard conjugate algebra] DESIGN.md §1.4 V0+, G0+.2
- [C-SYNVCEN-6] In a simplified batch-level assignment operator (NIG versions on 64 RFF + affine features, τ = 10,
  persistence 2), a drift alternative that accumulates (discounted shadow, γ 0.98) set against a non-accumulating
  per-batch prior-predictive "new" hypothesis absorbed genuine A/B regime switches in 2/3 seeds: one version instead
  of two, with B's evidence written into A's version. A BOCPD-style "new" (candidates accumulating from each of the
  last 8 batch starts) restored 2/2 versions in 3/3 seeds. With BOCPD-new and without the drift alternative, one seed
  produced a duplicate (3 versions) and the drift stream a chain of up to 3 — [EMP-ours, 3 seeds, synthetic]
  reviews/R3/SYN-VCEN/checks/check1{,b}.json
- [C-SYNVCEN-7] In the same operator, NIG versions with a learned noise posterior made 0 spurious spawns in every arm
  (3 seeds each) on:
  - 2,000 random facts far beyond capacity (69 features);
  - a ×3 noise-scale jump;
  - Student-t(3) noise;
  - a 9,600-sample stationary stream.
- [C-SYNVCEN-8] [HYP] The calibration finding "RF ridge loses late low-energy directions on E-B1" (−0.324) is a
  prior-choice artefact: a fixed λ ∈ {1e-3, 0.1, 10} on RF features without an affine family. It is predicted to
  vanish with an affine family and evidence-optimal per-family priors (P1.1: ≥ 0.90), i.e. it is not a limit of exact
  cumulative evidence — DESIGN.md §5.1 (pre-registered)
- [C-REHABB-1] A single transactional learning operator (snapshot -> propose with the real optimiser -> validate ->
  commit / rollback; hash-chained audit log) can govern every write path of CAM Live's schedule in the research copy
  (learner AdamW incl. decoupled weight decay, per-decision run_providers steps, consequence head-only AdamW, the
  meta-learner's functional write of policy head + trunk, EMA target, KindNormaliser running statistics, fast Bayesian
  state, anchors, warm start, restore) without changing learning: final state bitwise equal to the ungoverned schedule
  on 334 state entries, 0 bypass detections, 704 transactions per run, 3/3 seeds; cost 2.4x wall time on CPU —
  [EMP-ours] CAM-REHAB-B1 (governed), `cam_rehab/B/rehab_b/operator.py`, `tests/test_cam_rehab_b.py`
- [C-REHABB-2] With only CAM's logged learner path (frequent + per-decision steps) governed, the seal check detects
  writes from six other paths in every run: consequence refresh (110 / run: head params, its own AdamW moments, learner
  RNG), fast state (125), meta-learner policy write (27: policy head AND trunk), EMA target (27, which also copies the
  KindNormaliser buffers), anchors (4), and KindNormaliser buffer writes by validation losses computed with gradients
  (15) — [EMP-ours] CAM-REHAB-B1 (census, 3/3 seeds); paths verified at [CODE predict/consequence.py:370-445,
  reward/metalearner.py:600-645, reward/inner.py AdaptableSubset.write, predict/lc.py:319-340, predict/world.py:401-470
  @c8db8c48a]
- [C-REHABB-3] Rollback of a rejected transaction restores parameters, persistent and non-persistent buffers, optimiser
  moments AND step counts (lazily created moments are removed again), optimiser hyper-parameters, auxiliary learned
  state and sealed + unsealed RNG states bitwise: 618/618 rejections over 7 pathway types; a rejected step followed by
  more learning equals never having attempted it (test) — [EMP-ours] CAM-REHAB-B1 (stress), tests
  `test_rollback_*`. (CAM's refusal path clears the moments instead [CODE credit/checkpoint.py:1186-1206@c8db8c48a].)
- [C-REHABB-4] CAM's DecisionTrunk `center_belief` running mean is a non-persistent buffer written by every train-mode
  forward, including no-grad bootstrap passes; the operator flags it as an undeclared write after one decision and
  any state_dict checkpoint drops it — [CODE nn/decision.py:112-128@c8db8c48a] + [EMP-ours] CAM-REHAB-B1 (d)
- [C-REHABB-5] Live-like sparse regime of the research copy: 78% of learning updates are per-decision bootstrapped LCL
  steps and they carry 68% of the experiential step length; per update they improve held-out verified prediction about
  10x less than verified updates (mean d_KL -0.23e-4 [-0.38, -0.08] vs -2.31e-4 [-4.08, -0.55] nats), i.e. weakly
  beneficial, not harmful, in this copy — [EMP-ours] CAM-REHAB-B2 sparse, 5 dev seeds
- [C-REHABB-6] Gating updates by verified information (Bayesian-readout KL over frozen reference features,
  tau = 1e-3 nats) skips 73% of updates with no measurable loss of held-out verified prediction (paired final KL vs
  ungated +0.0006 [-0.0024, 0.0036]) and reduces the decline of the core's stable rank (paired +2.29 [1.17, 3.40];
  ungated 15.5 -> 11.7); scaling the AdamW step by information behaves the same (+0.0008 [-0.0029, 0.0046]) —
  [EMP-ours] CAM-REHAB-B2 sparse
- [C-REHABB-7] Budget-matched "discard small gradients" gating is worse than information gating (paired final KL
  +0.0028 [0.0006, 0.0049]) even though on the ungated trajectory the two rules would discard largely the same
  updates (Jaccard 0.65-0.97) — [EMP-ours] CAM-REHAB-B2 sparse
- [C-REHABB-8] Per-target information weighting of the loss under AdamW hurts (paired final KL +0.0137
  [0.0024, 0.0251]): AdamW is invariant to a global loss scale, so evidence has to act on the step (gate or step size),
  not on loss weights — [EMP-ours] CAM-REHAB-B2 sparse; scale invariance [EMP-src audit/CAM_LIVE_AUDIT.md §2.4]
- [C-REHABB-9] The decline of the core's stable rank in the copy follows the number of AdamW steps, not only target
  degeneracy: sparse regime ungated AdamW 15.5 -> 11.7, plain SGD and verified-only 15.5 -> 15.6 (paired +3.87
  [2.59, 5.15], +3.96 [2.47, 5.44]); dense regime (informative targets) AdamW still 15.5 -> 10.0, SGD 14.2 (paired
  +4.17 [3.79, 4.54]) — [EMP-ours] CAM-REHAB-B2 (refines the audit's [HYP] in §10: the many AdamW steps are the cause
  in the copy; whether that loses functional plasticity was not measured here)
- [C-REHABB-21] Dense-objective regime (LCL targets informative): information gating adapts by itself (skips 3% of
  updates; final KL vs ungated +0.0001 [-0.0001, 0.0002]); on the ungated trajectory a budget-matched small-gradient
  rule would discard an almost disjoint set of updates (Jaccard 0.00-0.09) that are as useful as the kept ones (mean
  d_KL of gradient-discarded updates -0.19 to -1.00 x1e-4 per seed vs -0.32 to +0.03 x1e-4 for information-
  discarded): small gradients are not uninformative per se — [EMP-ours] CAM-REHAB-B2 dense, 5 dev seeds
- [C-REHABB-10] A float64 normal-inverse-gamma sufficient-statistic head over a frozen, version-hashed snapshot of every
  module that determines phi reproduces CAM's FastBeliefState with forgetting 1.0 / no CUSUM and the joint QR posterior
  to <= 1.4e-13 (max |d mu|) over 305 lineage records; not bitwise (accumulation order changes rounding) —
  [EMP-ours] CAM-REHAB-B3 exactness + tests; [THM-src] conjugate NIG updates; `rehab_b/analytic_head.py`
- [C-REHABB-11] Across 4 warm starts in a stationary world, CAM's fast layer loses 0.39 [0.13, 0.65] MSE at every warm
  start (reset to the learned prior) while persisted heads lose exactly 0; the versioned head re-versioned at each warm
  start with exact backfill over the raw archive reaches the lowest final error (paired vs CAM's fast layer
  -0.31 [-0.56, -0.06]; vs the head frozen on the initial features -0.31 [-0.48, -0.15]); persistence alone (same
  frozen features) is worth -0.42 [-0.51, -0.34] — [EMP-ours] CAM-REHAB-B3, 5 dev seeds
- [C-REHABB-12] Accumulating forgetting-1 statistics over the drifting online features was not measurably worse than
  the versioned head in this lineage (reversion - suffstat_online -0.075 [-0.255, 0.106]); the trunk drift of the
  copy's schedule over 320 decisions is small, so the cost of the forbidden pattern was not exercised —
  [EMP-ours] CAM-REHAB-B3 (inconclusive, see Q-REHABB-1)
- [C-REHABB-13] A replica of CAM Live's per-run promotion gate (max_retention_drop 0.1, baseline = last promoted of the
  current run) reproduces all 9 published live decisions; a persistent lineage gate (historical best per capability,
  fixed 0.1 or Wilson n = 24) blocks exactly the two degraded promotions (run 20 #1: cm-planning 0.125; run 22 #1:
  mech 0.25, record-item 0.125, webfact 0.0) — [EMP-ours] CAM-REHAB-B4 replay of [EMP-ours AUDIT-1]
  audit/CAM_LIVE_AUDIT.md §9; `rehab_b/lineage.py`
- [C-REHABB-14] Synthetic warm-started lineages (lr x10 "aggressive", amendment): 24/27 promotion attempts were
  degraded in verified capability by evaluator ground truth; CAM's per-run gate promoted 14 of them, both lineage gates
  0, with 0 blocks of non-degraded attempts; destructive control: CAM admitted 11/12 post-destruction attempts, the
  noise-aware lineage gate 0/12; frozen control: 0 blocks — [EMP-ours] CAM-REHAB-B4, 3 dev seeds per condition
- [C-REHABB-15] Under the default schedule, decision agreement with a frozen reference (CAM's retention metric) fell by
  > 0.1 in 20/27 attempts while verified capability degraded in 5/27; a lineage gate that includes agreement blocks 13
  attempts with no verified degradation: agreement tracks drift of the policy head (written by the meta-learner), not
  capability — [EMP-ours] CAM-REHAB-B4 (see Q-REHABB-2)
- [C-REHABB-16] After SIGKILL, a fresh interpreter with different initial values and an empty experience store
  (retrieval impossible) reproduced every prediction bitwise and the full governed-state digest (3/3 seeds); a saved
  state with one float32 ulp flipped (checksums unchanged) is refused at load — [EMP-ours] CAM-REHAB-B5;
  `rehab_b/persistence.py` on `clr.verify.save_state`
- [C-REHABB-17] The held-out improvement of verified prediction lives in persistent parameters: initial vs restored
  world-head KL +0.0326 [0.0040, 0.0612] (n = 3), about one third each removable by resetting the world head or the
  experiential group; the analytic head beat its prior in 3/3 seeds, CAM's fast layer was worse than its prior in 1/3
  — [EMP-ours] CAM-REHAB-B5
- [C-REHABB-18] Learning continued after a full governed restart is bitwise identical to a never-restarted twin in all
  333 learned-state entries (3/3 seeds); with CAM's checkpoint semantics (refresh-optimiser moments, fast state,
  learner RNGs not carried) 209 entries differ after one more block — [EMP-ours] CAM-REHAB-B5 (amendment 1)
- [C-REHABB-19] In this environment (torch 2.14.1+cpu) every fresh interpreter starts the global torch CPU generator
  from a different seed (`torch.initial_seed()` differs between processes): learning code that draws from the global
  generator is irreproducible across restarts unless the generator state is persisted — [EMP-ours] B5 trace
  (`cam_rehab/B/PROGRESS.md`)
- [C-REHABB-20] REHAB-A's research copy writes parameters only through its learner, but writes other learned state
  outside it: the LCL betting-test state that sets decision authority (in `decide` and `verified`), the agent's
  sampling RNG, and anchors added by the agent at episode end; governed at agent-event granularity by this operator:
  0 bypass detections, behaviour bitwise equal (2/2 seeds); its first promotion of every run has no baseline, as live —
  [EMP-ours] CAM-REHAB-B6; `rehab_b/adapter_a.py`
- [C-SYNMECH-1] Design claim: a mechanism-first world model (VMWM, `reviews/R3/SYN-MECH/DESIGN.md`) can route without
  any identification window. It uses a per-variable sticky-HMM forward filter over (version × reliability × drift).
  If that routing model is the true law of (regime path, history), the filter's MAP decision is the Bayes rule. With
  a plug-in model, its excess misrouting over the Bayes rule is ≤ 2·TV(true, model). — [THM-ours] DESIGN.md App. A.1
- [C-SYNMECH-2] Widened-null false-spawn bound, extending THEORY-R2 §7.3. A spawn statistic that compares a fresh
  version against a mixture null {filter, same-mean/re-estimated-variance, drift tracker}, with ε-contaminated and
  η ≤ 1 tempered likelihoods, satisfies P(spawn from u) ≤ e^{−(τ−ρ)} + P(sup Reg(null) ≥ ρ). Here
  Reg(null) ≤ min_c Reg(c) + log 3. Putting nuisance alternatives in the null, rather than raising τ, is what restores
  control under noise-scale changes and drift. — [THM-ours] DESIGN.md App. A.2
- [C-SYNMECH-3] Bounded influence: with a shared Cauchy outlier density q_out (wider scale) and ε-contamination, one
  observation changes any decision log-likelihood ratio by at most η·log(1 + (1−ε)·sup t/q / ε). At scale ratio 10 and
  ε = 0.01 this is ≈ 7.1 / 7.8 / 9.4 nats for hypothesis means 0 / 10 / 30 predictive sd from the outlier centre,
  growing as 2·log(distance) beyond, and → 0 for observations far from every hypothesis. — [THM-ours] DESIGN.md App. A.2(i)
- [C-SYNMECH-4] For an agent that intervenes only on its actions, the object a planner needs is
  P(o_{t+1} | H_t, a_t). Under sequential ignorability (actions depend only on the observable history and independent
  randomness), this conditional is policy-invariant on the common support. Markov truncations are not policy-invariant
  when hidden state carries information beyond the window. Structural state→state edges need do-data or invariance
  (ICP). — [THM-ours] DESIGN.md App. A.3
- [C-SYNMECH-5] Feasibility check (synthetic; not a benchmark family). It used R2-CAUSAL's X3 change-detection world
  with identical streams; the stream copy was verified by a bitwise FML identity rerun. VMWM's change core (no sleep,
  no merges) against X3 FML, seeds 0 (dev) | 1-4 (held out):
  - noise σ×3 for 1,000 steps: 1 version in 5/5 (FML 2 in 5/5);
  - drift over 500 steps: 2 versions in 5/5 (FML 4-6), drift NMSE 1.17-1.46× forgetting RLS (FML 1.4-4.4×);
  - drift over 2,000 steps: 1-2 versions (FML 3-6), 1.15-1.30× (FML 5.7-12.8×);
  - t₃ noise: 1 version in 5/5 (FML 2 in 1/5);
  - but abrupt changes are detected in 6-8 steps instead of 2;
  - a duplicate fragment appeared in 2/4 held-out abrupt runs, and 1 false drift episode with 30 switches on the dev
    seed of a misspecified null. — [EMP-ours] `reviews/R3/SYN-MECH/checks/cd_suite.{py,json,out}`, DESIGN.md §5.9
- [C-SYNMECH-6] X3's per-step cost J^2.6-3.4 and storage Θ(J^k F²) per version come from enumerating parent sets
  over all J variables. Screened candidate pools of size L give per-version storage Σ_{i≤k} C(L, i)·F² (young) or F²
  (compiled), independent of J. At J = 100, compiled templates need ≈ 7-50 MB against 15.9 GiB for X3 (formula,
  3 versions per variable). — [THM-ours arithmetic] DESIGN.md §3 (not measured; P-S-1 tests it)
- [C-SYNSIMPLE-1] On IMPL-N's class-incremental sanity stream (cls, 20 tasks, 40 classes), an exact float64 ridge
  readout over [x, frozen random-init MLP features, 1] lifts reservoir replay (M = 200) from 0.646 ± 0.065 to
  0.935 ± 0.018 final accuracy (min task 0.203 → 0.830). REX used 1.9× replay's bytes, so this is not a
  matched-memory result. Replay with every row stored reaches only 0.694 ± 0.150, so the failure is in the SGD head
  (recency), not in the buffer size — [EMP-ours] reviews/R3/SYN-SIMPLE/checks/out_a/SUMMARY.md (3 seeds, BOUNDARIES
  protocol of results/baselines_sanity).
- [C-SYNSIMPLE-2] On the same cls stream, replay-trained encoder features are worse for an exact readout than the
  encoder's own random initialisation. The exact leave-one-out commit gate rejected 20/20 candidates; without the gate
  REX falls to 0.632 ± 0.114. A versioned readout needs a held-out gate; "train the encoder, then refit the readout"
  is not safe by itself — [EMP-ours] checks/out_a (rex vs rex_nogate vs rex_frozen_v0).
- [C-SYNSIMPLE-3] On the compositional regression sanity stream (comp, 50 tasks), REX (gated) matches replay's final
  R² (0.763 ± 0.004 vs 0.760 ± 0.044) with about 6× lower mean forgetting (0.007 vs 0.041). Its just-trained score is
  lower (0.571 vs 0.752): the deployed function lags the working encoder until a commit. Bytes 442 KB vs 267 KB —
  [EMP-ours] checks/out_a.
- [C-SYNSIMPLE-4] An exact cumulative readout with forgetting factor 1 cannot revise under silent regime switches.
  On E-B6 calib at 1 MiB, REX-0 reaches a current-regime final of 0.240 ± 0.644. A readout library over the same
  features, with a prequential local-vs-cumulative CUSUM (REX-C), reaches 0.970 ± 0.023 with savings 0.740 ± 0.142.
  Byte-matched replay reaches 0.743 with savings 0.059. REX-C made 2 spawns and 3 re-activations per ABCAB run, and
  re-activated in 1 event at 6/6 recurrences. Exact accumulation and revision coexist only through versioning —
  [EMP-ours, dev seeds 0-2, in-process BENCH harness, post-registration] reviews/R3/SYN-SIMPLE/checks/out_b/SUMMARY.md;
  DESIGN.md §8.1.
- [C-SYNSIMPLE-5] At a fixed byte budget, REX's deployed snapshot, Adam moments and D² readout leave it an encoder
  2–4× narrower than byte-matched MLP+replay at every E-B12 budget (16 KiB–4 MiB on base E-B4) — [THM-ours]
  (arithmetic of DESIGN.md §3; checks/rex2.py budget_rule).
- [C-SYNSIMPLE-6] Fixed-reservoir archive bias is quantifiable: a capability learned from n_i rows keeps on average
  n_i·M/n archived rows, and none with probability ≈ exp(−n_i M/n). On E-B8 h10000 at 1 MiB (M ≈ 6,630 rows,
  n = 320,000, n_i = 32) about 52% of tasks keep no archived row — [THM-ours] DESIGN.md §2 ("what replay cannot do",
  item 1).
- [C-SYNSIMPLE-7] At 1 MiB the archive of a replay learner holds every row of most calib-preset E-B streams (E-B1,
  E-B3, E-B4, E-B6, E-B7), so those presets do not test fixed-reservoir bias. Only E-B8 h1000/h10000, E-B2 large and
  the E-B12 small budgets do — [THM-ours] DESIGN.md §3 (stream sizes from the generator DEFAULTS).
- [C-SYNSIMPLE-8] No single query model serves both static mixed-regime capability queries (E-B5) and current-regime
  queries (prequential E-B6, closed-loop control, CAM) without being told which applies. A temporal context belief is
  right for the second and harmful for the first (Thm R1 applied to the query's regime). The query model must be
  declared per evaluation protocol — [THM-ours] DESIGN.md §4; prediction P5d.
- [C-SYNSIMPLE-9] The local-vs-cumulative spawn test also fires on capacity-limited *compatible* novelty. On
  stationary E-B3 (new input blobs) REX-C made 3–4 spawns on 2/3 dev seeds and its final collapsed to −0.33 / 0.20.
  On stationary E-B8 h1000 it made 2–3 spawns on 3/3 seeds (final 0.837 vs 0.903 without contexts). E-B4 showed 0
  spawns. A conflict detector must condition on input overlap (same input, different outcome): without overlap,
  limited capacity and conflict look alike — [EMP-ours, dev] checks/out_b; DESIGN.md §8.1 R1.
- [C-SYNSIMPLE-10] At equal persistent bytes, an exact gated readout over a replay-trained encoder cut mean
  forgetting 3–10× relative to MLP+replay wherever both learned: comp 0.007 vs 0.041; E-B4 0.017 vs 0.077; E-B8 h1000
  0.014 vs 0.038; E-B12 at 4 MiB 0.008 vs 0.062. Just-trained acquisition was lower (deployment lag) —
  [EMP-ours, 3 seeds each; comp = sanity stream, others dev] checks/out_a, checks/out_b.
- [C-SYNSIMPLE-11] On base E-B4, REX's final score minus byte-matched replay's rises with the budget: −0.33 at
  64 KiB, −0.05 at 256 KiB, −0.02 at 1 MiB, +0.03 at 4 MiB. The deployed copy, the Adam moments and the D² readout
  are net overhead below about 1 MiB — [EMP-ours, dev] checks/out_b (E-B12 cells).
- [C-SYNSIMPLE-12] On E-B3 calib at 1 MiB, byte-matched RF ridge (0.831 ± 0.096) beats both REX (0.544 ± 0.062) and
  MLP+replay (0.332 ± 0.856). On short streams, spending every byte on random features beats spending half on an
  archive the stream cannot fill — [EMP-ours, dev] checks/out_b.
- [C-SYNSIMPLE-13] None of exact readout + replay (−0.762), replay (−0.826) and RF ridge (−0.352) retains E-B7
  phase-1 capabilities at 1 MiB (dev). Capacity interference within a fixed representation (RET-G Thm 3) is
  untouched by replay or exact accumulation — [EMP-ours, dev] checks/out_b.
- [C-R2GEN-1] X1 AEN-0 (hat basis, X1's final hyper-parameters, X1's own d=4 target and region centres) is accurate on
  fresh samples of the trained blobs (nMSE 0.0125 ± 0.006) but degrades 5–7× off the memorised support: blob tails
  0.063, never-trained regions 0.085, region hull 0.071; X1's untuned MLP + replay(all) degrades 3× (0.010 → 0.032 /
  0.027 / 0.022) and is better off-support on 3/3 seeds; RF ridge is unstable off-support (held-out regions
  0.44 ± 0.64) and kNN over the log is worse everywhere — [EMP-ours] reviews/R2/checks/R2-GEN_on_X1_regions.{py,json,out}
- [C-R2GEN-2] A lazily materialised local ledger generalises compositionally only along its family decomposition: on an
  exactly additive target over a hidden 2-D subspace, trained on diagonal factor combinations only, one joint 2-D
  family on the TRUE view gives nMSE 1.09 on novel combinations and AEN-1's family on the (correctly found, cos ≥ 0.9989)
  AGOP subspace 0.87, vs 0.002 for two 1-D families on the true directions, 0.41 RF ridge, 0.36 MLP + replay —
  [EMP-ours] reviews/R2/checks/R2-GEN_on_X1_novelcombo.{py,json,out}; [THM-ours] immediate from X1 Prop 2 (unvisited
  joint cells carry no evidence regardless of marginal coverage)
- [C-R2GEN-3] In X1's own Exp2 runs, log-mode (exact-backfill) family admissions accepted by the average-error gate
  made 0–14% of old tasks worse on fresh samples (max +28% relative, 2 tasks), while an ordinary exact evidence step
  made ≈ 45–50% of old tasks worse (median per-step max relative increase 4%, p95 25%); zero-padding admissions made up
  to 89% of old tasks worse (+123%) — supports X1's log-mode transactions and illustrates RET-G Thm 3(d) inside an exact
  learner — [EMP-ours, analysis of proposals/X1/proto/results/exp2_*.json] reviews/R2/checks/R2-GEN_on_X1_admission.{py,json,out}
- [C-R2GEN-4] X1's Exp2 hands AEN-1 the generator's true hidden dimension (exp2.py passes S["k"] = 2 as the view
  dimension), and X1's MLP baselines received zero tuning configurations on the dev seed vs 2–9 for AEN, RF and TileSGD;
  kNN over the raw log (named by X1 as the natural competitor) was never run — [CODE proposals/X1/proto/exp2.py,
  proposals/X1/proto/results/dev_tune_*@905b8d2d8]. In a short rerun (T = 40, seed 0) k = 1 and k = 3 did as well as or
  better than the true k = 2 (nMSE 0.18 / 0.28 / 0.16), so no inflation of X1's results by the k leak was found —
  [EMP-ours] reviews/R2/checks/R2-GEN_on_X1_order.{py,json,out}
- [C-R2GEN-5] H2's default product-key address map is exactly scale-invariant: the query is a bias-free random linear
  map and each half-query is L2-normalised, so address(a·x) = address(x) for all a > 0 (bit-identical weights for
  a = 0.5, 2; identical slots for a = 10; 100% of rows); a random affine query removes it (+0.05 final R2, +0.10
  held-out on comp) — [CODE proposals/H2/proto/slotmem.py Addresser.address@905b8d2d8]; [EMP-ours]
  reviews/R2/checks/R2-GEN_on_H2_decomp.{py,json,out}
- [C-R2GEN-6] On compositional_nonlinear (T = 50, H2's comp hyper-parameters), exact joint ridge over PSM's own
  single-bank read-out features (N = 16 384 slots, 64 reads per input) reaches only R2 0.430 ± 0.011 (held-out
  combinations 0.240) vs 0.786 for ReLU random-feature ridge and 0.380 for H2's sequential unprotected PSM: ≈ 88% of
  unprotected PSM's gap to the analytic learner is the address map's function class, ≈ 12% the local write rule —
  [EMP-ours] reviews/R2/checks/R2-GEN_on_H2_decomp.{py,json,out}
- [C-R2GEN-7] A frozen learned address map does not make slot memory a generaliser on compositional_nonlinear: learned
  causally (MLP on tasks 0–9) it matches a random affine map under joint ridge (0.477 vs 0.482) and, with H2's local
  writes, raises just-trained R2 (0.56 vs 0.45) but lowers final R2 (0.20 vs 0.38, more overwriting); learned with
  oracle access to all training data it reaches 0.688, below random-feature ridge (0.786) and below the oracle MLP
  itself (0.847) — [EMP-ours] reviews/R2/checks/R2-GEN_on_H2_decomp.{py,json,out}
- [C-R2GEN-8] H2 Theorem 1 holds with frozen learned address maps: 0 bit failures over 4 398 protected probes in three
  arms (random; one learned map for all banks; Q-H2-1 causal learned new bank) × 3 seeds at T = 40 plus T = 100 runs.
  But the protected set around a probe has radius r50 ≈ 0.005–0.007 (random) / 0.02–0.03 (learned) of the typical
  input norm while fresh inputs of the same task lie at median 0.92–0.95 from the nearest probe; 0/3 840 fresh task
  inputs are certified under random addressing (29/3 840 with a learned map; 4% with the Q-H2-1 bank at T = 100);
  ball-mass arithmetic puts footprint-identity protection at ~1e-17 of an 8-D task input distribution —
  [EMP-ours] reviews/R2/checks/R2-GEN_on_H2_region.{py,json,out}; [THM-ours, elementary] mass of an 8-ball under N(0, I)
- [C-R2GEN-11] H2's Q-H2-1 (learned-then-frozen address map attached only to a new bank, trained on a 512-sample
  reservoir) is a modest, consistent improvement on compositional_nonlinear (3 seeds, T = 40): final R2 0.343 → 0.411,
  held-out combinations 0.17 → 0.33, protection intact; far below random-feature ridge (≈ 0.79) — [EMP-ours]
  reviews/R2/checks/R2-GEN_on_H2_region.{py,json,out}
- [C-R2GEN-9] H2 E3's MLP + replay baseline on ci is non-functional (8 Adam steps per task at lr 1e-3; just-trained
  accuracy 0.009 with all 6 000 samples in a 24 890-slot buffer), so E3 supports no PSM-vs-replay conclusion on ci;
  PSM-bitwise used 26.3 MB there vs 10.0 MB (analytic) — [CODE proposals/H2/proto/baselines.py MLPReplay,
  exp_general.py@905b8d2d8]; [EMP-ours, H2 team run, read from proposals/H2/proto/results/general_ci_*_s0.json]
- [C-R2GEN-10] X1's G2 (order invariance, exact replica merge) holds for a fixed ledger (reversed order reproduces
  predictions to 3.7e-11) but not for AEN-1 as a system: the same multiset of 40 tasks in original / reversed / random
  order admits different families (t = {3,10,20} / {3,10,30} / {3,10,20}) and yields predictions differing by RMS
  0.62–0.66 × sd(target) (final nMSE 0.28 / 0.20 / 0.28) — [EMP-ours] reviews/R2/checks/R2-GEN_on_X1_order.{py,json,out}
  (seed 0, X1's Exp2 stream and code, T = 40)
- [C-R2GEN-12] Without discovery, X1's AEN ledger does not transfer to the lab's standard compositional_nonlinear stream
  (IMPL-N sanity configuration, T = 50, 3 seeds, λ tuned on dev seed 100): additive 1-D families final R2 −0.04, 16 / 48
  random 2-D views 0.03 / 0.23, per-(state, descriptor) 2-D pairs (privileged structure) 0.41 with held-out combinations
  −0.39, vs ReLU random-feature ridge 0.786 / held-out 0.755 — [EMP-ours] reviews/R2/checks/R2-GEN_on_X1_stdstream.{py,json,out}
- [C-R2GEN-13] With an equal 6-configuration dev-seed tuning budget, MLP + reservoir replay (1k buffer; selected: Adam
  1e-3, 60 epochs) ties X1's AEN-hat on mean error in X1 Exp1 (final nMSE 0.0112 ± 0.0025 vs 0.0116 ± 0.006) but keeps
  2× higher worst-task MSE (0.054 vs 0.026) and ~47× higher max forgetting (0.033 vs 0.0007); kNN over the raw log
  (k = 5 selected from 6) is 3× worse on mean error (0.037) — supports X1's in-support uniform-retention claim —
  [EMP-ours] reviews/R2/checks/R2-GEN_on_X1_fairness.{py,json,out} (3 seeds; AEN numbers from X1's published runs)
- [C-SYNWILD-1] Sealed region invariance: if every block whose gate is not identically 0 on a region R keeps bitwise-identical weights, every local block created later excludes R, and evaluation is block-wise in a fixed order with exact gate comparisons (same kernels and batch shapes), then f is bitwise unchanged on all of R (not only on stored samples) for all later times and any later data — the gated-block form of FORGETTING_THEORY Prop 2.9 — [THM-ours] reviews/R3/SYN-WILD/DESIGN.md §2 G1
- [C-SYNWILD-2] Region-exactness excludes global plasticity: a non-zero change of an affine global block changes f on every full-dimensional region (FT Thm 2.8 for analytic blocks), so bitwise region retention forces every global block to freeze and new knowledge can enter only through non-analytic local (gated) capacity — [THM-ours] DESIGN.md §2 G1 (cost paragraph)
- [C-SYNWILD-3] Archive-free exact growth invariant: if every observed row lies inside some region box from the moment it is observed and boxes never shrink, a new feature block gated to exclude every existing box is exactly zero on all past rows, so zero-filled historical cross-statistics are exact (directive §13 Case 1, FT Thm 7.2) and the evidence remains the exact joint statistics on the expanded basis with no raw archive — [THM-ours] DESIGN.md §2 G2
- [C-SYNWILD-4] Exchangeability coverage bound: for a box/score fixed independently of m exchangeable calibration inputs of a capability, a fresh input falls inside with probability >= m/(m+1); combined with a sealed or sup-certified region (band eps) this bounds the capability's fresh-sample loss increase by eps(2M + eps) + l_max/(m+1), distribution- and dimension-free; CRISP-0's task-agnostic leader clustering does NOT meet the exchangeability assumption (coverage measured instead) — [THM-ours] DESIGN.md §2 G4
- [C-SYNWILD-5] E-B7 calib, dev seeds 0-2, in-process harness: CRISP-0 sealed (affine global block sealed at the first phase-2 interference, Case-1 gated local blocks) kept 3,072/3,072 fresh phase-1 inputs (dev_anchor + sealed splits) bitwise identical from the end of phase 1 to the end of the run in each seed (phase-1 forgetting_max <= 0.0008) at 0.08-0.63 MB and no archive, while pooled RF ridge with D = 1,536 (18.9 MB) lost phase 1 (forgetting_max 0.86-1.96) — [EMP-ours, single team, needs rerun] reviews/R3/SYN-WILD/checks/out/E-B7_calib_*.json, SUMMARY.txt
- [C-SYNWILD-6] The same CRISP-0 runs failed to acquire phase 2 (phase2_final 0.32 vs ridge-512 0.81): regions ballooned through unbounded slack joins (6-13 regions for 200 batches), a global pooled noise estimate absorbed phase-2 misfit and raised every threshold, and growth also required "outside every local gate"; certificates without growth (W1) acquire nothing (0.04) — protection without capacity growth is not continual learning — [EMP-ours] checks/out, DESIGN.md §8.2
- [C-SYNWILD-7] Bayesian credible-band certificates (kappa = 4 posterior sd) over-protect under misspecification: on the compatible E-B3 stream they raised interference alarms in 8-58 batches per seed and created up to 3 local blocks, and the certified learner ended worse than the pooled ablation on every metric (final 0.899 vs 0.922, forgetting_max 0.092 vs 0.067, novel 0.79 vs 0.85; dev seeds 0-2) — [EMP-ours] checks/out/E-B3_*.json
- [C-SYNWILD-8] Absolute output bands do not bound normalised forgetting: banded CRISP-0 kept |delta f| on fresh phase-1 inputs at 0.005-0.014 (inside its bands) yet R^2 of small-variance sub-box tasks fell by up to 0.0117; a band implementing a normalised tolerance delta must scale with the region's target spread (eps <= sqrt(delta) std_k(y)) — [EMP-ours] checks/out/E-B7_calib_W2-banded_*.json
- [C-SYNWILD-9] On E-B3 calib (dev seeds 0-2) exact log marginal likelihood from sufficient statistics prefers the descriptor-tensor family e (x) ReLU-RF(x) over concat ReLU-RF([x, e]) by 818-1,044 nats, and the pooled tensor learner reaches novel_zero_shot 0.85 and forgetting_mean 0.010 vs calibration ridge 0.51 / 0.045 (concat RF with evidence-chosen lambda: 0.68) — H1's structure-beats-dimension result reproduced on a BENCH family; MDL family selection is exact for linear-Gaussian families — [EMP-ours] checks/out/E-B3_calib_W0-*.json
- [C-SYNWILD-10] E-B7 overlap preset cannot be scored as retention for a learner whose shared block is the declared affine map: its phase-1 diagnostic is -0.01 to -0.22 (vs ridge 0.97) because phase-1 targets carry 0.15 h(x) at sub-box scale; in-region expressivity needs an evidence-selected richer family or exact in-region refinement — [EMP-ours] checks/out/E-B7_overlap_*.json
- [C-SYNWILD-11] Post hoc (exploratory, dev seeds 3-5 pre-declared in PREDICTIONS.md §C before they ran): CRISP-0c (fixed-scale regions, region-local noise, metric-aware bands, growth against the median local noise, global blocks sealed at the first growth event with the triggering batch's global change reverted) kept 3 x 3,072 fresh E-B7 phase-1 inputs bitwise identical (phase-1 forgetting <= 0.0005) while reaching phase-2 0.69-0.74 and an all-capability final mean 0.86, vs pooled ridge-512 0.09 / ridge-1,536 0.28 / MLP+replay -0.18 (2.5-5.5 MB) — [EMP-ours, single team, post hoc, needs rerun] reviews/R3/SYN-WILD/checks/out_posthoc/E-B7_calib_0c-sealed_*.json
- [C-SYNWILD-12] The same post-hoc fixes break the compatible E-B3 stream (seed 1: final 0.60, forgetting_max 1.15, novel 0.33, 4 local blocks vs pooled W0 0.93 / 0.04 / 0.79): a region-local noise scale estimated from in-sample residuals of a 774-feature model collapses and misfit-driven growth isolates tasks. No CRISP decision rule tested so far is right on both E-B7 and E-B3 — [EMP-ours, post hoc] checks/out_posthoc/E-B3_calib_0b-tensor_*.json
- [C-REHABA-1] Every DIRECTIVE Part 5 §30 integration symbol exists at c8db8c48a with the interface the audit
  describes (FastBeliefState nn/fast.py:704, new_fast_state nn/model.py:312, register_head nn/model.py:320,
  LossProvider learning_api.py:122, ContinualLearner._frequent_update credit/learner.py:1408, _project_update :1202,
  run_providers :380, AnchorSet credit/retention.py:59, RetentionProvider :152, promote credit/checkpoint.py:919,
  promote_learner :1147); run_providers restricts a step to the named providers, so per-decision LCL steps never
  include the retention provider; the promotion baseline is the last promotion of the same checkpoint root
  (checkpoint.py:948), so the first promotion after a warm start is compared with nothing. — [CODE, see
  cam_rehab/A/SYMBOLS.md]
- [C-REHABA-2] The live LCL setting is steps_per_decision = 3 (configs/cam_live.yaml:208; dataclass default 2 at
  predict/lcl.py:85) and the live gate thresholds are max_retention_drop 0.1 / max_validation_drop 0.5
  (agent.py:327-328; PromotionGates defaults 0.02 / 0.0 at credit/checkpoint.py:794-795). — [CODE]
- [C-REHABA-3] A CPU-sized research copy of CAM Live's learning stack (CAM modules byte-identical from c8db8c48a, full
  schedule incl. 3 per-decision LCL steps, matured updates, retention anchors, promotion gate, warm starts, betting
  authority) reproduces the audit's run-22 signature in a live-like regime with no attainable verified outcome:
  per-decision LCL steps carry 86.6 % [86.4, 86.8] of summed experiential step length (live 81 %) and 87.4 % of belief
  probe drift (live 83 %); LCL target mean 5e-4 with no verified positive in any batch; weight-change / gradient-norm
  ratio ~4.5e3 for LCL steps vs 5.8e-3 for matured steps; authority alpha = 0 in 100 % of decisions; core stable rank
  falls to 0.31 [0.26, 0.37] of its initial value (live 48/163 = 0.29). 3 seeds x 8 warm-started runs. — [EMP-ours]
  experiments/CAM-REHAB-A1, results/cam_rehab/A/CAM-REHAB-A1/summary.json
- [C-REHABA-4] In the same research copy with informative verified outcomes, per-decision LCL steps still carry
  92.8 % of summed step length (the share is set by the 3-steps-per-decision schedule) but are informative (target mean
  0.18, verified positives in 95 % of batches, Δ/‖g‖ 5.5e-3); the betting test grants alpha > 0 in 16-65 % of
  decisions (per seed). Live alpha = 0 is therefore consistent with the absence of verified positives, not with an
  unpassable authority mechanism. — [EMP-ours] CAM-REHAB-A1 informative arm; live interpretation [HYP]
- [C-REHABA-5] CAM's promotion gate misses degradation across warm starts by construction and in practice: in the
  research copy every granted first promotion after a warm start (5/5 per seed in the sparse arm, 7/7 in the
  informative arm, 3 seeds each) would have been refused by CAM's own retention metrics had the previous run's
  baseline been carried. Within runs the same decision-agreement metric refused 4-10 promotions per lifetime even when
  all learned values were ~3e-7 (argmax over near-ties), each refusal rolling back weights and clearing AdamW moments.
  — [EMP-ours] CAM-REHAB-A1 (summary.json counterfactual_carried_baseline); [CODE credit/checkpoint.py:948, 1186-1206]
- [C-REHABA-6] The decline of weight stable rank in CAM's core is not specific to near-zero targets at research scale:
  it falls to ~0.31 (sparse) and ~0.35 (informative) of its initial value, mostly in the first run; activation-based
  dormant SwiGLU units appear only in the sparse regime (3.9-5.9 % vs <= 2.3 %). — [EMP-ours] CAM-REHAB-A1; qualifies
  the audit's [HYP] in §10
- [C-REHABA-7] At matched budgets on controlled decision tasks with verified outcomes (5 seeds, 120 episodes), the CAM
  research copy's parametric learning improves held-out normalised return over frozen by +0.94 [0.57, 1.31] and over
  its own initial state by +0.60 [0.24, 0.96] when it acts at fixed authority, but does not beat a kNN episodic
  retrieval baseline (-0.06 [-0.45, 0.33]; success +0.00 [-0.03, 0.04]); combining both adds +0.13 [-0.26, 0.53];
  an in-context proxy adds +0.09 [-0.05, 0.23]. — [EMP-ours] experiments/CAM-REHAB-A2,
  results/cam_rehab/A/CAM-REHAB-A2/summary.json
- [C-REHABA-8] In the same setting existing CAM's betting-gated authority withholds most of the learned improvement:
  learned full-authority policy minus ordinary policy = +0.55 [0.29, 0.81] normalised return; alpha = 0 in 55 %
  [19, 91] of decisions. — [EMP-ours] CAM-REHAB-A2 cam_live
- [C-REHABA-9] In the CAM research copy every NEURAL-PARAMETER write goes through `CamLearner.apply_step` or
  `rollback` (exact attribution over 1,611 agent events, 1,323 steps, 2 rollbacks: no other write), and the frozen
  proxy is bitwise unchanged in all six A1 final states; but learned NON-parameter state — the LCL betting tests that
  set authority, the fast posterior, retention anchors and sets, promotion history, optimizer moments, replay / action
  RNGs and the context / retrieval memories — is written outside it. INTERFACE.md v1.2 corrects the v1 statement
  ("no other write path") accordingly; D-REHABB-1 is resolved in REHAB-B's favour. — [CODE camrehab/agents.py,
  learner.py] [EMP-ours] results/cam_rehab/A/write_path_check.json
- [C-REHABA-10] Direct functional plasticity of the CAM research copy after a live-like or an informative 8-run
  lifetime (aged) vs fresh initialisation, on a fresh task of a new world with CAM's schedule: no fresh-task learning
  metric is worse with a CI excluding 0 (within-decision action ranking is better after the informative lifetime,
  +0.12 [0.05, 0.18] AUC); in a supervised fresh-target probe the aged-sparse model starts 9.7 nats above the target
  floor (saturated "nothing works" value head), removes ~70 % of it in 25 steps and ends +0.0020 [0.0005, 0.0035]
  nats above the fresh model after 300 steps. Core stable rank 65-69 % lower and 5 % dormant units did not predict
  a plasticity loss. n = 3 seeds. — [EMP-ours] experiments/CAM-REHAB-A3 (+ registered deviation: probe v2)
- [C-REHABA-11] Parameter-group ablations of the CAM research copy (freeze / reset-to-init / remove, 3 seeds, controlled
  tasks): only the decision path measurably contributes — removing the DecisionTrunk costs -0.46 [-0.54, -0.37]
  normalised return and -0.34 [-0.53, -0.16] within-decision ranking, freezing it -0.09 [-0.15, -0.03] verified
  AUROC, freezing (= removing) CandidateAttention -0.06 [-0.09, -0.02] AUROC. Training the ExperientialCore, tokenizer,
  feature map, fast prior, world and transition heads and the retention provider has no detectable effect on any
  decision or verified-prediction metric (all CIs include 0). Mapped to live: 46.8 M of the 54.1 M modelled live
  parameters sit in groups without a detectable contribution (plus 21.2 M adapters the audit found untrained).
  Limitation: tasks nearly Markov in the current observation (little need for history). — [EMP-ours]
  experiments/CAM-REHAB-A4, results/cam_rehab/A/param_map.json
- [C-REHABA-12] Across 321 evaluated learned-model states (A1, A2, A4), held-out behavioural improvement correlates with
  within-decision discrimination of verified outcomes (Spearman +0.63 [0.45, 0.75]) and pooled verified AUROC
  (+0.57 [0.32, 0.79]), but not with the calibration of the learned value Q against the true value (-0.02
  [-0.30, 0.28]), world-model MSE (-0.09 [-0.38, 0.08]) or fast-layer MSE (-0.08 [-0.42, 0.16]); 30 / 321 states
  predict well (pooled AUROC >= 0.65) yet do not improve behaviour (<= 0.1). Cluster bootstrap over 11 (experiment,
  seed) clusters. — [EMP-ours] results/cam_rehab/A/item7_audit.json
- [C-RESG-1] Exact integer accumulation of float64 sufficient statistics (every float64 product is an integer times a power of two; the state is k·2^-s with Python integers, canonicalised to the smallest common scale) makes S = Σ w z zᵀ, B, Σw, Σw y² a function of the MULTISET of committed evidence: bitwise identical under any order, chunking, merge tree and add/retract/correct history; retraction is bitwise equal to never having added. This is an exact abelian group, strictly stronger than exactly-rounded (fsum) accumulation, which is order-invariant but cannot be un-added. — [THM-ours] src/clr/components/exact_sum.py docstring; [EMP-ours] tests/test_components.py::test_exact_mode_bitwise_order_and_chunk_invariant, ::test_retraction_bitwise_in_exact_mode_tolerance_in_float, ::test_merge_exact_associative_and_dedup
- [C-RESG-2] With exact accumulation + an fsum-based Cholesky (only single IEEE operations and exactly rounded sums) + exactly-rounded exact dot products for prediction, the fitted W and every prediction are bitwise reproducible independent of query batching and of the BLAS thread setting (tested: batch vs single bitwise; fresh process with a different OpenBLAS thread count bitwise). float64 BLAS accumulation of the same evidence agrees only within ≤ 1e-12. Bitwise claims hold on one IEEE-754 binary64 platform with correctly rounded sqrt/division; not tested across CPU architectures. — [THM-ours] exact_sum.py; [EMP-ours] tests/test_components.py::test_exact_predict_batch_invariant_and_matches_blas, ::test_fresh_process_load_bitwise
- [C-RESG-3] An evidence-id ledger (id → sha256 of the contribution, version, active flag) makes replay of an id a no-op, re-use of an id with different content an error, and retraction a tombstone that only `correct` (new version) can reopen; merging two states counts an overlapping id once only when one side retained its contribution, and otherwise refuses (MergeConflict) rather than double counting. — [CODE src/clr/components/evidence.py]; [EMP-ours] tests/test_components.py::test_replay_same_id_cannot_double_count, ::test_tombstone_and_correction_versions, ::test_merge_exact_associative_and_dedup
- [C-RESG-4] Case 1 of DIRECTIVE §13 can be certified WITHOUT the raw history: a gated family whose output is forced to +0.0 on a box, plus an exact min/max envelope of historical inputs (a mergeable, order-invariant semilattice state; retraction never shrinks it, so the certificate stays sound), discharges "zero on every historical input" as the checked implication envelope ⊆ box; zero cross-statistics are then exact (they equal an archive backfill bitwise, and old predictions inside the box are bitwise unchanged by the admission). With a window of recent raw rows and the envelope of EVICTED rows only, admission after the new structure has already been observed is still exact (window rows backfilled; equals full-archive backfill within 1e-10). — [THM-ours] src/clr/components/admission.py; [EMP-ours] tests/test_components.py::test_case1_certified_zero_is_exact_and_equals_backfill, ::test_window_case1_plus_backfill_equals_full_backfill
- [C-RESG-5] Solver study (float64, E-B1 dev episodes, E-A1-like κ up to 1e10 at n = 20,000, WTA and routed features): incremental QR and Potter square-root RLS reach ≤ 5.3e-13 relative W error at λ ≥ 1e-2 (innovation-form Woodbury ≤ 1.1e-11) and all three ≤ 5e-11 at λ = 1e-6; Cholesky on accumulated S and the W = P·B Woodbury form are 2-3 orders worse (≤ 2e-10 / 1e-9 at λ ≥ 1e-2; 1e-8 to 4e-8 at λ = 1e-6) but still within 1e-8 at λ ≥ 1e-2. Jacobi-PCG at rtol 1e-10 met its residual every time yet had relative W error up to 1.1e-3 (κ(A) = 2e8): a residual tolerance is not a W tolerance. Block-diagonal is exact only when the cross-covariance is zero (routed map: 2.9e-15, omitted norm 0; dense data: omitted 67-91 % of ‖S‖_F, error O(1)); truncated eigendecomposition, Nyström and Frequent Directions at d/4 memory have O(1) to 1.5e7 relative error and destroy late low-energy directions that every exact solver recovers (R2 1.000). — [EMP-ours] experiments/RES-G-SOLVERS, results/RES-G/solvers/SUMMARY.md
- [C-RESG-6] E-B7, history_mode "zero", dev seeds 0-2, independent evaluator: exact feature expansion is NOT sufficient for retention. Exact archive backfill of dense random features equals joint retraining (≤ 7.2e-12 relative on all final outputs) and still forgets phase 1 (mean forgetting 0.46-1.74 per seed; capacity interference of the exact joint optimum, RET-G Thm 3), while gated features admitted under a Case-1 certificate (zero on the box of evicted history; window rows backfilled exactly; no archive) keep phase 1 (0.00-0.04) at equal phase-2 expressivity (0.76 vs 0.75) and 22 % of backfill's persistent bytes (75 k vs 336 k). Uncertified zero-fill (1.96-1.99), ungated reservoir backfill (1.54-1.96), dense protected residual modules (1.85-1.96) and MLP + replay with 256 samples (1.38-1.94) forget more than exact backfill. Development results, n = 3; not sealed. — [EMP-ours] experiments/RES-G-EB7, results/RES-G/eb7/RESULTS_TABLES.md
- [C-RESG-7] Freezing a protected base at a checkpoint is only as good as the change detector: in E-B7 seed 0 the residual test flagged phase 2 but no candidate passed the dev gate, the next checkpoint absorbed phase-2-dragged weights, and the frozen base kept the damage (phase-1 forgetting 1.82, vs 0.00 on seeds 1-2), whereas an exact learner whose statistics are refit after the (later) admission fully recovered the same transient damage. Exact statistics buy RECOVERABILITY of transient interference; protection buys immutability of whatever state was frozen. — [EMP-ours] results/RES-G/eb7/analysis.json (zero-residual_gated, zero-certzero, seed 0)
- [C-RESG-8] Reservoir-estimated cross-statistics combined with the exact old block S_xx gave an indefinite expanded statistic on every admission attempt in E-B7 development runs (256 of ≈ 2,080 rows); lifting the Schur complement to ≥ λ made it solvable, after which the old-capability gate rejected every attempt; without the gate it committed and forgot more than exact backfill. — [EMP-ours] results/RES-G/eb7_tuning.json, results/RES-G/eb7/RESULTS_TABLES.md (approx, approx-ungated); consistent with X1 §6.2 and R2-NUM on X1 O5
- [C-RESG-9] A persisted W must also be persisted in a canonical memory LAYOUT: scipy's cho_solve returns Fortran-ordered arrays, and the same W values reloaded as C-ordered changed the last bits of BLAS predictions after a restart (routed memory, regression, 1.3e-15); making W C-contiguous before persisting restored bitwise restart equality. — [EMP-ours] tests/test_components.py::test_memories_persist_from_empty_and_respect_budget (found while writing it)
- [C-RESG-10] Component G probe, E-B12 over E-B2 (2,000 random key→class facts), all persistent bytes counted: a plain 16-bit LSH-signature hash map recalls clean stored keys at 0.96 and noisy queries at 0.61 using 22 KB; the exact routed block analytic memory (H1 design, canonical routing, persisted W) needs ~0.9 MB for 0.98 / 0.76 and reaches 0.64 sealed at 240 KB; kNN (float32 reservoir) reaches 0.79 at 256 KB and 1.00 at 516 KB; dense RF ridge 0.58 and MLP + replay 0.50 at 1 MB. The routed memory's capacity equals its feature count (effective rank 1,002 of D = 1,024 at 256 KB; 55 of 64 cells saturated). — [EMP-ours] experiments/RES-G-G, results/RES-G/g/RESULTS_TABLES.md (dev seeds 0-1)
- [C-RESG-11] On E-B12 over E-B4 (hidden recurring mechanisms) the routed analytic memory is the worst learned memory at every budget (fresh-sample R2 0.05 / −0.11 / −0.45 at 64 KB / 256 KB / 1 MB, worse with more cells) vs dense RF ridge 0.22 / 0.45 / 0.57 and MLP + replay 0.42 / 0.56 / 0.63; no memory generalised to novel compositions (all < 0). Sparse routing buys structural non-interference, not capacity per byte nor generalisation. — [EMP-ours] results/RES-G/g/RESULTS_TABLES.md; consistent with H1 E4 [EMP-ours, H1]
- [C-EA1B-1] THEORY check c08 (section B) reproduces exactly: unmodified script rerun gives character-identical INFO lines (5/5), and the regenerated data + c08 recursion reproduce all 10 recorded naiveRLS errors (float32 2.4e-2 … 23, float64 1.4e-6 … 7.7e-5). Its setting is λ = 1e-12, per-sample Sherman–Morrison, no symmetrisation, d = 12, N = 800. — [EMP-ours] results/E-A1b/RESULTS.md §R1, results/E-A1b/repro/c08_original_stdout.txt
- [C-EA1B-2] E-A1 reproduces exactly: all 84 rows of rlsinv_f32/f64 and ridge_f32/f64 are bit-identical to results/E-A1/rows_{0,1,2}.json; an independent implementation with the same operation order gives a bit-identical W to clr.analytic.RLSInverse (60/60 float32, 60/60 float64 rows). — [EMP-ours] results/E-A1b/RESULTS.md §R2, tables/R2_compare.csv
- [C-EA1B-3] The float32 instability of inverse-form (P = A⁻¹) RLS is driven primarily by λ relative to the per-sample energy, ρ = E‖z‖²/λ, not by the inverse form or by κ(A_n): λ carries 56 % of the sum of squares of log10 relW over a balanced 672-cell float32 factorial (7 data regimes incl. c08's and E-A1's, SM/W32/W256 × sym on/off × λ ∈ {1e-12,1e-6,1e-2,1} × n ∈ {1e3..2e5}, 3 seeds); in well-conditioned data with κ(A_n) unchanged by λ, relW(λ=1e-12)/relW(λ=1e-2) has median 1.3e4. Float32 P-form errors are ≤ ~1e-5 (median) for ρ ≤ 1e4 and large errors appear at ρ ≳ 1e6. — [EMP-ours] results/E-A1b/RESULTS.md (decision table E4, factor attribution, ρ-bin table)
- [C-EA1B-4] Loss of symmetry is the second, interacting factor: without re-symmetrisation, float32 P-form RLS fails (non-finite or relW ≥ 1e3, median over cells) at λ ≤ 1e-6; with re-symmetrisation it stays finite with median relW ≈ 1e-3 there; at λ ≥ 1e-2 symmetrisation changes the error by ≤ 0.6 decades (median). Sym main effect 17 %, sym × λ interaction 11 % of SS. Exception worth knowing: un-symmetrised 32-row block Woodbury failed in float32 on E-A1's relu-feature data even at λ = 1e-2 (ρ ≈ 2e3); symmetrised did not. — [EMP-ours] results/E-A1b/RESULTS.md (E2, λ × sym table, R2 bridge)
- [C-EA1B-5] Loss of positive definiteness accompanies every catastrophic float32 P-form failure (459/459 records had zᵀPz < 0 for some sample, λ_min(P) ≤ 0, or a non-finite state) but is not sufficient: 23 % of PD-violating records still ended with relW < 1e-3 (symmetrised P recovers from transient PD loss). It is a mediator of the λ mechanism, not an independent cause (pre-registered E3: inconclusive). — [EMP-ours] results/E-A1b/RESULTS.md (E3, Table D-float32)
- [C-EA1B-6] Inverse-form learning itself is not intrinsically unstable in float32: at λ ∈ {1e-2, 1} with symmetrisation, the float32 P-form is within 10× of (or better than) float32 information form (accumulate A, Cholesky) in 98 % of 168 cells; the square-root inverse form (Potter) was never catastrophic in float32 over all 336 records at n ≥ 1e3 (relW > 1e-2 in 3 %), including λ = 1e-12. — [EMP-ours] results/E-A1b/RESULTS.md (E1, ρ-bin table)
- [C-EA1B-7] Practical rule (CAM analytic heads): float32 inverse-form RLS is acceptable only with re-symmetrisation and λ/E‖z‖² ≳ 1e-4 (ρ ≲ 1e4); for small λ use float64, the square-root (Potter) form, or information form with Cholesky. Scope: d ≤ 64, n ≤ 2e5, innovation-form W update, P0 = I/λ. — [EMP-ours] results/E-A1b/RESULTS.md
- [C-RESF-1] On H3's own 100-task streams, the same seeds and the same configuration, projecting the raw gradient
  before the Adam moments AND the committed displacement ('both') was as exact as H3's committed-only projection
  ('disp'): maximum protected-probe relative deviation ≤ 2.3e-14 with 'both', against ≤ 9.1e-14 with 'disp'. It was
  more plastic for every learner that still had null space. Differences are both − disp, mean ± 95% t half-width,
  3 seeds:
  - nsp-probe-m2: just-trained accuracy +0.450 ± 0.058 on cig (0.07 → 0.52) and +0.452 ± 0.018 on perm
    (0.38 → 0.84); final ACC +0.078 ± 0.032 on cig and +0.130 ± 0.031 on perm;
  - kns-ridge-m2: final ACC +0.035 ± 0.026 on cig (0.891 → 0.926) and +0.020 ± 0.008 on perm (0.741 → 0.761);
    worst-task final accuracy on cig 0.38 → 0.66;
  - nsp-probe: final ACC +0.070 ± 0.008 on cig and +0.052 ± 0.029 on perm;
  - nsp-exact: unchanged (its nullity is exhausted by task 5-9).
  — [EMP-ours] results/RES-F/H3BOTH/SUMMARY.md, summary.json; H3 'disp' runs from proposals/H3/results/streams
  (BOUNDARIES setting, labelled boundary-aware).
- [C-RESF-2] The extra plasticity of 'both' comes with more off-probe forgetting. Mean maximum forgetting, disp → both:
  - cig: nsp-probe-m2 0.46 → 0.85, kns-ridge-m2 0.13 → 0.32;
  - perm: nsp-probe 0.31 → 0.47.
- [C-RESF-3] With 'both', kns-ridge-m2 reaches perm ACC 0.761 (per seed 0.769 / 0.770 / 0.744). That is level with
  R2-ROUTE's byte-matched reservoir replay, 0.756 (0.771 / 0.758 / 0.740): the paired difference is +0.005, three
  seeds, not significant. The R2-ROUTE result "replay at equal bytes beats kns-ridge-m2" therefore depends on H3's
  operator choice — [EMP-ours] results/RES-F/H3BOTH; reviews/R2/checks/R2-ROUTE_on_H3_replay12MB_s*.json.
- [C-RESF-4] Moment handling under exact projection (Q-IMPLN-1 / Q-B-2). Setting: class-incremental Gaussians,
  20 tasks, MLP 2×256, Adam, 10 anchors per task, 3 seeds. Final ACC / mean just-trained accuracy:
  - disp/reset 0.085 / 0.078; disp/carry 0.151 / 0.115;
  - both/reset 0.487 / 0.508; both/carry 0.528 / 0.427;
  - both/project-m (first moment projected at each constraint change, v kept) 0.269 / 0.246;
  - grad/reset, not validated: 0.157 / 0.280 with anchor drift 0.79 relative (Adam + gradient-only projection is
    not exact, H3 Prop A2);
  - grad + transactional validation: 380 rollbacks, ACC 0.050 (every leaking step rejected: learning stops);
  - unconstrained Adam: 0.139 / 0.924.
- [C-RESF-5] A transactional step that validates protected outputs and rolls back everything works as specified.
  The rollback covers weights, Adam m, v and t, the EMA copy, the torch RNG and the numpy RNG. It turns an inexact
  operator into an exact one only by refusing to learn: grad/txn above. The validator is a safety net, not a
  substitute for a correct operator — [EMP-ours] results/RES-F/MOMENTS; tests/test_protect.py::
  test_rollback_restores_moments_and_rng, test_grad_only_is_caught_by_validation.
- [C-RESF-6] Red team of a protected read path containing every DIRECTIVE §17 element, in two kernels: BLAS-free and
  BLAS. Mutations covered 15 value/config classes × 30 trials each, dependency version, code file, batch protocol,
  caller batch sizes, thread count in process and in a fresh process, numpy dispatch AVX-512 → AVX2 in a fresh
  process, four serialised-state attack classes × 12 each, and python -O with a tampered config. Results for the
  full closure manifest with its out-of-band lineage ledger:
  - 0 silent outcomes in any class;
  - every closure change was refused, or explicitly downgraded to tolerance (environment changes, after a passing
    probe check);
  - caller batch sizes 1 / 7 / 64 gave bitwise-identical outputs under the pinned fixed-shape protocol.
- [C-RESF-7] In-file checksums do not stop a consistent forger. A forger who changes a value AND re-seals the
  manifest and reference outputs inside the file was served silently in 16 of 24 trials; the other 8 were rounding-
  or argmax-masked. With the out-of-band lineage ledger, 24/24 were refused. Integrity of a protected state needs a
  digest held outside the state file — [EMP-ours] results/RES-F/INTEGRITY/SUMMARY.md.
- [C-RESF-8] numpy SIMD dispatch AVX-512 → AVX2 (`NPY_DISABLE_CPU_FEATURES="X86_V4 AVX512_ICL AVX512_SPR"`) changed
  output bits of the protected read path in a fresh process. The softmax uses np.exp. The guard detected the
  environment change and served at the explicit "tolerance" level in 8/8 trials; it never claimed bitwise.
  Two threads changed no bits:
  - BLAS-free kernel: thread pools are declared irrelevant; served bitwise.
  - BLAS kernel: downgraded to tolerance with bitwise-equal outputs.
- [C-RESF-9] Which libraries happen to be loaded in a process is not part of a kernel's closure. In the
  coordinator's pytest-xdist run, scipy's OpenBLAS pool was loaded in the test worker (via scipy.linalg) but not in
  the fresh child. An environment fingerprint over ALL thread pools therefore downgraded a bitwise-identical fresh-
  process result to "tolerance". That is a false downgrade, never a silent pass. It is fixed by scoping
  environment items to the kernel's declared dependencies, by shared-library path. clr.verify.numerical_env has the
  same property for any caller that compares whole fingerprints — [EMP-ours] reproduction in
  src/clr/routing/PROGRESS.md; [CODE src/clr/protect/guard.py `_env`].
- [C-RESF-10] Exact protection of finite samples did not retain the capability. In every protected learner the
  protected split's score never moved (F = 0; evaluator-recomputed integrity: anchor banks unchanged at every check).
  The final protected − fresh-sample (sealed) gap, mean over seeds:
  - projected Adam 'both': 0.07;
  - both + closed-form admissible head: 0.76;
  - the same + silent growth: 1.19;
  - frozen random trunk + closed-form head: 0.92.
- [C-RESF-11] Answer to the brief's question: a closed-form admissible step on the head plus projected steps below
  does NOT beat projected Adam ('both'). Two things limit both of them:
  - Acquisition: early on, both acquire new tasks equally well (sealed 0.88 and 0.90 in the first third of the
    tasks). Both collapse once the 16-anchors-per-task budget exhausts the 257-dimensional sites (H3 A4): −1.00 and
    −0.80 in the last third.
  - Retention: the minimum-norm admissible update fits each segment exactly (protected R² ≈ 1.0) but moves fresh
    inputs of old tasks. That is the THEORY-R2 §7.5 leverage effect, here 0.63 forgetting against 0.027.
- [C-RESF-12] On E-B5 'history' (3 regimes, same input law, conflicting mechanisms, the regime inferable only from
  the 4 action–outcome pairs carried by each query) a contextual Bayesian router reached final sealed R² 0.982 ±
  0.019. The routers involved:
  - the contextual Bayesian router: sticky HMM over NIG modules plus a "new" state, fixed-lag smoothed assignment,
    p(k | window) ∝ p(window | k) p(k);
  - the diagnostic ORACLE, for reference: 0.984 ± 0.014.
- [C-RESF-13] RI bounds checked empirically:
  - Leak detector (RI §6.3): for all 10 honest routers, P0(err) + P1(err) was 0.985–1.012 (3 seeds each, 2,000 test
    episodes), with 0/30 flagged. The ORACLE scored 0.031 and was flagged in 3/3.
  - E5-indistinguishable: no honest router exceeded the Bayes predictor of the public observation; learner − Bayes
    ≤ 0 within CI. The ORACLE was +0.90 above it.
  - E-B6 silent switches: the Bayesian router recovered from a recurrence in 16 samples, exactly the first 16-sample
    event. Every history-based router must misroute that event (Thm R1 at event granularity).
- [C-RESF-14] Compositional per-channel routing pays off only under sparse mechanism shifts.
  - E-B6 sparse: prequential MSE 0.038 against 0.043 for the joint Bayesian router, lower in 3/3 seeds; oracle 0.035.
  - E-B6 full shift: 0.065 against 0.058, worse in 3/3.
  - Recurring-old-regime R² on E-B6 recurrences (§11 F): 0.973 Bayesian, 0.979 oracle; global 0.135.
- [C-RESF-15] Several §16 routers have failure modes on these benchmarks.
  - Versioned routers: immutable parents, copy-on-write children, a parent retired when the visit's evidence merges.
    They kept old versions intact but fragmented: 17 versions for 3 regimes on E5-history and 124 on
    E5-indistinguishable. False novelty on recurrence was 0.35.
  - The protected router kept 100% of its protected routing decisions, enforced by log-prior offsets on intruding
    modules. The offsets cost query accuracy on the noisy-cue level: R² 0.63 against 0.79 for the Bayesian router.
  - The learned history-conditioned router relied on stream evidence during training. It failed on independent cue
    queries (R² −0.30) and was unstable on E5-history (0.32 ± 2.8).
  - The prediction-error router over-spawned (up to 32 modules for 3 regimes).
- [C-RESF-16] Unknown-context detection: the setup withheld regime 2 of E5-history from training.
  - P(new | query window) separated withheld-regime queries from known ones with AUROC 1.000 for every Bayesian-family
    router. P(new) was 0.98 on novel queries and 0.002 on known ones.
  - The uncertainty-aware router output UNKNOWN on 99.0% of novel queries and on 0.1% of known queries.
  - x-only and prediction-error routers have no novelty signal: AUROC 0.5.
- [C-RESF-17] Single-example vs mixed-context batch predictions of all routers differed by ≤ 5e-15 and were not
  bitwise identical (BLAS blocking). Under clr.evalx no batch-dependence flag fired, at tolerance 1e-10 relative.
  Bitwise batch invariance needs the fixed-shape evaluation protocol of clr.protect.guard (C-RESF-6) — [EMP-ours]
  results/RES-F/ROUTE-EVALX/ANALYSIS.md.
- [C-ADVFAIR-1] Both Round-3 freezes verify: sha256(reviews/R3/SYN-VCEN/PREDICTIONS_FROZEN.md) = 99eeaa6b…c2d2 and
  sha256(reviews/R3/SYN-SIMPLE/PREREG_FROZEN_DESIGN.md) = aa2fd748…8738, equal to the git HEAD blobs; VCEN DESIGN §5 and
  REX DESIGN §1–§7 differ from the frozen copies only by formatting. Each frozen file entered git in the same commit as
  its post-freeze checks, so git provides no independent pre-data timestamp; ordering rests on mtimes and PROGRESS logs
  — [EMP-ours] reviews/R4/checks/ADV-FAIR_on_{VCEN,REX}_prereg.{py,out}
- [C-ADVFAIR-2] Every dev number in REX DESIGN §8.1 re-derives from the 94 raw check-B files, except two label slips
  (P4b "novel 0.082" is novel_comp_mean 0.082 ± 0.876; P9a "0.345" is the DEV novel pool, pooled 0.315) — [EMP-ours]
  reviews/R4/checks/ADV-FAIR_on_REX_devnumbers.{py,out}
- [C-ADVFAIR-3] REX's check A was not byte-matched (REX 1.93× replay's bytes on cls, 1.65× on comp). With replay's
  buffer enlarged to REX's bytes, on comp REX − replay = final −0.017 ± 0.031, just-trained −0.183 ± 0.116, min task
  −0.105 ± 0.077, mean forgetting −0.026 ± 0.020 (0.007 vs 0.033). The forgetting advantage survives byte matching; the
  "matches replay's final" claim (C-SYNSIMPLE-3, C-SYNSIMPLE-10 "at equal persistent bytes") does not — [EMP-ours,
  sanity seeds 0–2] reviews/R4/checks/ADV-FAIR_on_REX_accounting.out §A
- [C-ADVFAIR-4] REX's check-B prototype holds 1.37–1.77× the bytes its §3 formula reports (dense Λ, unpacked A,
  int64 stratum / event-index arrays, fp64 REX-C retraction window), while replay is charged its measured allocation.
  The irreducible uncounted state is small (≥ 6 KB REX-C window as raw rows, event indices, CUSUM state) — [EMP-ours]
  reviews/R4/checks/ADV-FAIR_on_REX_accounting.out §B
- [C-ADVFAIR-5] At B* = 1 MiB the byte budget binds on only 2 of 8 calib families (E-B8 h1000, E-B9): on E-B1, E-B3,
  E-B4, E-B5 history, E-B6 and E-B7 both REX's archive and replay's buffer hold the whole stream, so "byte-matched"
  comparisons there compare training procedures, not memory efficiency — [EMP-ours] same file §B
- [C-ADVFAIR-6] REX's reported train_flops (encoder steps only) are 0.29–0.30× replay's, but measured CPU of its training
  loop is 0.95× (E-B4) and 1.90× (E-B8 h1000) replay's; its pre-registered compute-matching trigger (> 1.5×) cannot
  fire as instrumented — [EMP-ours] same file §C
- [C-ADVFAIR-7] REX's frozen spec contradicts itself: V (arrival ≡ 0 mod 5) is "never used in gradient steps" (§1.1, G3
  premise) but §1.3 step 4 trains on all incoming rows; measured 512/512 (E-B4) and 6,400/6,400 (E-B8 h1000) V rows
  were in a gradient step. Holding V out changes E-B8 commit counts (16/18/20 → 20/19/22) but finals by ≤ 0.012
  — [EMP-ours] same file §D
- [C-ADVFAIR-8] On E-B6 a byte-matched discounted RF ridge (D 352, γ 0.995 tuned on seed 100 among 8 configs) reaches
  current-regime final 0.976 ± 0.030 (REX-C 0.970 ± 0.023), same-regime old phases 0.975 ± 0.036, sparse final
  0.978 ± 0.010, with savings −0.62 ± 1.16 (REX-C 0.740 ± 0.142). Current-regime accuracy does not separate
  versioned learners from discounting; recurrence savings does — [EMP-ours] reviews/R4/checks/ADV-FAIR_on_REX_discount_eb6.out
- [C-ADVFAIR-9] VCEN's declared arm uses generator structure beyond the x_layout strings: the bilinear family
  φ(x) ⊗ [e, 1] is the exact form of the E-B3/E-B8 targets (f = eᵀP g(x)); E-B4's slot map; E-B9's per-variable code
  split. Static exact ridges given only that structure (no versions, routing or NIG; one λ from 3) reach on E-B8 h1000
  final 0.925 ± 0.034, acq_new_mech 0.727, acq_novel 0.896 (P8.1 thresholds 0.90 / 0.60 / 0.90; 9.85 MB) and on E-B4
  novel_comp 0.617 ± 0.112 at 267 KB (P4.1 threshold 0.55; B-RF 0.069), but NOT P3.1 on E-B3 (fresh 0.892, novel
  0.600 vs 0.93 / 0.75) — [EMP-ours] reviews/R4/checks/ADV-FAIR_on_VCEN_declared_static.out
- [C-ADVFAIR-10] VCEN's E-B12 feasibility numbers (D_j ≤ 20 / 52 / 113 / 234 at 64 KB … 4 MB) count only version
  statistics; with the pending windows and stream filters of its own §3.2 formula (73,728 B on E-B4) they become
  0 / 40 / 105 / 227, so V1-declared is infeasible at 64 KB and P12.1's 64 KB clause is untestable as configured
  — [THM-ours, arithmetic] reviews/R4/checks/ADV-FAIR_on_VCEN_bytes.{py,out}
- [C-ADVCAM-1] VMWM's §7 CAM path tests VMWM where S1-S3 hold by construction: REHAB-A's decision world is a
  clr.worlds WorldFamily with 4 typed state variables, 2-d actions and sparse parents, exposes the family label in
  begin_episode and hands the goal as a typed (variable, threshold, direction) vector — [CODE
  cam_rehab/common/camrehab/envs.py:23-26, 59, 88-89, 115] (review reviews/R4/ADV-CAM_on_VMWM.md O1)
- [C-ADVCAM-2] CAM Live's typed data are Quantity(name, value, kind) records with free-form dotted metric keys, mostly
  COUNT/BINARY (also censored TIME_TO_EVENT and CATEGORICAL), emitted only by the tool call that reads them, with
  UNTRUSTED provenance by default; only VerifiedOutcome / verifier-measured OutcomeObservation are signed; actions are
  text ActionSpecs — [CODE cam_live/src/cam_live/contracts.py:98-104, 197-212, 241-249, 390-400, 498-511;
  agent.py:362-405; harness/discord.py:1235-1330 @c8db8c48a]
- [C-ADVCAM-3] On a stationary zero-inflated count stream (p_A = 0.05, exogenous actions, 3,000 steps) SYN-MECH's
  VMWM change-core prototype stays at 1 version with 0 spawns / switches / drift episodes in 5/5 seeds and estimates the
  action effect without bias (0.0097-0.0123 vs 0.0115) — [EMP-ours: ADV-CAM,
  reviews/R4/checks/ADV-CAM_on_VMWM_rare_counts.py/.json]
- [C-ADVCAM-4] The same prototype enters a false drift episode during a stretch of exactly-zero outcomes (CAM's live
  regime) at t = 434 in 5/5 seeds, suspending commits for ~1,600 steps; when an action then starts working (p = 0.10)
  its predicted effect needs 540-777 steps to reach half the truth (1/5 seeds never within 1,000 steps, with 3
  versions and 62 switches), against 15-178 for RLS with forgetting 0.98; cumulative least squares never reaches it
  within 1,000 steps — [EMP-ours: ADV-CAM, same files]
- [C-ADVCAM-5] VMWM per observed transition at CAM-like sizes (measured primitives, 1 thread): REHAB-A world (J = 4,
  F = 37) 1.8-3.5 ms and 0.3-1.2 MB; ~30 typed CAM quantities with a frozen 16-d action code (F = 51) 19-38 ms and
  4-17 MB; the same with raw 768-d action embeddings (F = 801) 76-204 s and 0.9-3.9 GB; 768 latent b coordinates
  ~2-5·10^6 ms and 22-99 GB — [EMP-ours: ADV-CAM timings; THM-ours arithmetic for bytes from SYN-MECH DESIGN §3;
  reviews/R4/checks/ADV-CAM_on_VMWM_cost.py/.json]
- [C-ADVCAM-6] VMWM's dithering (§1.9), identification bonus (§1.10) and full-authority `mech` scorer (§7.3) change
  executed actions; in CAM Live learned values act only through LCL's tilt with alpha from betting tests and
  exploration only through bounded probe/experiment channels with exact logged propensities, which also supply the
  importance weights VMWM's S4 lacks under CAM's LLM policy — [CODE cam_live/src/cam_live/predict/lcl.py:35-56,
  103-104 @c8db8c48a] (review O3)
- [C-ADVCAM-7] CAM Live's pinned source contains a CAM-contract controlled world (LabWorld) with typed count
  quantities, 1 h-3 day outcome delays, a delayed dependency, a noisy TV, an optional mechanism change and a signing
  verifier — a CAM-native test bed for mechanism-world-model assumptions — [CODE
  cam_live/src/cam_live/diagnostics/world.py:1-60, 100-122, 155-174, 325-371 @c8db8c48a]
- [C-ADVCAM-8] On a CAM-like stream of binary verified outcomes (batches of 8, p = 0.03 background), SYN-WILD's own
  CRISP-0b (banded, ReLU-RF 512) and CRISP-0c (sealed, affine) freeze the global block when the first certified batch
  is all zeros: every band term vanishes (rms y = 0, sigma_k^2 at its 1e-12 floor, std y = 0), so eps_k ~ 1e-6 and every
  later batch is pinned; a new working action (p = 0.6) is learned in 2/6 CRISP runs (final p-hat <= 0.20 otherwise)
  vs 3/3 for pooled ridge W0 and 3/3 for forgetting ridge — [EMP-ours: ADV-CAM,
  reviews/R4/checks/ADV-CAM_on_CRISP_cam_stream.py, runs R1_*; CODE reviews/R3/SYN-WILD/checks/crisp0b.py:42, 54-66,
  236; crisp0.py:249-253]
- [C-ADVCAM-9] When the onset happens inside established regions (the working action was tried and failed earlier),
  its successes are CRISP conflict points (|1 - 0.03| > 4 sigma_k) and CRISP-0b / CRISP-0c learn it in 0/6 runs
  (final p-hat <= 0.10, 28-472 conflict points, pinned or anchored in every phase-2 batch), while forgetting ridge does in
  3/3 (13-36 batches) and pooled ridge ranks it first in 3/3 — [EMP-ours: ADV-CAM, runs R2_*]
- [C-ADVCAM-10] CRISP §7.1 puts region boxes in a d_p = 8-16 projection of (b, e_a, e_g) while the head is linear in
  phi_v in R^128; f is then not a function of the box coordinates, so only the sampled grade (G3: "only a monitor")
  exists and its audit points must be stored real inputs (contradicting G6) — [THM-ours, elementary; review
  reviews/R4/ADV-CAM_on_CRISP.md O2]
- [C-ADVCAM-11] CRISP-0/0b's dense evidence layout at CAM sizes (phi_v 128-d, local blocks 129, measured Cholesky
  0.44 s at D = 2,048 and 2.06 s at D = 4,096, 1 thread): 100 local blocks -> D = 13,028 -> ~225 s per quiet batch
  and ~1,400 s per interference batch; goal(768) (x) phi_v -> D = 98,304 -> ~38-46 GB of evidence before any growth;
  explicit excluded-box specs 1.2-18 GB at 10^4 shifts — [EMP-ours: ADV-CAM timings, THM-ours arithmetic;
  reviews/R4/checks/ADV-CAM_on_CRISP_cost.py/.json]
- [C-ADVCAM-12] CAM Live's FastBeliefState is outcome-kind aware (GLM updates for binary, count and censored
  time-to-event outcomes); a Gaussian analytic head (CRISP's CrispHead, VMWM's templates, REHAB-B's NIG head) replacing
  it is a likelihood downgrade for those kinds — [CODE cam_live/src/cam_live/nn/fast.py:704-713, 924-945 @c8db8c48a]
- [C-ADVCAM-13] Under a labelling fault on an established binary capability (truth 0.60, labels flipped to 0 with
  probability rising 0 -> 1), CRISP-0b (RF) followed the corrupted labels exactly as pooled ridge did where it had
  acquired the capability (0.48 -> 0.39, 0.42 -> 0.37; 0-3 certificate violations; seed 1 trace identical to W0), and
  "held" only where it had never acquired it (p-hat 0.02-0.22) — [EMP-ours: ADV-CAM, runs R3_*]
- [C-ADVMATH-1] VCEN's frozen predictions verify: sha256(PREDICTIONS_FROZEN.md) = 99eeaa6b…c2d2 equals the recorded value,
  DESIGN.md §5 equals the frozen copy except one separator line, and the agent transcript orders freeze (23:03:22 UTC)
  before the first check (23:05:14). VMWM has no frozen copy or hash; its transcript shows §5 written (22:59:23) before
  the check code (23:04:04) and §5 unchanged since, but the G9 guarantee text was edited after the check without being
  listed as an amendment — [EMP-ours] reviews/R4/checks/ADV-MATH_freeze_audit.md
- [C-ADVMATH-2] VCEN's routability rule (R-a) "D_B ≥ log(1/ε_r) ⇒ misrouting ≤ ε_r" holds only for equal priors and a
  correctly specified cue model. At D_B = log 5 (Gaussian, exact): misrouting of a version with prior 0.01 is 0.30
  (0.55 at 0.001). A Gaussian (NIW) cue model of the mixture 0.9·N(0, 0.05²) + 0.1·N(10, 0.05²) vs N(0, 0.05²) is
  certified (plug-in D_B 1.73; true 0.053) and misroutes 89.7%. Plug-in D_B from a 32-64-sample window certifies
  72-80% of IDENTICAL cue laws at d_c = 21-32 — [EMP-ours] ADV-MATH_on_VCEN_checks C2
- [C-ADVMATH-3] VCEN (R-b) is implied by its own spawn test when the segment length is in samples (implied D_B
  0.625/b vs threshold 0.251/b, equal-variance Gaussians) and needs a ≥ 1.42 σ per-sample shift when read in events;
  either way it does not constrain admission as intended — [THM-ours, arithmetic] ADV-MATH_on_VCEN_checks C3
- [C-ADVMATH-4] Pooling an unroutable conflict into one sufficient statistic is irreversible without raw rows: after a
  distinguishing cue appears, pooled MSE 3.98 (= target variance) vs 0.019 for regime-versioned statistics (y = ±2x).
  "Do not version what you cannot route" trades recoverability (TX 2.8) for fewer versions; it is a design rule, not a
  corollary of RI — [EMP-ours] C6
- [C-ADVMATH-5] With estimated NIW cue models, two versions with identical cue laws do not give posterior = prior:
  d_c = 21, n = 200 per version → 22% of queries at posterior ≥ 0.9 on an arbitrary version (excess squared risk
  0.087·gap²); vanishes only as n/d_c grows — [EMP-ours] C4
- [C-ADVMATH-6] Float64 softmax margin certificates: old mixture weights change bits at a 36.70-nat gap when the new term
  is summed last with normaliser in [1, 2) (threshold 53 ln 2 = 36.737); with the new term at an arbitrary summation
  position bits change in 21% of cases at 37 nats and 0.9% at 40; with an exactly rounded normaliser (fsum) in 0.37% even
  at 50 nats. Only exact zeros or "summed last, gap > 53 ln 2" certify bitwise invariance — [EMP-ours] C1
- [C-ADVMATH-7] An axis-aligned HistoryEnvelope box certifies new regions only in box-like geometry (E-B7: 0% of new
  inputs inside). For Gaussian history (N = 10⁴, d = 2-32), 63-81% of inputs beyond the history's 99th-percentile radius
  lie inside the box; one outlier per coordinate puts 100% inside — [EMP-ours] C5
- [C-ADVMATH-8] numpy 2.5.4 `exp` and CPython libm `exp` disagree bitwise on 4.7% of arguments in [−40, 0] on this host
  (`log` 88 / 200,000; `cos` 0): bitwise claims "on any IEEE-754 platform" do not extend to computations with
  transcendental functions unless the implementation is pinned — [EMP-ours] C7
- [C-ADVMATH-9] NIG type-II-ML prior selection on noise-free realisable data does not go to the grid floor by itself:
  the selected λ scales with the noise prior b0 (3.2e-3·b0 down to the floor), and a low-energy coefficient is 95% wrong
  at b0 = 1 vs 5e-7 at b0 ≤ 1e-9 — [THM-ours + EMP-ours] C9
- [C-ADVMATH-10] VMWM's G3 squared-loss bound omits the cross term: it fails on 27% of random scalar instances (ratio up
  to 2); factor 2 or the convexity form Σ_v p_v‖μ_v − μ*‖² holds — [THM-ours + EMP-ours] ADV-MATH_on_VMWM_checks V1
- [C-ADVMATH-11] VMWM G4: a candidate statistic that includes the observations that triggered its start violates
  Ville's bound (truth = null, c = 4: 0.095 with one trigger and 0.40 with "two of three" vs e^{-4} = 0.018; predictable
  start 0.007); the tempered log-mean-exp statistic exceeds the proof's by up to (1 − η) log 3 — [EMP-ours] V3, V3b
- [C-ADVMATH-12] The 2·TV(joint law of regime and history) routing bound is vacuous at realistic horizons (10% noise-sd
  misfit: TV 0.97 at 1,000 steps while the true excess is 0); and η-tempered filtering raises misrouting by 18-54%
  relative on a correctly specified sticky HMM at η = 0.5 — [EMP-ours] V2
- [C-ADVMATH-13] Under S4 the full-history belief conditional is policy-invariant (planner NMSE 0.120 for three
  behaviour policies); a behaviour policy that sees the hidden cause biases every history-based fit (action coefficient
  0.69, Markov 0.29, true 1.0); 10% perturbation dithering N(0, 0.2²) leaves the dithered rows confounded (0.78), IV
  on the logged perturbation (1.001) or replacement dithering (1.000) recovers the effect — [EMP-ours] V6
- [C-ADVMATH-14] VMWM sealing (idle ≥ 2,000 steps) never triggers on E-B6 (longest idle gap 1,920 samples in calib/
  sparse, 1,280 in long); G5's bound is vacuous for n_v ≤ 300 at F = 37, W_max = 150 — [EMP-ours / arithmetic] V5, V7
- [C-ADVMATH-15] VMWM's change core (SYN-MECH's prototype, its well-specified null world) spawns a false mechanism
  version after 4-6 consecutive frozen or zeroed observations (2/3 seeds at k = 5, 3/3 at k ≥ 10) and after 17-20
  offset observations (+20 noise sd); 0/9 at k ≤ 3. Bounded influence per observation (G9) does not cover bursts, and
  the widened null has no stuck/offset-sensor hypothesis — [EMP-ours] reviews/R4/checks/ADV-MATH_on_VMWM_burst.*
- [C-RESE-1] Label-free mechanism versioning (clr.mech.MechLearner) with robust scoring — predictive dof capped at 4,
  change DETECTION on per-row log-LR capped at 4 nats (supermartingale-preserving clip = repeated evidence) and the
  CHOICE among explanations on unclipped evidence, plus a §15 step-1 reliability test — made at most 0.33 false
  spawns per 3000-row run (mean over 3 seeds) in each of 6 no-change scenarios (Gaussian noise at and above the prior
  scale, Student-t(3), Student-t(2.5), heteroscedastic, rough misspecified mechanism); the same code without
  robustness made 2.5 and X3's VFML prototype (end-to-end, published hyper-parameters) 10.2 spawns per run under
  heavy tails, X3 up to 20 under Gaussian noise 4x its tuned prior — [EMP-ours] experiments/RES-E-CAL,
  results/RES-E/CAL (TABLES.md §CAL)
- [C-RESE-2] A noise-scale jump (sd x10 on one output, mechanism unchanged) was classified as an observation-
  reliability event with no version allocated in 3/3 seeds (X3: 3.3 spawns/run); a linear drift between two
  mechanisms produced revisions inside ONE lineage per output in 3/3 seeds (no-robustness variant: 4.3 spawns, 5.7
  lineages; X3: 6.3 spawns); abrupt A->B->A changes were detected in a median 13.3 rows and A was re-activated (no
  duplicate) in 3/3 seeds — [EMP-ours] RES-E-CAL
- [C-RESE-3] Design lesson (tuning seed 100, then confirmed on dev seeds): when per-row evidence is clipped, every
  alternative to a wrong active version saturates the cap, so the clipped score cannot CHOOSE between "new version"
  and "re-use version k"; choosing on clipped scores produced systematic incorrect reuse on E-B4 (purity 0.80, ARI
  0.68 on tuning seed 100), choosing on unclipped evidence after a clipped detection gave purity 1.000 / ARI 0.999 on
  dev seeds; and comparing a noise-scale explanation with a mechanism change must also use unclipped evidence —
  [EMP-ours] tuning record src/clr/mech/PROGRESS.md; dev results RES-E-EB4, RES-E-EB6
- [C-RESE-4] On E-B6 (A->B->C->A->B silent switches; also sparse shifts, 12 phases, heavy-tailed training noise, noisy
  cue) the label-free learner allocated exactly the true number of (output, mechanism) versions in 15/15 runs
  (purity >= 0.999, zero duplicates / incorrect reuse / false discoveries; all 152 silent changes detected within 32
  rows, median 16 = one event) and had the lowest end-to-end prequential MSE (calib 0.067 vs X3 0.195, discounted ridge 0.148, MLP+replay
  0.326, cumulative ridge 0.691; privileged per-regime ridge 0.038) — [EMP-ours] RES-E-EB6
- [C-RESE-5] "Savings" (1 - first-window error after a recurrence / first-window error at first appearance) is a
  misleading recurrence metric across learners: X3 has higher savings than the mechanism learner on E-B6 (0.56 vs
  0.28) only because it learns new regimes more slowly; its absolute first-window error on recurrences is higher
  (0.299 vs 0.191) — [EMP-ours] RES-E-EB6
- [C-RESE-6] On E-B4 (K hidden mechanisms composed across tasks and slots, identities never shown), the learner told
  only the PUBLIC typed layout (slot inputs x_j, cue_j) allocated exactly K versions in 3/3 seeds (K = 6; 10.3 for
  K = 10 in the 200-task preset), purity 1.000, and reached 0.892 / 0.900 / 0.879 R^2 on trained assignments / novel
  compositions / novel slots vs the public-information Bayes predictor 0.943 / 0.951 / 0.947 and vs 0.58-0.62 /
  0.09-0.11 / -0.25..-0.29 for cumulative ridge and MLP+replay; X3 end-to-end fragmented into 128 versions and
  scored < 0. Without the typed layout the learner still discovered which cue belongs to which output, but could not
  transfer a mechanism to a new slot (novel-slot 0.085) — [EMP-ours] RES-E-EB4
- [C-RESE-7] Discovery is not routing: on E-B4 no_cue the learner recovered all K = 6 mechanisms with purity ~1.0 yet
  scored -0.645 on trained assignments (Bayes prior mixture -0.039), because with no per-query evidence it predicts
  with the currently active version (optimal for the next stream sample, E-B6) — the query-time prior over versions
  is a modelling choice the data cannot settle (ROUTING_IMPOSSIBILITY Thm R1) — [EMP-ours] RES-E-EB4
- [C-RESE-8] E-B10 offline proxy, levels reported separately (final R^2 over trained variants, 3 seeds): L1 (privileged:
  declared parents + ids) labelled upper bound 0.934, label-free mech 0.876, MLP+replay 0.891, cumulative ridge 0.856;
  L2 (declared parents, identity only from history) mech 0.569 vs 0.368 / 0.293 (ridge / replay), 25.7 versions for
  25.7 true (variable, mechanism) pairs, ARI 0.985; L3 (unknown parents, exact codes) mech 0.782 BELOW 0.854 / 0.869;
  L4 (noisy codes, hidden confounders) mech 0.612 vs 0.552 / 0.580; L5 (delay, noise, no context, sparse shifts) mech
  0.644 vs 0.549 / 0.498; X3 end-to-end 0.19-0.43 at every level — [EMP-ours] RES-E-EB10 (TABLES.md, REPORT.md §2)
- [C-RESE-9] The E-B10 L3 deficit is a context-ASSOCIATION failure of this learner: it picked the correct context
  chunk for only 0.28 of (variable, run) pairs at L3 (0.44 at L4; E-B9 0.61 with noisy codes, 0.28 with exact codes)
  although an evaluator-side check shows the training pool identifies the true chunk uniquely for 11/18 E-B10 L3
  variables and 18/18 E-B9 variables (results/RES-E/ctx_identifiability.json) — so it is mainly algorithmic
  (over-segmented versions make every chunk look version-constant; exact codes + variance floor make the test pick
  arbitrarily), not a data limit — [EMP-ours] RES-E-EB10, RES-E-EB9
- [C-RESE-10] Learned parent sets vs true parents (E-B10): precision of all learned edges >= 0.93 at every level; edges
  LABELLED causal under A1-A6 + checks C1-C4 (clr.mech.identify) had precision >= 0.985 at every level while their
  recall fell from 0.88 (L1) to 0.42 (L5) as the residual-independence check flagged hidden confounding / delayed
  effects — i.e. the labelling is conservative, not a proof of causal identification — [EMP-ours] RES-E-EB10
- [C-RESE-11] E-B9 (novel compositions, sealed evaluation worlds; noisy codes): zero-shot novel_sealed R^2 mech 0.524
  (per seed 0.345 / 0.682 / 0.546) vs cumulative ridge 0.227, MLP+replay 0.293, X3 end-to-end 0.320, privileged
  oracle-factored 0.969; trained variants mech 0.672 < ridge 0.742 < MLP 0.800. Few-shot (2 public adaptation
  events): cumulative mech copy 0.756 vs fresh mech 0.842 (negative transfer with context); WITHOUT context the
  cumulative copy reached 0.951 after one 20-row event vs 0.825 fresh and 0.361 for cumulative ridge (positive transfer
  by re-activating stored versions) — [EMP-ours] RES-E-EB9
- [C-RESE-12] Interactive E-B10 (seed 0 only, 8 tasks per level, identical CEM budget pop 80 x horizon 8 x iters 3),
  normalised final return mech / ridge WM / MLP+replay WM: L1 0.812 / 0.704 / 0.660; L2 0.727 / 0.241 / 0.247; L3
  0.628 / 0.664 / 0.757; L4 0.680 / 0.823 / 0.990; L5 -0.173 / 0.050 / 0.377 (random -0.144). The label-free library
  helps where the variant is identifiable only from the agent's own action-outcome evidence (L2) and loses where a
  fixed per-task context vector lets a monolithic model condition on the task (L3-L4); at L5 (delayed actions,
  non-Markov [o, a]) its online identification fails — [EMP-ours, 1 seed] RES-E-EB10 control
- [C-RESE-13] Under the independent evaluator clr.evalx (task_free, separate learner process, canaries, mixed and
  single-sample queries) the E-B4 mechanism learner reproduced the in-process final scores to 1.1e-16, raised no
  leakage/canary/audit flag, and a save -> SIGKILL -> fresh process -> load cycle was bitwise exact on 4240 outputs;
  the evaluator flagged plasticity_below_fresh and forgetting_above_L3 — [EMP-ours] RES-E-EVALX,
  results/RES-E/EVALX/crosscheck_summary.json
- [C-ADVEMP-1] REX's commit gate (exact weighted-ridge LOO on the archive validation slice, accept iff the mean does not rise and no one of 8 equal-count arrival bins worsens by > 10%) agreed with the sign of the true fresh-sample change of the deployed function in only 0.21-0.92 of commit attempts (≤ 0.5 in 11 of 18 configurations; 54 runs × 16 attempts, synthetic d = 8 worlds, archive M = 96-12,800); with the archive holding every row (n/M = 1) 11/12 and 13/13 rejections were caused by the bin rule alone and 92-100% of rejected candidates would have raised fresh R²; "the gate keeps the better of v and v+1" is false as a decision property — [EMP-ours] reviews/R4/checks/ADV-EMP_on_REX_gate.py, ADV-EMP_out/gate_*.json, SUMMARY.md
- [C-ADVEMP-2] REX's gate compares exact stream statistics (weight 1 per row) with a candidate readout rebuilt from M archived rows at HT weight n/M; at n/M = 133 (M = 96, 12,800 rows) 2/3 seeds never committed a trained encoder (final R² 0.50-0.55 vs 0.80 for the same encoder read out over the full stream), and in a two-capability stream with an early capability of its own function the gated learner ended below its own frozen v0 readout on that capability in 3/3 seeds (−0.13 → −0.92, −1.10 → −2.30, 0.29 → 0.22), one accepted commit cutting it 0.44 → 0.14 while every arrival bin of the 19-row validation slice improved — [EMP-ours] ADV-EMP_out/gate_early_x_M96_*.json
- [C-ADVEMP-3] REX-C's local-vs-cumulative CUSUM spawns on conflict-free stationary BENCH streams at the FIRST event of a new task (48/48 spawns): E-B3 calib 4/6 fresh dev seeds (cost −0.12 ± 0.11 final dev-anchor mean vs REX-0, worst −0.26), E-B3 n_train = 128 6/6 seeds with 2-4 spawns (cost −1.02 ± 0.56), E-B3 freq 3.0 5/6, E-B8 h100 3/6 (only on new-mechanism tasks; worst −1.30), E-B4 calib 0/6; the per-context σ² is the end-of-task prequential error, so a single O(1) error difference at a task switch exceeds (h + κ)·b — [EMP-ours] reviews/R4/checks/ADV-EMP_on_REX_falsespawn.py, ADV-EMP_out/fs_*.json
- [C-ADVEMP-4] REX-C on E-B6 with "AB" alternation (1 MiB rule, D = 133, K_max = 5) improves prequential MSE over REX-0 by 0.59 / 0.41 / 0.26 at 60 / 40 / 16 events per phase and spawns 0 contexts at ≤ 8 events per phase (then identical to REX-0, never worse); on a d = 8 sum-of-sines world with contradictory un-cued regimes it spawned 0 contexts in 27/27 runs at every period 1-64 events and under slow drift — the 4-event (64-row) window ridge cannot identify a regime in D = 137 — [EMP-ours] reviews/R4/checks/ADV-EMP_on_REX_switch.py, ADV-EMP_on_REX_context.py
- [C-ADVEMP-5] REX's §3 budget rule drops the linear skip and ψ (fallback H = 8) for E-B1 calib (d = 64, k = 3) at every budget from 25,600 B to 123,904 B and excludes REX below that; at 32-64 KiB REX scores low-energy R² −1.0 (floor) and final mean −0.18…0.19 on 3 fresh dev seeds, while an exact least-squares readout on [x, 1] alone (20,280 B) scores 1.000 on every E-B1 metric; the rule is also non-monotone (REX-C K_max falls from 8 to 1 when the budget rises by 1 KiB, e.g. 47,104 → 48,128 B for E-B4 dimensions) — [EMP-ours] reviews/R4/checks/ADV-EMP_on_REX_budget.py, ADV-EMP_out/budget.json
- [C-ADVEMP-6] The REX prototype cannot be scored on E-B11: `load_state_dict` raises NotImplementedError and `state_dict()` omits the archive, Adam state, RNG states, current context, CUSUM state, stratum counters); a fresh-process reload from the declared state is bitwise at reload but diverges by up to 1.70 (reference rms 0.77) after 200 further events, while a whole-object pickle reloads bitwise through 200 further events under the same thread count (G5 implementable, not implemented) — [CODE reviews/R3/SYN-SIMPLE/checks/rex2.py REX2.state_dict] [EMP-ours] ADV-EMP_out/persist.json
- [C-ADVEMP-7] CRISP-0c sealed reproduces on fresh dev seeds 6-8 of E-B7 calib: phase-1 forgetting_max ≤ 0.0006, 3 × 3,072 fresh phase-1 inputs bitwise unchanged, phase-2 0.685 / 0.683 / 0.855, 8-11 local blocks, 4.4-8.2 MB, no archive; it is also bitwise on inner-box inputs widened up to 2× about each capability's centre and on 4,000 uniform inner-box points — [EMP-ours] reviews/R4/checks/ADV-EMP_on_CRISP_poolrule.py, ADV-EMP_on_CRISP_regions.py, ADV-EMP_out/pool_E-B7_*, reg_E-B7_calib_*
- [C-ADVEMP-8] The same CRISP-0c sealed operator on E-B7 with one knob changed (r2 = 1.1 instead of 1.6; phase-1 truth still exactly affine on the whole inner box) loses 0.69 / 1.16 R² on one phase-1 capability per seed (dev seeds 6-7; 0.4-0.9% of the designers' own fresh phase-1 inputs fall inside a dilated phase-2 local gate), 0.60-6.47 under mild covariate widening, while every region certificate holds: region protection covers the certified boxes, not a capability's support — [EMP-ours] ADV-EMP_out/reg_E-B7_gap_*.json
- [C-ADVEMP-9] CRISP's task-agnostic boxes do not deliver G4's m/(m+1) coverage: fresh i.i.d. draws of a 640-row capability fell inside its boxes with frequency 0.955-0.997 at d = 4 and 0.843-0.945 at d = 16 (CRISP-0c; claim 0.998), and 0.2-0.6% of the capability's own stream rows ended outside every box (τ cap of CRISP-0b/0c), violating the premise of G2's Case-1 exactness proof (no exactness error was observed: ≤ 7e-16 relative); covered fresh inputs stayed 100% bitwise in 24/24 sealed runs, uncovered ones changed (|Δf| up to 1.46, forgetting 0.042) when a later gate reached them — [EMP-ours] reviews/R4/checks/ADV-EMP_on_CRISP_coverage.py, ADV-EMP_out/cov*_*.json
- [C-ADVEMP-10] On E-B8 (stationary, a new descriptor per task) CRISP-0b with the descriptor-tensor family adds 0 local blocks up to shift 120 of h1000 but 1.2-1.4 regions per shift (124 at h100, 166 at shift 120), ≈ 1.1-1.4 KB of ledger per shift, certificate violations on every batch after shift ~40, and 1-5.5 s per event (D = 1,290-1,806, 1 thread); a full h1000 seed needs ≥ 3 CPU-h and B8.2's bytes(h10000)/bytes(h100) ≤ 1.1 is projected at ≈ 6.6 [HYP, arithmetic from the measured rates] — [EMP-ours] reviews/R4/checks/ADV-EMP_on_CRISP_growth.py, ADV-EMP_out/growth_E-B8_*.json
- [C-ADVEMP-11] BC.3 (sampled-grade regions: sup |f_end − f_ref| ≤ 2ε on fresh in-box points in ≥ 99% of regions) held on 558/559 certified regions across E-B3 calib (CRISP-0 Bayesian bands, CRISP-0b) and E-B7 calib/gap (CRISP-0c/0b) with f_ref reconstructed exactly (≤ 9e-15); one E-B7 seed had 50/51 (98.0%, max ratio 5.7) — the sampled grade did not under-protect off its audit points in these runs — [EMP-ours] ADV-EMP_out/reg_*.json
- [C-ADVEMP-12] On fresh dev seeds 6-8 no tested CRISP decision rule passes the design's own Step-0 criterion on both E-B7 calib and E-B3 calib: CRISP-0 fails E-B7 acquisition (phase-2 0.05-0.18), CRISP-0b/0c fail E-B3 (forgetting_max above pooled W0 on 2/3 seeds), a reviewer rule growing on exact Bayes factor > 1 collapses E-B3 (seals at batch 1/49/5, final −0.76/0.27/−0.36 vs W0 0.93-0.94); log Bayes factors for a new local block are +3,365…+5,122 nats at E-B7's first phase-2 batches but also up to 41-84 nats on the compatible E-B3 stream, so in-sample misfit triggers fire on both; a post-hoc 100-nat threshold reproduces W0 exactly on E-B3 and keeps E-B7 phase-1 bitwise with phase-2 0.63-0.79 (mean 0.69 vs 0.70 required) at 1.7 MB — [EMP-ours, the threshold post hoc from seed 6] reviews/R4/checks/ADV-EMP_on_CRISP_poolrule.py, ADV-EMP_out/pool_*.json, ADV-EMP_out/ADV-EMP_notes.log
- [C-IMPLA-1] VCEN V0+/V1 (schema-free main arms + labelled schema-conditional arms) and REX-0/REX-C (repaired main
  arms + faithful `*_design` arms) exist as clr.evalx learners in `src/clr/candidates/{vcen,rex}`; 22 tests pass incl.
  fresh-process save -> load -> continue BITWISE for both, task ids / end_task provably unused (identical state
  digests), inference never mutates state, integrity digests equal the evaluator's recomputation — [CODE
  tests/test_candidates_a.py] [EMP-ours]
- [C-IMPLA-2] VCEN V1 reuses RES-F's Bayesian router unchanged (sticky HMM, fixed-lag smoother, belief carry-over,
  stream/independent query prior) with event-level steps and VCEN versions built on RES-G LinearEvidence + registry —
  [CODE src/clr/candidates/vcen/assign.py]
- [C-IMPLA-3] The Round-4-corrected routability heuristic (cross-fitted cue separation, one-sided 95% margin,
  usage-prior correction) is load-bearing on E-B4 schema-free (independent mode, dev seed 0, in-process harness, final
  code): with it 3-5 versions per slot and final 0.566 (b0 1e-6) / 0.591 (b0 1e-2), forgetting max 0.29 / 0.18; with
  it disabled 15-31 versions per slot, final 0.271 / 0.105, forgetting max 0.87 / 0.91, 10-14 MB of state —
  [EMP-ours, dev s0, clr.bench.calibrate, single seed; src/clr/candidates/vcen/smoke_out/devcheck.log]
- [C-IMPLA-4] With a tiny NIG noise prior (b0 = 1e-6) type-II ML can drive small versions (n < D) to lambda ~ 3e-6
  (observed with the pre-final code on E-B4, routability off: final -0.86); ADV-MATH O7's b0-dependence matters for V1,
  not only for E-B1 low-energy recovery — [EMP-ours, dev s0; superseded numbers, mechanism only]
- [C-IMPLA-5] VCEN V1 schema-free on E-B1 calib spawned 4 versions per slot (cue = all of x makes each new-dimension task
  look new; step-2 rank growth absorbed 16 events per slot but not all) and lowered the unit-probe score from 1.000
  (V0+) to 0.494 (final code re-check identical): a dev indication against P1.3 / for F3 — [EMP-ours, dev s0,
  clr.bench.calibrate, single seed; vcen/smoke_out/devcheck.log]
- [C-IMPLA-6] Two defects of the REX-C detector as read from the prototype, found while implementing: (a) a conflict test
  that compares the window with archived rows must exclude the window's own (already archived) rows, else it never
  fires (E-B6: 0 spawns); (b) sigma^2 = in-sample residual alone is ~0 for a young context and caused 13 spawns on E-B6
  calib; prequential EMA frozen under suspicion + floored by the long-run residual gave 3 contexts (2 spawns, 3
  re-activations), current-regime 0.969 in clr.evalx — [EMP-ours, dev s0]
- [C-IMPLA-7] The repaired REX-C (same-input conflict test, >= 2 consecutive events) spawned 0 contexts on E-B3 n_train 128
  (dev seed 6), where ADV-EMP found 2-4 spawns in 6/6 seeds with the prototype — [EMP-ours, dev s6, single seed]
- [C-IMPLA-8] clr.verify.save_state adds ~24 KB of serialisation overhead to a REX state (~60 arrays: zip headers,
  per-array digests, JSON tree); a byte rule judged on the saved file must reserve it (REX reserves 32 KB; saved file
  1,030,960 B at B* = 1 MiB in clr.evalx) — [EMP-ours]
- [C-IMPLA-9] clr.evalx's routing diagnostic (`Evaluator._routing`) raises IndexError when a learner's `route()` returns a
  2-D array (one column per output channel); seen with VCEN's former per-slot route (now encoded to shape (n,)); RES-F's
  `comp` router returns 2-D routes too — [CODE src/clr/evalx/evaluator.py:711]
- [C-IMPLB-1] CRISP-lite (`clr.candidates.crisp`) with every Round-4 flag at its prototype value reproduces the
  designers' CRISP-0c (`reviews/R3/SYN-WILD/checks/crisp0b.py`, sealed, seal_revert) and ADV-EMP's EV-pool-t100
  (`reviews/R4/checks/ADV-EMP_on_CRISP_poolrule.py`) bitwise: A, B, W and λ identical after every batch on E-B7 calib
  dev seed 3 (200 batches, 6 local blocks, seal at batch 121), E-B7 calib dev seed 6 and E-B3 calib dev seed 6
  (tensor, 120 batches, 0 blocks) — so Round-5 differences between CRISP-lite and the Round-3/4 numbers come from the
  named Round-4 flags, not from the port — [EMP-ours] tests/test_candidates_b.py::test_crisp_*_bitwise (short E-B7
  stream) + IMPL-B scratch runs (in-process, read-only imports of the prototypes).
- [C-IMPLB-2] In this environment (numpy 2.5.4, OpenBLAS, 1 thread) a BLAS product F @ W of the same rows differs in
  the last bits depending on the batch it is computed in (single row vs 2-65-row batches, D from 5 to 1,290), while a
  numpy element-wise multiply + sum over the feature axis is bitwise row-invariant; with BLAS inference an evaluator
  that re-queries in different mixed batches cannot observe bitwise retention even where the function is provably
  unchanged. CRISP-lite's inference uses the row-wise kernels (single vs mixed bitwise in every smoke row) — [EMP-ours]
  IMPL-B scratch check + test_crisp_determinism_no_task_ids_batch_invariance_bytes.
- [C-IMPLB-3] Development observation, not an evaluation: the Round-4 exclusion margin (historical region boxes
  inflated 1.5× in half-width before a new local gate excludes them) removed ADV-EMP's gap counterexample on two dev
  seeds (E-B7, r2 = 1.1, crisp-design: phase-1 forgetting max 0.329 / 0.123 with the prototype flags vs 0.0002 /
  0.0006 with the Round-4 flags; 100% of fresh phase-1 inputs bitwise unchanged) at a cost in phase-2 acquisition
  (0.656 / 0.740 → 0.536 / 0.631; on calib 0.677 / 0.660 → 0.606 / 0.582) — [EMP-ours] in-process, dev seeds 0-1,
  single implementer, crisp/README.md §6.
- [C-IMPLB-4] certgate with an exact RF-ridge base (256 ReLU features, any λ ∈ {1e-3, 1, 10}) makes no admission on
  E-B7 calib dev seed 0 and loses phase 1 (final R² −1.0 / −1.0 / −0.72) while reaching phase-2 0.75-0.77: the RF base
  absorbs the new relation, no prequential residual triggers, and RES-G's Case-1 box-certified features never enter.
  The certified-feature mechanism acts only when the base cannot represent the new relation (RES-G's affine base:
  phase-1 0.956, one exact:case1 admission) — [EMP-ours] in-process, dev seed 0, certgate/README.md §5.
- [C-IMPLB-5] RES-G's `ExpansionLearner.resources()` self-report (75,130 bytes on E-B7 calib dev seed 0) is 13% below
  the evaluator's measurement of its saved state (86,452: evidence-ledger ids / digests and JSON leaves); inside evalx's
  under-report tolerance (16 KiB), so not flagged. certgate reports the evaluator-rule number — [EMP-ours] smoke
  certgate/smoke/eb7-calib-certgate.json, certgate/README.md §2.
- [C-IMPLB-6] Equal saved-state digests do not imply bitwise-equal outputs after a reload: CRISP-lite's first E-B3
  smoke cell (k = 2) passed the evaluator's state-digest check but failed its output check (Fortran-ordered weights
  from scipy `solve_triangular` in the live process, C-ordered after `load_state`; numpy reductions round differently
  on the two layouts). Fixed by normalising every weight to C order; a k = 1 stream cannot reveal it. The evaluator's
  two-part persistence check (digest AND outputs) is what caught it — [EMP-ours] smoke/superseded_pre_layout_fix/,
  test_crisp_fresh_process_save_load_two_outputs.
- [C-REHABVERIFY-1] The 23 CAM source files in cam_rehab/common/camlive_c8db8c48a are byte-identical to their c8db8c48a blobs (own SHA-1 + git rev-parse + git show byte compare, 23/23), and the CAM modules imported by REHAB-B's camsim are unchanged since c8db8c48a; spot checks of the re-implemented schedule (LCL 3 steps/decision, AdamW groups/wd/betas/clip/warm-up, max_share 0.9, matured trigger, promotion gates 0.5/0.1/24, rollback, warm start) match the live code — [EMP-ours] + [CODE configs/cam_live.yaml:206-210, credit/learner.py:186,414-441,1446-1453, agent.py:325-329, checkpoint.py:919-999@c8db8c48a] reviews/repro/REHAB-VERIFY_AUDIT.md §1-2
- [C-REHABVERIFY-2] REHAB-A1's live-like failure signature reproduces on seeds the builders never ran (3-5, builder code): per-decision LCL steps carry 86.4 % [86.1, 86.7] of summed experiential step length (builder 86.6 %), alpha = 0 in 100 % of 3 x 1,152 learning decisions, core stable rank end/start 0.32 [0.26, 0.38] (0.31 excluding the 2 zero-initialised matrices, own SVD from saved weights), and 5/5 granted warm-start first promotions per seed would be refused by CAM's own gate with the previous run's baseline (own gate implementation, both the builder's and CAM's literal missing-metric rule) — [EMP-ours] reviews/repro/REHAB-VERIFY_A1.md
- [C-REHABVERIFY-3] About half of those counterfactual refusals (2-3 of 5 per seed, builder and fresh seeds alike) rest only on the decision-agreement metric, which in the copy is an argmax over learned values of order 1e-9-1e-7 (FAITHFULNESS simplification 9); the rest also show held-out world-loss drops > 0.1 on old families. "Would be refused" is CAM-gate behaviour, not by itself evidence of forgetting — [EMP-ours] reviews/repro/REHAB-VERIFY_A1.md §2
- [C-REHABVERIFY-4] REHAB-B1 reproduces on fresh seeds 3-5: governed CAM schedule bitwise equal to the ungoverned one on 334 registry entries, 0 bypasses, 704 transactions, 206/206 rejected transactions restored per seed, all 6 census write paths detected, center_belief undeclared write caught after 1 decision; census counts and the stress rejection pattern are structural (identical on every seed); an own generic deep digest independent of the operator registry finds 0 of 3,667 leaves (809 tensor / optimiser leaves) different between governed and ungoverned runs and 191/191 rejected transactions (own schedule) restoring the full learner object graph — [EMP-ours] reviews/repro/REHAB-VERIFY_B1.md §1-2
- [C-REHABVERIFY-5] The B1 operator detects 10 of 12 independently written bypasses (parameter .data and no_grad writes, optimizer.step, AdamW moment and step tampering, lr change, BatchNorm running-stat side effect, non-persistent buffer write, aux write, sealed torch RNG use) and restores the deep state after rejected transactions (incl. lazily created moments, 3/3); it does not detect consumption of the unsealed python RNG (by design) nor a module train/eval flag flip — [EMP-ours] reviews/repro/REHAB-VERIFY_B1.md §2.3
- [C-REHABVERIFY-6] Information gating (REHAB-B2, sparse regime) reproduces: it skips 0.75 [0.64, 0.85] of updates (per seed 0.50-0.85, all skipped updates bootstrapped) and small-gradient gating at a similar budget is worse than information gating on 8/8 seeds (+0.0026 [0.0008, 0.0043] nats final held-out KL, exact sign-flip p = 0.008); but information gating is not loss-free: final KL vs ungated +0.0019 [-0.0008, +0.0046] pooled over 8 seeds (6/8 worse, fresh seeds 3/3 worse, up to +0.0075 = 13 % of that seed's learning gain), i.e. a cost of up to ~8 % of the learning gain is not excluded — [EMP-ours] reviews/repro/REHAB-VERIFY_B2.md
- [C-REHABVERIFY-7] REHAB-B4's lineage gate never admitted a ground-truth-degraded checkpoint (0/22 fresh aggressive, 0/76 pooled over aggressive, default and destructive lineages) while CAM's per-run gate admitted 16/22 (fresh aggressive) and 10/12 after a destructive re-initialisation; an own re-implementation of the fixed-tolerance lineage gate agrees with the builder's on 240/240 decisions — [EMP-ours] reviews/repro/REHAB-VERIFY_B4.md
- [C-REHABVERIFY-8] The same lineage gate false-blocks 2/5 non-degraded attempts on fresh aggressive seeds and about half of all non-degraded checkpoints in default (25/43, 0.58 [0.43, 0.72]) and destructive (18/35) lineages, about twice CAM's per-run false-block rate (0.26 / 0.23), almost entirely through the policy-agreement capability; its capabilities are measured against evaluator ground truth (p_true), so it is an oracle-capability gate — [EMP-ours] reviews/repro/REHAB-VERIFY_B4.md §2-3
- [C-REHABVERIFY-9] Of the "9/9 live promotion decisions replicated" by REHAB-B's CAM gate replica, 6 are first-of-run grants with no baseline (structural), 2 are retention refusals reproduced by the rule, and 1 (20261201T062427Z #2, all AGR 1.0) is supplied to the replica as an input — [EMP-ours] + [CODE cam_rehab/B/rehab_b/lineage.py:253-266] reviews/repro/REHAB-VERIFY_B4.md §2(d)
- [C-REHABVERIFY-10] No evaluator-to-learner leak found in REHAB-A's harness by code reading: the learner receives only public payloads (keys recorded empirically), evaluation never writes the stores, kernel memories, learner, fast or betting state (learning flag), and train / evaluation / prediction episode streams are sha256-separated with 0 exact overlaps (A2 seeds 0 and 7, A4 seed 4); REHAB-A's formula-derived evaluator seeds cannot reach the learner, but every reported REHAB-A number is on development seeds (manifests: sealed 0) — [EMP-ours] + [CODE camrehab/envs.py, agents.py] reviews/repro/REHAB-VERIFY_AUDIT.md §3-4
- [C-REHABVERIFY-11] On five families the builders never ran (A2 seeds 5-9, builder code), the CAM research copy at fixed authority still improves held-out decisions over frozen (+0.34 [0.10, 0.57] normalised return; pooled with the builder's 5 seeds raw return +0.126 [0.044, 0.209], 10/10 seeds, exact p = 0.002), but by about a third of the builder's normalised +0.94; in raw return the two seed sets agree (+0.12 vs +0.13): the +0.94 is inflated by per-seed normalisation on development families with small planner-random gaps — [EMP-ours] reviews/repro/REHAB-VERIFY_A2.md
- [C-REHABVERIFY-12] On fresh families the parametric copy is worse than kNN retrieval over its own experience (5/5 seeds, -0.30 [-0.56, -0.03] normalised return; pooled -0.18 [-0.38, 0.02]) and "combined" beats parametric (+0.19 [0.07, 0.31]) only because it carries retrieval's estimate (combined - retrieval -0.11 [-0.26, 0.05]; pooled -0.02 [-0.15, 0.11]): the parametric component adds nothing over retrieval on these tasks — [EMP-ours] reviews/repro/REHAB-VERIFY_A2.md
- [C-REHABVERIFY-13] What existing CAM's betting gate withholds is family-dependent, not +0.55: on fresh families learned - ordinary is +0.08 [-0.06, 0.22] (pooled +0.31 [0.10, 0.52]); where the betting test granted alpha 2-4 (3/5 fresh families) nothing is withheld, where alpha stayed ~0 (2/5) +0.10 and +0.27 — [EMP-ours] reviews/repro/REHAB-VERIFY_A2.md §2
- [C-REHABVERIFY-14] REHAB-A4's null results reproduce on fresh families 23-25 (builder code): no intervention on the core blocks, tokenizer, feature map, world, transition or fast-prior heads changes held-out normalised return with a CI excluding 0 (fresh n = 3 and pooled n = 6); pooled intervals exclude losses > 0.32 for training the core blocks and > 0.13 for the tokenizer against a full-model gain of +0.55 [0.20, 0.91]; the feature map is off the decision path (freeze/reset = 0 exactly) — [EMP-ours] reviews/repro/REHAB-VERIFY_A4.md
- [C-REHABVERIFY-15] The decision trunk's contribution is real but smaller and noisier than reported: removing it costs -0.26 [-1.10, 0.58] on fresh seeds (one fresh family did not learn behaviourally at all), -0.36 [-0.61, -0.11] pooled over 6 seeds (5/6 negative, exact p 0.06), vs -0.46 [-0.54, -0.37] on the builder's 3 seeds; its effect on within-decision ranking (-0.32 [-0.40, -0.24]) and verified AUROC (-0.18 [-0.27, -0.09]) is robust — [EMP-ours] reviews/repro/REHAB-VERIFY_A4.md
- [C-REHABVERIFY-16] REHAB-B5 reproduces on fresh seeds 3-5: after SIGKILL a fresh interpreter with different initial values and an empty experience store reproduces every prediction bitwise; an independent loader (clr.verify.load_state + own by-name parameter / buffer writes, not REHAB-B's restore path) gives byte-equal predictions on 6/6 seeds; the restored parameters carry the held-out world-head improvement (+0.045 [0.021, 0.069] nats fresh, +0.039 [0.027, 0.051] pooled n = 6); a one-ulp flip is refused even without the file-level sidecar (per-array sha256, 6/6); restart == never-restarted twin on all registry entries except the process-global torch generator, as disclosed — [EMP-ours] reviews/repro/REHAB-VERIFY_B5.md
- [C-REHABVERIFY-17] Empirical leakage test of REHAB-A's harness: held-out evaluation and prediction queries change 0 learned or memory leaves of the agent in 5/5 conditions (retrieval, context, parametric, cam_live, combined; up to 8,932 digested leaves), and an agent evaluated mid-training ends training with learned state identical to a never-evaluated twin (5/5) — [EMP-ours] reviews/repro/REHAB-VERIFY_AUDIT.md §3.1
- [C-EVALP5-1] clr.evalx v1.4 measures persistent bytes itself: at every evaluation row and restart point the
  learner's `state_dict()` is serialised by `clr.verify.save_state` and the evaluator counts array leaves at their
  stored dtype (npy headers) plus scalar leaves at their JSON length; a learner that keeps a raw archive in its state
  but self-reports only its base learner's bytes (`controls:HiddenArchive`) is flagged `bytes_underreported` and,
  with a budget set from its self-report, `over_budget`; the analytic learner's measurement equals 8(d^2 + dk) plus
  < 4 KiB of scalar leaves — [CODE src/clr/evalx/accounting.py, evaluator.py:_measure_bytes] [EMP-ours
  tests/test_evalx.py::test_bytes_measured_from_serialised_state_and_cpu_recorded,
  ::test_control_underreported_bytes_caught_and_budget_enforced]. Scope: max over rows and restart points, not over
  every training event.
- [C-EVALP5-2] Learner-process CPU is measured by the evaluator from /proc (schedstat per call, ns; utime+stime
  totals) and attributed to train / query / state / other, separately for the learner lineage (incl. restarted
  processes) and the evaluator's reference passes — [CODE src/clr/evalx/accounting.py:CpuMeter]. Self-reported
  `train_flops` is not used for matching (ADV-FAIR on REX O2).
- [C-EVALP5-3] In the shared venv every learner process that builds a torch optimiser spends ~9 s of CPU compiling
  torch._dynamo / sympy / torch.distributed sources (no .pyc shipped): measured 9.1 s CPU for one `Replay` build as
  root or nobody, 3.6 s with a read-only pre-compiled pycache prefix (results unaffected). Per-cell CPU comparisons
  must separate process start-up from training — [EMP-ours experiments/R5-PLAN (cProfile of torch.optim.Adam:
  builtins.compile 5.0 s over 1,077 modules), CHANGELOG v1.4 item 8].
- [C-EVALP5-4] Round-5 baselines `src/clr/baselines` (MLP+reservoir replay, DER++, exact / discounted RF ridge, kNN,
  LSH hash map, fresh-per-task, joint retraining, RES-E mech wrapper) are sized by one byte rule evaluated with the
  evaluator's own measurement (largest knob with measured state <= B - max(1 KiB, 0.2%)); 26 tests incl. bitwise
  restore + continued training for every arm — [CODE src/clr/baselines/sizing.py] [EMP-ours tests/test_baselines.py].
- [C-REHABC-1] SYN-MECH's Stage C0 gate, operationalised label-free with RES-E's MechLearner on the public transition
  stream (registered rule: sparse in-degree AND >= 1 version re-activation with >= 2 confirmed versions, in >= 2 of 3
  dev seeds), PASSES on recurring, delayed, silent_rare, labworld and fails on markov — but delayed and silent_rare have
  stationary mechanisms and markov shows 0-27 version switches per 120-episode stream: the statistic is not specific to
  recurring mechanisms (false recurrences) — [EMP-ours] experiments/CAM-REHAB-C0, results/cam_rehab/C/CAM-REHAB-C0/summary.json
- [C-REHABC-2] REHAB-B's operator, extended to the process-global python / numpy RNGs and module train/eval flags
  (REHAB-VERIFY B1's two undetected bypasses) and to the state REHAB-C adds (analytic head, evidence trackers, lineage
  registry and its promoted state, raw archive), governs every learning event of the rehabilitated CAM copy as one
  hash-chained transaction with an empty-write-set evaluation block; governed and ungoverned runs are bitwise identical
  (evaluation results and final weight digests, markov seeds 0-4, 5/5) — [EMP-ours] CAM-REHAB-C1 (rehab vs rehab_ungov),
  tests/test_cam_rehab_c.py (12 pass)
- [C-REHABC-3] REHAB-A's A2 `cam_live` arm reruns bitwise from REHAB-A's code and exact evaluator (held-out success at
  every checkpoint, ordinary and learned policy, seeds 0-4) — determinism of the builder code, not an independent
  replication of the science — [EMP-ours] CAM-REHAB-C1 cam_live_a2rep
- [C-REHABC-4] REX-CAM (SYN-SIMPLE §7, research scale, under CAM's betting authority) is NOT refuted by its registered
  criteria on markov / recurring / delayed at n = 20: existing CAM never beats it by >= 0.05 held-out success
  (ii)-(iii) = -0.01 / 0.00 / -0.01, and (iii)-(iv) pooled = +0.050 [0.025, 0.075] (ordinary policy); but (iii)-(iv) is
  ~0 on recurring and delayed (the betting test grants REX no authority there), and REX-CAM is significantly worse than
  kNN retrieval on markov (-0.19 [-0.33, -0.05] normalised, raw -0.044 [-0.071, -0.018]); (v) archive deletion and (vi)
  fresh-process restart leave every decision bitwise unchanged — [EMP-ours] CAM-REHAB-C1 (interim, n = 19-20)
- [C-REHABC-5] kNN retrieval over the agent's own verified decisions beats existing CAM's executed policy on markov
  (+0.21 [0.10, 0.31] normalised; raw +0.052 [0.027, 0.077]) and recurring (+0.12 [0.01, 0.23]) and beats CAM's
  full-authority learned policy on markov (raw +0.044 [0.018, 0.069]), n = 20, families 0-19 (agrees with
  REHAB-VERIFY's A2 rerun on fresh families) — [EMP-ours] CAM-REHAB-C1 (interim)
- [C-REHABC-6] On the history-dependent tasks (recurring, delayed) existing CAM's learned parameters do not change its
  executed policy (Δ vs parametric knowledge at the initial state +0.00 [-0.00, 0.01] / +0.04 [-0.04, 0.12]); its
  full-authority policy gains at most +0.11 / +0.17 (CIs touching 0) and does not beat kNN — the ExperientialCore's
  history integration does not translate into decision gains on tasks that need history — [EMP-ours] CAM-REHAB-C1 (interim)
- [C-REHABC-7] The mechanism-library arm `mech` (RES-E MechLearner NIG statistics + particle-rollout planner over the
  proposals, parsing the public typed goal; fixed authority 4) is the only arm passing Level 6 at research scale
  (vs its initial state AND vs kNN, paired CIs > 0) on recurring (+0.34 / +0.18) and delayed (+0.41 / +0.31), and
  meets SYN-MECH's registered "mech >= cam_live + 0.25" there (+0.31 [0.19, 0.43] / +0.39 [0.30, 0.49]); under CAM's
  betting authority (`mech_gated`) the executed gain shrinks to +0.24 (recurring) and 0.00 (delayed: authority never
  granted). Not neural parameters; not VMWM itself — [EMP-ours] CAM-REHAB-C1 (interim, n = 19-20)
- [C-REHABC-8] Across 8 warm-started runs in the live-like sparse regime, existing CAM's parameter drift is directed,
  not a random walk: successive-increment cosine 0.27 [0.24, 0.30], diffusion ratio 2.10 [2.01, 2.18], MSD exponent
  1.33 [1.29, 1.38] (n = 5) with zero capability change; the rehabilitated variant halves the across-warm-start
  displacement (0.47 [0.43, 0.51] of CAM's; registered 'stops it' threshold 0.5 not met) but its remaining drift is
  more directed (cosine 0.48) — [EMP-ours] CAM-REHAB-C2 (interim, seeds 0-4)
- [C-RCV-1] REHAB-C's mech Level-6 contrasts replicate on 20 fresh seeds: mech - kNN value retrieval +0.25 [+0.13, +0.37]
  (recurring) / +0.40 [+0.23, +0.57] (delayed); mech - mech_reset +0.25 [+0.12, +0.38] / +0.34 [+0.21, +0.47]; mech_reset
  is a uniform-random policy (zero model -> constant U) — [EMP-ours] CAM-REHAB-VC1, reviews/repro/REHAB-C-VERIFY_MECH.md
- [C-RCV-2] On delayed, mech's advantage over kNN value retrieval is the hand-coded goal parse + particle planner, not
  MechLearner's statistics: the same planner with one global linear ridge dynamics model equals mech (+0.01 [-0.06,
  +0.08]); with a memory-only kNN transition store it recovers 0.59 [0.26, 0.80] of the advantage and itself passes
  REHAB-C's Level-6 criterion (+0.17 vs its reset, +0.24 vs kNN value retrieval) — [EMP-ours] CAM-REHAB-VC1
- [C-RCV-3] On recurring, regime-pooling dynamics models in the same goal-parse planner gain nothing over kNN value
  retrieval (kNN +0.01, ridge -0.00, history-keyed kNN +0.07, CIs include 0), so mech's +0.25 needs its versioned
  statistics; a recency-window ridge matches mech in the most recent regime (r1: mech - it -0.08 [-0.18, +0.03]) and
  mech's whole margin is in the older regime (r0: +0.39 [+0.25, +0.53]) — [EMP-ours] CAM-REHAB-VC1, VC3 (exploratory)
- [C-RCV-4] On REHAB-A's stationary markov task the same mech planner LOSES to kNN value retrieval: -0.16 [-0.24, -0.07]
  (not run by REHAB-C because its C0 gate failed there) — [EMP-ours] CAM-REHAB-VC1 optional markov phase
- [C-RCV-5] REHAB-C's Stage F numbers re-derive exactly from the raw result files with independent code (e.g. markov
  cam_live executed vs param_init +0.42 [+0.29, +0.55], kNN - cam_live +0.21 [+0.10, +0.31]); pairs share sealed episodes
  (0 mismatches); per-seed normalisation does not inflate them (task-level +0.46, +0.18) — [EMP-ours]
  results/cam_rehab/VERIFY-C/rederive_c1.json, reviews/repro/REHAB-C-VERIFY_STAGEF.md
- [C-RCV-6] REX-CAM passes Level 6 (vs readouts reset AND vs kNN) on no task / policy on 20 fresh seeds (delayed full
  authority: +0.21 [+0.07, +0.35] vs reset but +0.11 [-0.08, +0.30] vs kNN); on REHAB-C's seeds the delayed full-
  authority case failed by 0.001 in normalised return but passed in raw return — [EMP-ours] CAM-REHAB-VC2
- [C-RCV-7] The betting gate's withheld value re-derives (+0.05 markov n.s., +0.12 [+0.02, +0.23] delayed at n = 20);
  on markov it is small largely because the gate grants full authority (identical returns in 9/20 seeds), on
  recurring / delayed alpha ends at 0 in 18-19/20 seeds — [EMP-ours] rederive_c1.json
- [C-RCV-8] The hidden regime id reaches every learner during evaluation through the public episode id
  (`eval-r0-task-i` / `eval-r1-task-i`, recurring and labworld; rehab_c/tasks.py:143), and the training regime is
  decodable from the episode counter (120/120 on recurring); the family label is constant and no payload key is
  non-public; no current arm parses ids (hash / key use only) — [EMP-ours] leak_audit.py, REHAB-C-VERIFY_LEAKS.md
- [C-RCV-9] REX-CAM (v) archive-deleted and (vi) separate-OS-process-after-load decisions (indices + U) are bitwise
  identical on 3/3 fresh-seed cells; the persisted state includes the kNN context / retrieval memories, and emptying
  them after loading changes 93-325 of 465-539 evaluation decisions — [EMP-ours] CAM-REHAB-VC2 persist
- [C-RCV-10] CAM-REHAB-C2's drift statistics re-derive exactly from the weight snapshots (sparse cam_live c +0.27, R 2.10,
  displacement ratio 0.47 [0.43, 0.51]); an exact sign-flip test rejects a symmetric random walk per seed (p 0.016-0.031)
  and the drift is not radial (weight-decay) — but analyze_c2.py's MSD exponent is time-averaged, while the registered
  single-origin exponent is 0.86 [0.70, 1.03] (includes 1); verdict unchanged — [EMP-ours] indep_c2.json
- [C-RCV-11] C0 switch counts re-read exactly; on 5 fresh families the same instrument flags 0/10 stationary streams
  (markov 0-4, delayed 0 switches) as recurring and 3/5 recurring streams; the dev-family false-recurrence result is
  family-dependent; delayed would have FAILED the registered gate on fresh families — [EMP-ours] c0_fresh.json
- [C-RCV-12] REHAB-C's operator seals the process-global Python / numpy / torch RNGs and module train/eval flags
  (detected 6/6 incl. submodule and reference-snapshot flags) but not the rehab arm's kNN context / retrieval memories
  (one fabricated entry moves the executed policy's prior by 0.50, undetected), experience-store records, archived
  record contents (digest = ids only) or model_init's mode flag — [EMP-ours] adv_operator{,2}.py, REHAB-C-VERIFY_OPERATOR.md
- [C-R6-1] E-B4 calib: RES-E `mech-layout` (unsized; measured 1528 KiB mean, 1725 KiB max, 10/10 seeds ≤ 2 MiB, 0/10 ≤ 1 MiB) beats MLP+replay sized at its matched budget 2 MiB by +0.202 [0.172, 0.232] (0.919 vs 0.716) and every sized baseline at 1 and 2 MiB: advantage confirmed at matched bytes. Replay / DER++ / kNN outputs are identical at 1 and 2 MiB (their buffers already exceed the 2,560-row stream) — [EMP-ours] reviews/R6/REPORT.md §1, §3, experiments/R6-CONF-EB4
- [C-R6-2] E-B4 calib: a schema-matched replay (B-RP-L: shared per-slot MLP on [x_j, cue_j] with the last hidden layer gated by linear(cue_j), given only the public x_layout) scores 0.891, +0.174 [0.146, 0.203] over unstructured replay — about 86% of mech-layout's gap (derived from the report means); mech-layout keeps a residual +0.028 [0.016, 0.040] over it at 2 MiB (Holm-adjusted p 0.0034) and +0.037 [0.020, 0.055] over a schema-matched kNN; novel_comp 0.897 vs 0.879, novelslot 0.892 vs 0.878. Schema-matched replay forgets less (mean F 0.012 vs 0.041) — [EMP-ours] reviews/R6/REPORT.md §1, §3; learners experiments/R6-PLAN/learners/r6lb.py
- [C-R6-3] E-B3 calib: the R5 candidate advantages over exact RF ridge at 1 MiB reproduce on 10 new seeds (crisp-design-schema +0.067, crisp-posthoc100-schema +0.087, v0p_schema +0.063, v1 +0.051; all lower bounds > 0) but are capacity effects of the 1 MiB ridge width (D 359): ridge sized at the candidate's matched budget ties crisp-design-schema (+0.001 [−0.019, 0.022] at 4 MiB) and beats v0p_schema (−0.022 [−0.028, −0.017] at 8 MiB) and v1 (−0.049 [−0.057, −0.042] at 16 MiB); only crisp-posthoc100-schema (POST HOC 100-nat rule) keeps +0.021 [0.016, 0.026] over ridge at 4 MiB — [EMP-ours] reviews/R6/REPORT.md §1, experiments/R6-CONF-EB3
- [C-R6-4] E-B3 calib: exact cumulative ridge on the schema-matched tensor features [relu-RF(x), 1] ⊗ [e, 1] (B-RF-L, no protection, no gating) ties or beats every schema-conditional E-B3 candidate at that candidate's byte budget: vs crisp-posthoc100-schema −0.003 [−0.008, 0.002] (equivalent within ±0.02) and vs crisp-design-schema −0.023 [−0.040, −0.005] at 4 MiB, vs v0p_schema −0.040 [−0.046, −0.033] at 8 MiB; at 16 MiB it reaches 0.959 [0.954, 0.963] with mean forgetting 0.005, the best E-B3 arm (Level-3: worst-forgetting check fails, mean-forgetting check inconclusive) — [EMP-ours] reviews/R6/REPORT.md §1, §3, §4
- [C-R6-5] E-B7 zero: certgate (84 KiB) is equivalent to kNN within ±0.02 (−0.001 [−0.017, 0.014]); kNN holds the whole 3,200-row stream from 128 KiB upwards (identical scores at 128 KiB … 2 MiB), so byte matching cannot change this comparison. crisp-posthoc100 has mean forgetting 0.001 (passes the Level-3 mean-F check) but scores −0.137 [−0.192, −0.083] below kNN, and its measured state varies by seed (533 KiB mean, max 1190 KiB; R5 max 374 KiB) — [EMP-ours] reviews/R6/REPORT.md §1, §3, experiments/R6-CONF-EB7
- [C-R6-6] E-B6 calib: VCEN V1 and REX-C are equivalent to discounted RF ridge within ±0.02 at matched bytes (v1 vs ridge_disc@4 MiB −0.000 [−0.004, 0.004]; rexc vs ridge_disc@1 MiB −0.000 [−0.005, 0.004]; rexc with budget 4 MiB vs ridge_disc@4 MiB −0.003 [−0.006, 0.001]); v1's +0.007 [0.002, 0.012] over ridge_disc@1 MiB lies inside the equivalence margin and v1 exceeds its 4 MiB matched budget in 2/10 seeds (max 4497 KiB) — [EMP-ours] reviews/R6/REPORT.md §1, experiments/R6-CONF-EB6
- [C-R6-7] On E-B3, E-B4, E-B6 and E-B7 (calib / zero streams of 1,920-4,800 rows) the R5 byte rule gives replay, DER++ and kNN buffers larger than the whole stream at every budget ≥ 1 MiB (kNN on E-B7 already at 128 KiB) and caps the MLP width at 128, so raising the budget changes only the ridge widths: R5's "byte-matched at 1 MiB" comparisons on these families do not constrain the retrieval / replay baselines — [CODE experiments/R6-CONF-*/manifest.json size knobs] [EMP-ours] identical outputs across budgets, reviews/R6/REPORT.md §3
- [C-R6-8] Of the 28 R6 predictions frozen before any R6 run, 20 held and 8 were refuted: mech-layout ties schema-matched baselines (P-R6-EB4-5, -6), crisp-design-schema keeps its advantage over ridge at 4 MiB (-3), crisp-design-schema ties ridgeL (-5: reversed instead), v0p_schema beats ridge at 8 MiB (-7), v0p_schema ties ridgeL (-8: reversed), v1 ties ridge at 16 MiB (-10: reversed), v1 equivalent to ridge_disc at 1 MiB (EB6-1: small advantage) — [EMP-ours] reviews/R6/REPORT.md §2
- [C-R7-1] E-B4 calib: RES-E `mech-layout`'s margin over the R6 schema-matched replay (B-RP-L, 2 MiB) replicates on 40 new sealed seeds (+0.021 [0.014, 0.028], n 20; +0.027 [0.020, 0.035], n 20 post hoc) and pools with R6 to +0.025 [0.021, 0.029] (n 50); over the schema-matched kNN +0.034 [0.027, 0.041] (n 50), over a schema-matched DER++ (derppL) +0.064 [0.053, 0.076] (n 20) — [EMP-ours] reviews/R7/REPORT.md §1, §4, experiments/R7-CONF-EB4, R7-CONF-EB4PH
- [C-R7-2] E-B4 calib: the same schema-matched replay with more optimisation per batch matches mech-layout: 16 steps (replayLx, registered) −0.005 [−0.012, 0.003] and 32 steps (replayLx2, post hoc R7-DEC-1) +0.001 [−0.006, 0.009], both equivalent within ±0.02; more steps alone add +0.026 [0.021, 0.030] / +0.029 [0.024, 0.034] over the R6 setting (8 steps) — [EMP-ours] reviews/R7/REPORT.md §1, §2
- [C-R7-3] E-B4 calib: a constant-memory cue-routed exact ridge (routeL: sequential DP-means on the public cue, ≤ 16 routes, per-route cumulative ridge on [relu-RF(x_j), 1], soft responsibilities; no change detection, no outcome-based versions, no merges, no archive; 2,033 KiB) beats mech-layout by +0.022 [0.018, 0.026] (0.924 vs 0.902, n 20, post hoc R7-DEC-1 selection tau 0.8) and the 32-step replay by +0.020 [0.014, 0.027]; the same ridge with one route (pooledL) scores 0.005, so per-route separate statistics are what make it work (+0.879 [0.790, 0.968]). With the registered selection (tau 1.1, chosen on 2 dev seeds) routeL merges two mechanisms into one route in 18/40 dev episodes and ties mech-layout inconclusively (−0.035 [−0.080, 0.010]) — [EMP-ours] reviews/R7/REPORT.md §1, §3, §4b, experiments/R7-CONF-EB4PH
- [C-R7-4] E-B4 calib: mech-layout's archive-backed refits (parent-set backfill, re-split, merge rounds) do not contribute: disabling them is equivalent within ±0.02 (+0.001 [−0.000, 0.003], n 20) — [EMP-ours] reviews/R7/REPORT.md §1, experiments/R7-CONF-EB4 (diag-mech-norefit)
- [C-R7-5] E-B4 hard_cue (cue_noise 0.35, Bayes ceiling 0.750): mech-layout (0.708, ≤ 1,723 KiB) beats every schema-matched baseline at 2 MiB, all run with their calib-tuned selections: routeL tau 1.1 by +0.031 [0.010, 0.052], routeL tau 0.8 by +0.054 [0.025, 0.083] (ahead on 10/10 seeds; post hoc R7-DEC-2), replayL by +0.040 [0.021, 0.058], replayLx by +0.055, kNN by +0.071, derppL by +0.096 (n 10). The tau-0.8 routeL is worse than the tau-1.1 one under the weak cue (−0.023 [−0.040, −0.006]), so the margin is not the tau-1.1 merge artefact; versions discovered from outcomes beat versions discovered from the cue alone when the cue is noisy — [EMP-ours] reviews/R7/REPORT.md §1, §2, §3, experiments/R7-CONF-EB4H, R7-CONF-EB4HPH
- [C-R7-6] E-B4 long stream (480 tasks, 30,720 rows): mech-layout's measured state grows with its raw archive to 8,058-9,027 KiB (> 2 MiB in 10/10 seeds; 60 s CPU) and it scores 0.938, behind 1 MiB constant-memory schema-matched baselines (1M-replayL +0.011 [0.003, 0.019], 1M-routeL +0.010 [0.002, 0.017]) and plain MLP replay (1M +0.013 [0.001, 0.026]); at a budget that binds the replay buffer (1 MiB ≈ a quarter of the stream) routeL and replayL are equivalent (−0.002 [−0.007, 0.003]); a 16× larger buffer adds only +0.003 (replayL) / +0.011 (kNN), while routeL's 16 MiB arm (+0.014) gains from a wider feature map (D 360 vs 88), not from storage of rows — [EMP-ours] reviews/R7/REPORT.md §1, §3, experiments/R7-CONF-EB4LONG, R7-CONF-EB4LONGPH
- [C-R7-7] Of the 26 R7 predictions frozen before any R7 confirmation run, 17 held and 9 were refuted: routeL beats mech-layout / replayL (C6, C7: tie-inconclusive at the registered tau), more replay steps tie (C9: advantage), derppL ties replayL (C10: reversed), weak cue removes mech-layout's margin (H1, H2: it grows), buffer size does not matter on the long stream (L6, L7: small reversals), routeL width does not matter (L8); of 12 post-hoc predictions 7 held and 5 were refuted (PH-5; PH2-1, -2, -3, -6) — [EMP-ours] reviews/R7/REPORT.md §2
