# CAM Live research integration report (DIRECTIVE Part 5 §30 Stages A-F; Part 6 items 1-10)

Coordinator synthesis, session 2, 2026-12-09 ~07:40 UTC. Every number below is copied from a generated report and
cited.

**Scope.** Research copies only:
- CAM Live's own modules, byte-identical at c8db8c48a (`cam_rehab/common/camlive_c8db8c48a/`, `PROVENANCE.json`),
  at CPU scale: 316 k trainable parameters vs 85.6 M live (`cam_rehab/A/FAITHFULNESS.md`);
- controlled tasks plus CAM's own LabWorld (byte-identical copy).

**Isolation.** Nothing was deployed. Live CAM was never imported, run or signalled. No learned-policy authority was
raised: every CAM-type arm acts through CAM's unchanged betting test; "full authority" is a counterfactual
measurement only.

**Teams and sources.** Builders REHAB-A, REHAB-B and REHAB-C; independent reviewers REHAB-VERIFY (A and B) and
REHAB-C-VERIFY (C). Sources:
- `cam_rehab/A/RESULTS.md`, `cam_rehab/B/RESULTS.md`;
- `results/cam_rehab/C/REPORT.md` (final; with a coordinator post-hoc note) and
  `results/cam_rehab/C/CAM-REHAB-C1/LEVEL6_HOLM.md`;
- `reviews/repro/REHAB-VERIFY_INDEX.md`, `reviews/repro/REHAB-C-VERIFY_INDEX.md`.

**Conventions.** Intervals are 95 % paired t-intervals over seeds. "Normalised return" = held-out verified return
normalised per world between random and oracle.

## 0. Answer in one paragraph

**Genuine parametric learning in CAM that improves its decisions beyond what a memory of the same verified experience
gives is not established at research scale.**
- CAM's neural learning does improve verified returns over its own initial parameters where outcomes are informative:
  markov +0.42 [0.29, 0.55] (n = 20); CAM's own LabWorld +0.30 (n = 10).
- It is never better than kNN retrieval over the same verified decisions. On markov kNN is better by +0.21
  [0.10, 0.31].
- With a multiplicity correction, 0 of 30 CAM-type neural (task, arm, policy) combinations pass Level 6, i.e. beat
  both their initial parameters and kNN.
- The rehabilitated CAM, with REHAB-B's components wired in, is not better than existing CAM on any task, and is worse
  on markov (−0.09, n = 20).
- The components themselves work as engineered, mostly bitwise:
  - a unified transactional operator;
  - information-gated updates;
  - a persistent versioned analytic head;
  - lineage retention baselines;
  - fresh-process persistence.

  They fix the audit's integrity failures (bypasses, warm-start loss of the fast layer, promotion of degraded
  checkpoints, restart semantics), but none measurably improves decisions.
- The only arms that beat retrieval are mechanism-library arms with a planner. The independent review traced most of
  that advantage to the planner's hand-coded goal parse; learned versioned statistics were needed only where old
  regimes recur.
- In CAM's live-like sparse regime nothing learned can influence behaviour (authority 0, U ≈ 3e-7, capability slope
  0.000 per warm start).

## 1. Stages A-F

| stage | built (where) | key evidence | verdict | independent check |
|---|---|---|---|---|
| A faithful existing CAM | REHAB-A, `cam_rehab/common/camrehab/` (CAM modules unmodified; full LCL schedule, matured updates, replay strata, retention, promotion, warm start, betting authority) | Reproduces the audit's run-22 signature in a live-like regime: per-decision LCL steps carry 87 % of step length with targets ~5e-4; authority 0 in 100 % of decisions; core stable rank → 0.31; every granted first promotion after a warm start would have been refused with a carried baseline [A1] | reproduced | REHAB-VERIFY: A1 reproduced; REHAB-C reran A2's cam_live bitwise |
| B cumulative analytic head | REHAB-B `VersionedAnalyticHead` + `FeatureSnapshot` (float64 NIG statistics per hashed feature version, forgetting 1.0, exact backfill on re-versioning, fail-closed load) | Equals CAM's FastBeliefState(forgetting 1) and the joint posterior to ≤ 1.4e-13. CAM's fast layer loses 0.39 [0.13, 0.65] MSE at every warm start; persisted heads lose 0 [B3]. In decisions, analytic head enabled vs disabled: n.s. on every task (markov +0.02, recurring +0.04, delayed −0.01, silent_rare +0.05, labworld −0.03; n = 20/10) [C1] | exact and persistent; no decision benefit | not independently rerun (B3) |
| C versioned mechanism heads | REHAB-C `mechagent` (RES-E MechLearner NIG world model + particle-rollout planner; `mech` at fixed authority 4, `mech_gated` under CAM's betting test); C0 gate | Beats its reset and kNN on recurring / delayed / silent_rare (7 of 16 combinations Holm-significant). Loses to kNN on labworld (−0.33) and markov (−0.16, VERIFY). C0: 11-77 spurious version switches on dev families, 0-4 on fresh ones | narrowed: on delayed the gain is the goal-parse planner (ridge world model matches, kNN transitions pass Level 6); versioned statistics needed only on recurring, with all of the margin on the older regime | REHAB-C-VERIFY (20 fresh seeds, registered controls) |
| D learning operator | REHAB-B `operator` + `adapter_a.Governor`, extended by REHAB-C (`GovernorC`) | Governed == ungoverned bitwise (3/3 seeds; C: 5/5 + identical weight digests); 618/618 rejected transactions restored bitwise; six write paths outside the learner found in CAM's schedule [B1, B6]. Information gate (tau 1e-3 nats) skips 73 % of updates in the sparse regime, final KL unchanged, less rank decline [B2] | works as engineered; integrity, not decisions | REHAB-VERIFY: 2/12 bypasses missed (Python RNG, train/eval flag), fixed in C. REHAB-C-VERIFY: context / retrieval memories, store records, archive and the model_init flag are still not sealed |
| E cross-run retention | REHAB-B `LineageGate` (historical bests per retention set across the lineage, noise-aware; refusals roll back to the last promoted state incl. optimiser moments) | Blocks the live runs 20 #1 and 22 #1 that CAM promoted; synthetic lineages: CAM promoted 14 of 24 degraded attempts, lineage 0, with 0 false blocks [B4]. CAM's argmax-agreement retention metric drops in 20/27 attempts vs verified-capability drops in 5/27 | blocks degraded checkpoints | REHAB-VERIFY: 0/76 degraded admitted, but an oracle-capability gate with 2/5 false blocks |
| F decision usefulness | REHAB-A A2, REHAB-C C1: frozen CAM, existing learned CAM, new learner disabled / enabled, retrieval-only (kNN) and parametric-at-init, all at matched episode budgets | See §2 | neural parametric learning ≥ initial parameters on informative tasks, never > kNN | REHAB-VERIFY (A2 corrected: +0.34 not +0.94; gate +0.08 not +0.55); REHAB-C-VERIFY re-derived C1 exactly |

## 2. Stage F (Part 6 item 6): what improves verified held-out returns

From `results/cam_rehab/C/REPORT.md`, final. Values are paired Δ normalised return; ">0" / "<0" = CI excludes 0;
n = 20 for markov / recurring / delayed and n = 10 for silent_rare / labworld.

| contrast | markov | recurring | delayed | silent_rare | labworld |
|---|---|---|---|---|---|
| existing learned CAM vs original frozen CAM (executed policy) | +0.44 >0 | +0.00 | +0.04 | −0.04 | +0.17 >0 |
| parametric knowledge vs its initial state (existing CAM) | +0.42 >0 | +0.00 | +0.04 | −0.00 | +0.30 >0 |
| kNN retrieval vs existing CAM (executed) | +0.21 >0 | +0.12 >0 | +0.06 | +0.08 | +0.05 |
| rehabilitated CAM vs existing learned CAM | −0.09 <0 | +0.04 | −0.02 | +0.04 | −0.03 |
| operator + information gate + lineage gate (no analytic head) vs CAM | −0.11 | +0.01 | −0.02 | −0.00 | −0.00 |
| new learner (analytic head in U) enabled vs disabled | +0.02 | +0.04 | −0.01 | +0.05 | −0.03 |
| authority withheld by the betting gate (existing CAM) | +0.05 | +0.10 | +0.12 >0 | +0.05 | +0.00 |

Readings:
1. Learned parameters help where verified outcomes are informative and the task is near-Markov in the current
   observation (markov, LabWorld). They do nothing measurable on history-dependent tasks (recurring, delayed) or with
   long stretches of zero outcomes (silent_rare).
2. Memory-only retrieval over the same verified experience is at least as good everywhere.
3. CAM's betting gate withholds little; its cost is significant only on delayed.
4. No rehabilitation component changes returns.

## 3. Part 6 items 1-10

| item | where | result | status |
|---|---|---|---|
| 1 persistent analytic learning across warm starts | B3, C1 | exact (≤ 1.4e-13), no warm-start loss vs CAM's −0.39 MSE; no decision effect | done; integrate for integrity, not for returns |
| 2 evidence-aware updates | B2, C1 | information gating beats a budget-matched gradient-norm gate; prediction neutral; less rank decline; no return effect | done |
| 3 one learning operator for every write path | B1, B6, C | bitwise governed == ungoverned, rollback exact; remaining unsealed state listed (row D) | done with known gaps |
| 4 persistent cross-run retention baselines | B4 | lineage gate blocks degraded promotions that CAM made; oracle-capability caveat | done; needs a non-oracle capability measure |
| 5 direct functional plasticity | A3 | no loss of functional plasticity after either lifetime despite a 65-69 % stable-rank drop; weight-spectrum proxies did not predict plasticity | done |
| 6 independent decision-usefulness evaluation | A2, C1 + VERIFY | §2 | done, independently re-derived |
| 7 prediction accuracy vs value calibration vs behaviour | A §5 (321 points, cluster bootstrap) | behaviour tracks within-decision discrimination of verified outcomes (pooled AUROC ρ +0.57 [0.32, 0.79]), not world-model accuracy or value calibration (ρ −0.02); in the live-like regime authority 0 and U ≈ 3e-7, so no learned quantity can affect behaviour | done |
| 8 fresh-process persistence | B5, C (REX) | train → save → SIGKILL → fresh interpreter → restore: state digest and predictions bitwise; continuing equals the never-restarted twin in all 333 entries; REX-CAM decisions identical after archive deletion and hard kill in 86/86 cells | done, independently reproduced |
| 9 ablations of the 86 M parameters | A4 (n = 3) | only the decision path (DecisionTrunk, CandidateAttention, verified head) contributes measurably; no detectable contribution from training the ExperientialCore (36.6 M live), tokenizer, feature map, fast prior, world / transition heads or retention provider (46.8 M of 54.1 M modelled parameters), on near-Markov controlled tasks | done; transfer to long-history live tasks is a hypothesis |
| 10 simplified mechanism-learning CAM variant | C1: REX-CAM, mech / mech_gated | REX-CAM is not refuted against existing CAM (CAM beats REX by ≥ 0.05 on 0/3 tasks); pooled readouts-vs-reset +0.05 [0.02, 0.07]; fails Level 6 on 20 fresh seeds. mech: see row C | done |

Warm-start drift (C2, registered random-walk test):
- Existing CAM's parameter drift across warm starts is directed, not a random walk. In the sparse regime the
  successive-increment cosine is +0.26 [0.23, 0.30]; VERIFY's sign-flip test agrees (p 0.016-0.031 per seed).
- Capability slope is 0.000 per run.
- The rehabilitated copy moves 0.47 [0.44, 0.50] as far per warm start. The upper bound is 0.50, so the registered
  "stops it" criterion (CI entirely below 0.5) is just missed.
- The implemented MSD exponent is not the registered single-origin one; the verdict is unchanged (VERIFY).

## 4. What to integrate into the continual-learning candidate (research recommendation; no deployment)

Recommend (integrity value demonstrated; no decision value claimed):
1. **The unified operator.** Extend it to seal the context and retrieval memories, store records, archive and
   initialisation flags first.
2. **Fresh-process persistence of the full governed state.**
3. **Persistent versioned analytic heads** in place of reset-at-warm-start fast state.
4. **A lineage retention gate measured on verified capability, not argmax agreement.** The current gate uses oracle
   capability sets, so a non-oracle measure is needed first.

Do not claim, on present evidence:
- that any of these improves CAM's decisions;
- that neural parametric learning beats retrieval;
- that the mechanism library learns what helps (beyond recurring regimes).

Where the evidence points:
- The decision-relevant quantity is within-decision discrimination of verified outcomes, at the authority actually
  granted.
- In CAM's live-like regime there is almost no verified information to learn from, and no authority for anything
  learned to act through.
- Learning machinery cannot fix the absence of verified signal. The directive forbids raising authority to force an
  effect, and nothing here does.

## 5. Open problems (KB: Q-REHABC-*, Q-RCV-*)

- An arm that learns the goal semantics from outcomes (removing the goal-parse confound).
- A minimal two-version routed model as the recurring-regime control.
- A non-oracle lineage capability measure.
- The regime id in evaluation episode ids (`rehab_c/tasks.py`) should be removed even though no arm reads it.
- The ablation result (item 9) on tasks that need long histories.
- A CAM-scale (85.6 M) rerun of the decisive Stage F contrasts.
