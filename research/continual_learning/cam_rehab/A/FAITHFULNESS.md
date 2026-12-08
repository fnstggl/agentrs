# The CAM research copy (Stage A): what is faithful and every simplification

REHAB-A, session 2. Code: `cam_rehab/common/camrehab/`; CAM source copy: `cam_rehab/common/camlive_c8db8c48a/`
(byte-identical blobs of c8db8c48a, `PROVENANCE.json`). Built on `audit/scripts/cam_baseline_probe.py` (same modules,
same `adamw_cam` grouping, same `cam_step` recipe, now inside a full schedule). Symbols verified in `SYMBOLS.md`.
Tags: [CODE file:line@c8db8c48a] for live behaviour; the research-copy behaviour is [CODE camrehab/<file>].

## 1. Faithful (CAM code imported unmodified, or CAM's logic re-implemented line by line)

| component | research copy | source of truth |
|---|---|---|
| ExperientialCore, DecisionTrunk, FeatureMap, CandidateAttention, GoalValueHead, OutcomeHead, LatentTransition, FastPrior, FastBeliefState, online_nll, transition_nll, nstep_parts, LCLConfig, LCLState, RestartBetting, tilt, experiment_dist, bet_increment | imported verbatim | `camlive_c8db8c48a/` |
| z = DecisionTrunk(b, e_a, e_g) + CandidateAttention(e_a, h, pad); phi = FeatureMap(z, e_q) | `model.latent`, `model.features` | [CODE predict/lcl.py:336-341] |
| parameter groups `experiential` / `heads`; AdamW per group, wd 0.01 on >= 2-D only, betas (0.9, 0.999), lr 1e-4 / 3e-4, clip 1.0 per group, linear 8-step warm-up per group then constant | `learner._make_opt`, `apply_step` | [CODE credit/learner.py:414-441, 1475-1481]; configs/cam_live.yaml optim |
| max_share 0.9 balancing of the experiential gradient across providers | `apply_step` | [CODE credit/learner.py:1446-1453] |
| per-decision LCL steps: 3 per decision, only the named provider (retention excluded), same optimizers | `run_providers` | [CODE credit/learner.py:380-403; lcl_agent.py:632-635; configs/cam_live.yaml:208] |
| LCL loss: batch 12, newest decision always, recent share 0.6 from the current/previous objective, n-step 3, gamma 0.9, bootstrap max over candidates from the ONLINE network under no_grad (no target network), clamp [0,1]; verified head on matured labels only; pending verification -> r_obj 0 | `lcl_rows`, `lcl_targets`, `LCLProvider` | [CODE predict/lcl.py:308-429] |
| matured trigger: >= 4 independent matured units, steps = min(8, units // 4); batch 16 with fresh share 0.25 then replay strata (recent .30, informative .20, success .125, failure .125, delayed .15, family .10) | `poll`, `learn`, `_sample`, `store.sample_ids` | [CODE credit/learner.py:652-697; credit/replay.py:64] |
| world model: NLL of the realised outcome from z_chosen + latent transition to a DETACHED b_next produced by the same network | `WorldProvider` | [CODE predict/providers.py:54-66, 154-231] |
| fast prior: ALPaCA-style prequential NLL through FeatureMap / FastPrior | `FastPriorProvider` | [CODE predict/providers.py:233-300; nn/fast.py:649] |
| retention: AnchorSet of reference b and z_chosen (first come, <= 256 per family, last 64 records of a closed objective), MSE relative to the reference mean square, 8 anchors evenly over families, only in matured updates | `AnchorSet`, `RetentionProvider` | [CODE credit/retention.py:59-183; agent.py:1520-1526] |
| promotion: every 24 matured frequent updates (+ run end), validation = negated held-out losses on held-out objectives (15 %, by hash), retention = neg world loss + decision agreement on retention sets (first 24 records), max validation drop 0.5, max retention drop 0.1, baseline = last promotion of the SAME run (none at a run's first promotion), fail closed without held-out evidence, refusal -> rollback of weights / schedule / fast state with AdamW moments cleared | `PromotionManager`, `promote`, `rollback` | [CODE credit/checkpoint.py:919-999, 1147-1209; agent.py:326-329, 4264-4400] |
| warm start: new checkpoint root (no promoted baseline), fast state reset to the learned prior, experience store fresh except retention records, optimizer moments + schedules carried, betting state carried | `warm_start` | [CODE agent.py:4580-4670] |
| fast state: FastBeliefState(forgetting 0.999, change_h 12), updated at maturity with phi cached at prediction time (stale by design) | `fast_update` | [CODE nn/fast.py:704-988]; audit §6 |
| authority: alpha = 4 x level(ordinary betting test) x reliability; probe 0.1 executes pi_L, experiment 0.15 executes pi_X; exact mixture propensity mu; tests updated at maturity with bet_increment | `CamAgent.policy`, `_on_verified` | [CODE predict/lcl.py:519-560, 620-806; configs/cam_live.yaml:206-210] |
| persistent core state disabled | `encode_context(state=None)` | [CODE nn/persist.py:75-76] |

## 2. Simplifications (each a deliberate deviation; none increases learned-policy authority)

1. **Scale.** d_model 64 / 2 layers / 4 heads / d_ff 128 / 4 slots / F 16 / head hidden 64, versus 768 / 6 / 12 /
   1024 / 8 / 128 / 256 live. Trainable parameters: 316 k (222 k experiential + 94 k heads) versus 85.6 M live
   (mapping by module: `results/cam_rehab/A/param_map.json`).
2. **Frozen 9B backbone -> fixed proxy.** `FrozenProxy` = fixed random tanh features of the raw item / action / goal
   vectors (buffers, never trained). Stands in for the backbone embedding + detached `sem_proj` (both frozen live).
   **LoRA + LatentBridge (21.2 M) are absent**: live they changed 0.4 % over the lineage and all 6 run-22 slow steps
   were reverted (audit §2.2), so the slow timescale, its held-out guard and `_project_update` (used only by the slow
   step) are not exercised.
3. **Backbone proposals and prior.** The environment proposes 6 candidate actions; the LLM's base distribution p_base
   is replaced by uniform (`parametric`) or by an in-context proxy (kernel estimate over the last 24 verified
   decisions: `context`, `combined`, `cam_live`).
4. **Tokenizer.** `VectorTokenizer` (trainable content / kind / exact-value channels) replaces ExperienceTokenizer;
   elapsed time enters through the core exactly as live.
5. **Heads not modelled:** lcl_intent (no intermediate-outcome repertoire; live it never received a label),
   predict_evaluator, predict_policy (trained by the meta-learner), predict_consequence (+ its own per-decision AdamW
   refresh), predict_content, predict_downstream (never trained live), credit_cocoa, credit_rudder, R_psi + the
   meta-learner (never changed live). Therefore two of live's four write paths are absent: the meta-learner's direct
   functional update of predict_policy + exp.trunk (53 updates, ~4 % of step length in run 22) and the consequence
   refresh. In the research copy every write goes through `CamLearner.apply_step` (+ rollback / load).
6. **World head:** a Gaussian OutcomeHead on z_chosen predicting the realised next-observation change, instead of
   WorldHeads over outcome kinds and queries.
7. **LCL:** no hindsight relabelling and no intent loss (no intermediate outcomes); U = Q(a|O) + P_verified(a) (no
   repertoire term, no planning advantage, no reward residual); no support weights (all proposals supported), no
   diverse exploration q_div, no recovery mode.
8. **Objectives.** An LCL objective / trajectory is one episode (<= 6 decisions); a run is many objectives of one
   task family. Live objectives are run-long. Consequence: retention sets are frozen per (family, run) and anchors are
   added at every episode end.
9. **Decision agreement** (promotion retention metric) uses argmax U of the learned values instead of argmax of the
   meta-trained policy head (not modelled).
10. **Anchors keep their records across warm starts** (live keeps anchor ids and reference outputs; whether their
    records survive the fresh store is not established) — an assumption favourable to retention.
11. **Verification:** the evaluator computes outcomes and delivers them 2 decisions later; no signatures (the
    learner runs in a separate process and never receives truth other than its own verified outcomes).
12. **Activation checkpointing** in the core is switched off (identical values and gradients; speed only).
13. **Validation metrics** for promotion are held-out world NLL and held-out LCL loss (live: every provider's
    held-out loss).

## 3. Observed consequences of the faithful schedule worth knowing before reusing the copy

- After a refused promotion CAM's rollback clears the AdamW moments (live behaviour). In all six CAM-REHAB-A1
  lifetimes the last run-end promotion was refused, so every saved final state (`agent_final.pt`) carries weights and
  schedule steps (3,148 in the sparse arm) but EMPTY optimizer moments; a continued lifetime therefore starts with
  full-learning-rate Adam steps without warm-up.
- The promotion gate's decision-agreement metric is an argmax over learned values on 24 records; when the values are
  near-ties (sparse regime, ~3e-7) it fluctuates and triggers refusals / rollbacks that are not evidence of forgetting.
