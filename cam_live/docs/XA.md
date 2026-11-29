# XA — where the experience-to-action pipeline fails (directive 2026-11-29d, D1 §3 / D2 §3)

Workstream XA, 2026-11-29. Read-only on code. Probes: `docs/verification/repro/xa/`; numbers: `docs/evidence/XA/`;
run outputs: `runs/cam_live/xa/` (frozen code `code_c78b1b26`, Ornith embedding caches, features, the Ornith
workshop run). Everything below is measured on the full-size CAM network (50m experiential core, encoders, trunk,
world / evaluator / policy / content / consequence heads) on **Ornith-1.5-9B** representations unless a line says
Qwen3-4B; never a reduced proxy.

**Question.** When CAM prefers action A over action B, does A lead to better consequences?

**Answer (short).** No. For the objective quantity, CAM's preference between actions of the same kind is at chance
(0.47-0.55 pairwise against the oracle; 0.5 = chance). Its learned score does not encode the difference either.

- **Where it fails: goal-relevant consequence prediction.** No network predicts how much an action advances the
  objective, although CAM's own experience contains it (counting 0.74) and the decision latent z largely carries
  it.
- **What works.** Ornith beliefs stay distinct, and history-dependent facts reach z (probes 0.73-0.74).
  Execution-level predictions (refused / ok / new) are learned through EU's readout, but they are not connected to
  goal value.
- **The fix.** A z-head refreshed during the run fixes prediction: 0.74 fresh, 0.83 with same-mechanism lifetime
  knowledge.
- **The next bottleneck.** LA's authority calibration trusts such well-ranked but noisy-outcome predictions only at
  ρ 0.1-0.2. Without a ranking-sensitive reliability for that family they barely reach behaviour.
- **Not binding yet:** candidate generation.

## Data and controls

| source | situations | candidates | oracle | used for |
|---|---|---|---|---|
| live attempt 5 (`discord-100-planning-20261129T131315Z`) | 58 decisions (86 records) | Ornith-generated + schema walker, 16 per decision | none | stages 1-3, 5, 6 |
| live attempt 6 (`…171241Z`), snapshot at 18:24 (25 decisions) and the final records (53) | | Ornith | none | 1-3, 6 (repetition loop) |
| LA's workshop runs (`runs7` B/Cr2 world seeds 0-2, `runs10` B/Cr2 world 0; 8 runs x 90 decisions) | 720 | Qwen3-4B-generated, 8 per decision | hidden mechanics (`eval/workshop.py`), cooldown-aware | 1-7; Ornith-recomputed |
| XA's Ornith workshop run `XAo` (attempt 6's configuration, warm start from ckpt_00000064, world 0, 2 x 12 decisions) | 24 | Ornith-generated | yes | 4, 7 with Ornith's own generation |

The oracle is evaluation-only: the hidden expected units of each candidate / the world's best, 0 for a read or a run
its station's cooldown would refuse (as `eval/workshop.py:policy_quality`). No learner ever sees it.

Weights: **fresh** (seeded initialisation), **cq1o** / **cq2o** (EU's Ornith checkpoints: OC's core + the consequence
head trained on 20+ stores), **ck64** (live attempt 5's final checkpoint, 81 M trainable). Controls: history-free
(window = goal + tools), newest-item-only, shuffled history (items permuted, times re-sorted), action-free (a
prediction that does not read the candidate ranks at 0.5 by construction; it is the chance line of every ranking
table), untrained vs trained weights, and oracle-free counting baselines computed from the run's own realised
outcomes (what a learner with the same experience could know).

## Stage-by-stage verdicts

Ranking numbers are within-decision pairwise accuracy of a signal against the oracle over pairs of offered runs
with different oracle values (0.5 = chance = any action-free prediction; 95 % interval over decisions), unless
stated. "Counting" = the oracle-free estimate from the run's own realised outcomes (mean units of the same station x
recipe, then of the station, then of all runs; 0 while the station's cooldown is running).

| stage | verdict | key number (control) | evidence |
|---|---|---|---|
| 1 representation: distinct beliefs | **works** (on Ornith) | belief pairwise relative distance, workshop situations: fresh 1.04, cq1o 0.96, ck64 0.78 (history-free 0.14-0.17); live 0.74 / 0.67 / 0.56. No collapse like EU's Qwen 0.52 → 0.05 | `model_stages.json` geometry |
| 2 history / semantics reach z | **partially** | probes held out by world: "candidate's station in cooldown from a run before the newest action" z 0.73 (history-free 0.54, shuffled 0.65), readout r 0.78; "this action's earlier yield ≥ 3 units" z 0.74 (history-free 0.18-0.41); same with fresh weights. Training lowers the history's share of z: ‖z_full − z_newest-only‖/‖z‖ 0.23 fresh → 0.14 ck64 | `model_stages.json` probes, sensitivity |
| 3 actions → distinguishable predicted consequences | **fails** for the goal quantity; **works** for execution outcomes in-run | among the offered runs of a decision, within-decision sd of the hidden expected units 1.79 (XAo, Ornith) / 1.35 (Qwen), of the world model's predicted units 0.20 / 0.32, of LA's calibrated x 0.015 / 0.030; recomputed ck64 world-model units 0.015 (counting 1.5); live Q_raw range 0.003; attempt 6's consequence head saturated (p_ok, p_new ≈ 1.0, within sd 0.001) | `runs_spread.json`, `model_stages_q.json` spread, `recorded.json` live |
| 4 predictions rank actions by actual consequences | **fails** | units prediction: recorded Qwen 0.52 [0.49, 0.53], recorded Ornith (XAo) 0.55 [0.42, 0.62], recomputed Ornith 0.47-0.52 for every weight set incl. fresh and every history condition; counting 0.74 [0.73, 0.76] (Ornith XAo 0.72); in-run consequence p_ok 0.69 (XAo: cooldown refusals) | `recorded.json`, `ornith_workshop.json`, `model_stages.json` rank |
| 5 goal value: mis-scaled or uninformative | **uninformative** | LA's Q among runs 0.52 (Spearman +0.06) Qwen, 0.55 (+0.03) Ornith; oracle-on-prediction slope within decisions −0.92 (ck64); trained world-model ranking = untrained one (Spearman 0.90 ck64 vs fresh); Q's 0.72 on all candidates is the run-vs-read zero (is_run alone 0.75) | `recorded.json`, `model_stages_q.json` scale, rank_agreement |
| 6 predictions reach selection | **path works; authority caps it** | rule replay (720 decisions): recorded +0.053 over the prior, learned predictions ablated +0.050 (TV 0.018); oracle injected +0.071 at the earned budget (~0.25 nats), +0.123 at 1 nat; a 0.83-ranking refreshed z-head injected earns ρ 0.19 and gives +0.052 / +0.086 (ablated +0.050 / +0.071); live attempt 5 ablated TV 0.0017, 0 / 58 argmax; attempt 6 loop: Q does not separate repeats (AUC 0.20), selection = π0 | `ablation*.json`, `a6_loop.json` |
| 7 candidate generation excludes preferred actions | **not yet binding** | best feasible run absent: Ornith 92 %, Qwen 76 %; best offered / best feasible 0.785 / 0.657; counting-best absent 25 % / 62 %; realised 0.32 / 0.13 of the feasible best | `ornith_workshop.json`, `recorded.json` |
| calibration / authority | **works against noise; too slow for good noisy-outcome predictions** | reliability of the recorded unit predictions 0.07 (correctly low); refreshed z-heads ranking 0.74 / 0.83 earn only 0.09 / 0.19; oracle 0.43 | `ablation*.json` |

## 1-2. Representation and history (Ornith recomputation)

`xa_model.py` recomputes, for every executed record and every history condition, the belief b, every candidate's z,
the consequence head's readout r and predictions, the world model's predicted mean of every query the candidate was
asked (network alone: fast layer at its prior), the goal evaluator and the policy head. `xa_analyse.py` measures.

| weights | b distance, workshop (history-free) | b distance, live | z chosen, workshop | z within a decision | ‖b_full − b_newest‖/‖b‖ | ‖z_full − z_newest‖/‖z‖ |
|---|---|---|---|---|---|---|
| fresh | 1.04 (0.17) | 0.74 | 0.91 | 0.69 | 0.38 | 0.23 |
| cq1o / cq2o (same core) | 0.96 (0.16) | 0.67 | 0.88 | 0.70 | 0.35 | 0.21 |
| ck64 | 0.78 (0.14) | 0.56 | 0.80 | 0.69 | 0.25 | 0.14 |

- No collapse on Ornith: training contracts the beliefs by a quarter, not tenfold (EU's Qwen replay: 0.52 → 0.05-0.08).
- z is spread by the action: within a decision the candidates' z are as far apart (0.69) as the chosen z of different
  decisions (0.80-0.91).
- The history beyond the newest item moves b by 25-38 % and z by 14-23 %, less after training.

Linear probes (standardised, PCA 32, L2 by leave-one-run-out; trained on world-0 runs, tested on worlds 1-2;
the facts exclude the newest executed action, so they are not in the immediate observation):

| fact (latent) | fresh full | ck64 full | ck64 history-free | ck64 newest item only | ck64 shuffled |
|---|---|---|---|---|---|
| candidate's station still in cooldown (z) | 0.73 | 0.73 | 0.54 | 0.74 | 0.65 |
| same, readout r | 0.78 | 0.78 | 0.70 | 0.76 | 0.74 |
| this station x recipe yielded >= 3 units earlier in the objective (z) | 0.74 | 0.74 | 0.18 | 0.69 | 0.67 |
| same, readout r (values = kind: no quantities) | 0.49 | 0.62 | 0.78 * | 0.69 | 0.59 |
| a run with >= 5 units happened before the newest action (b) | 0.89 | 0.88 | 0.53 | 0.78 | 0.71 |

(*) history-free r reads only goal and tool items, so its 0.78 is an action-identity confound (the generator offers
the same favourite runs in every world); the z-history-free 0.18 is the same confound reversed.

Verdict: the decision-relevant history (cooldowns, what this action yielded before) is in z, at the same level
with fresh and trained weights. It is information the architecture and Ornith's embeddings provide, not something
CAM learned, and nothing downstream reads it for value (stage 4). Live probes (attempts 5 and 6, train on one,
test on the other, n = 53 / 86) are too small to separate conditions and are reported in `model_stages.json` only.

## 3-5. Predicted consequences, their ranking, goal value

What CAM recorded (`xa_recorded.py`, every candidate of every decision; runs only, i.e. the choice between offered
station x recipe runs; `recorded.json`, `ornith_workshop.json`):

| signal | Qwen-CAM, 720 decisions: pairwise acc [95 %] / Spearman | Ornith-CAM XAo, 24 decisions |
|---|---|---|
| oracle-free counting, lifetime of the run (cooldown-aware) | **0.74** [0.73, 0.76] / +0.66 | **0.72** |
| counting within the objective only | 0.66 / +0.68 | 0.68 |
| backbone prior (log-prob) | 0.47 / −0.07 | 0.48 |
| world model, predicted units of the run | 0.52 / +0.03 | 0.55 |
| LA's calibrated declared family x(a) | 0.55 / +0.13 | 0.55 |
| LA's Q | 0.52 / +0.06 | 0.55 |
| consequence head p(ok) (in-run refresh on) | 0.50 | 0.69 |
| consequence head p(new) | 0.47 | 0.52 |
| policy head logit | 0.55 | 0.72 |
| goal evaluator / imagination / VOI | 0.51 / 0.54 / 0.53 | 0.36 / 0.61 / 0.55 |

On all candidates (runs and reads) Q scores 0.72, but a constant "is it a run" scores 0.75: that is the structural
zero LA assigns to actions without an attributed outcome, not learned value. The Ornith p(ok) and policy numbers
come from 24 decisions with 7 cooldown refusals: they rank runs whose station was just used below the others.

Recomputed on Ornith for every weight set (`model_stages_q.json`, `model_stages.json`; all runs incl. those in
cooldown):

| weights | world-model units | p(ok) | p(new) | evaluator | policy | units: within-decision sd (counting 1.5) |
|---|---|---|---|---|---|---|
| fresh | 0.53 [0.51, 0.55] | 0.47 | 0.45 | 0.58 | 0.51 | 0.036 |
| cq1o | 0.52 | 0.47 | 0.57 | 0.56 | 0.52 | — |
| ck64 | 0.47 [0.46, 0.49] | 0.53 | 0.53 | 0.54 | 0.52 | 0.015 |

History-free and shuffled windows move these by at most ±0.05 (history-free slightly lower), all near chance. The trained world model's ranking of the
candidates is the untrained one (within-decision Spearman ck64 vs fresh 0.90 [0.90, 0.91]): what varies is the
random-feature response to the action encoding, not learned value. Within-decision slope of the oracle on the
predicted units: +1.04 fresh, −0.92 ck64, with a predicted range of 0.04-0.10 units against the oracle's 0.6 of the best run's expected yield (about 3.5 units; best
expected yield 7.4 / 5.6 / 2.8 units in worlds 0 / 1 / 2).
**Verdict (5): uninformative, not mis-scaled** — rescaling a signal whose rank is at chance amplifies noise.

Live: CAM's learned values are flat because the declared family (`membership.confirmed`) never moved in any live run;
Q_raw's median within-decision range is 0.003 (attempt 5), the world model's membership prediction varies by sd
0.036 within a decision vs 0.011 between decisions (ck64) — noise around zero. The consequence head is the only
candidate-specific learned signal, and by attempt 6 it had saturated (p_ok and p_new ≈ 1.0 on nearly every
candidate, within-decision sd 0.001): the in-run refresh fitted the live base rates (almost everything executes and
returns something new).

## Where is goal value learnable? (causal tests on the same Ornith features)

Target: the declared goal-relevant consequence, the units an executed run produced (environment-reported, realised;
the oracle only scores). Scored on the offered runs the cooldown would accept (pairs with different oracle values),
held out by run. Training data: the executed runs of the training runs (79 for world 0, ~100-160 for two worlds).

| pathway | same mechanics (train world 0, held-out world-0 run) | other mechanics (train two worlds, test the third: w0 / w1 / w2) | evidence |
|---|---|---|---|
| oracle-free counting from the run's own history | 0.50 (this run repeats little) | 0.57 / 0.75 / 0.67 | `zprobe_rotation.json` |
| linear Poisson read-out of z, full window (fresh / ck64) | **0.87 / 0.85** [0.80, 0.87] | 0.46 / 0.40 / 0.25 (fresh), 0.48 / 0.39 / 0.27 (ck64) | `zprobe.json`, `zprobe_rotation.json` |
| same, history-free / shuffled window (ck64) | 0.88 / 0.80 | 0.27 / 0.23 / 0.37; 0.44 / 0.43 / 0.33 | same |
| consequence readout r (values = kind) | 0.69 | 0.63 / 0.55 / 0.36 | same |
| EU readout with values = "event" (exact quantities) + e_a, Poisson head, 40 epochs, 2 seeds | — | 0.50 / 0.43 / 0.47 (history-free 0.50 / 0.44 / 0.45, shuffled 0.49 / 0.45 / 0.42) | `learn_rotation.json` |
| action encoding alone / z, gradient-trained | — | 0.50 / 0.44 / 0.42; 0.51 / 0.44 / 0.37 | `learn_rotation.json` |
| the agent's own providers (world model + fast prior + content + consequence), 6 replay epochs from ck64 | **0.64** (untrained 0.45) | w1 0.51, w2 0.30 | `learn_wm.json` |
| in-context Bayesian linear regression on z (the fast layer's computation on z-PCA features, reset per objective, no training) | — | worlds 1-2: **0.59** [0.57, 0.63] (fresh and ck64 alike); on the readout r 0.48-0.50 | `fastblr.json` |

Reading:
- **For a fixed mechanism, value through the weights is learnable from z.** A linear read-out reaches 0.85-0.88 with
  any weights and without history, because z encodes the action. The agent's own world model on the same data
  reaches only 0.64, and the live learner gives it about 0.2 steps per decision. The objective and the update budget
  of the existing head miss what z can carry.
- **For a new mechanism, no trained pathway estimates value in context.** With this little data every trained read-out
  learns the training worlds' action-to-yield map and transfers at or below chance (0.25-0.55). Counting over the
  objective's own history reaches 0.67-0.75. Recovering this needs learning across many mechanisms (meta-learning),
  more than the 3 worlds here.
- **The designed in-context mechanism works on z but not on phi.** A Bayesian last layer on z features ranks unseen
  mechanics at 0.59. CAM's actual fast layer + world head (recorded) ranks them at 0.52. This matches EU's D-EU-2
  (phi collinear across candidates, so the fast layer acts as a shared intercept).

### In-run refresh of a z-head (prequential; `xa_online.py`, `online.json`)

Before each decision a Poisson GLM on z-PCA-32 (ck64) is refit to the executed runs seen so far (the limit of many
refresh steps), predicts every offered run, then the executed run's realised units join its data. Matched set: the
595 decisions where every arm has a prediction (pairwise accuracy among the offered runs the cooldown accepts):

| head | accuracy | by thirds of the run |
|---|---|---|
| fresh, this run's own experience only | **0.738** | 0.67 / 0.72 / 0.79 |
| counting over the run's earlier records | 0.664 | 0.58 / 0.63 / 0.70 |
| reset at every objective, as the fast layer resets (280 matched decisions; per-run 0.733) | 0.617 | — |
| lifetime from the same mechanism (the other run of that world), frozen | 0.768 | — |
| same-mechanism lifetime + in-run refresh | **0.833** | 0.84 / 0.81 / 0.85 |
| lifetime from other mechanisms, frozen | 0.40 | — |
| other-mechanism lifetime + in-run data (weight 3 / weight 30) | 0.44 / 0.52 | — |

- A head on z that keeps learning during the run, across its objectives, learns an unfamiliar mechanism faster
  than counting. z shares structure between actions, so one station's runs inform its other recipes.
- Resetting per objective, as the fast layer does, throws that away.
- Retention replay of other mechanisms' value data is harmful: with weight 3 the head stays at 0.44. For this head,
  retention has to be dominated by the current run or objective family.

## 6. Do predictions reach selection? (rule replay)

`xa_ablate.py`, `xa_ablate_blr.py` and `xa_ablate_kl1.py` replay LA's `calibrated_residual` (predict/trust.py, frozen code) over every
recorded workshop decision, in order, with the recorded choice fed back. Reliability is earned from the registry's
resolutions, recomputed for injected predictions against the realised units. On the 4 Cr2 runs the recorded arm
reproduces the recorded distribution (TV ≤ 0.012). Quality = expected oracle quality of the executed distribution,
relative to the prior as executed (0.093). Pooled over 720 decisions (`ablation*.json`):

| predictions of the declared units | earned budget (~0.25 nats) | 1 nat | 4 nats | LA reliability of runs |
|---|---|---|---|---|
| recorded | +0.053 [0.045, 0.061] | +0.072 | +0.078 | 0.07 |
| learned predictions ablated (reference level) | +0.050 | +0.071 | +0.076 | 0.07 |
| in-context BLR on z injected | +0.049 | +0.071 | — | 0.07 |
| counting injected | +0.058 | +0.084 | +0.105 | 0.13 |
| in-run refreshed z-head injected (0.74) | +0.053 | +0.074 | — | 0.09 |
| same-mechanism lifetime + in-run z-head injected (0.83) | +0.052 (budget 0.21) | +0.086 | — | 0.19 |
| oracle injected | +0.071 [0.062, 0.079] | +0.123 | +0.174 | 0.43 |

For scale: the best offered candidate scores 0.62 and the best feasible action 0.94. At 4 nats the KL used is
0.46-0.81 nats: the α ≤ 4 cap binds before the budget does.

- **Learned predictions add nothing at any budget.** Ablating them leaves +0.050 / +0.071 / +0.076. The rule's gain
  over the prior is the structural zero for reads plus authority.
- **Correct predictions reach selection, in proportion to their reliability and the authority.** The oracle earns
  ρ 0.43 and adds +0.018 / +0.052 / +0.096 over the recorded arm. Counting earns ρ 0.13 and adds +0.005 / +0.013 /
  +0.027. Even the oracle at 4 nats realises 0.27 against 0.62 available in the offered set: π0 anchoring is a
  real second limit.
- **Well-ranked predictions of noisy outcomes earn little trust.** The refreshed z-heads rank at 0.74-0.83, but their
  reliability reaches only 0.09-0.19: each realised unit count is a noisy Poisson draw, so their per-outcome log
  score barely beats LA's level reference. x is shrunk to ρμ + (1−ρ)m, and W+ (hence the budget) grows slowly. The
  0.83 head adds +0.015 over the ablated arm at 1 nat and nothing at the earned budget; the oracle adds +0.052.
- **Ranking alone does not earn trust.** The in-context BLR ranks at 0.59 but its naive predictive distribution
  never beats LA's reference forecaster in log score (ρ stays 0.07), so it changes nothing.
- **Live attempt 5:** the ablated arm against the recorded one gives TV 0.0017 and 0 of 58 argmax changes. KL used
  ≤ 5e-6 of 0.1, relevance never validated, W+ stays at 1.0.
- **Live attempt 6, decisions 30-53** (the repetition loop of 16 `sandbox.list_files` and 7 `internal.inspect`;
  `a6_loop.json`; exact repeats = same operation and arguments executed earlier in the objective):
  - p(new) partly separates repeats from the alternatives: 0.76 vs 0.92, AUC 0.62.
  - Q does not: AUC 0.20 (inverted), magnitudes about 1e-4.
  - Selection follows π0: the mass on repeats is 0.285 against π0's 0.291, KL 2e-7.
  - The one learned signal that sees the loop (p(new)) has no validated relation to the goal, so it never enters Q.

## 7. Candidate generation

| | Ornith-generated (XAo, 24 decisions) | Qwen-generated (720) |
|---|---|---|
| best feasible run absent from the offered set | 0.92 [0.79, 1.00] | 0.76 [0.73, 0.79] |
| best offered / best feasible | 0.785 | 0.657 |
| distinct runs offered per decision | 5.6 | 4.9 |
| the run counting would prefer, absent | **0.25** [0.08, 0.42] | 0.62 [0.59, 0.66] |
| among the generator's own calls only (no schema walker): best absent / best / feasible | 0.92 / 0.51 | 0.97 / 0.28 |
| realised: rule / prior, as a share of the feasible best | 0.32 / 0.32 | 0.13 / 0.10 |

The generator rarely offers the oracle's best action, but Ornith (with the walker) offers what an experience-based
learner would choose in 75 % of decisions, and the offered set's best is 0.785 of the feasible best while the rule
realises 0.32. Generation becomes the limit only after the value and authority problems are solved. That is where
Directive 1 §7 (learned intentions that condition generation) would start to pay.

## Diagnosis

The question was: when CAM prefers A over B, does A lead to better consequences? **No.** For the objective quantity,
CAM's preference among actions of the same kind is at chance (0.47-0.55 against 0.5). The only systematic preference,
runs over reads, comes from LA's structural zero, not from learning. Stage by stage:

1. **Representation (works, on Ornith).** Beliefs stay distinct. History reaches z: probes find cooldowns and an
   action's earlier yield at 0.73-0.74. EU's collapse (Qwen replay, core trained for 8 epochs) does not appear in Ornith's checkpoints, which were trained less (OC + live attempt 5's lifetime). Training lowers the history's share of z, which is worth watching but is not the bottleneck.
2. **Consequence prediction for the goal quantity (fails, the primary failure).** The world-model head's predicted units are nearly constant
   across actions and rank them at chance, whether weights are trained or fresh and whatever the history condition.
   After training it ranks the candidates exactly as the untrained network did. The same experience supports
   0.74 by counting, and 0.85-0.88 by a linear read-out of z for a known mechanism. Execution-level consequences
   (refused / ok / new) are learned and history-sensitive through EU's readout, but not linked to goal value. In
   live they saturate.
3. **Long-horizon valuation (fails; its target is absent).** Q is one-step. In live its declared family never varies,
   so even a perfect predictor would give a flat Q. Nothing values information or preparation.
4. **Reaching selection (path works; authority and π0 anchoring cap it).** Correct predictions earn reliability and
   move choices, within a budget that limits the oracle to +0.018 at the earned level and +0.096 at 4 nats.
5. **Candidate generation (secondary).** The offered sets contain actions worth 0.79 of the feasible best, and the
   rule realises 0.32.
6. **Calibration (works against noise, too slow for good predictions).** It correctly refuses authority to the
   current near-constant scores (ρ 0.07). But it also gives only ρ 0.09-0.19 to refreshed z-heads that rank at
   0.74-0.83, because their per-outcome log score against a level reference improves little on noisy counts.

So the binding stage is (2): **no network turns CAM's experience into a per-action prediction of goal-relevant
consequences**, although the information is in the experience and largely in z. Once (2) is fixed, which a z-head
refreshed in-run does (0.74-0.83), the next binding stage is the authority calibration of (4) / (6): LA trusts
well-ranked but noisy-outcome predictions only at ρ 0.1-0.2. Fixing calibration or authority
first would amplify near-constant scores; the operator's instruction rules that out and the ablation shows it would
gain nothing.

## Smallest intervention (recommendation to LC)

Two coupled changes, both confined to the declared / goal-relevant attributed family, reusing existing parts:

1. **A goal-consequence head on z, refreshed during the run.**
   - Form: a small count / real head on z for that family (Poisson or Student-t; a linear read-out of z suffices
     here), trained after every executed decision with EU's `ConsequenceRefresher` pattern (steps on the newest
     record + recent records). Retention is restricted to the current run / objective family (other mechanisms'
     value data drags it to 0.44). Not reset at a new objective. LA's Q reads it as x_f(a).
   - Evidence: prequential ranking among offered runs 0.74 from a fresh head and 0.83 with same-mechanism
     lifetime knowledge, against 0.52 for today's world head + fast layer and 0.66 for counting.
   - The core does not change: z already carries what is needed.
2. **Authority for that family earned from ranking evidence.**
   - The problem: with LA's per-outcome log-score mixture against a level reference, even the 0.83 head earns
     ρ 0.19. It adds nothing at the earned budget and +0.015 at 1 nat.
   - The change: a reliability that responds to the calibration slope (a + b·x with b > 0 by 2 sd, already
     computed by `CalibrationMap`), with the KL budget / α tied to it.
   - Evidence: the oracle bound in the same replay is +0.052 at 1 nat and +0.096 at 4 nats; counting at 4 nats
     gives +0.027.

Ruled out as the smallest change, by the evidence above:
- authority alone: learned predictions add 0 at every budget;
- generation changes: offered sets hold 0.79 of the feasible best, the rule realises 0.32;
- more latent capacity or anti-collapse: z holds the facts and supports 0.74-0.88;
- a quantity-reading history readout (values = "event"): chance in the world rotation;
- the fast layer on better features: 0.59-0.62, lower than the per-run head because it resets per objective;
- rescaling Q: rank at chance.

**Success measures for LC's build:**
- prequential within-decision ranking against the workshop oracle above about 0.7;
- LA's reliability of the family above 0.3;
- a replayed and online quality gain over the ablated arm at the same budget (the replay harness:
  `xa_ablate_blr.py <out> <prediction source>`).

**Live.** The live objective's declared family (members) never moved, so (1) has nothing to learn there. Live needs a
goal signal that varies: hindsight or intermediate verifiable outcomes as the value target (Directive 1 §6). It also
needs the consequence head kept from saturating: attempt 6's p_ok and p_new reached ≈ 1.0 on every candidate.

## Caveats

- **Qwen-generated workshop situations.** Seven of eight workshop datasets are Qwen3-4B-generated situations and
  candidate sets, re-encoded with Ornith (a measurement of the Ornith CAM network on fixed situations). Only XAo (24
  decisions) is Ornith end to end.
- **Small samples.** The live probes (53 + 86 records) are too small to separate conditions. The world rotation has 3
  worlds, so its below-chance numbers are within the spread of a random transferred map.
- **Adapters at zero.** The recomputation uses Ornith embeddings with LoRA at zero, not the checkpoints' adapters.
  EU §7 / §9 measured adapter effects on the prior at 0.004-0.02 nats.
- **Fast layer.** The recomputation evaluates the network alone, with the fast layer at its prior. The recorded runs
  include the fast layer, and agree.
- **Query-text embeddings.** `model_stages.json` was computed before those texts were cached, so its world-model
  numbers used zero query embeddings. `model_stages_q.json` recomputes them with the texts and agrees (fresh 0.53,
  ck64 0.47).
- **Horizon model not re-measured.** The horizon model (`predict/horizon.py`) is off in every checkpoint and was not
  re-trained here. EU §1 found it does not beat the unconditional baseline on 2 of 3 held-out runs. It predicts
  content, not value, so it cannot rank actions by goal consequences as built.
- **Cooldown in the rankings.** Stage 3-5 rankings from `xa_analyse.py` include runs in cooldown (oracle 0). The
  learnability tables (`xa_zprobe.py`, `xa_learn.py`, `xa_fastblr.py`) exclude them. Both conventions are stated
  where used.

## Reproduce

Frozen code: `git archive c78b1b26 cam_live | tar -x -C runs/cam_live/xa/code_c78b1b26`. Environment:
`PYTHONPATH=runs/cam_live/xa/code_c78b1b26/cam_live/src`, `/workspace/camlive/.venv_ornith/bin/python`,
`OMP_NUM_THREADS=4..16` (unbounded threads make the small-op scripts 20x slower when several share the CPU),
`CUDA_VISIBLE_DEVICES=` for everything except the two embedding jobs.

| step | command (in `docs/verification/repro/xa/`) | output |
|---|---|---|
| extract stores | EU's `eu_extract.py runs/cam_live/xa/ds <store>=<name> ...` | `runs/cam_live/xa/ds/*.pkl` |
| Ornith embeddings (GPU, shared lock, one hold each, 50 s / 5 s) | `xa_embed.sh`, `xa_embed2.sh` | `emb_cache_xa.pt`, `emb_cache_xa2.pt` |
| recorded signals, oracle ranking, coverage | `xa_recorded.py docs/evidence/XA/recorded.json` | `recorded.json` |
| Ornith workshop run (GPU, 2 holds) + analysis | `xa_ornith_ws_run.sh`, `xa_ornith_ws.py` | `ornith_workshop.json` |
| features per weight set | `xa_model.py --weights fresh / cq1o / cq2o / ck64 --datasets ...` (`--tag <w>q --cache emb_cache_xa2.pt --conds full` for the query-text rerun) | `runs/cam_live/xa/feats/` |
| stages 1-5 | `xa_analyse.py`; `xa_analyse.py --weights freshq,ck64q --out .../model_stages_q.json` | `model_stages*.json` |
| z read-outs | `xa_zprobe.py zprobe.json`; `xa_zprobe.py zprobe_rotation.json rotation` | `zprobe*.json` |
| readout / world-model learning arms | `xa_learn.py --precompute-only <runs>`, then `--rotation`, `--wm-only` | `learn_rotation.json`, `learn_wm.json` |
| in-context BLR | `xa_fastblr.py fastblr.json` | `fastblr.json` |
| rule replay | `xa_ablate.py`, `xa_ablate_blr.py`, `xa_ablate_kl1.py <out> [arms]` | `ablation*.json` |
| attempt 6 loop | `xa_a6_loop.py a6_loop.json` | `a6_loop.json` |
| within-decision spreads among offered runs | `xa_runs_spread.py runs_spread.json` | `runs_spread.json` |
| prequential refreshed z-head (+ export for the replay) | `xa_online.py online.json`; `xa_ablate_blr.py <out> run_only` / `"lifetime_same_world+run"` | `online.json`, `ablation_online_*.json` |
