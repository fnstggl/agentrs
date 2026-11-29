# XA — where the experience-to-action pipeline fails (directive 2026-11-29d, D1 §3 / D2 §3)

Workstream XA, 2026-11-29. Read-only on code. Probes: `docs/verification/repro/xa/`; numbers: `docs/evidence/XA/`;
run outputs: `runs/cam_live/xa/` (frozen code `code_c78b1b26`, Ornith embedding caches, features, the Ornith
workshop run). Everything below is measured on the full-size CAM network (50m experiential core, encoders, trunk,
world / evaluator / policy / content / consequence heads) on **Ornith-1.5-9B** representations unless a line says
Qwen3-4B; never a reduced proxy.

**Question.** When CAM prefers action A over action B, does A lead to better consequences?

**Answer (short).** No, and the learned score does not say so either. The failure is in one place: CAM's
networks do not predict the *goal-relevant* consequence of an action (how much it advances the objective), although
its own experience contains that information. Execution-level predictions (refused / ok / new result) are learned
and history-sensitive, but only through the consequence head's readout, which bypasses the decision latent z, and
they are not connected to goal value. Everything downstream (LA's calibration, the KL-bounded residual) works as
designed on what it is given: it correctly gives the near-constant learned values no authority. Candidate
generation and authority are secondary limits that only bind once a correct value exists.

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
| 3 actions → distinguishable predicted consequences | **fails** for the goal quantity; **works** for execution outcomes in-run | declared units x: within-decision sd 0.017 vs between 0.15 (XAo, Ornith); world-model units within sd 0.016 (ck64 recomputed) vs counting 1.5; live Q_raw range 0.003; attempt 6's consequence head saturated (p_ok, p_new ≈ 1.0, within sd 0.001) | `ornith_workshop.json`, `model_stages.json` spread, `recorded.json` live |
| 4 predictions rank actions by actual consequences | **fails** | units prediction: recorded Qwen 0.52 [0.49, 0.53], recorded Ornith (XAo) 0.55 [0.42, 0.62], recomputed Ornith 0.47-0.52 for every weight set incl. fresh and every history condition; counting 0.74 [0.73, 0.76] (Ornith XAo 0.72); in-run consequence p_ok 0.69 (XAo: cooldown refusals) | `recorded.json`, `ornith_workshop.json`, `model_stages.json` rank |
| 5 goal value: mis-scaled or uninformative | **uninformative** | LA's Q among runs 0.52 (Spearman +0.06) Qwen, 0.55 (+0.03) Ornith; oracle-on-prediction slope within decisions −0.68 (ck64); trained world-model ranking = untrained one (Spearman 0.92 ck64 vs fresh); Q's 0.72 on all candidates is the run-vs-read zero (is_run alone 0.75) | `recorded.json`, `model_stages.json` scale, rank_agreement |
| 6 predictions reach selection | **path works; authority caps it** | rule replay (720 decisions): recorded +0.053 over the prior, learned predictions ablated +0.050 (TV 0.018); oracle injected +0.071 at the earned budget (~0.25 nats), +0.123 at 1 nat, +0.047 at 0.1; live attempt 5 ablated TV 0.0017, 0 / 58 argmax; attempt 6 loop: Q does not separate repeats (AUC 0.20), selection = π0 | `ablation.json`, `a6_loop.json` |
| 7 candidate generation excludes preferred actions | **not yet binding** | best feasible run absent: Ornith 92 %, Qwen 76 %; best offered / best feasible 0.785 / 0.657; counting-best absent 25 % / 62 %; realised 0.32 / 0.13 of the feasible best | `ornith_workshop.json`, `recorded.json` |
| calibration | **works** | reliability of the recorded unit predictions 0.07 (correctly low); of injected oracle predictions 0.43 | `ablation.json` |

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

History-free and shuffled windows give the same numbers within ±0.03. The trained world model's ranking of the
candidates is the untrained one (within-decision Spearman ck64 vs fresh 0.90 [0.90, 0.91]): what varies is the
random-feature response to the action encoding, not learned value. Within-decision slope of the oracle on the
predicted units: +1.04 fresh, −0.92 ck64, with a predicted range of 0.04-0.10 units against the oracle's ~4.
**Verdict (5): uninformative, not mis-scaled** — rescaling a signal whose rank is at chance amplifies noise.

Live: CAM's learned values are flat because the declared family (`membership.confirmed`) never moved in any live run;
Q_raw's median within-decision range is 0.003 (attempt 5), the world model's membership prediction varies by sd
0.036 within a decision vs 0.011 between decisions (ck64) — noise around zero. The consequence head is the only
candidate-specific learned signal, and by attempt 6 it had saturated (p_ok and p_new ≈ 1.0 on nearly every
candidate, within-decision sd 0.001): the in-run refresh fitted the live base rates (almost everything executes and
returns something new).
