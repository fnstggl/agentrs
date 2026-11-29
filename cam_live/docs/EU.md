# EU — from experience to understanding (operator investigations 3, 4, 5)

Workstream EU, 2026-11-29. Code: `predict/consequence.py`, `nn/readout.py`, `nn/fast.py` (offset), `predict/predictor.py`,
`agent.py:result_signature` (3 lines). Evidence scripts: `docs/evidence/EU/scripts/`; numbers: `docs/evidence/EU/*.json`.
All new behaviour is off by default unless stated.

**Status (2026-11-29).** (A) The registered `action.succeeded` prediction was a shared, momentum-like intercept of the
binary fast layer, anti-predictive in CAM's environment (D-EU-2), with the base rate counted twice (D-EU-1, fixed, on
by default since 2a4b2e3); refusal details never entered the experience (D-EU-3, fixed behind a flag, no held-out
gain); refused retries looked novel (D-EU-4, fixed). (B) A history-dependent consequence head (outcome class + result
novelty, action-conditioned readout of the window) beats the heuristics held out on 2 of 3 live runs, ties on attempt
4, and needs the history (cut window −0.04 to −0.18 AUC). (C) Its predictions are registered PredictionRecords that
LA's calibrated rule scores; experienced checkpoints for LA / LL (`runs/cam_live/eu/experienced/`). (§6) With a
per-decision refresh and retention replay it beats the best heuristic prequentially on attempt 4 (0.87 vs 0.84) and
keeps earlier knowledge. (§1) Multi-horizon content prediction uses the history (history-free / shuffled worse) and
beats copy-last, but beats the unconditional baseline on only 1 of 3 held-out runs: not yet usable. (3A) z loses history under training (beliefs collapse); the readout
bypasses it; not fixed. (§7) With the prompt held fixed, attempt 4's adapters move the prior on other families by
0.004-0.017 nats per decision, with no argmax change (negligible; no fix). (§8) On Ornith-1.5-9B embeddings of the same
records, the consequence head ties Qwen3-4B on p(ok), is better on refusals and worse on novelty (in progress: Ornith's
own stores).

## A. Why CAM's execution predictions are worse than chance (investigation 5)

**Trace.** `agent.py:_queries_for` asks `action.succeeded` (binary) of every candidate; `Predictor.evaluate_candidates`
registers `p = sigmoid(head_logit(z) + phi·(w_post − w_prior))`: the world model's Bernoulli head on the decision latent
plus the shift of the **fast binary posterior**, one logistic regression over `phi` shared by every candidate, every
binary metric and the whole objective (`predictor.py:_means`). Label: 1 iff status ok (and not verified false), 0 for
denied / failed / timeout; needs_approval skipped until it executes (`agent.py:record_result`). The world head is
trained on the same label by `WorldModelLoss` (frequent, every ~3 decisions in attempt 4); the fast layer is updated
on every outcome (`Predictor.observe_outcomes`).

**Candidates checked** (`scripts/eu_defects.py`, all 18 copied stores; `evidence/EU/defects.json`):

| candidate | verdict | evidence |
|---|---|---|
| label / sign inversion | ruled out | after an ok the decision's logit rises, after a refusal / failure it falls (attempt 4: 90 of 90 steps) |
| queued / refused / denied mapping | ruled out | denied and failed are 0, needs_approval skipped; store labels equal the event statuses |
| own outcome leaking into the context | ruled out | 0 of 332 live records hold their own action item; the previous action is in 329 of 329 |
| stale weights | ruled out | 27 frequent + 3 slow updates in 92 decisions, predictions from the live weights |
| binary normaliser | ruled out | binary NLL < 1, denominator 1 |
| features can't see the previous outcome | partly | kind (FAILURE / ACTION), `action.ok` and "=> denied/resource_limit" are in the previous action's item; the refusal **detail** (limit, "retry in N s") is never an item (D-EU-3) |
| **training on a different target than the registered prediction** | **defect D-EU-1** | the fast posterior is fitted to the outcomes alone (`fast_inputs` gives no offset for binary) while its shift is *added* to a head already trained on the same label: with a correct head p = 0.8 the combination drifts to 0.90-0.93 (with an offset: 0.78-0.80, `tests/nn/test_eu_fast_offset.py`); live mean p 0.73-0.88 vs base rate 0.67-0.84 |
| **decision-level momentum** | **main cause (D-EU-2)** | see below |
| novelty identity | **defect D-EU-4** | `result_signature` kept the retry-after countdown: 0 of 56 rate-limit refusals repeated a signature, so a refused write retried in its window counted as a new result (attempt 4: count-based P(new) of refused writes 0.75). Fixed (72f0a34) |

**D-EU-2, the mechanism.** Split each decision's registered logits into the decision level (mean over its candidates)
and the within-decision deviation:

| store (n) | base rate | sd level | sd within | AUC registered | AUC level | AUC within | AUC fast-layer replay |
|---|---:|---:|---:|---:|---:|---:|---:|
| live 104208Z (120) | 0.74 | 0.46 | 0.036 | 0.51 | 0.52 | 0.31 | 0.56 |
| live 144554Z (120) | 0.84 | 0.45 | 0.029 | 0.31 | 0.31 | 0.50 | 0.45 |
| live 223555Z, attempt 4 (91) | 0.67 | 0.29 | 0.043 | 0.43 | 0.40 | 0.69 | 0.39 |
| 13 staging stores with both classes | 0.65-0.94 | 0.17-0.57 | 0.01-0.10 | < 0.5 in 9 | < 0.5 in 10 | > 0.5 in 8 | < 0.5 in 8 |

The prediction is one number per decision (sd 0.17-0.57 logits) with a candidate-specific part 10x smaller. The fast
posterior's spectrum after attempt 4 (one eigenvalue 0.054, the rest > 0.58 of the prior's 1) shows `phi` collinear
across candidates and decisions, so the fast layer is a single intercept. Replaying the real `FastBeliefState` with one
shared feature on the outcome sequence alone reproduces the recorded level (increments correlate 0.93 in attempt 4,
0.32-0.91 elsewhere) and its AUC (< 0.5 in 10 of 16 stores; the registered prediction: 11 of 16). A running success intercept is a momentum statistic: it is
highest after a run of successes, which is exactly when CAM's environment refuses (median 9-10 successful writes in the
last hour at a rate-limit refusal, limit 10 / h) and lowest after a failure, after which the backbone switches to
something that works. The head's candidate-specific part has some skill (AUC 0.69 in attempt 4) but is swamped.
`D-EU-3`: the retry-after the runtime reports is not in CAM's experience at all.

Fixes: the consequence head (§B) predicts the execution outcome per candidate from an action-conditioned read of
the history, not from a shared intercept. **D-EU-1 measured** (`scripts/eu_offset.py`, `evidence/EU/offset.json`):
the real `FastBeliefState` on top of the consequence head's held-out p(ok), in record order, with the predictor's
combination: without the offset the fast layer worsens NLL on all three live runs (shared phi: 0.32 → 0.33, 0.13 →
0.16, 0.59 → 0.72); with `fast_binary_offset` it improves calibration on two and is neutral on one (shared phi NLL
0.27 / 0.13 / 0.52, Brier 0.078 / 0.038 / 0.158 vs head 0.098 / 0.037 / 0.177; operation one-hot phi Brier 0.075 /
0.035 / 0.148), AUC unchanged (±0.02). On by default in `configs/cam_live.yaml` since the coordinator's decision of 2026-11-29 (code default false).
**D-EU-3 fixed** behind `agent.refusal_detail_items` (off): a refusal without observations adds an item with its
detail and every number as a quantity named by the preceding word ("retry in 3278 s" → `detail.in` = 3278 s);
replayed into the live windows it changes held-out skill by nothing measurable (attempt 4 p(ok) 0.82 → 0.82 with the
kind read-out, 0.78 with the event read-out; 104208Z 0.957 → 0.959; `evidence/EU/rotate_detail.json`).

## B. Targets that need the history and the semantic content (investigations 3, 4)

**Targets** (`predict/consequence.py`), observed for every executed decision, no verifier needed: the execution
**outcome class** (ok / refused by the runtime / failed / other) and **result novelty** (the result's identity,
`agent.py:result_signature`, was not returned before in the objective). **Mechanism**: an action-conditioned read of
the window (`nn/readout.py:ActionHistoryReadout`): each candidate attends to the window's items by the cosine of the
fixed content channel (heads from "anything like this" to "this very action"), recency and a learned per-kind bias,
and reads what the matched items *were* (kind + age, `values="kind"`); a linear read-out of `[z, r]` per ensemble
member (`hidden=0`). The belief-only path cannot express "what happened the last times I did this".

**Protocol** (`scripts/eu_rotate.py`, `evidence/EU/rotate_v1.json`, `rotate_seeds12.json`): real Qwen3-4B embeddings
of every text (cache, LoRA at zero), the full-size 50m experiential network (frozen at its seeded initialisation
here), trained on two live stores, measured on the third (never trained on); epochs chosen by inner validation
between the two training stores only. Arms: full window / goal + tools + newest 3 items (`cut3`) / goal + tools only
(`free`) / no readout (`z`).

| held out | p(ok) AUC full (3 seeds) | cut3 | free | z only | op_last | rule | recorded CAM | novelty AUC full | cut3 | rep_seen | count-based |
|---|---|---|---:|---:|---:|---:|---:|---|---|---:|---:|
| 104208Z | 0.957 / 0.951 / 0.949 | 0.88-0.90 | 0.79 | 0.85 | 0.904 | 0.854 | 0.51 | 0.88-0.90 | 0.79-0.85 | 0.77 | - |
| 144554Z | 0.984 / 0.981 / 0.980 | 0.88-0.92 | 0.90 | 0.95 | 0.923 | 0.595 | 0.31 | 0.85-0.86 | 0.75-0.79 | 0.72 | - |
| 223555Z (attempt 4) | 0.822 / 0.795 / 0.745 | 0.64-0.72 | 0.70 | 0.68 | 0.839 | 0.825 | 0.43 | 0.79-0.84 | 0.72-0.75 | 0.72 | 0.67 |

Refusal AUC: 0.95-0.96 / 0.98 / 0.72-0.78 (rule 0.85 / 0.60 / 0.90). On writes only (where the history decides):
0.83-0.85 / 0.85-0.89 / 0.72-0.74 vs cut3 0.71-0.77 / 0.63-0.64 / 0.52-0.66. Paired bootstrap of p(ok) AUC − op_last:
+0.052 [0.001, 0.110], +0.061 [−0.005, 0.159], −0.017 [−0.125, 0.093] (seed 0).

**Full size with the experiential network trained** (`scripts/eu_replay.py`, the agent's frequent providers world
model + fast prior + content + consequence at the configured learning rates; live stores, attempt 4 held out;
`evidence/EU/b2_live_223555Z.json`): p(ok) AUC 0.816 / 0.846 / 0.836 / 0.807 after 2 / 4 / 6 / 8 epochs, refusal
0.84 / 0.86 / 0.81 / 0.78, novelty 0.81 / 0.74 / 0.70 / 0.78; the world model's own `action.succeeded` head on the
same weights 0.72 / 0.72 / 0.68 / 0.53.

**Reading.** The consequence head beats every heuristic on two of three held-out runs (p(ok), refusal, novelty) and
ties the best one on attempt 4, whose refusals come from a rate limit over *other* write operations than the
training runs' (create_channel 22 times vs once in training); novelty beats both heuristics on all three. Cutting
the window costs 0.04-0.18 AUC: the prediction uses the history. Variants that failed, and why (all in
`evidence/EU/probe_*.json`): values from the core output / full token (`full`, `event`) with an MLP head memorised
the 240 training records (held-out AUC 0.38-0.76, writes ≈ 0.5); the old combined recipe with staging stores in
training was anti-predictive (0.38-0.57). The data are small (332 live records); what generalised was the low-capacity
read-out of *what happened* to matched actions.

**Representation (amendment 3A; `scripts/eu_repr.py`, `evidence/EU/repr_*.json`).** Linear probes held out by run:
"the latest write was refused" is decodable from the belief b at 0.79-0.85 (seeded init) and 0.77-0.80 (attempt 4's
trained weights); from the decision latent z only 0.64-0.70 / 0.54-0.76; "this action was executed before" from z
0.65-0.69 / 0.60-0.69, the same with the window cut (the history does not reach z). The semantic content channel
barely separates outcomes: the same rendering with "=> ok/none" vs "=> denied/resource_limit" has content cosine
0.997-0.999, different arguments of one operation 0.96 (`evidence/EU/precision.json`); the outcome lives in the kind
and value channels (fp16 storage error ~5e-4, far below). The bridge's bf16 noise is G4-core's D-G4C-7 (not re-run).

*Why z loses it* (full size, the core trained by replay on live runs 2-3 with the agent's providers; attempt 4 held
out; `evidence/EU/repr_{wm,cq,cq_ac}.json`): the beliefs collapse in training (pairwise relative distance 0.52 at
initialisation → 0.05-0.08 in every arm), while z stays spread by the action (0.38-0.97): in
`nn/decision.py:DecisionTrunk` the RMS-normalised situation enters with the same weight as the RMS-normalised action,
so a collapsed b leaves only a ~6 % history perturbation in z. After training "latest write refused" is at chance
from z (0.36-0.53; init 0.64-0.70) while b keeps it (0.69-0.80). The consequence objective on z (`cq`) and VICReg on z
(`cq_ac`: effective rank of z 3-4.5 → 5.5-7.6) do not restore it (0.38-0.53). What reads the history successfully is
the readout, which bypasses z. Two fixes tried (same protocol, `evidence/EU/repr_cq_acb.json`, `repr_cq_cb.json`,
`b3a_more.json`): VICReg on the beliefs (`collapse_on: "b"`) leaves them collapsed (0.055-0.086) and z at chance
(0.36-0.49); **centering the belief before the trunk** (`representation.center_belief`, 93ca1cc) brings "latest write
refused" in z back to its initialisation level (0.65-0.67) and "executed before" to 0.63-0.75, but held out it does
not improve the consequence head (p(ok) 0.818 vs 0.846) and costs the world model's own head (0.57 vs 0.72). Both
stay off; the history reaches the consequence predictions through the readout, not through z.

## C. Integration and decisions

**In the learner and the records (all behind section `consequence`, off by default).** `ConsequenceLoss` is a
frequent-timescale provider of the continual learner (`predict/providers.py:default_providers`); the head is a
registered head (group heads), so it is in every checkpoint and restores in a rebuilt agent (agent-level test
`tests/predict/test_eu_consequence.py::test_the_agent_trains_the_heads_registers_and_resolves_and_checkpoints_them`).
Its labels come from the stored records (no state to carry). Per candidate the predictor registers
PredictionRecords before the outcome (Bernoulli, epistemic sd from the ensemble): `result.new`, `action.refused`, and
`action.ok.consequence` (or, with `exec_source`, p(ok) as `action.succeeded`); `CamLiveAgent._resolve_consequences`
answers them from the executed result (`prediction_registry.jsonl`, scored by the registry and by LA's reliability).
Decision records carry `extras.cq_p_ok / cq_p_ok_sd / cq_p_refused / cq_p_failed / cq_p_new / cq_p_new_sd` and, with
`record_cut: n`, the prospective history-cut baseline `cq_cut_p_ok / cq_cut_p_new`.

**What the existing gate would have done** (`scripts/eu_decide.py`, attempt 4's 86 recorded backbone_prior decisions;
head trained on the other two live runs; the CB2 execution gate unchanged, fitted prequentially on each chosen
action's observed execution; `evidence/EU/decide_*.json`): weight > 0 from decision 34 (39 of 86 decisions, final
0.44), argmax changed in 21, mean TV 0.19; probability mass on writes in the 23 rate-limited decisions 20.8 → 16.3
expected refused retries. Control with CAM's recorded (AUC 0.43) predictions: weight from decision 6 (76 of 86) and
20.8 → 17.8 — the gate standardises within the decision, which removes the anti-predictive level; it was simply
switched off (`agent.prior_exec_residual` false). Offline estimate on recorded candidate sets, not a run. The decision
path is LA's (policy.py moved to LA on 2026-11-29); not changed by EU.

## §1 of the amendment of 2026-11-29c: multi-horizon predictive latent learning

`predict/horizon.py` (section `horizon`, off): `p(y_{t,k} | z_t, k, Δt_k, a_{t+1:t+k-1})`, k = 1 / 4 / 16 decisions, y
= the frozen content target of everything the next k decisions return (stable targets), IMP's ensemble content head
as the body (U = members' spread: `extras.hz_ig_k / hz_epi_k`), a learned gain on the same target over the window's
newest k decisions, optional VICReg variance / covariance on the beliefs. Replay arms (`scripts/eu_horizon.py`):
history-free, action-free, shuffled history, anti-collapse; baselines unconditional and copy-last.

**First numbers** (attempt 4 held out, trained on live runs 2-3, 4 epochs, model mean with train-fitted variance;
MSE per dimension k = 1 / 4 / 16; `evidence/EU/hz_223555Z.json`):

| arm | k=1 | k=4 | k=16 |
|---|---:|---:|---:|
| unconditional (train mean) | 0.275 | 0.186 | 0.106 |
| copy-last (y_{t-k,k}) | 0.226 | 0.185 | 0.093 |
| z_t + actions (`hz`) | 0.275 | 0.174 | 0.109 |
| **action-free (belief b, `hz_noact`)** | **0.220** | 0.157 | 0.093 |
| history-free (`hz_free`) | 0.347 | 0.193 | 0.116 |
| shuffled history (`hz_shuf`) | 0.345 | 0.183 | 0.096 |
| z_t + actions + VICReg on b (`hz_ac`, 0.04) | 0.256 | 0.143 | 0.079 |
| belief b + rank-8 actions (`hzb`) | 0.229 | 0.146 | 0.083 |
| `hzb` history-free / shuffled | 0.357 / 0.328 | 0.283 / 0.169 | 0.205 / 0.083 |
| **belief b + rank-8 actions + VICReg on b (`hzb_acb`)** | **0.224** | **0.144** | **0.081** |

History matters (history-free / shuffled are worse than every other arm at k = 1 and 4); conditioning on actions
through z overfits (worse than action-free), so actions enter through a rank-8 bottleneck on the belief (`inputs:
"belief"`, 68e9c5f). With belief inputs and VICReg on the beliefs (`hzb_acb`) the prediction beats copy-last and the
unconditional baseline at every horizon on attempt 4 (k = 1 by 1 %, k = 4 by 22 %, k = 16 by 13 %;
`evidence/EU/hzb_223555Z.json`). **The other two rotations do not confirm it** (`hzb_live_*.json`): held out on run 2
MSE 0.646 / 0.206 / 0.068 vs unconditional 0.586 / 0.200 / 0.061 (copy-last 1.19 / 0.35 / 0.108), on run 3 0.577 /
0.218 / 0.097 vs 0.568 / 0.201 / 0.084 (copy-last 1.07 / 0.31 / 0.073): it beats copy-last at k = 1 / 4 and the
history-free model everywhere (0.80 / 0.24 / 0.106, 0.66 / 0.22 / 0.104), but not the training mean. So it uses the
history, but with ~240 training records it does not yet predict the 16-dimensional content better than the base rate
of a new run. Not given to LA. Not done: the EMA latent target, the randomised-action causal check.

## Experienced checkpoint for LA / LL (`scripts/eu_experienced.py`)

`runs/cam_live/eu/experienced/ckpt_00000094` (v1) and `ckpt_00000095` (v2, temperatures fitted on the inner held-out
split): live attempt 4's `ckpt_00000093` unchanged (core frozen at attempt 4's weights) + the consequence head trained
through `ConsequenceLoss` on 20 stores (live attempts 2-4, 17 staging stores), epochs by inner validation (10).
Held out (`held_out_report*.json`, trained without these 5 stores): pooled n = 220 p(ok) AUC 0.814 (op_last 0.79),
refusal 0.83, result.new 0.875 (repeat rule 0.84); attempt 4 0.79 / 0.83 / 0.85; staging mech 0.80 (op_last 0.65),
record-item 0.82 (0.61), planning 0.87 (0.87). v1 is overconfident on unseen operations (attempt 4 Brier 0.28 vs base
rate 0.22). v2's temperatures fitted on the inner held-out split are 1.07 / 1.18 (class / novelty): pooled Brier
0.200 → 0.197, NLL 0.85 → 0.79, attempt 4 Brier 0.283 → 0.280 - the overconfidence is on operations never seen in
training, which an in-distribution temperature cannot fix; use the predictions' epistemic sd. Load: section
`consequence: {enabled: true}`, `agent.init_from(<ckpt>, "weights")` / `--init-from <ckpt> --init-mode weights`;
verified with `scripts/eu_verify_ckpt.py` (0 damaged files; the head's 22 tensors + `temp` load into a fresh head).

**Workshop-experienced** `ckpt_00000096` (+ 6 of LA's workshop runs, per-store labels, inner split incl. a workshop
run, temperatures 1.30 / 1.73): on a workshop run it never saw (n = 51) p(ok) AUC 0.923 (op_last 0.707), Brier 0.120
(base rate 0.190), refused 0.917, result.new 0.963 (repeat rule 0.926); after the first 6 decisions (which paired runs
can share) 0.918 / 0.134 / 0.911 / 0.953; attempt 4 Brier now 0.185, below its base rate 0.221
(`evidence/EU/held_out_report_ckpt_00000096.json`).

## §6 of the amendment of 2026-11-29c: learning within a run

The agent's learner gave the head ~0.2 steps per decision (a frequent update per 4 independent matured outcomes, the
first 8 steps at warm-up lr): LA measured no skill after 45 decisions (AUC 0.44-0.55). Replay study
(`scripts/eu_online.py`, attempt 4 in decision order, fresh head, encoder frozen at attempt 4's weights, each record
scored before training on it; `evidence/EU/online.json`, seed 0):

| start | steps / decision | lr | retention share | prequential p(ok) AUC (2nd half) | earlier runs' held-out AUC after (before 0.947) |
|---|---:|---:|---:|---|---:|
| fresh | 1 | 2e-4 | 0 | 0.62 (0.79) | - |
| fresh | 4 | 1e-3 | 0 | 0.70 (0.79) | - |
| fresh | 8 | 3e-3 | 0 | 0.79 (0.90) | - |
| experienced (70 % of runs 2-3) | 1 | 2e-4 | 0 / 0.5 | 0.82 (0.85) / **0.84 (0.88)** | 0.93 / **0.95** |
| experienced | 4 | 1e-3 | 0 / 0.5 | 0.69 (0.83) / **0.87 (0.91)** | 0.57 / 0.90 |
| experienced | 8 | 1e-3 | 0 / 0.5 | 0.67 (0.81) / 0.79 (0.86) | 0.50 / 0.87 |

A fresh head learns within the run at 4-8 steps per decision (second half 0.79-0.90); an experienced head with
retention replay beats the best heuristic on attempt 4 prequentially (0.87 vs op_last 0.84) and keeps what it knew
(0.90-0.95 on the earlier runs' held-out records), while the same refresh without retention forgets (0.50-0.93).
Recommended: `refresh_steps: 4, refresh_lr: 1e-3, refresh_retain: 0.5` (or 1 step at 2e-4, retain 0.5). The same
study on the workshop (held-out run la_runs6_stalled_C_s0; experienced = 70 % of 4 other workshop runs;
`evidence/EU/online_workshop.json`): fresh head without learning 0.36, fresh + refresh 0.68 (second half 0.78);
experienced without in-run learning 0.86; experienced + refresh + retention **0.90** (0.92), earlier runs 0.88 (before
0.87); result.new 0.90-0.97. Implemented:
`ConsequenceRefresher` (section consequence `refresh_steps`, off): after every executed decision, head-only steps on the
newest record + recent records of the objective + a retention share of other objectives, with a revert guard on the
learner's validation split (`agent.py:_consequence_refresh`).

**Full size, paired** (HMX workshop, Qwen3-4B + 50m core, rule backbone_prior, fresh consequence head, seed 0 / world
0, 3 objectives x 15 decisions; `evidence/EU/hmx_inrun_curves.json`): prequential AUC of the registered `result.new`
by thirds of the run - learner only (EU_R0) 0.28 / 0.74 / 0.84 (all 0.57); + per-decision refresh (EU_R4: 4 steps,
lr 1e-3, retention 0.5) 0.54 / 0.92 / 0.86 (all 0.75). No refusal occurred at cooldown 60 s and executions almost
always succeeded, so `action.refused` / `action.succeeded` are not measurable in these runs. The revert guard undid 31
of 37 refreshes (tolerance 0.02 nats on the learner's held-out objectives): conservative; the gain came from the
accepted ones. The consequence predictions do not enter this rule's decisions (that is LA's calibrated rule), so the
units produced (58 vs 74) are not attributed to it.

## §7 Attempt 4's adapters on other families' prompts (quick check, 2026-11-29)

LA saw P(read) drop from 0.98 to 0.83 at decision 0 of a workshop agent warm-started from attempt 4. LA and LL traced it to the
decision-0 proposer prompt: the weights-mode warm start carried in the trainable policy's tool order (LL's fix,
`agent.proposer_policy_order`). It is not adapter interference. This section checks the remaining question: with the
prompt held fixed, do attempt 4's semantic adapters (LoRA + bridge, 3 accepted slow steps) move the prior?

Protocol (`scripts/eu_interf_capture.py`, `eu_interf_score.py`, `eu_interf_report.py`, `chain_interf_capture.sh`):
- **Capture.** 41 backbone-prior inputs (reasoned prompt, every candidate's prefix / head / tail, the belief b given to
  the bridge) were recorded from full-size runs warm-started from ckpt_00000095 (attempt 4's weights), learning off.
  Families: HMX workshop (16 decisions), MECH:7 (8), SW:rle (1), WEBFACT:0 (8), and in family PLAN:staging (8).
- **Scoring.** Each input is scored on one Qwen3-4B four ways: base (LoRA B = 0, no bridge input), attempt 4's LoRA
  only, attempt 4's bridge only (base LoRA, its bridge reading b), and both. Both reproduces the captured scores
  exactly (max difference 0.0).
- **Measure.** π0 = softmax of the prior over the candidates, as `backbone_prior` reads it.

Result (`evidence/EU/interf_score_a4.json`, `interf_report_a4.json`):

| family | n | KL(base ‖ both) [95 % CI] | LoRA only | bridge only | argmax changed (both) | P(base's top) base → both |
|---|---:|---|---:|---:|---:|---|
| HMX | 16 | 0.0044 [0.0012, 0.0087] | 0.0058 | 0.0068 | 0 / 16 | 0.763 → 0.767 |
| MECH | 8 | 0.0098 [0.0033, 0.0179] | 0.0077 | 0.0131 | 0 / 8 | 0.494 → 0.495 |
| WEBFACT | 8 | 0.0173 [0.0030, 0.0396] | 0.0199 | 0.0298 | 0 / 8 | 0.770 → 0.770 |
| SW | 1 | 0.0000 | 0.0000 | 0.0000 | 0 / 1 | 0.336 → 0.336 |
| PLAN (in family) | 8 | 0.0077 [0.0001, 0.0226] | 0.0266 | 0.0080 | 1 / 8 | 0.805 → 0.783 |

- **Workshop quality.** The expected quality of π0 (hidden mechanics) moves −0.010 [−0.023, +0.001] with both,
  −0.013 with LoRA only, −0.014 with bridge only (paired, n = 16; base 0.235).
- **Decision 0.** HMX P(top) is 0.555 with base and 0.544 with both.
- **Verdict: negligible.** KL is 0.004-0.017 nats per decision, 6-25 times below LA's 0.1-nat budget. No argmax
  changes out of family. The quality change is not distinguishable from zero.
- **Which group.** LoRA and bridge contribute similar amounts and partly cancel.
- **Caveat.** This covers attempt 4's three slow steps (LoRA delta norm 0.08). A longer lifetime moves the adapters
  further, so the check should be repeated on a long-lifetime checkpoint (`eu_interf_score.py` takes any adapter file).
- **No fix.** As directed, no retention mechanism was added. A KL-to-base generator retention with a held-out gate in
  the slow step was written and tested, then removed. It is kept as a patch outside the repository
  (`runs/cam_live/eu/interf/adapter_retention_unused.patch`) for the case where a long lifetime shows a material shift.

## §8 The consequence head on Ornith-1.5-9B (job 2; 2026-11-29, in progress)

Same records, same recipe, other backbone.
- **Embedding.** Every text of the Qwen-era stores (3 live runs, 17 staging runs, 6 LA workshop runs; 4390 texts) was
  embedded with Ornith-1.5-9B through CAM's qwen3_5 path: LoRA at zero, taps on layers 15 / 23 / 31, d_sem 12288,
  362 s on the GPU (`scripts/chain_ornith_embed.sh`, `eu_embed.py` with `EU_SET` overrides).
- **Comparison.** The consequence head was compared with the Qwen3-4B cache on identical held-out records, seeds and
  arms.
- **Checks.**
  - The generalised `eu_rotate.py` (any stores, `--unit objective`, checkpoint cores) reproduces the earlier Qwen
    table exactly.
  - A width test at d_sem 12288 runs end to end.
  - The consequence head carries no d_sem dimension. The core's semantic projection takes the backbone's width.

**Frozen-encoder probe** (`scripts/eu_rotate.py`: seeded 50m core, trained on two live runs, measured on the third,
epochs by inner validation, seeds 0-2). Each cell is Ornith vs Qwen3-4B, mean over seeds. Evidence:
`evidence/EU/ornith_rotate_live_{orn,qwen}.json`, `ornith_paired_*.json`.

| held out | p(ok) full window | cut3 | free | z only | refusal (full) | novelty (full) |
|---|---|---|---|---|---|---|
| 104208Z | 0.958 vs 0.952 | 0.892 vs 0.889 | 0.862 vs 0.832 | 0.868 vs 0.863 | 0.957 vs 0.953 | 0.887 vs 0.890 |
| 144554Z | 0.965 vs 0.982 | 0.931 vs 0.908 | 0.930 vs 0.897 | 0.925 vs 0.956 | 0.966 vs 0.982 | 0.871 vs 0.852 |
| 223555Z (attempt 4) | 0.828 vs 0.787 | 0.738 vs 0.671 | 0.682 vs 0.670 | 0.736 vs 0.680 | 0.868 vs 0.755 | 0.753 vs 0.810 |

Paired bootstrap of the seed-averaged prediction, AUC(Ornith) − AUC(Qwen), full window:
- p(ok): +0.006 [−0.009, 0.025], −0.019 [−0.037, −0.004], +0.036 [−0.053, 0.123].
- Refusal on attempt 4: **+0.106 [0.022, 0.201]**.
- Novelty on attempt 4: −0.073 [−0.161, 0.009].

**Full replay with the core trained** (`scripts/eu_replay.py`: the agent's frequent providers + consequence head, live
runs, attempt 4 held out). Each cell is Ornith / Qwen after 2 / 4 / 6 / 8 epochs (`evidence/EU/ornith_replay_*.json`):
- p(ok): 0.795 / 0.832 / 0.838 / 0.839 vs 0.814 / 0.852 / 0.834 / 0.831.
- Refusal: 0.820 / 0.867 / 0.870 / 0.880 vs 0.837 / 0.850 / 0.801 / 0.807.
- Novelty: 0.755 / 0.697 / 0.629 / 0.660 vs 0.807 / 0.723 / 0.640 / 0.776.
- cut3 p(ok): 0.661 / 0.765 / 0.793 / 0.788 vs 0.684 / 0.722 / 0.764 / 0.744.
- The world model's own `action.succeeded` (arm wm): 0.289 / 0.572 / 0.681 / 0.673 vs 0.670 / 0.460 / 0.477 / 0.575.
- 104208Z held out, same order:
  - p(ok) 0.915 / 0.922 / 0.927 / 0.936 vs 0.900 / 0.924 / 0.924 / 0.921.
  - Refusal 0.917 / 0.925 / 0.928 / 0.937 vs 0.902 / 0.926 / 0.930 / 0.924.
  - Novelty 0.884 / 0.880 / 0.843 / 0.860 vs 0.881 / 0.848 / 0.873 / 0.874.
  - cut3 p(ok) 0.892 / 0.903 / 0.924 / 0.897 vs 0.874 / 0.898 / 0.865 / 0.844.
  - op_last 0.904.
- 144554Z held out, same order:
  - p(ok) 0.960 / 0.970 / 0.976 / 0.978 vs 0.950 / 0.968 / 0.977 / 0.977.
  - Refusal 0.960 / 0.972 / 0.975 / 0.978 vs 0.950 / 0.964 / 0.974 / 0.974.
  - Novelty 0.662 / 0.737 / 0.837 / 0.777 vs 0.659 / 0.696 / 0.757 / 0.727.
- Over the three held-out runs with the core trained, Ornith ties on p(ok) and is better on refusal. Novelty is worse
  on attempt 4 only.
- Heuristics on the same records: op_last 0.839, rule 0.825.

**Second family: the workshop** (LA's 6 HMX runs, each held out by run, seeds 0-1, frozen seeded core;
`evidence/EU/ornith_rotate_ws_{orn,qwen}.json`). Mean over runs and seeds, Ornith vs Qwen3-4B:
- p(ok): full 0.905 vs 0.919, cut3 0.928 vs 0.951, z only 0.935 vs 0.948. op_last is 0.56 on these runs.
- Novelty: 0.948 vs 0.949, 0.954 vs 0.961, 0.907 vs 0.886. rep_seen is 0.84.
- Per run the two backbones are within ±0.04, except the two short runs2 runs (few records), where Qwen is ahead
  by 0.03-0.09.
- No refusals occurred in runs2, so refusal is only defined on the other four runs (0.78-0.97, within ±0.02 of each
  other).

**Content-match temperature, fitted per backbone** (`consequence.sim_temp`, default 1.0). It multiplies every readout
head's cosine sharpness; the rotation now chooses it with the epochs on the inner validation split (`eu_rotate.py
--sim-temps 0.25,0.5,1,2 --select ok+new`; `evidence/EU/simtemp_*.json`). The aim was to close Ornith's novelty gap
on attempt 4: Ornith's same-operation cosines are 0.93 ± 0.08 vs Qwen's 0.97 ± 0.04. Held out, mean of 3 seeds,
fixed at 1 / control (fixed, same criterion) / fitted:
- **Qwen.** The fit chooses 2 in 8 of 9 cases. Attempt 4: p(ok) 0.787 / 0.794 / **0.830**, refusal 0.755 / 0.762 /
  **0.800**, novelty 0.810 / 0.809 / 0.813. The other runs move within ±0.004.
- **Ornith.** The fit chooses 2 / 1 / 0.5 mixed. Attempt 4: novelty 0.753 / 0.765 / 0.742, p(ok) 0.828 / 0.818 /
  0.826. The other runs move within ±0.005.
- **Verdict: the gap is not closed.** Ornith's fit does not move toward a softer kernel, so the gap is not the
  kernel's scale. The recipe is unchanged (`sim_temp` stays 1.0).
- The mechanism stays available. On Qwen a fitted sharper kernel helps attempt 4 (+0.04 p(ok) and refusal), but
  that is outside this change's criterion and is not adopted here.

**Reading so far.**
- On CAM's own Discord records, the consequence head on Ornith's representations matches Qwen3-4B on p(ok).
- It is better on refusals, where the rate-limited writes of attempt 4 decide.
- Result novelty is mixed: worse on attempt 4 (probe and replay), equal or better on the other runs and the workshop.
- Ornith gives no general advantage for this target yet. The history still matters on Ornith: cut3 and free fall
  below the full window on every run.
- Pending:
  - Ornith's own CAM-loop stores and checkpoints (BB's OBp_s0 / OC_s0): `scripts/chain_ornith_cq.sh`, which adds
    their texts to the cache, holds them out by run (by objective with fewer than 3 runs), reads their core as the
    frozen encoder, and fully replays each one with the other runs in training.

**Ornith's own runs** (BB's OC and OBp, final stores; `chain_ornith_cq2.sh`). Each run is held out by run, with 3
seeds. Training is the other Ornith run plus the re-embedded live and workshop runs (`eu_rotate.py --train-extra`).
Inner validation splits the other run's objectives in two halves. Values are with OC's trained core as the frozen
encoder vs a seeded core (`evidence/EU/ornith_rotate_orn2*.json`).
- **OBp held out** (OC's core never saw OBp). p(ok): full window 0.692 vs 0.581, cut3 0.746 vs 0.667, z only 0.677 vs
  0.505; refusal 0.737 vs 0.717; novelty 0.740 vs 0.703; op_last 0.425.
- **OC held out** (OC's core was trained on OC in-run). p(ok): full 0.570 vs 0.502, cut3 0.795 vs 0.734, z only 0.771
  vs 0.579; novelty 0.956 vs 0.930; op_last 0.455.
- **Full replay, core trained from its seeded start** (`eu_replay.py`; trained on the other Ornith run + the
  re-embedded live runs; `evidence/EU/ornith_replay_orn_snap_*.json`). After 2 / 4 / 6 / 8 epochs:
  - OBp held out: p(ok) full 0.419 / 0.602 / 0.613 / 0.624, cut3 0.581 / 0.624 / 0.699 / 0.774; novelty full
    0.812 / 0.766 / 0.750 / 0.688; op_last 0.425.
  - OC held out: p(ok) full 0.450 / 0.511 / 0.485 / 0.563, cut3 0.745 / 0.771 / 0.818 / 0.784; novelty full 0.921
    throughout vs cut3 0.63-0.72; op_last 0.455.
- **Reading.** The Ornith-trained core is the better encoder. With about 40 records per run, the full-window readout
  (trained mostly on Discord / workshop history) transfers worse than cut3 for p(ok) on these families. More Ornith
  runs are the lever.

**Ornith-experienced checkpoint for live attempt 5** (`scripts/chain_ornith_cq.sh` / `chain_ornith_cq2.sh`,
`eu_experienced.py --src`, `eu_ckpt_optim.py`, `chain_v2_layout.sh`). It is BB's OC run (CAM on Ornith, the live
configuration, 5 objectives) with the consequence head trained by replay on every store in Ornith embeddings
(Qwen-era live / staging / workshop runs re-embedded, plus OC and OBp). The experiential core stays frozen at OC's
weights.
- **Recipe.** Epochs are chosen on the inner validation split; temperatures are fitted there too. The shipped head is
  trained on all stores.
- **Optimizer states.** OC's optimizer states are carried for every parameter whose weights did not change. The tool
  verifies this by tensor equality. The consequence head's moments start clean. Without this, a lifetime warm start
  would have restarted every AdamW moment at full learning rate.
- **Layout.** Each checkpoint sits in the warm-start run layout `<run>/checkpoints/<ckpt>` with `<run>/learner` =
  OC's final learner directory, so the lifetime's retention records resolve.

| checkpoint | held out (never trained on) | pooled n | p(ok) AUC (op_last) | Brier (base) | refusal AUC | novelty AUC (rep_seen) |
|---|---|---:|---|---|---:|---|
| v1o `attempt5/OC_cq/checkpoints/ckpt_orn_cq1o` (launched, attempt 5) | attempt 4, 4 staging runs, OC | 260 | **0.843** (0.752) | **0.127** (0.184) | 0.884 | **0.886** (0.842) |
| v2o `attempt5/OC_cq_v2/checkpoints/ckpt_orn_cq2o` (next candidate; also trained on OBp) | attempt 4, 4 staging runs, OBp | 254 | **0.828** (0.772) | **0.143** (0.178) | 0.866 | **0.875** (0.849) |

By held-out part (v1o):
- attempt 4: p(ok) 0.844 (op_last 0.839), novelty 0.801 (rep_seen 0.721).
- OC MECH: p(ok) 0.855 (0.604), novelty 0.839 (0.726).
- OC CU: p(ok) 0.696 (0.652).

**Lifetime check.** Both pass BB's lifetime-mode check under `configs/ornith_live.yaml`
(`docs/evidence/CB/scripts/ornith_warm_check.py`; `evidence/EU/ornith_warm_check_v{1o,2o}.json`):
- No signature problems.
- 470 weight tensors loaded, none new or dropped, all equal at start.
- Optimizer states:
  - experiential: 133 restored.
  - heads: 59 restored, 118 unstepped (the new consequence head, plus head parameters OC never stepped).
  - semantic adapters: 108 unstepped (OC's only adapter step had been undone by the held-out guard).
- Retention records: 12 / 12 copied.

Live attempt 5 started from v1o at 13:13 UTC (coordinator).

## §9 In-run prior shift (LA chain14, Cr2 seed 1): which channel? (2026-11-29)

**Question.** In Cr2_s1, the backbone prior's quality falls by objective (0.195 → 0.013-0.088) while B's does not. LA
suspected CAM's learning, which ran more often in Cr2.

**Measurement** (`scripts/eu_interf_capture2.py`, `eu_interf_score.py`, `eu_interf_report.py` with `EU_WORLD=1`;
`chain_interf2.sh`; evidence `evidence/EU/interf2_score_cr2.json`):
- **Capture.** 24 prior inputs from Cr2-like states: an agent warm-started from LA's final Cr2_s1 checkpoint, with
  learning off, Cr2's rule and consequence settings, world 1, 3 objectives × 8 decisions. Each input records the
  prompt, every candidate, the learned core's b, and the b the initial core gives (initial experiential weights,
  base-LoRA embeddings).
- **Scoring.** The same prompts and candidates are scored under base, learned LoRA, learned bridge (with the learned
  or the initial b), and all learned.

| channel | KL(base ‖ channel), nats per decision | argmax changed | mean P(non-run) | expected prior quality (world 1) |
|---|---|---|---|---|
| base | 0 | 0 / 24 | 0.756 | 0.149 |
| learned LoRA | 0.019 [0.011, 0.033] | 1 / 24 | 0.730 | 0.166 |
| learned bridge, learned b | 0.015 [0.009, 0.022] | 2 / 24 | 0.756 | 0.147 |
| learned bridge, initial b | 0.015 [0.007, 0.025] | 2 / 24 | 0.778 | 0.135 |
| all learned | 0.016 [0.006, 0.029] | 1 / 24 | 0.757 | 0.145 |
| all learned, initial b | 0.016 [0.006, 0.028] | 2 / 24 | 0.746 | 0.152 |

**Learned weights.** With the prompt fixed, no learned channel moves the prior materially. P(non-run) is already 1.00
under base weights at decision 0 of every objective. The learned adapters are tiny (LoRA B norm 0.015, bridge out
0.009; 3 slow steps, all in warm-up).

**Where the shift is.** LA's recorded decisions, split by candidate provenance:
- Cr2's backbone writes fewer run candidates: 1.4 per decision in obj0 vs 0.1 in obj3; B stays at 0.7-1.3.
- Cr2's backbone-written runs fall from prior −2.3 to about −4, and schema-walker runs from −4.9 to −9.3.
  Non-run candidates are unchanged.
- B's runs stay at −1.5 to −3.4.

**Conclusion.**
- The cause is the prompt content Cr2's own decisions produce: own records, observations after productive runs,
  cooldowns and jams. Learning is not degrading the pretrained prior, so no adapter retention was added.
- LA's frozen-adapter control is the direct test.
- Pinning down the prompt sections needs one Cr2 seed rerun with `agent.keep_prompts=true`, then Cr2's prompts scored
  against B's under base weights.

## §10 The slow-step guard's tolerance: calibrated to its purpose? (2026-11-29)

**Data.** Every slow adapter step in every learner log (`scripts/eu_guard_scan.py`; 196 logs; full scan `runs/cam_live/eu/guard/scan.json`, summaries `evidence/EU/guard_*.json`):
- 768 steps in total. Runs were classed by the backbone in their checkpoints; the debug "tiny" backbone is excluded.
- 351 real-backbone steps: 251 applied, 78 reverted, 22 deferred.
- 277 of these ran today's guard (tolerance floor 1e-4 |loss|): 236 applied, 41 reverted. The others ran the
  pre-G2L-9 code, whose floor was 1e-7.
- The guard is not blocking every step: 85 % are applied. But short lifetimes are often left with no applied step
  (9 of 63 runs, e.g. OC: 1 step, reverted; OBp: 1 deferred).

**What vetoed the 41 reverted steps** (each step classed by its strongest veto; "relative" = share of that provider's
held-out loss):
- 1: a rise > 1 % of the loss.
- 7: significant (> 2 paired SE) and material (≥ 1e-3 relative).
- 11: a single validation chunk, so no noise estimate, with a material rise.
- 8: **not significant**. bridge_grounding (loss about 10-20 nats, paired SE about 2.3e-3 relative) met the absolute
  cap `slow_guard_abs_tol` = 0.01, which lies below 2 SE: vetoes at 0.5-1.8 SE.
- 7: **significant but immaterial**. Consistent rises of 1.4e-4 to 5e-4 relative in fast_prior / world_model, whose
  paired SE is tiny (median 3e-6 / 2e-5 relative), so the 1e-4 floor binds.
- 7: **one chunk and immaterial** (< 1e-3 relative; the floor alone decides).
- 22 % of all judged provider terms had one chunk.

**Noise** (`scripts/eu_guard_noise.py`, `eu_embed_noise.py`):
- **Re-evaluation of an unchanged model is exact.** Attempt 4's weights on its store, the guard's 24 cells: maximum
  difference 0.0.
- **Re-embedding noise is below the floor.** A slow step invalidates the embedding cache, and re-embedding in new
  batch compositions perturbs the embeddings. A null step with every cached embedding perturbed by 1e-4 … 3e-3
  relative moves the held-out losses by at most 2.6e-5 (fast_prior) and 6.7e-5 (world_model) relative. That is 0 of
  32 null steps vetoed under either rule.
- **On CPU the re-embedding is exact.** Qwen3-4B bf16 gives identical embeddings for 48 attempt-4 texts embedded in
  one call, one text per call, and in shuffled batches of 3: maximum relative difference 0.0
  (`evidence/EU/guard_embed_noise_cpu.json`). The GPU's batch-shape dependence is unmeasured; the null test bounds its
  effect up to 3e-3.
- **Reading.** Numerical noise is below the 1e-4 floor, so the floor is right as a noise floor. The vetoes are real,
  consistent changes caused by the adapter step.
- **Where the rule is miscalibrated for its stated purpose** (reject harmful updates):
  - The absolute cap makes the test stricter than its own 2 SE for providers with large losses.
  - With one chunk there is no noise estimate, and any rise of 0.01 % vetoes.
  - A significant rise of 0.01-0.05 % vetoes a step while other providers gain several times more.
  - Such rises are smaller than the drift every provider's held-out loss shows between consecutive slow steps from
    frequent updates (median 4e-4 … 0.8 relative, DX round 2).

**Calibrated rule** (`credit.learner`, `slow_guard_rule: calibrated`, off by default; test
`tests/credit/test_eu_guard_calibrated.py`):
- A provider vetoes only a rise that is significant (> `slow_guard_z` = 2 paired SE) **and** material
  (> `slow_guard_material_rel` = 1e-3 of its held-out loss).
- It also vetoes any rise above `slow_guard_max_rel` = 1 % of its loss, however noisy.
- With a single chunk, materiality alone decides.
- There is no absolute cap. The drift bound and the deferral without held-out evidence are unchanged.

**Replay on the logged verdicts** (`scripts/eu_guard_replay.py`; the guard's own numbers):

| materiality m | reverted → applied | still reverted | newly reverted |
|---|---:|---:|---:|
| 3e-4 | 11 | 30 | 0 |
| 5e-4 | 15 | 26 | 0 |
| **1e-3** | **20** | **21** | **0** |
| 2e-3 | 30 | 11 | 0 |

At m = 1e-3, about the 20 steps it would accept:
- Largest held-out rise per step: median 7.5e-4 relative, maximum 3.6e-3 (consequence, 0.7 SE, not significant).
  Other providers gain in the same steps.
- The steps that stay reverted include every significant-and-material rise and every one-chunk rise ≥ 1e-3 (e.g. OC's
  world_model +1.2e-3), plus a few kept by other terms.
- LoRA deltas are 0.007-0.07 (median 0.015), smaller than the typical step today's guard already applies
  (median 0.082).

**Effect on the prior: inferred, not measured.** §7 / §9 measured the prior under adapters accumulated from accepted
steps of that size (attempt 4: LoRA B norm 0.074; Cr2: 0.015). They moved it by 0.004-0.019 nats per decision with no
or rare argmax changes. A direct check needs a run under the calibrated rule, then `eu_interf_score.py` on its
adapters (a big-model step, deferred while the live run uses the GPU).

**Verdict.** The floor is right; the composition of the tolerance is not. The calibrated rule keeps the guard's purpose
(no significant, material degradation of any provider; the hard bound and the drift bound stay) and removes the
non-significant and immaterial vetoes. Recommended for a paired A/B (legacy vs calibrated) before any default change.

**Paired A/B.** LA runs it inside chain18 on snapshot 11 (HEAD 931ef838, which includes this change): Cr2sl
(legacy) vs Cr2sc (calibrated, m = 1e-3), Cr2's settings, world 0, seed 0, paired at decision 0. My own
`chain_guard_ab.sh` is withdrawn so the comparison does not run twice. `scripts/chain_guard_score.sh RUN_L RUN_C`
then:
- captures 24 world-0 Cr2-state prior inputs from the legacy arm's final checkpoint (learning off);
- scores both arms' final adapters on them and on the 41 other-family prompts: KL, argmax, P(non-run) and prior
  quality vs base, with the LoRA / bridge / core channels;
- tallies both runs' slow steps with their veto terms.
