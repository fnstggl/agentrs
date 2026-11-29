# CAM Live research journal — run obj01

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-1` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001217)
- [FACT] Latest independently verified result: status pending, value 0 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001212)
- [FACT] Resources used: duration_s 307.638 of 2.592e+06; money 0 (no limit set); compute_s 111.31 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.ledger 11/15, workshop.run 3/15, workshop.inspect 1/15 (records: dec-0000000067, dec-0000001192)
- [FACT] operation “workshop.ledger” chosen 11 time(s) (records: dec-0000000067, dec-0000000158, dec-0000000573, dec-0000000652, dec-0000000729, dec-0000000808, … +5 more)
- [FACT] operation “workshop.run” chosen 3 time(s) (records: dec-0000000244, dec-0000000402, dec-0000000479)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000324)
- [FACT] 2 experiments registered with a hypothesis and a prediction before their outcome (records: exp-0000000004, exp-0000000516)

## 3. What succeeded
- [FACT] 14 executed action(s) finished with status ok: workshop.ledger 11/14, workshop.run 2/14, workshop.inspect 1/14 (records: ev-0000000070, ev-0000000161, ev-0000000247, ev-0000000327, ev-0000000483, ev-0000000576, … +8 more)
- [FACT] 2 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000090, ev-0000000178)
- [FACT] 4 delayed outcome(s) matured for “workshop.run” actions: total 18, mean 4.5, range 0–6 (0 measured by the verifier) (records: ev-0000000258, ev-0000000266, ev-0000000496, ev-0000000581)

## 4. What failed
- [FACT] 1 action(s) did not complete: failed/unknown 1/1 (records: ev-0000000406)
- [FACT] 1 obstacle record(s): informational 1/1 (records: ob-0000000488)
- [FACT] Obstacle on action acce5f5000019_ceb181b02860b703: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.run finished with status ok” (records: ob-0000000488)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “unknown” (basis: ob-0000000488)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “invalid_arguments” (basis: ob-0000000488)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “stale_observation” (basis: ob-0000000488)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000000488)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 6 registered prediction(s) have been resolved; mean absolute error 2.97; 50% within one and 67% within two predictive standard deviations (n=6) (records: pred-0000000091, pred-0000000179, pred-0000000259, pred-0000000267, pred-0000000497, pred-0000000582)
- [FACT] 2 experiment(s) have no assessment by the learner yet (records: exp-0000000004, exp-0000000516)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.ledger 3/7, workshop.run 3/7, workshop.inspect 1/7; second half: workshop.ledger 8/8 (total-variation distance 0.57) (records: dec-0000000067, dec-0000000573, dec-0000000652, dec-0000001192)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.57 ≥ 0.25); the records do not say why (basis: dec-0000000067, dec-0000000573, dec-0000000652, dec-0000001192)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 22 of 23 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: heads 7/14, experiential 7/14 (records: lu-0000000074, lu-0000000164, lu-0000000250, lu-0000000330, lu-0000000331, lu-0000000409, … +16 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.005295724665295289}, weight change {}, losses {'surprise': 0.2144162547548952} (records: lu-0000001215)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 15/15); latest bootstrap mix 1.0 (records: mu-0000000075, mu-0000000165, mu-0000000251, mu-0000000332, mu-0000000412, mu-0000000489, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001216)
- [FACT] Record counts — decisions 15, experiments 2, resolved predictions 6, learning updates 23, meta updates 15, obstacles 1 (records: run directory)
