# CAM Live research journal — run obj00

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-0` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 80 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000000662)
- [FACT] Latest independently verified result: status pending, value 22 against target 80, uncertainty 0; excluded: none. 13 signed verifications so far (records: ev-0000000656)
- [FACT] Resources used: duration_s 492.512 of 2.592e+06; money 0 (no limit set); compute_s 91.5861 (no limit set); max_external_actions 0 (no limit set); max_decisions 12 of 12 (records: state.json)

## 2. What it has attempted
- [FACT] 12 decisions recorded (by data provenance: staging 12); chosen operations: workshop.run 7/12, workshop.ledger 4/12, workshop.inspect 1/12 (records: dec-0000000021, dec-0000000632)
- [FACT] operation “workshop.run” chosen 7 time(s) (records: dec-0000000021, dec-0000000157, dec-0000000217, dec-0000000270, dec-0000000402, dec-0000000462, … +1 more)
- [FACT] operation “workshop.ledger” chosen 4 time(s) (records: dec-0000000058, dec-0000000342, dec-0000000520, dec-0000000577)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000103)
- [FACT] 2 experiments registered with a hypothesis and a prediction before their outcome (records: exp-0000000303, exp-0000000658)

## 3. What succeeded
- [FACT] 11 executed action(s) finished with status ok: workshop.run 6/11, workshop.ledger 4/11, workshop.inspect 1/11 (records: ev-0000000024, ev-0000000061, ev-0000000106, ev-0000000160, ev-0000000274, ev-0000000345, … +5 more)
- [FACT] 8 delayed outcome(s) matured for “workshop.run” actions: total 34, mean 4.25, range 0–9 (0 measured by the verifier) (records: ev-0000000031, ev-0000000033, ev-0000000175, ev-0000000283, ev-0000000351, ev-0000000419, … +2 more)

## 4. What failed
- [FACT] 1 action(s) did not complete: failed/unknown 1/1 (records: ev-0000000221)
- [FACT] 1 obstacle record(s): informational 1/1 (records: ob-0000000279)
- [FACT] Obstacle on action acce5f5000004_ceb181b02860b703: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.run finished with status ok” (records: ob-0000000279)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “unknown” (basis: ob-0000000279)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “invalid_arguments” (basis: ob-0000000279)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “stale_observation” (basis: ob-0000000279)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000000279)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 7 registered prediction(s) have been resolved; mean absolute error 2.46; 86% within one and 100% within two predictive standard deviations (n=7) (records: pred-0000000032, pred-0000000176, pred-0000000284, pred-0000000352, pred-0000000420, pred-0000000479, … +1 more)
- [FACT] 2 experiment(s) have no assessment by the learner yet (records: exp-0000000303, exp-0000000658)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 4/6, workshop.ledger 1/6, workshop.inspect 1/6; second half: workshop.ledger 3/6, workshop.run 3/6 (total-variation distance 0.33) (records: dec-0000000021, dec-0000000270, dec-0000000342, dec-0000000632)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.33 ≥ 0.25); the records do not say why (basis: dec-0000000021, dec-0000000270, dec-0000000342, dec-0000000632)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 18 of 18 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 6/12, heads 6/12 (records: lu-0000000064, lu-0000000109, lu-0000000163, lu-0000000164, lu-0000000165, lu-0000000224, … +12 more)
- [FACT] Latest such update (fast; trigger: “2 matured outcome(s)”): prediction change {'belief_kl': 0.2152495492847016}, weight change {}, losses {'surprise': 2.56197307539045} (records: lu-0000000660)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 12 skipped (insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 5/12, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 4/12, no_policy_update_recorded 3/12); latest bootstrap mix 1.0 (records: mu-0000000027, mu-0000000065, mu-0000000110, mu-0000000166, mu-0000000225, mu-0000000280, … +6 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000000661)
- [FACT] Record counts — decisions 12, experiments 2, resolved predictions 7, learning updates 18, meta updates 12, obstacles 1 (records: run directory)
