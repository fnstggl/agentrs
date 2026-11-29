# CAM Live research journal — run obj03

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-3` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001205)
- [FACT] Latest independently verified result: status pending, value 21 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001199)
- [FACT] Resources used: duration_s 613.201 of 2.592e+06; money 0 (no limit set); compute_s 141.816 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.run 8/15, workshop.ledger 6/15, workshop.inspect 1/15 (records: dec-0000000066, dec-0000001176)
- [FACT] operation “workshop.run” chosen 8 time(s) (records: dec-0000000154, dec-0000000234, dec-0000000313, dec-0000000855, dec-0000000929, dec-0000001018, … +2 more)
- [FACT] operation “workshop.ledger” chosen 6 time(s) (records: dec-0000000066, dec-0000000468, dec-0000000546, dec-0000000624, dec-0000000701, dec-0000000777)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000391)

## 3. What succeeded
- [FACT] 14 executed action(s) finished with status ok: workshop.run 7/14, workshop.ledger 6/14, workshop.inspect 1/14 (records: ev-0000000069, ev-0000000157, ev-0000000237, ev-0000000316, ev-0000000394, ev-0000000471, … +8 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000082)
- [FACT] 9 delayed outcome(s) matured for “workshop.run” actions: total 24, mean 2.67, range 0–6 (0 measured by the verifier) (records: ev-0000000172, ev-0000000176, ev-0000000255, ev-0000000334, ev-0000000946, ev-0000000960, … +3 more)

## 4. What failed
- [FACT] 1 action(s) did not complete: failed/unknown 1/1 (records: ev-0000000859)
- [FACT] 1 obstacle record(s): informational 1/1 (records: ob-0000000938)
- [FACT] Obstacle on action acce5f5000055_c9650b7cc2488d7d: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.run finished with status ok” (records: ob-0000000938)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.6): “resource_limit” (basis: ob-0000000938)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.1): “unknown” (basis: ob-0000000938)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.03333333333333333): “invalid_arguments” (basis: ob-0000000938)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.03333333333333333): “stale_observation” (basis: ob-0000000938)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 10 registered prediction(s) have been resolved; mean absolute error 1.9; 70% within one and 100% within two predictive standard deviations (n=10) (records: pred-0000000083, pred-0000000173, pred-0000000177, pred-0000000256, pred-0000000335, pred-0000000947, … +4 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.ledger 3/7, workshop.run 3/7, workshop.inspect 1/7; second half: workshop.run 5/8, workshop.ledger 3/8 (total-variation distance 0.20) (records: dec-0000000066, dec-0000000546, dec-0000000624, dec-0000001176)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 24 of 25 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 9/18, heads 9/18 (records: lu-0000000073, lu-0000000160, lu-0000000240, lu-0000000241, lu-0000000319, lu-0000000320, … +18 more)
- [FACT] Latest such update (fast; trigger: “2 matured outcome(s)”): prediction change {'belief_kl': 0.5423920278224715}, weight change {}, losses {'surprise': 2.891543672401825} (records: lu-0000001202)
- [FACT] Mean absolute error of resolved predictions: 1.18 over the earlier half, 2.62 over the later half (records: pred-0000000083, pred-0000000173, pred-0000000177, pred-0000000947, pred-0000000961, pred-0000001039)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 16 skipped (insufficient_independent_outcomes:5<8 | pooled: insufficient_independent_outcom… 6/16, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 2/16, insufficient_independent_outcomes:5<8 | pooled: insufficient_independent_outcom… 2/16, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 1/16, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 1/16, insufficient_independent_outcomes:6<8 | pooled: insufficient_independent_outcom… 1/16); latest bootstrap mix 1.0 (records: mu-0000000074, mu-0000000161, mu-0000000242, mu-0000000321, mu-0000000398, mu-0000000475, … +10 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001204)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 10, learning updates 25, meta updates 16, obstacles 1 (records: run directory)
