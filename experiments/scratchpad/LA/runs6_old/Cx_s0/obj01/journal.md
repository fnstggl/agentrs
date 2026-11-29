# CAM Live research journal — run obj01

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-1` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001232)
- [FACT] Latest independently verified result: status pending, value 0 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001226)
- [FACT] Resources used: duration_s 326.188 of 2.592e+06; money 0 (no limit set); compute_s 114.797 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.inspect 7/15, workshop.run 6/15, workshop.ledger 2/15 (records: dec-0000000066, dec-0000001219)
- [FACT] operation “workshop.inspect” chosen 7 time(s) (records: dec-0000000149, dec-0000000323, dec-0000000503, dec-0000000592, dec-0000000677, dec-0000000855, … +1 more)
- [FACT] operation “workshop.run” chosen 6 time(s) (records: dec-0000000066, dec-0000000420, dec-0000000773, dec-0000000931, dec-0000000994, dec-0000001219)
- [FACT] operation “workshop.ledger” chosen 2 time(s) (records: dec-0000000238, dec-0000001063)

## 3. What succeeded
- [FACT] 10 executed action(s) finished with status ok: workshop.inspect 7/10, workshop.ledger 2/10, workshop.run 1/10 (records: ev-0000000153, ev-0000000241, ev-0000000326, ev-0000000507, ev-0000000595, ev-0000000680, … +4 more)
- [FACT] 5 delayed outcome(s) matured for “workshop.inspect” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000170, ev-0000000351, ev-0000000524, ev-0000000612, ev-0000000701)
- [FACT] 1 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000254)
- [FACT] 6 delayed outcome(s) matured for “workshop.run” actions: total 20, mean 3.33, range 0–10 (0 measured by the verifier) (records: ev-0000000337, ev-0000000339, ev-0000000685, ev-0000000689, ev-0000000795, ev-0000000797)

## 4. What failed
- [FACT] 5 action(s) did not complete: denied/resource_limit 3/5, failed/unknown 2/5 (records: ev-0000000070, ev-0000000424, ev-0000000933, ev-0000000997, ev-0000001221)
- [FACT] 5 obstacle record(s): resource 3/5, informational 2/5 (records: ob-0000000158, ob-0000000512, ob-0000001003, ob-0000001073, ob-0000001230)
- [FACT] Obstacle on action acce5f5000015_c9650b7cc2488d7d: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.inspect finished with status ok” (records: ob-0000000158)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.15384615384615385): “resource_limit” (basis: ob-0000000158)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.15384615384615385): “unknown” (basis: ob-0000000158)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “invalid_arguments” (basis: ob-0000000158)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “stale_observation” (basis: ob-0000000158)
- [FACT] Obstacle on action acce5f5000019_c9650b7cc2488d7d: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.inspect finished with status ok” (records: ob-0000000512)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.21428571428571427): “unknown” (basis: ob-0000000512)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.14285714285714285): “resource_limit” (basis: ob-0000000512)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “invalid_arguments” (basis: ob-0000000512)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “stale_observation” (basis: ob-0000000512)
- [FACT] Obstacle on action acce5f5000025_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 55 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000001003)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.2): “resource_limit” (basis: ob-0000001003)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.2): “unknown” (basis: ob-0000001003)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.06666666666666667): “invalid_arguments” (basis: ob-0000001003)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.06666666666666667): “stale_observation” (basis: ob-0000001003)
- [FACT] Obstacle on action acce5f5000026_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 49 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000001073)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.25): “resource_limit” (basis: ob-0000001073)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.1875): “unknown” (basis: ob-0000001073)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.0625): “invalid_arguments” (basis: ob-0000001073)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.0625): “stale_observation” (basis: ob-0000001073)
- [FACT] Obstacle on action acce5f5000029_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 1 s” (records: ob-0000001230)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.29411764705882354): “resource_limit” (basis: ob-0000001230)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.17647058823529413): “unknown” (basis: ob-0000001230)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.058823529411764705): “invalid_arguments” (basis: ob-0000001230)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.058823529411764705): “stale_observation” (basis: ob-0000001230)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 12 registered prediction(s) have been resolved; mean absolute error 2.07; 83% within one and 83% within two predictive standard deviations (n=12) (records: pred-0000000171, pred-0000000255, pred-0000000338, pred-0000000340, pred-0000000352, pred-0000000525, … +6 more)
- [FACT] 1 obstacle(s) have no recorded follow-up outcome yet (records: ob-0000001230)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.inspect 4/7, workshop.run 2/7, workshop.ledger 1/7; second half: workshop.run 4/8, workshop.inspect 3/8, workshop.ledger 1/8 (total-variation distance 0.21) (records: dec-0000000066, dec-0000000592, dec-0000000677, dec-0000001219)
- [FACT] After 3 obstacle(s) the next chosen action used a different operation (records: ob-0000000158, ob-0000000512, ob-0000001073)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 23 of 24 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 8/16, heads 8/16 (records: lu-0000000074, lu-0000000075, lu-0000000157, lu-0000000244, lu-0000000329, lu-0000000427, … +17 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.05986124746761021}, weight change {}, losses {'surprise': 1.0989797354521609} (records: lu-0000001229)
- [FACT] Mean absolute error of resolved predictions: 0.692 over the earlier half, 3.44 over the later half (records: pred-0000000171, pred-0000000255, pred-0000000338, pred-0000000613, pred-0000000686, pred-0000000690)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 15/15); latest bootstrap mix 1.0 (records: mu-0000000077, mu-0000000159, mu-0000000245, mu-0000000330, mu-0000000431, mu-0000000513, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001231)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 12, learning updates 24, meta updates 15, obstacles 5 (records: run directory)
