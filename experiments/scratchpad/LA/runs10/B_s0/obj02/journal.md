# CAM Live research journal — run obj02

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-2` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001206)
- [FACT] Latest independently verified result: status pending, value 22 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001200)
- [FACT] Resources used: duration_s 389.296 of 2.592e+06; money 0 (no limit set); compute_s 152.933 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.ledger 7/15, workshop.run 7/15, workshop.inspect 1/15 (records: dec-0000000067, dec-0000001191)
- [FACT] operation “workshop.ledger” chosen 7 time(s) (records: dec-0000000067, dec-0000000155, dec-0000000808, dec-0000000885, dec-0000000962, dec-0000001037, … +1 more)
- [FACT] operation “workshop.run” chosen 7 time(s) (records: dec-0000000328, dec-0000000408, dec-0000000480, dec-0000000572, dec-0000000638, dec-0000000711, … +1 more)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000243)
- [FACT] 2 experiments registered with a hypothesis and a prediction before their outcome (records: exp-0000000004, exp-0000000753)

## 3. What succeeded
- [FACT] 11 executed action(s) finished with status ok: workshop.ledger 7/11, workshop.run 3/11, workshop.inspect 1/11 (records: ev-0000000070, ev-0000000158, ev-0000000246, ev-0000000331, ev-0000000484, ev-0000000715, … +5 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.inspect” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000263)
- [FACT] 2 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000084, ev-0000000174)
- [FACT] 6 delayed outcome(s) matured for “workshop.run” actions: total 29, mean 4.83, range 0–8 (0 measured by the verifier) (records: ev-0000000349, ev-0000000351, ev-0000000498, ev-0000000512, ev-0000000731, ev-0000000748)

## 4. What failed
- [FACT] 4 action(s) did not complete: failed/unknown 2/4, denied/resource_limit 2/4 (records: ev-0000000412, ev-0000000574, ev-0000000643, ev-0000001193)
- [FACT] 4 obstacle record(s): informational 2/4, resource 2/4 (records: ob-0000000490, ob-0000000648, ob-0000000720, ob-0000001204)
- [FACT] Obstacle on action acce5f5000034_c9650b7cc2488d7d: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.run finished with status ok” (records: ob-0000000490)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.3333333333333333): “resource_limit” (basis: ob-0000000490)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “unknown” (basis: ob-0000000490)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05555555555555555): “invalid_arguments” (basis: ob-0000000490)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05555555555555555): “stale_observation” (basis: ob-0000000490)
- [FACT] Obstacle on action acce5f5000036_ceaa83e93374d1c5: “workshop.run: resource: rate limit: station S2 accepts one run per 150 s; retry in 82 s”; next: “alternative workshop.run finished with status failed (unknown)” (records: ob-0000000648)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.3684210526315789): “resource_limit” (basis: ob-0000000648)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.15789473684210525): “unknown” (basis: ob-0000000648)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05263157894736842): “invalid_arguments” (basis: ob-0000000648)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05263157894736842): “stale_observation” (basis: ob-0000000648)
- [FACT] Obstacle on action acce5f5000037_ceb181b02860b703: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.run finished with status ok” (records: ob-0000000720)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.35): “resource_limit” (basis: ob-0000000720)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.2): “unknown” (basis: ob-0000000720)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05): “invalid_arguments” (basis: ob-0000000720)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05): “stale_observation” (basis: ob-0000000720)
- [FACT] Obstacle on action acce5f5000044_2ef930d55b8ca51c: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 16 s” (records: ob-0000001204)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.38095238095238093): “resource_limit” (basis: ob-0000001204)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.19047619047619047): “unknown” (basis: ob-0000001204)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.047619047619047616): “invalid_arguments” (basis: ob-0000001204)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.047619047619047616): “stale_observation” (basis: ob-0000001204)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 9 registered prediction(s) have been resolved; mean absolute error 3.24; 56% within one and 78% within two predictive standard deviations (n=9) (records: pred-0000000085, pred-0000000175, pred-0000000264, pred-0000000350, pred-0000000352, pred-0000000499, … +3 more)
- [FACT] 1 obstacle(s) have no recorded follow-up outcome yet (records: ob-0000001204)
- [FACT] 2 experiment(s) have no assessment by the learner yet (records: exp-0000000004, exp-0000000753)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 4/7, workshop.ledger 2/7, workshop.inspect 1/7; second half: workshop.ledger 5/8, workshop.run 3/8 (total-variation distance 0.34) (records: dec-0000000067, dec-0000000572, dec-0000000638, dec-0000001191)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.34 ≥ 0.25); the records do not say why (basis: dec-0000000067, dec-0000000572, dec-0000000638, dec-0000001191)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 24 of 25 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: heads 8/17, experiential 8/17, semantic_adapters 1/17 (records: lu-0000000161, lu-0000000162, lu-0000000249, lu-0000000334, lu-0000000335, lu-0000000415, … +18 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.09374459097189479}, weight change {}, losses {'surprise': 0.9808445988225145} (records: lu-0000001203)
- [FACT] Mean absolute error of resolved predictions: 2.43 over the earlier half, 3.89 over the later half (records: pred-0000000085, pred-0000000175, pred-0000000264, pred-0000000352, pred-0000000499, pred-0000000513)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:6<8 | pooled: insufficient_independent_outcom… 6/15, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 3/15, insufficient_independent_outcomes:5<8 | pooled: insufficient_independent_outcom… 3/15, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 1/15, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 1/15, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 1/15); latest bootstrap mix 1.0 (records: mu-0000000074, mu-0000000163, mu-0000000250, mu-0000000336, mu-0000000416, mu-0000000491, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001205)
- [FACT] Record counts — decisions 15, experiments 2, resolved predictions 9, learning updates 25, meta updates 15, obstacles 4 (records: run directory)
