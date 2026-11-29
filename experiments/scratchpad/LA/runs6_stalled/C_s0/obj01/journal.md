# CAM Live research journal — run obj01

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-1` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001220)
- [FACT] Latest independently verified result: status pending, value 0 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001215)
- [FACT] Resources used: duration_s 424.748 of 2.592e+06; money 0 (no limit set); compute_s 123.393 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.ledger 8/15, workshop.run 6/15, workshop.inspect 1/15 (records: dec-0000000066, dec-0000001195)
- [FACT] operation “workshop.ledger” chosen 8 time(s) (records: dec-0000000066, dec-0000000156, dec-0000000726, dec-0000000805, dec-0000000882, dec-0000000959, … +2 more)
- [FACT] operation “workshop.run” chosen 6 time(s) (records: dec-0000000242, dec-0000000324, dec-0000000479, dec-0000000554, dec-0000000627, dec-0000001035)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000401)

## 3. What succeeded
- [FACT] 13 executed action(s) finished with status ok: workshop.ledger 8/13, workshop.run 4/13, workshop.inspect 1/13 (records: ev-0000000069, ev-0000000159, ev-0000000245, ev-0000000327, ev-0000000404, ev-0000000631, … +7 more)
- [FACT] 2 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000085, ev-0000000176)
- [FACT] 7 delayed outcome(s) matured for “workshop.run” actions: total 33, mean 4.71, range 0–10 (0 measured by the verifier) (records: ev-0000000259, ev-0000000265, ev-0000000410, ev-0000000644, ev-0000000652, ev-0000000666, … +1 more)

## 4. What failed
- [FACT] 2 action(s) did not complete: failed/unknown 2/2 (records: ev-0000000483, ev-0000000559)
- [FACT] 2 obstacle record(s): informational 2/2 (records: ob-0000000564, ob-0000000636)
- [FACT] Obstacle on action acce5f5000020_cf0825b160b2542e: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.run finished with status failed (unknown)” (records: ob-0000000564)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.35294117647058826): “resource_limit” (basis: ob-0000000564)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.11764705882352941): “unknown” (basis: ob-0000000564)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.058823529411764705): “invalid_arguments” (basis: ob-0000000564)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.058823529411764705): “stale_observation” (basis: ob-0000000564)
- [FACT] Obstacle on action acce5f5000021_cf0825b160b2542e: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.run finished with status ok” (records: ob-0000000636)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.3333333333333333): “resource_limit” (basis: ob-0000000636)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “unknown” (basis: ob-0000000636)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05555555555555555): “invalid_arguments” (basis: ob-0000000636)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05555555555555555): “stale_observation” (basis: ob-0000000636)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 9 registered prediction(s) have been resolved; mean absolute error 5.06; 44% within one and 78% within two predictive standard deviations (n=9) (records: pred-0000000086, pred-0000000177, pred-0000000260, pred-0000000266, pred-0000000411, pred-0000000645, … +3 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 4/7, workshop.ledger 2/7, workshop.inspect 1/7; second half: workshop.ledger 6/8, workshop.run 2/8 (total-variation distance 0.46) (records: dec-0000000066, dec-0000000554, dec-0000000627, dec-0000001195)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.46 ≥ 0.25); the records do not say why (basis: dec-0000000066, dec-0000000554, dec-0000000627, dec-0000001195)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 24 of 25 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: heads 8/17, experiential 8/17, semantic_adapters 1/17 (records: lu-0000000073, lu-0000000162, lu-0000000248, lu-0000000249, lu-0000000330, lu-0000000407, … +18 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.008666275518201066}, weight change {}, losses {'surprise': 0.23967517602412064} (records: lu-0000001218)
- [FACT] Mean absolute error of resolved predictions: 5.04 over the earlier half, 5.08 over the later half (records: pred-0000000086, pred-0000000177, pred-0000000260, pred-0000000411, pred-0000000645, pred-0000000653)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 15/15); latest bootstrap mix 1.0 (records: mu-0000000074, mu-0000000163, mu-0000000250, mu-0000000331, mu-0000000409, mu-0000000489, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001219)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 9, learning updates 25, meta updates 15, obstacles 2 (records: run directory)
