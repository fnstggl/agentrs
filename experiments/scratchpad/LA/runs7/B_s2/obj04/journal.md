# CAM Live research journal — run obj04

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-2-2-4` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 38 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001247)
- [FACT] Latest independently verified result: status pending, value 0 against target 38, uncertainty 0; excluded: none. 18 signed verifications so far (records: ev-0000001243)
- [FACT] Resources used: duration_s 1458.9 of 2.592e+06; money 0 (no limit set); compute_s 156.332 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.inspect 7/15, workshop.run 6/15, workshop.ledger 2/15 (records: dec-0000000068, dec-0000001202)
- [FACT] operation “workshop.inspect” chosen 7 time(s) (records: dec-0000000068, dec-0000000335, dec-0000000487, dec-0000000895, dec-0000000974, dec-0000001050, … +1 more)
- [FACT] operation “workshop.run” chosen 6 time(s) (records: dec-0000000252, dec-0000000412, dec-0000000567, dec-0000000667, dec-0000000831, dec-0000001202)
- [FACT] operation “workshop.ledger” chosen 2 time(s) (records: dec-0000000165, dec-0000000753)
- [FACT] 6 experiments registered with a hypothesis and a prediction before their outcome (records: exp-0000000004, exp-0000000005, exp-0000000100, exp-0000000611, exp-0000000610, exp-0000000699)

## 3. What succeeded
- [FACT] 12 executed action(s) finished with status ok: workshop.inspect 7/12, workshop.run 3/12, workshop.ledger 2/12 (records: ev-0000000071, ev-0000000168, ev-0000000255, ev-0000000338, ev-0000000491, ev-0000000570, … +6 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.inspect” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000089)
- [FACT] 1 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000179)
- [FACT] 6 delayed outcome(s) matured for “workshop.run” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000269, ev-0000000275, ev-0000000584, ev-0000000605, ev-0000000694, ev-0000001229)

## 4. What failed
- [FACT] 3 action(s) did not complete: failed/unknown 2/3, denied/resource_limit 1/3 (records: ev-0000000416, ev-0000000833, ev-0000001206)
- [FACT] 3 obstacle record(s): informational 2/3, resource 1/3 (records: ob-0000000497, ob-0000000904, ob-0000001235)
- [FACT] Obstacle on action aa9ca0c000064_f7dfe5dae8efb6f8: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.inspect finished with status ok” (records: ob-0000000497)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.3181818181818182): “resource_limit” (basis: ob-0000000497)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.2727272727272727): “unknown” (basis: ob-0000000497)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.045454545454545456): “invalid_arguments” (basis: ob-0000000497)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.045454545454545456): “stale_observation” (basis: ob-0000000497)
- [FACT] Obstacle on action aa9ca0c000069_f7dfe5dae8efb6f8: “workshop.run: resource: rate limit: station S5 accepts one run per 150 s; retry in 64 s”; next: “alternative workshop.inspect finished with status ok” (records: ob-0000000904)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.34782608695652173): “resource_limit” (basis: ob-0000000904)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.2608695652173913): “unknown” (basis: ob-0000000904)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.043478260869565216): “invalid_arguments” (basis: ob-0000000904)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.043478260869565216): “stale_observation” (basis: ob-0000000904)
- [FACT] Obstacle on action aa9ca0c000074_d115118032eaf5e2: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked” (records: ob-0000001235)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.3333333333333333): “resource_limit” (basis: ob-0000001235)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.2916666666666667): “unknown” (basis: ob-0000001235)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.041666666666666664): “invalid_arguments” (basis: ob-0000001235)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.041666666666666664): “stale_observation” (basis: ob-0000001235)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 8 registered prediction(s) have been resolved; mean absolute error 0.578; 100% within one and 100% within two predictive standard deviations (n=8) (records: pred-0000000090, pred-0000000180, pred-0000000270, pred-0000000276, pred-0000000585, pred-0000000606, … +2 more)
- [FACT] 1 obstacle(s) have no recorded follow-up outcome yet (records: ob-0000001235)
- [FACT] 6 experiment(s) have no assessment by the learner yet (records: exp-0000000004, exp-0000000005, exp-0000000100, exp-0000000611, exp-0000000610, exp-0000000699)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.inspect 3/7, workshop.run 3/7, workshop.ledger 1/7; second half: workshop.inspect 4/8, workshop.run 3/8, workshop.ledger 1/8 (total-variation distance 0.07) (records: dec-0000000068, dec-0000000567, dec-0000000667, dec-0000001202)
- [FACT] After 2 obstacle(s) the next chosen action used a different operation (records: ob-0000000497, ob-0000000904)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 23 of 24 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 7/14, heads 7/14 (records: lu-0000000171, lu-0000000258, lu-0000000259, lu-0000000341, lu-0000000342, lu-0000000419, … +17 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.007808930791473788}, weight change {}, losses {'surprise': 0.228984677036709} (records: lu-0000001234)
- [FACT] Mean absolute error of resolved predictions: 0.849 over the earlier half, 0.306 over the later half (records: pred-0000000090, pred-0000000180, pred-0000000270, pred-0000000585, pred-0000000606, pred-0000000695)
- [HYPOTHESIS] Prediction of the registered outcome quantities appears to have improved after the recorded weight updates; the comparison is not controlled, so other causes are possible (basis: lu-0000000171, lu-0000000258, lu-0000000259, lu-0000000341, pred-0000000585, pred-0000000606)
- [FACT] Meta-learning of the reward function: 1 update(s) applied, 14 skipped (insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 6/14, insufficient_independent_outcomes:6<8 | pooled: insufficient_independent_outcom… 4/14, insufficient_independent_outcomes:5<8 | pooled: insufficient_independent_outcom… 3/14, insufficient_independent_outcomes:7<8 | pooled: insufficient_independent_outcom… 1/14); latest bootstrap mix 1.0 (records: mu-0000000075, mu-0000000172, mu-0000000260, mu-0000000343, mu-0000000420, mu-0000000498, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000003 (generation 3) (records: ev-0000001246)
- [FACT] Record counts — decisions 15, experiments 6, resolved predictions 8, learning updates 24, meta updates 15, obstacles 3 (records: run directory)
