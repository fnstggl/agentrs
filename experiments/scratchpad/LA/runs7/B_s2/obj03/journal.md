# CAM Live research journal — run obj03

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-2-2-3` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 38 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001239)
- [FACT] Latest independently verified result: status pending, value 1 against target 38, uncertainty 0; excluded: none. 18 signed verifications so far (records: ev-0000001235)
- [FACT] Resources used: duration_s 1001.52 of 2.592e+06; money 0 (no limit set); compute_s 173.122 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.inspect 8/15, workshop.run 5/15, workshop.ledger 2/15 (records: dec-0000000066, dec-0000001186)
- [FACT] operation “workshop.inspect” chosen 8 time(s) (records: dec-0000000066, dec-0000000417, dec-0000000494, dec-0000000570, dec-0000000727, dec-0000000879, … +2 more)
- [FACT] operation “workshop.run” chosen 5 time(s) (records: dec-0000000249, dec-0000000330, dec-0000000649, dec-0000001035, dec-0000001113)
- [FACT] operation “workshop.ledger” chosen 2 time(s) (records: dec-0000000163, dec-0000000803)
- [FACT] 3 experiments registered with a hypothesis and a prediction before their outcome (records: exp-0000000004, exp-0000000098, exp-0000000362)

## 3. What succeeded
- [FACT] 14 executed action(s) finished with status ok: workshop.inspect 8/14, workshop.run 4/14, workshop.ledger 2/14 (records: ev-0000000069, ev-0000000166, ev-0000000252, ev-0000000333, ev-0000000420, ev-0000000497, … +8 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.inspect” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000090)
- [FACT] 1 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000179)
- [FACT] 6 delayed outcome(s) matured for “workshop.run” actions: total 1, mean 0.167, range 0–1 (0 measured by the verifier) (records: ev-0000000270, ev-0000000272, ev-0000000357, ev-0000000669, ev-0000001055, ev-0000001222)

## 4. What failed
- [FACT] 1 action(s) did not complete: failed/unknown 1/1 (records: ev-0000001117)
- [FACT] 1 obstacle record(s): informational 1/1 (records: ob-0000001197)
- [FACT] Obstacle on action aa9ca0c000058_f7dfe5dae8efb6f8: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.inspect finished with status ok” (records: ob-0000001197)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.3333333333333333): “resource_limit” (basis: ob-0000001197)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.23809523809523808): “unknown” (basis: ob-0000001197)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.047619047619047616): “invalid_arguments” (basis: ob-0000001197)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.047619047619047616): “stale_observation” (basis: ob-0000001197)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 8 registered prediction(s) have been resolved; mean absolute error 0.636; 88% within one and 100% within two predictive standard deviations (n=8) (records: pred-0000000091, pred-0000000180, pred-0000000271, pred-0000000273, pred-0000000358, pred-0000000670, … +2 more)
- [FACT] 3 experiment(s) have no assessment by the learner yet (records: exp-0000000004, exp-0000000098, exp-0000000362)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.inspect 4/7, workshop.run 2/7, workshop.ledger 1/7; second half: workshop.inspect 4/8, workshop.run 3/8, workshop.ledger 1/8 (total-variation distance 0.09) (records: dec-0000000066, dec-0000000570, dec-0000000649, dec-0000001186)
- [FACT] After 1 obstacle(s) the next chosen action used a different operation (records: ob-0000001197)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 24 of 25 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: heads 8/16, experiential 8/16 (records: lu-0000000169, lu-0000000255, lu-0000000256, lu-0000000336, lu-0000000337, lu-0000000423, … +18 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.013256450349427108}, weight change {}, losses {'surprise': 0.31198484526610526} (records: lu-0000001227)
- [FACT] Mean absolute error of resolved predictions: 0.842 over the earlier half, 0.431 over the later half (records: pred-0000000091, pred-0000000180, pred-0000000271, pred-0000000358, pred-0000000670, pred-0000001056)
- [HYPOTHESIS] Prediction of the registered outcome quantities appears to have improved after the recorded weight updates; the comparison is not controlled, so other causes are possible (basis: lu-0000000169, lu-0000000255, lu-0000000256, lu-0000000336, pred-0000000358, pred-0000000670)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 3/15, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 3/15, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 1/15); latest bootstrap mix 1.0 (records: mu-0000000073, mu-0000000170, mu-0000000257, mu-0000000338, mu-0000000424, mu-0000000501, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000003 (generation 3) (records: ev-0000001238)
- [FACT] Record counts — decisions 15, experiments 3, resolved predictions 8, learning updates 25, meta updates 15, obstacles 1 (records: run directory)
