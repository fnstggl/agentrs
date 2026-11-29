# CAM Live research journal — run obj01

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-1` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001221)
- [FACT] Latest independently verified result: status pending, value 22 against target 100, uncertainty 0; excluded: none. 18 signed verifications so far (records: ev-0000001217)
- [FACT] Resources used: duration_s 497.914 of 2.592e+06; money 0 (no limit set); compute_s 133.179 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.ledger 8/15, workshop.run 6/15, workshop.inspect 1/15 (records: dec-0000000064, dec-0000001177)
- [FACT] operation “workshop.ledger” chosen 8 time(s) (records: dec-0000000064, dec-0000000152, dec-0000000476, dec-0000000632, dec-0000000709, dec-0000001018, … +2 more)
- [FACT] operation “workshop.run” chosen 6 time(s) (records: dec-0000000239, dec-0000000319, dec-0000000554, dec-0000000787, dec-0000000866, dec-0000000946)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000398)

## 3. What succeeded
- [FACT] 14 executed action(s) finished with status ok: workshop.ledger 8/14, workshop.run 5/14, workshop.inspect 1/14 (records: ev-0000000067, ev-0000000155, ev-0000000242, ev-0000000322, ev-0000000401, ev-0000000479, … +8 more)
- [FACT] 2 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000086, ev-0000000167)
- [FACT] 7 delayed outcome(s) matured for “workshop.run” actions: total 27, mean 3.86, range 0–6 (0 measured by the verifier) (records: ev-0000000259, ev-0000000261, ev-0000000339, ev-0000000574, ev-0000000807, ev-0000000886, … +1 more)

## 4. What failed
- [FACT] 1 action(s) did not complete: failed/unknown 1/1 (records: ev-0000000950)
- [FACT] 1 obstacle record(s): informational 1/1 (records: ob-0000001030)
- [FACT] Obstacle on action acce5f5000026_c9650b7cc2488d7d: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000001030)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.15384615384615385): “resource_limit” (basis: ob-0000001030)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.15384615384615385): “unknown” (basis: ob-0000001030)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “invalid_arguments” (basis: ob-0000001030)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “stale_observation” (basis: ob-0000001030)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 9 registered prediction(s) have been resolved; mean absolute error 2.52; 67% within one and 78% within two predictive standard deviations (n=9) (records: pred-0000000087, pred-0000000168, pred-0000000260, pred-0000000262, pred-0000000340, pred-0000000575, … +3 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.ledger 3/7, workshop.run 3/7, workshop.inspect 1/7; second half: workshop.ledger 5/8, workshop.run 3/8 (total-variation distance 0.20) (records: dec-0000000064, dec-0000000554, dec-0000000632, dec-0000001177)
- [FACT] After 1 obstacle(s) the next chosen action used a different operation (records: ob-0000001030)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 25 of 26 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: heads 8/17, experiential 8/17, semantic_adapters 1/17 (records: lu-0000000071, lu-0000000158, lu-0000000159, lu-0000000245, lu-0000000325, lu-0000000404, … +19 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.47485247148787874}, weight change {}, losses {'surprise': 4.39447913357901} (records: lu-0000001209)
- [FACT] Mean absolute error of resolved predictions: 2.6 over the earlier half, 2.45 over the later half (records: pred-0000000087, pred-0000000168, pred-0000000260, pred-0000000340, pred-0000000575, pred-0000000808)
- [HYPOTHESIS] Prediction of the registered outcome quantities appears to have improved after the recorded weight updates; the comparison is not controlled, so other causes are possible (basis: lu-0000000071, lu-0000000158, lu-0000000159, lu-0000000245, pred-0000000340, pred-0000000575)
- [FACT] Meta-learning of the reward function: 1 update(s) applied, 14 skipped (insufficient_independent_outcomes:5<8 | pooled: insufficient_independent_outcom… 3/14, insufficient_independent_outcomes:7<8 | pooled: insufficient_independent_outcom… 3/14, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 3/14, insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 2/14, insufficient_independent_outcomes:6<8 | pooled: insufficient_independent_outcom… 1/14, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 1/14); latest bootstrap mix 1.0 (records: mu-0000000072, mu-0000000160, mu-0000000246, mu-0000000326, mu-0000000407, mu-0000000483, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000003 (generation 3) (records: ev-0000001220)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 9, learning updates 26, meta updates 15, obstacles 1 (records: run directory)
