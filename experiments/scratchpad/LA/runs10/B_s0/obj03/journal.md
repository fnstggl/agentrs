# CAM Live research journal — run obj03

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-3` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001188)
- [FACT] Latest independently verified result: status pending, value 7 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001183)
- [FACT] Resources used: duration_s 337.704 of 2.592e+06; money 0 (no limit set); compute_s 146.286 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.ledger 10/15, workshop.run 4/15, workshop.inspect 1/15 (records: dec-0000000066, dec-0000001162)
- [FACT] operation “workshop.ledger” chosen 10 time(s) (records: dec-0000000066, dec-0000000154, dec-0000000409, dec-0000000550, dec-0000000630, dec-0000000854, … +4 more)
- [FACT] operation “workshop.run” chosen 4 time(s) (records: dec-0000000240, dec-0000000486, dec-0000000708, dec-0000000771)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000331)
- [FACT] 2 experiments registered with a hypothesis and a prediction before their outcome (records: exp-0000000004, exp-0000000275)

## 3. What succeeded
- [FACT] 13 executed action(s) finished with status ok: workshop.ledger 10/13, workshop.run 2/13, workshop.inspect 1/13 (records: ev-0000000069, ev-0000000157, ev-0000000243, ev-0000000334, ev-0000000412, ev-0000000554, … +7 more)
- [FACT] 2 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000083, ev-0000000170)
- [FACT] 3 delayed outcome(s) matured for “workshop.run” actions: total 10, mean 3.33, range 3–4 (0 measured by the verifier) (records: ev-0000000258, ev-0000000270, ev-0000000794)

## 4. What failed
- [FACT] 2 action(s) did not complete: denied/resource_limit 2/2 (records: ev-0000000488, ev-0000000710)
- [FACT] 2 obstacle record(s): resource 2/2 (records: ob-0000000560, ob-0000000780)
- [FACT] Obstacle on action acce5f5000050_4b535dabc1981ba6: “workshop.run: resource: rate limit: station S4 accepts one run per 150 s; retry in 39 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000560)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.4090909090909091): “resource_limit” (basis: ob-0000000560)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.18181818181818182): “unknown” (basis: ob-0000000560)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.045454545454545456): “invalid_arguments” (basis: ob-0000000560)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.045454545454545456): “stale_observation” (basis: ob-0000000560)
- [FACT] Obstacle on action acce5f5000053_4b535dabc1981ba6: “workshop.run: resource: rate limit: station S4 accepts one run per 150 s; retry in 2 s”; next: “alternative workshop.run finished with status ok” (records: ob-0000000780)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.43478260869565216): “resource_limit” (basis: ob-0000000780)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.17391304347826086): “unknown” (basis: ob-0000000780)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.043478260869565216): “invalid_arguments” (basis: ob-0000000780)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.043478260869565216): “stale_observation” (basis: ob-0000000780)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 5 registered prediction(s) have been resolved; mean absolute error 1.45; 60% within one and 100% within two predictive standard deviations (n=5) (records: pred-0000000084, pred-0000000171, pred-0000000259, pred-0000000271, pred-0000000795)
- [FACT] 2 experiment(s) have no assessment by the learner yet (records: exp-0000000004, exp-0000000275)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.ledger 4/7, workshop.run 2/7, workshop.inspect 1/7; second half: workshop.ledger 6/8, workshop.run 2/8 (total-variation distance 0.18) (records: dec-0000000066, dec-0000000550, dec-0000000630, dec-0000001162)
- [FACT] After 1 obstacle(s) the next chosen action used a different operation (records: ob-0000000560)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 22 of 23 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: heads 7/14, experiential 7/14 (records: lu-0000000160, lu-0000000246, lu-0000000247, lu-0000000337, lu-0000000338, lu-0000000415, … +16 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.005090994448562095}, weight change {}, losses {'surprise': 0.17904870485407542} (records: lu-0000001186)
- [FACT] Meta-learning of the reward function: 1 update(s) applied, 14 skipped (insufficient_independent_outcomes:7<8 | pooled: insufficient_independent_outcom… 7/14, insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 4/14, insufficient_independent_outcomes:6<8 | pooled: insufficient_independent_outcom… 3/14); latest bootstrap mix 1.0 (records: mu-0000000073, mu-0000000161, mu-0000000248, mu-0000000339, mu-0000000416, mu-0000000492, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001187)
- [FACT] Record counts — decisions 15, experiments 2, resolved predictions 5, learning updates 23, meta updates 15, obstacles 2 (records: run directory)
