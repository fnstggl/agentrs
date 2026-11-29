# CAM Live research journal — run obj02

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-2` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001177)
- [FACT] Latest independently verified result: status pending, value 0 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001172)
- [FACT] Resources used: duration_s 375.286 of 2.592e+06; money 0 (no limit set); compute_s 138.942 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.ledger 7/15, workshop.run 7/15, workshop.inspect 1/15 (records: dec-0000000066, dec-0000001139)
- [FACT] operation “workshop.ledger” chosen 7 time(s) (records: dec-0000000066, dec-0000000157, dec-0000000403, dec-0000000678, dec-0000000758, dec-0000000913, … +1 more)
- [FACT] operation “workshop.run” chosen 7 time(s) (records: dec-0000000244, dec-0000000478, dec-0000000543, dec-0000000611, dec-0000000835, dec-0000001067, … +1 more)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000325)

## 3. What succeeded
- [FACT] 11 executed action(s) finished with status ok: workshop.ledger 7/11, workshop.run 3/11, workshop.inspect 1/11 (records: ev-0000000069, ev-0000000160, ev-0000000247, ev-0000000328, ev-0000000406, ev-0000000682, … +5 more)
- [FACT] 2 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000089, ev-0000000172)
- [FACT] 5 delayed outcome(s) matured for “workshop.run” actions: total 4, mean 0.8, range 0–4 (0 measured by the verifier) (records: ev-0000000262, ev-0000000266, ev-0000000855, ev-0000001156, ev-0000001170)

## 4. What failed
- [FACT] 4 action(s) did not complete: denied/resource_limit 3/4, failed/unknown 1/4 (records: ev-0000000480, ev-0000000546, ev-0000000614, ev-0000001071)
- [FACT] 4 obstacle record(s): resource 3/4, informational 1/4 (records: ob-0000000551, ob-0000000620, ob-0000000687, ob-0000001148)
- [FACT] Obstacle on action acce5f5000035_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 45 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000551)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.3684210526315789): “resource_limit” (basis: ob-0000000551)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.15789473684210525): “unknown” (basis: ob-0000000551)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05263157894736842): “invalid_arguments” (basis: ob-0000000551)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05263157894736842): “stale_observation” (basis: ob-0000000551)
- [FACT] Obstacle on action acce5f5000036_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 38 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000620)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.4): “resource_limit” (basis: ob-0000000620)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.15): “unknown” (basis: ob-0000000620)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05): “invalid_arguments” (basis: ob-0000000620)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05): “stale_observation” (basis: ob-0000000620)
- [FACT] Obstacle on action acce5f5000037_2ef930d55b8ca51c: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 32 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000687)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.42857142857142855): “resource_limit” (basis: ob-0000000687)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.14285714285714285): “unknown” (basis: ob-0000000687)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.047619047619047616): “invalid_arguments” (basis: ob-0000000687)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.047619047619047616): “stale_observation” (basis: ob-0000000687)
- [FACT] Obstacle on action acce5f5000043_c9650b7cc2488d7d: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.run finished with status ok” (records: ob-0000001148)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.4090909090909091): “resource_limit” (basis: ob-0000001148)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.18181818181818182): “unknown” (basis: ob-0000001148)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.045454545454545456): “invalid_arguments” (basis: ob-0000001148)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.045454545454545456): “stale_observation” (basis: ob-0000001148)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 7 registered prediction(s) have been resolved; mean absolute error 1.29; 86% within one and 100% within two predictive standard deviations (n=7) (records: pred-0000000090, pred-0000000173, pred-0000000263, pred-0000000267, pred-0000000856, pred-0000001157, … +1 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.ledger 3/7, workshop.run 3/7, workshop.inspect 1/7; second half: workshop.run 4/8, workshop.ledger 4/8 (total-variation distance 0.14) (records: dec-0000000066, dec-0000000543, dec-0000000611, dec-0000001139)
- [FACT] After 1 obstacle(s) the next chosen action used a different operation (records: ob-0000000687)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 24 of 25 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 8/17, heads 8/17, semantic_adapters 1/17 (records: lu-0000000073, lu-0000000163, lu-0000000164, lu-0000000250, lu-0000000331, lu-0000000332, … +18 more)
- [FACT] Latest such update (fast; trigger: “3 matured outcome(s)”): prediction change {'belief_kl': 1.200231553409772}, weight change {}, losses {'surprise': 4.426060684411202} (records: lu-0000001175)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 15/15); latest bootstrap mix 1.0 (records: mu-0000000074, mu-0000000165, mu-0000000251, mu-0000000333, mu-0000000410, mu-0000000486, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001176)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 7, learning updates 25, meta updates 15, obstacles 4 (records: run directory)
