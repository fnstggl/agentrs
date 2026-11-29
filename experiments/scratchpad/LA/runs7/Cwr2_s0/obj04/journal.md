# CAM Live research journal — run obj04

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-4` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001208)
- [FACT] Latest independently verified result: status pending, value 28 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001203)
- [FACT] Resources used: duration_s 530.253 of 2.592e+06; money 0 (no limit set); compute_s 168.807 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.ledger 8/15, workshop.run 6/15, workshop.inspect 1/15 (records: dec-0000000066, dec-0000001183)
- [FACT] operation “workshop.ledger” chosen 8 time(s) (records: dec-0000000066, dec-0000000155, dec-0000000548, dec-0000000627, dec-0000000950, dec-0000001028, … +2 more)
- [FACT] operation “workshop.run” chosen 6 time(s) (records: dec-0000000241, dec-0000000322, dec-0000000477, dec-0000000705, dec-0000000793, dec-0000000872)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000401)

## 3. What succeeded
- [FACT] 14 executed action(s) finished with status ok: workshop.ledger 8/14, workshop.run 5/14, workshop.inspect 1/14 (records: ev-0000000069, ev-0000000158, ev-0000000244, ev-0000000325, ev-0000000404, ev-0000000552, … +8 more)
- [FACT] 2 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000088, ev-0000000169)
- [FACT] 7 delayed outcome(s) matured for “workshop.run” actions: total 34, mean 4.86, range 0–11 (0 measured by the verifier) (records: ev-0000000261, ev-0000000263, ev-0000000344, ev-0000000719, ev-0000000733, ev-0000000815, … +1 more)

## 4. What failed
- [FACT] 1 action(s) did not complete: failed/unknown 1/1 (records: ev-0000000481)
- [FACT] 1 obstacle record(s): informational 1/1 (records: ob-0000000558)
- [FACT] Obstacle on action acce5f5000065_cf0825b160b2542e: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000558)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5): “resource_limit” (basis: ob-0000000558)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.09090909090909091): “unknown” (basis: ob-0000000558)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.045454545454545456): “invalid_arguments” (basis: ob-0000000558)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.045454545454545456): “stale_observation” (basis: ob-0000000558)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 9 registered prediction(s) have been resolved; mean absolute error 3.27; 44% within one and 67% within two predictive standard deviations (n=9) (records: pred-0000000089, pred-0000000170, pred-0000000262, pred-0000000264, pred-0000000345, pred-0000000720, … +3 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.ledger 3/7, workshop.run 3/7, workshop.inspect 1/7; second half: workshop.ledger 5/8, workshop.run 3/8 (total-variation distance 0.20) (records: dec-0000000066, dec-0000000548, dec-0000000627, dec-0000001183)
- [FACT] After 1 obstacle(s) the next chosen action used a different operation (records: ob-0000000558)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 24 of 25 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 8/17, heads 8/17, semantic_adapters 1/17 (records: lu-0000000073, lu-0000000161, lu-0000000247, lu-0000000328, lu-0000000329, lu-0000000330, … +18 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.004091176530465996}, weight change {}, losses {'surprise': 0.17239453298771415} (records: lu-0000001206)
- [FACT] Mean absolute error of resolved predictions: 3.21 over the earlier half, 3.31 over the later half (records: pred-0000000089, pred-0000000170, pred-0000000262, pred-0000000345, pred-0000000720, pred-0000000734)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 5/15, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 4/15, insufficient_independent_outcomes:7<8 | pooled: insufficient_independent_outcom… 3/15, no_supported_episode:effective_sample_size_too_small | pooled: insufficient_ind… 1/15, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 1/15, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 1/15); latest bootstrap mix 1.0 (records: mu-0000000074, mu-0000000162, mu-0000000248, mu-0000000331, mu-0000000408, mu-0000000485, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001207)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 9, learning updates 25, meta updates 15, obstacles 1 (records: run directory)
