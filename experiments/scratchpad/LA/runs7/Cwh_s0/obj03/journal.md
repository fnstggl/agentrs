# CAM Live research journal — run obj03

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-3` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001203)
- [FACT] Latest independently verified result: status pending, value 34 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001197)
- [FACT] Resources used: duration_s 559.342 of 2.592e+06; money 0 (no limit set); compute_s 143.001 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.ledger 7/15, workshop.run 7/15, workshop.inspect 1/15 (records: dec-0000000067, dec-0000001165)
- [FACT] operation “workshop.ledger” chosen 7 time(s) (records: dec-0000000067, dec-0000000392, dec-0000000547, dec-0000000784, dec-0000000860, dec-0000001009, … +1 more)
- [FACT] operation “workshop.run” chosen 7 time(s) (records: dec-0000000156, dec-0000000236, dec-0000000469, dec-0000000625, dec-0000000705, dec-0000000939, … +1 more)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000314)

## 3. What succeeded
- [FACT] 14 executed action(s) finished with status ok: workshop.ledger 7/14, workshop.run 6/14, workshop.inspect 1/14 (records: ev-0000000070, ev-0000000159, ev-0000000239, ev-0000000317, ev-0000000395, ev-0000000472, … +8 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000083)
- [FACT] 8 delayed outcome(s) matured for “workshop.run” actions: total 39, mean 4.88, range 0–11 (0 measured by the verifier) (records: ev-0000000176, ev-0000000178, ev-0000000257, ev-0000000489, ev-0000000646, ev-0000000725, … +2 more)

## 4. What failed
- [FACT] 1 action(s) did not complete: failed/unknown 1/1 (records: ev-0000000943)
- [FACT] 1 obstacle record(s): informational 1/1 (records: ob-0000001018)
- [FACT] Obstacle on action acce5f5000056_868fe2e7ca6af04a: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000001018)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.3684210526315789): “resource_limit” (basis: ob-0000001018)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.15789473684210525): “unknown” (basis: ob-0000001018)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05263157894736842): “invalid_arguments” (basis: ob-0000001018)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05263157894736842): “stale_observation” (basis: ob-0000001018)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 9 registered prediction(s) have been resolved; mean absolute error 3.26; 44% within one and 78% within two predictive standard deviations (n=9) (records: pred-0000000084, pred-0000000177, pred-0000000179, pred-0000000258, pred-0000000490, pred-0000000647, … +3 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.ledger 3/7, workshop.run 3/7, workshop.inspect 1/7; second half: workshop.run 4/8, workshop.ledger 4/8 (total-variation distance 0.14) (records: dec-0000000067, dec-0000000547, dec-0000000625, dec-0000001165)
- [FACT] After 1 obstacle(s) the next chosen action used a different operation (records: ob-0000001018)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 24 of 25 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 9/18, heads 9/18 (records: lu-0000000074, lu-0000000162, lu-0000000242, lu-0000000243, lu-0000000320, lu-0000000321, … +18 more)
- [FACT] Latest such update (fast; trigger: “3 matured outcome(s)”): prediction change {'belief_kl': 0.5608128596498466}, weight change {}, losses {'surprise': 7.204601667448866} (records: lu-0000001200)
- [FACT] Mean absolute error of resolved predictions: 2.49 over the earlier half, 3.88 over the later half (records: pred-0000000084, pred-0000000177, pred-0000000179, pred-0000000490, pred-0000000647, pred-0000000726)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 16 skipped (insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 5/16, insufficient_independent_outcomes:6<8 | pooled: insufficient_independent_outcom… 3/16, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 2/16, insufficient_independent_outcomes:7<8 | pooled: insufficient_independent_outcom… 2/16, insufficient_independent_outcomes:5<8 | pooled: insufficient_independent_outcom… 1/16, no_supported_episode:effective_sample_size_too_small | pooled: insufficient_ind… 1/16); latest bootstrap mix 1.0 (records: mu-0000000075, mu-0000000163, mu-0000000244, mu-0000000322, mu-0000000399, mu-0000000476, … +10 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001202)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 9, learning updates 25, meta updates 16, obstacles 1 (records: run directory)
