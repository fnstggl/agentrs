# CAM Live research journal — run obj01

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-1` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 80 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000000779)
- [FACT] Latest independently verified result: status pending, value 14 against target 80, uncertainty 0; excluded: none. 15 signed verifications so far (records: ev-0000000775)
- [FACT] Resources used: duration_s 517.905 of 2.592e+06; money 0 (no limit set); compute_s 93.7812 (no limit set); max_external_actions 0 (no limit set); max_decisions 12 of 12 (records: state.json)

## 2. What it has attempted
- [FACT] 12 decisions recorded (by data provenance: staging 12); chosen operations: workshop.ledger 6/12, workshop.run 5/12, workshop.inspect 1/12 (records: dec-0000000049, dec-0000000736)
- [FACT] operation “workshop.ledger” chosen 6 time(s) (records: dec-0000000049, dec-0000000118, dec-0000000185, dec-0000000321, dec-0000000677, dec-0000000736)
- [FACT] operation “workshop.run” chosen 5 time(s) (records: dec-0000000387, dec-0000000448, dec-0000000508, dec-0000000568, dec-0000000625)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000251)

## 3. What succeeded
- [FACT] 11 executed action(s) finished with status ok: workshop.ledger 6/11, workshop.run 4/11, workshop.inspect 1/11 (records: ev-0000000052, ev-0000000121, ev-0000000188, ev-0000000254, ev-0000000324, ev-0000000390, … +5 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.inspect” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000263)
- [FACT] 4 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000063, ev-0000000130, ev-0000000195, ev-0000000333)
- [FACT] 6 delayed outcome(s) matured for “workshop.run” actions: total 14, mean 2.33, range 0–6 (0 measured by the verifier) (records: ev-0000000401, ev-0000000405, ev-0000000465, ev-0000000525, ev-0000000584, ev-0000000762)

## 4. What failed
- [FACT] 1 action(s) did not complete: failed/unknown 1/1 (records: ev-0000000629)
- [FACT] 1 obstacle record(s): informational 1/1 (records: ob-0000000686)
- [FACT] Obstacle on action acce5f5000021_cf0825b160b2542e: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000686)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “unknown” (basis: ob-0000000686)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “invalid_arguments” (basis: ob-0000000686)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “stale_observation” (basis: ob-0000000686)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000000686)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 11 registered prediction(s) have been resolved; mean absolute error 1.72; 82% within one and 91% within two predictive standard deviations (n=11) (records: pred-0000000064, pred-0000000131, pred-0000000196, pred-0000000264, pred-0000000334, pred-0000000402, … +5 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.ledger 4/6, workshop.inspect 1/6, workshop.run 1/6; second half: workshop.run 4/6, workshop.ledger 2/6 (total-variation distance 0.50) (records: dec-0000000049, dec-0000000387, dec-0000000448, dec-0000000736)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.50 ≥ 0.25); the records do not say why (basis: dec-0000000049, dec-0000000387, dec-0000000448, dec-0000000736)
- [FACT] After 1 obstacle(s) the next chosen action used a different operation (records: ob-0000000686)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 20 of 21 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 7/14, heads 7/14 (records: lu-0000000056, lu-0000000124, lu-0000000191, lu-0000000257, lu-0000000258, lu-0000000259, … +14 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.673610914145546}, weight change {}, losses {'surprise': 2.468459774088955} (records: lu-0000000767)
- [FACT] Mean absolute error of resolved predictions: 0.772 over the earlier half, 2.51 over the later half (records: pred-0000000064, pred-0000000131, pred-0000000196, pred-0000000402, pred-0000000406, pred-0000000466)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 12 skipped (insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 9/12, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 2/12, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 1/12); latest bootstrap mix 1.0 (records: mu-0000000057, mu-0000000125, mu-0000000192, mu-0000000260, mu-0000000328, mu-0000000394, … +6 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000003 (generation 3) (records: ev-0000000778)
- [FACT] Record counts — decisions 12, experiments 0, resolved predictions 11, learning updates 21, meta updates 12, obstacles 1 (records: run directory)
