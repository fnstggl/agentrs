# CAM Live research journal — run obj01

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-1` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 80 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000000761)
- [FACT] Latest independently verified result: status pending, value 0 against target 80, uncertainty 0; excluded: none. 13 signed verifications so far (records: ev-0000000756)
- [FACT] Resources used: duration_s 285.218 of 2.592e+06; money 0 (no limit set); compute_s 89.2621 (no limit set); max_external_actions 0 (no limit set); max_decisions 12 of 12 (records: state.json)

## 2. What it has attempted
- [FACT] 12 decisions recorded (by data provenance: staging 12); chosen operations: workshop.ledger 7/12, workshop.run 3/12, workshop.inspect 2/12 (records: dec-0000000051, dec-0000000737)
- [FACT] operation “workshop.ledger” chosen 7 time(s) (records: dec-0000000051, dec-0000000119, dec-0000000187, dec-0000000253, dec-0000000553, dec-0000000623, … +1 more)
- [FACT] operation “workshop.run” chosen 3 time(s) (records: dec-0000000321, dec-0000000382, dec-0000000737)
- [FACT] operation “workshop.inspect” chosen 2 time(s) (records: dec-0000000435, dec-0000000493)
- [FACT] 3 experiments registered with a hypothesis and a prediction before their outcome (records: exp-0000000004, exp-0000000005, exp-0000000583)

## 3. What succeeded
- [FACT] 11 executed action(s) finished with status ok: workshop.ledger 7/11, workshop.run 2/11, workshop.inspect 2/11 (records: ev-0000000054, ev-0000000122, ev-0000000190, ev-0000000256, ev-0000000324, ev-0000000439, … +5 more)
- [FACT] 4 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000062, ev-0000000132, ev-0000000197, ev-0000000264)
- [FACT] 4 delayed outcome(s) matured for “workshop.run” actions: total 11, mean 2.75, range 0–5 (0 measured by the verifier) (records: ev-0000000338, ev-0000000340, ev-0000000563, ev-0000000754)

## 4. What failed
- [FACT] 1 action(s) did not complete: failed/unknown 1/1 (records: ev-0000000386)
- [FACT] 1 obstacle record(s): informational 1/1 (records: ob-0000000444)
- [FACT] Obstacle on action acce5f5000017_ceb181b02860b703: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.inspect finished with status ok” (records: ob-0000000444)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.23076923076923078): “unknown” (basis: ob-0000000444)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “invalid_arguments” (basis: ob-0000000444)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “stale_observation” (basis: ob-0000000444)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “visual_grounding” (basis: ob-0000000444)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 8 registered prediction(s) have been resolved; mean absolute error 1.63; 62% within one and 100% within two predictive standard deviations (n=8) (records: pred-0000000063, pred-0000000133, pred-0000000198, pred-0000000265, pred-0000000339, pred-0000000341, … +2 more)
- [FACT] 3 experiment(s) have no assessment by the learner yet (records: exp-0000000004, exp-0000000005, exp-0000000583)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.ledger 4/6, workshop.run 2/6; second half: workshop.ledger 3/6, workshop.inspect 2/6, workshop.run 1/6 (total-variation distance 0.33) (records: dec-0000000051, dec-0000000382, dec-0000000435, dec-0000000737)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.33 ≥ 0.25); the records do not say why (basis: dec-0000000051, dec-0000000382, dec-0000000435, dec-0000000737)
- [FACT] After 1 obstacle(s) the next chosen action used a different operation (records: ob-0000000444)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 19 of 20 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 7/14, heads 7/14 (records: lu-0000000125, lu-0000000126, lu-0000000193, lu-0000000259, lu-0000000260, lu-0000000327, … +13 more)
- [FACT] Latest such update (fast; trigger: “2 matured outcome(s)”): prediction change {'belief_kl': 1.0255908937620037}, weight change {}, losses {'surprise': 3.9076511342042632} (records: lu-0000000759)
- [FACT] Mean absolute error of resolved predictions: 0.837 over the earlier half, 2.41 over the later half (records: pred-0000000063, pred-0000000133, pred-0000000198, pred-0000000339, pred-0000000341, pred-0000000564)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 12 skipped (insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 12/12); latest bootstrap mix 1.0 (records: mu-0000000058, mu-0000000127, mu-0000000194, mu-0000000261, mu-0000000329, mu-0000000390, … +6 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000000760)
- [FACT] Record counts — decisions 12, experiments 3, resolved predictions 8, learning updates 20, meta updates 12, obstacles 1 (records: run directory)
