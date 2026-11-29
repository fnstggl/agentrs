# CAM Live research journal — run obj04

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-4` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001190)
- [FACT] Latest independently verified result: status pending, value 0 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001185)
- [FACT] Resources used: duration_s 424.322 of 2.592e+06; money 0 (no limit set); compute_s 172.955 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.ledger 10/15, workshop.run 4/15, workshop.inspect 1/15 (records: dec-0000000066, dec-0000001165)
- [FACT] operation “workshop.ledger” chosen 10 time(s) (records: dec-0000000066, dec-0000000393, dec-0000000629, dec-0000000707, dec-0000000784, dec-0000000861, … +4 more)
- [FACT] operation “workshop.run” chosen 4 time(s) (records: dec-0000000156, dec-0000000235, dec-0000000468, dec-0000000540)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000313)

## 3. What succeeded
- [FACT] 14 executed action(s) finished with status ok: workshop.ledger 10/14, workshop.run 3/14, workshop.inspect 1/14 (records: ev-0000000069, ev-0000000159, ev-0000000238, ev-0000000316, ev-0000000396, ev-0000000544, … +8 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000084)
- [FACT] 5 delayed outcome(s) matured for “workshop.run” actions: total 17, mean 3.4, range 0–6 (0 measured by the verifier) (records: ev-0000000174, ev-0000000178, ev-0000000255, ev-0000000557, ev-0000000571)

## 4. What failed
- [FACT] 1 action(s) did not complete: failed/unknown 1/1 (records: ev-0000000472)
- [FACT] 1 obstacle record(s): informational 1/1 (records: ob-0000000549)
- [FACT] Obstacle on action acce5f5000065_5687601747230d6a: “workshop.run: executor error: AttributeError: type object 'FailureClass' has no attribute 'EXECUTION_ERROR'; whether the action took effect is unknown, its estimated cost 0 is booked”; next: “alternative workshop.run finished with status ok” (records: ob-0000000549)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5): “resource_limit” (basis: ob-0000000549)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.2): “unknown” (basis: ob-0000000549)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.03333333333333333): “invalid_arguments” (basis: ob-0000000549)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.03333333333333333): “stale_observation” (basis: ob-0000000549)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 6 registered prediction(s) have been resolved; mean absolute error 3.72; 33% within one and 67% within two predictive standard deviations (n=6) (records: pred-0000000085, pred-0000000175, pred-0000000179, pred-0000000256, pred-0000000558, pred-0000000572)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 4/7, workshop.ledger 2/7, workshop.inspect 1/7; second half: workshop.ledger 8/8 (total-variation distance 0.71) (records: dec-0000000066, dec-0000000540, dec-0000000629, dec-0000001165)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.71 ≥ 0.25); the records do not say why (basis: dec-0000000066, dec-0000000540, dec-0000000629, dec-0000001165)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 23 of 24 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 7/15, heads 7/15, semantic_adapters 1/15 (records: lu-0000000073, lu-0000000074, lu-0000000162, lu-0000000241, lu-0000000319, lu-0000000320, … +17 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.004388284184322688}, weight change {}, losses {'surprise': 0.19675285729415065} (records: lu-0000001188)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 15/15); latest bootstrap mix 1.0 (records: mu-0000000075, mu-0000000163, mu-0000000242, mu-0000000322, mu-0000000400, mu-0000000476, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001189)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 6, learning updates 24, meta updates 15, obstacles 1 (records: run directory)
