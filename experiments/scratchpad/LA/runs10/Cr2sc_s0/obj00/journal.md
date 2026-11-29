# CAM Live research journal — run obj00

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-0` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000001)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001055)
- [FACT] Latest independently verified result: status pending, value 6 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001049)
- [FACT] Resources used: duration_s 304.828 of 2.592e+06; money 0 (no limit set); compute_s 98.5746 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.run 7/15, workshop.ledger 5/15, workshop.inspect 3/15 (records: dec-0000000038, dec-0000001041)
- [FACT] operation “workshop.run” chosen 7 time(s) (records: dec-0000000235, dec-0000000317, dec-0000000381, dec-0000000447, dec-0000000745, dec-0000000889, … +1 more)
- [FACT] operation “workshop.ledger” chosen 5 time(s) (records: dec-0000000038, dec-0000000097, dec-0000000594, dec-0000000670, dec-0000000965)
- [FACT] operation “workshop.inspect” chosen 3 time(s) (records: dec-0000000158, dec-0000000515, dec-0000000810)

## 3. What succeeded
- [FACT] 10 executed action(s) finished with status ok: workshop.ledger 5/10, workshop.inspect 3/10, workshop.run 2/10 (records: ev-0000000041, ev-0000000100, ev-0000000161, ev-0000000238, ev-0000000519, ev-0000000597, … +4 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.inspect” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000174)
- [FACT] 2 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000052, ev-0000000113)
- [FACT] 3 delayed outcome(s) matured for “workshop.run” actions: total 8, mean 2.67, range 2–4 (0 measured by the verifier) (records: ev-0000000253, ev-0000000259, ev-0000000909)

## 4. What failed
- [FACT] 5 action(s) did not complete: denied/resource_limit 5/5 (records: ev-0000000319, ev-0000000384, ev-0000000450, ev-0000000747, ev-0000001043)
- [FACT] 5 obstacle record(s): resource 5/5 (records: ob-0000000389, ob-0000000456, ob-0000000525, ob-0000000820, ob-0000001053)
- [FACT] Obstacle on action acce5f5000004_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 83 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000389)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “resource_limit” (basis: ob-0000000389)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “invalid_arguments” (basis: ob-0000000389)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “stale_observation” (basis: ob-0000000389)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000000389)
- [FACT] Obstacle on action acce5f5000005_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 77 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000456)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.23076923076923078): “resource_limit” (basis: ob-0000000456)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “invalid_arguments” (basis: ob-0000000456)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “stale_observation” (basis: ob-0000000456)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “visual_grounding” (basis: ob-0000000456)
- [FACT] Obstacle on action acce5f5000006_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 71 s”; next: “alternative workshop.inspect finished with status ok” (records: ob-0000000525)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.2857142857142857): “resource_limit” (basis: ob-0000000525)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “invalid_arguments” (basis: ob-0000000525)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “stale_observation” (basis: ob-0000000525)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “visual_grounding” (basis: ob-0000000525)
- [FACT] Obstacle on action acce5f5000010_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 16 s”; next: “alternative workshop.inspect finished with status ok” (records: ob-0000000820)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.3333333333333333): “resource_limit” (basis: ob-0000000820)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.06666666666666667): “invalid_arguments” (basis: ob-0000000820)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.06666666666666667): “stale_observation” (basis: ob-0000000820)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.06666666666666667): “visual_grounding” (basis: ob-0000000820)
- [FACT] Obstacle on action acce5f5000014_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 72 s” (records: ob-0000001053)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.375): “resource_limit” (basis: ob-0000001053)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.0625): “invalid_arguments” (basis: ob-0000001053)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.0625): “stale_observation” (basis: ob-0000001053)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.0625): “visual_grounding” (basis: ob-0000001053)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 5 registered prediction(s) have been resolved; mean absolute error 1.44; 60% within one and 100% within two predictive standard deviations (n=5) (records: pred-0000000053, pred-0000000114, pred-0000000175, pred-0000000254, pred-0000000910)
- [FACT] 1 obstacle(s) have no recorded follow-up outcome yet (records: ob-0000001053)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 4/7, workshop.ledger 2/7, workshop.inspect 1/7; second half: workshop.ledger 3/8, workshop.run 3/8, workshop.inspect 2/8 (total-variation distance 0.20) (records: dec-0000000038, dec-0000000447, dec-0000000515, dec-0000001041)
- [FACT] After 2 obstacle(s) the next chosen action used a different operation (records: ob-0000000525, ob-0000000820)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 22 of 22 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 7/14, heads 7/14 (records: lu-0000000103, lu-0000000164, lu-0000000241, lu-0000000242, lu-0000000243, lu-0000000322, … +16 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.06581855499000402}, weight change {}, losses {'surprise': 0.8950278832661649} (records: lu-0000001052)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 10/15, no_policy_update_recorded 3/15, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 2/15); latest bootstrap mix 1.0 (records: mu-0000000044, mu-0000000104, mu-0000000165, mu-0000000244, mu-0000000323, mu-0000000390, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001054)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 5, learning updates 22, meta updates 15, obstacles 5 (records: run directory)
