# CAM Live research journal — run obj00

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-0` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001043)
- [FACT] Latest independently verified result: status pending, value 22 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001038)
- [FACT] Resources used: duration_s 584.959 of 2.592e+06; money 0 (no limit set); compute_s 242.8 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.run 10/15, workshop.ledger 4/15, workshop.inspect 1/15 (records: dec-0000000037, dec-0000001015)
- [FACT] operation “workshop.run” chosen 10 time(s) (records: dec-0000000158, dec-0000000225, dec-0000000369, dec-0000000447, dec-0000000526, dec-0000000607, … +4 more)
- [FACT] operation “workshop.ledger” chosen 4 time(s) (records: dec-0000000037, dec-0000000097, dec-0000000738, dec-0000001015)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000295)

## 3. What succeeded
- [FACT] 10 executed action(s) finished with status ok: workshop.run 5/10, workshop.ledger 4/10, workshop.inspect 1/10 (records: ev-0000000040, ev-0000000100, ev-0000000161, ev-0000000228, ev-0000000298, ev-0000000372, … +4 more)
- [FACT] 2 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000052, ev-0000000113)
- [FACT] 6 delayed outcome(s) matured for “workshop.run” actions: total 24, mean 4, range 1–7 (0 measured by the verifier) (records: ev-0000000174, ev-0000000176, ev-0000000245, ev-0000000389, ev-0000000468, ev-0000000547)

## 4. What failed
- [FACT] 5 action(s) did not complete: denied/resource_limit 5/5 (records: ev-0000000609, ev-0000000673, ev-0000000820, ev-0000000885, ev-0000000951)
- [FACT] 5 obstacle record(s): resource 5/5 (records: ob-0000000679, ob-0000000747, ob-0000000890, ob-0000000957, ob-0000001024)
- [FACT] Obstacle on action acce5f5000008_868fe2e7ca6af04a: “workshop.run: resource: rate limit: station S5 accepts one run per 150 s; retry in 84 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000679)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “resource_limit” (basis: ob-0000000679)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “invalid_arguments” (basis: ob-0000000679)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “stale_observation” (basis: ob-0000000679)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000000679)
- [FACT] Obstacle on action acce5f5000009_868fe2e7ca6af04a: “workshop.run: resource: rate limit: station S5 accepts one run per 150 s; retry in 79 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000747)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.23076923076923078): “resource_limit” (basis: ob-0000000747)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “invalid_arguments” (basis: ob-0000000747)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “stale_observation” (basis: ob-0000000747)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “visual_grounding” (basis: ob-0000000747)
- [FACT] Obstacle on action acce5f5000011_1a615f20a2d56652: “workshop.run: resource: rate limit: station S5 accepts one run per 150 s; retry in 61 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000890)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.2857142857142857): “resource_limit” (basis: ob-0000000890)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “invalid_arguments” (basis: ob-0000000890)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “stale_observation” (basis: ob-0000000890)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “visual_grounding” (basis: ob-0000000890)
- [FACT] Obstacle on action acce5f5000012_66e69602f289a9a0: “workshop.run: resource: rate limit: station S5 accepts one run per 150 s; retry in 55 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000957)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.3333333333333333): “resource_limit” (basis: ob-0000000957)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.06666666666666667): “invalid_arguments” (basis: ob-0000000957)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.06666666666666667): “stale_observation” (basis: ob-0000000957)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.06666666666666667): “visual_grounding” (basis: ob-0000000957)
- [FACT] Obstacle on action acce5f5000013_868fe2e7ca6af04a: “workshop.run: resource: rate limit: station S5 accepts one run per 150 s; retry in 50 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000001024)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.375): “resource_limit” (basis: ob-0000001024)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.0625): “invalid_arguments” (basis: ob-0000001024)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.0625): “stale_observation” (basis: ob-0000001024)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.0625): “visual_grounding” (basis: ob-0000001024)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 7 registered prediction(s) have been resolved; mean absolute error 2.48; 71% within one and 100% within two predictive standard deviations (n=7) (records: pred-0000000053, pred-0000000114, pred-0000000175, pred-0000000246, pred-0000000390, pred-0000000469, … +1 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 4/7, workshop.ledger 2/7, workshop.inspect 1/7; second half: workshop.run 6/8, workshop.ledger 2/8 (total-variation distance 0.18) (records: dec-0000000037, dec-0000000447, dec-0000000526, dec-0000001015)
- [FACT] After 2 obstacle(s) the next chosen action used a different operation (records: ob-0000000747, ob-0000001024)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 22 of 22 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 7/14, heads 7/14 (records: lu-0000000103, lu-0000000164, lu-0000000231, lu-0000000232, lu-0000000233, lu-0000000301, … +16 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.029185116013363363}, weight change {}, losses {'surprise': 0.5171805660415454} (records: lu-0000001041)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 7/15, insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 5/15, no_policy_update_recorded 3/15); latest bootstrap mix 1.0 (records: mu-0000000043, mu-0000000104, mu-0000000165, mu-0000000234, mu-0000000302, mu-0000000376, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001042)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 7, learning updates 22, meta updates 15, obstacles 5 (records: run directory)
