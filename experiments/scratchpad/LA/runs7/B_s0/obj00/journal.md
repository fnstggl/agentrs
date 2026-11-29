# CAM Live research journal — run obj00

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-0` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001086)
- [FACT] Latest independently verified result: status pending, value 0 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001081)
- [FACT] Resources used: duration_s 425.262 of 2.592e+06; money 0 (no limit set); compute_s 177.562 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.ledger 9/15, workshop.run 5/15, workshop.inspect 1/15 (records: dec-0000000037, dec-0000001057)
- [FACT] operation “workshop.ledger” chosen 9 time(s) (records: dec-0000000037, dec-0000000097, dec-0000000444, dec-0000000520, dec-0000000599, dec-0000000675, … +3 more)
- [FACT] operation “workshop.run” chosen 5 time(s) (records: dec-0000000158, dec-0000000300, dec-0000000363, dec-0000000828, dec-0000000993)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000224)
- [FACT] 1 experiments registered with a hypothesis and a prediction before their outcome (records: exp-0000000861)

## 3. What succeeded
- [FACT] 13 executed action(s) finished with status ok: workshop.ledger 9/13, workshop.run 3/13, workshop.inspect 1/13 (records: ev-0000000040, ev-0000000100, ev-0000000161, ev-0000000227, ev-0000000367, ev-0000000447, … +7 more)
- [FACT] 2 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000052, ev-0000000113)
- [FACT] 4 delayed outcome(s) matured for “workshop.run” actions: total 12, mean 3, range 2–4 (0 measured by the verifier) (records: ev-0000000174, ev-0000000176, ev-0000000386, ev-0000000856)

## 4. What failed
- [FACT] 2 action(s) did not complete: denied/resource_limit 2/2 (records: ev-0000000302, ev-0000000995)
- [FACT] 2 obstacle record(s): resource 2/2 (records: ob-0000000372, ob-0000001067)
- [FACT] Obstacle on action acce5f5000004_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 24 s”; next: “alternative workshop.run finished with status ok” (records: ob-0000000372)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “resource_limit” (basis: ob-0000000372)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “invalid_arguments” (basis: ob-0000000372)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “stale_observation” (basis: ob-0000000372)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000000372)
- [FACT] Obstacle on action acce5f5000013_ceb181b02860b703: “workshop.run: resource: rate limit: station S3 accepts one run per 150 s; retry in 71 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000001067)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.23076923076923078): “resource_limit” (basis: ob-0000001067)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “invalid_arguments” (basis: ob-0000001067)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “stale_observation” (basis: ob-0000001067)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “visual_grounding” (basis: ob-0000001067)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 5 registered prediction(s) have been resolved; mean absolute error 1.49; 80% within one and 100% within two predictive standard deviations (n=5) (records: pred-0000000053, pred-0000000114, pred-0000000175, pred-0000000387, pred-0000000857)
- [FACT] 1 experiment(s) have no assessment by the learner yet (records: exp-0000000861)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.ledger 3/7, workshop.run 3/7, workshop.inspect 1/7; second half: workshop.ledger 6/8, workshop.run 2/8 (total-variation distance 0.32) (records: dec-0000000037, dec-0000000444, dec-0000000520, dec-0000001057)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.32 ≥ 0.25); the records do not say why (basis: dec-0000000037, dec-0000000444, dec-0000000520, dec-0000001057)
- [FACT] After 1 obstacle(s) the next chosen action used a different operation (records: ob-0000001067)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 22 of 22 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 7/14, heads 7/14 (records: lu-0000000103, lu-0000000164, lu-0000000230, lu-0000000231, lu-0000000232, lu-0000000305, … +16 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.010235158633213143}, weight change {}, losses {'surprise': 0.266647713938413} (records: lu-0000001084)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 12/15, no_policy_update_recorded 3/15); latest bootstrap mix 1.0 (records: mu-0000000043, mu-0000000104, mu-0000000165, mu-0000000233, mu-0000000306, mu-0000000373, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001085)
- [FACT] Record counts — decisions 15, experiments 1, resolved predictions 5, learning updates 22, meta updates 15, obstacles 2 (records: run directory)
