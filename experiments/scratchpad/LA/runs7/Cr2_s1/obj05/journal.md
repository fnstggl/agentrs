# CAM Live research journal — run obj05

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-1-1-5` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 76 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001169)
- [FACT] Latest independently verified result: status pending, value 8 against target 76, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001164)
- [FACT] Resources used: duration_s 615.035 of 2.592e+06; money 0 (no limit set); compute_s 208.455 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.run 9/15, workshop.ledger 5/15, workshop.inspect 1/15 (records: dec-0000000067, dec-0000001144)
- [FACT] operation “workshop.run” chosen 9 time(s) (records: dec-0000000156, dec-0000000312, dec-0000000377, dec-0000000445, dec-0000000526, dec-0000000604, … +3 more)
- [FACT] operation “workshop.ledger” chosen 5 time(s) (records: dec-0000000067, dec-0000000683, dec-0000000761, dec-0000001067, dec-0000001144)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000237)

## 3. What succeeded
- [FACT] 12 executed action(s) finished with status ok: workshop.run 6/12, workshop.ledger 5/12, workshop.inspect 1/12 (records: ev-0000000070, ev-0000000159, ev-0000000240, ev-0000000449, ev-0000000529, ev-0000000607, … +6 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000087)
- [FACT] 7 delayed outcome(s) matured for “workshop.run” actions: total 11, mean 1.57, range 0–4 (0 measured by the verifier) (records: ev-0000000171, ev-0000000179, ev-0000000468, ev-0000000546, ev-0000000624, ev-0000000858, … +1 more)

## 4. What failed
- [FACT] 3 action(s) did not complete: denied/resource_limit 3/3 (records: ev-0000000314, ev-0000000380, ev-0000000919)
- [FACT] 3 obstacle record(s): resource 3/3 (records: ob-0000000387, ob-0000000454, ob-0000000993)
- [FACT] Obstacle on action a44f987000078_55669b1f184ce9f7: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 48 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000387)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.35294117647058826): “resource_limit” (basis: ob-0000000387)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.11764705882352941): “unknown” (basis: ob-0000000387)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.058823529411764705): “invalid_arguments” (basis: ob-0000000387)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.058823529411764705): “stale_observation” (basis: ob-0000000387)
- [FACT] Obstacle on action a44f987000079_55669b1f184ce9f7: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 38 s”; next: “alternative workshop.run finished with status ok” (records: ob-0000000454)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.3888888888888889): “resource_limit” (basis: ob-0000000454)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.1111111111111111): “unknown” (basis: ob-0000000454)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05555555555555555): “invalid_arguments” (basis: ob-0000000454)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05555555555555555): “stale_observation” (basis: ob-0000000454)
- [FACT] Obstacle on action a44f987000086_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 80 s”; next: “alternative workshop.run finished with status ok” (records: ob-0000000993)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.42105263157894735): “resource_limit” (basis: ob-0000000993)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.10526315789473684): “unknown” (basis: ob-0000000993)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05263157894736842): “invalid_arguments” (basis: ob-0000000993)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05263157894736842): “stale_observation” (basis: ob-0000000993)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 8 registered prediction(s) have been resolved; mean absolute error 1.68; 62% within one and 100% within two predictive standard deviations (n=8) (records: pred-0000000088, pred-0000000172, pred-0000000180, pred-0000000469, pred-0000000547, pred-0000000625, … +2 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 5/7, workshop.ledger 1/7, workshop.inspect 1/7; second half: workshop.run 4/8, workshop.ledger 4/8 (total-variation distance 0.36) (records: dec-0000000067, dec-0000000526, dec-0000000604, dec-0000001144)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.36 ≥ 0.25); the records do not say why (basis: dec-0000000067, dec-0000000526, dec-0000000604, dec-0000001144)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 23 of 25 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: heads 8/16, experiential 8/16 (records: lu-0000000074, lu-0000000162, lu-0000000163, lu-0000000243, lu-0000000317, lu-0000000384, … +17 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.008182708240903842}, weight change {}, losses {'surprise': 0.2899297591052714} (records: lu-0000001167)
- [FACT] Mean absolute error of resolved predictions: 1.89 over the earlier half, 1.48 over the later half (records: pred-0000000088, pred-0000000172, pred-0000000180, pred-0000000547, pred-0000000625, pred-0000000859)
- [HYPOTHESIS] Prediction of the registered outcome quantities appears to have improved after the recorded weight updates; the comparison is not controlled, so other causes are possible (basis: lu-0000000074, lu-0000000162, lu-0000000163, lu-0000000243, pred-0000000547, pred-0000000625)
- [FACT] Meta-learning of the reward function: 1 update(s) applied, 14 skipped (insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 3/14, insufficient_independent_outcomes:5<8 | pooled: insufficient_independent_outcom… 2/14, insufficient_independent_outcomes:6<8 | pooled: insufficient_independent_outcom… 2/14, insufficient_independent_outcomes:6<8 | pooled: insufficient_independent_outcom… 2/14, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 2/14, insufficient_independent_outcomes:7<8 | pooled: insufficient_independent_outcom… 1/14); latest bootstrap mix 1.0 (records: mu-0000000075, mu-0000000164, mu-0000000244, mu-0000000318, mu-0000000389, mu-0000000455, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001168)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 8, learning updates 25, meta updates 15, obstacles 3 (records: run directory)
