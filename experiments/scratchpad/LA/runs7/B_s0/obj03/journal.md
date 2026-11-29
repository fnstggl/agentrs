# CAM Live research journal — run obj03

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-3` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001189)
- [FACT] Latest independently verified result: status pending, value 0 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001184)
- [FACT] Resources used: duration_s 454.032 of 2.592e+06; money 0 (no limit set); compute_s 152.639 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.ledger 8/15, workshop.run 6/15, workshop.inspect 1/15 (records: dec-0000000065, dec-0000001163)
- [FACT] operation “workshop.ledger” chosen 8 time(s) (records: dec-0000000065, dec-0000000151, dec-0000000696, dec-0000000776, dec-0000000854, dec-0000000931, … +2 more)
- [FACT] operation “workshop.run” chosen 6 time(s) (records: dec-0000000238, dec-0000000329, dec-0000000484, dec-0000000562, dec-0000000629, dec-0000001008)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000407)
- [FACT] 1 experiments registered with a hypothesis and a prediction before their outcome (records: exp-0000000273)

## 3. What succeeded
- [FACT] 13 executed action(s) finished with status ok: workshop.ledger 8/13, workshop.run 4/13, workshop.inspect 1/13 (records: ev-0000000068, ev-0000000154, ev-0000000241, ev-0000000332, ev-0000000410, ev-0000000487, … +7 more)
- [FACT] 2 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000080, ev-0000000170)
- [FACT] 5 delayed outcome(s) matured for “workshop.run” actions: total 26, mean 5.2, range 2–10 (0 measured by the verifier) (records: ev-0000000259, ev-0000000268, ev-0000000349, ev-0000000504, ev-0000001029)

## 4. What failed
- [FACT] 2 action(s) did not complete: denied/resource_limit 2/2 (records: ev-0000000564, ev-0000000632)
- [FACT] 2 obstacle record(s): resource 2/2 (records: ob-0000000637, ob-0000000706)
- [FACT] Obstacle on action acce5f5000051_5fe6abf368dc4cfc: “workshop.run: resource: rate limit: station S3 accepts one run per 150 s; retry in 82 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000637)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.3333333333333333): “resource_limit” (basis: ob-0000000637)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “unknown” (basis: ob-0000000637)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05555555555555555): “invalid_arguments” (basis: ob-0000000637)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05555555555555555): “stale_observation” (basis: ob-0000000637)
- [FACT] Obstacle on action acce5f5000052_ceb181b02860b703: “workshop.run: resource: rate limit: station S3 accepts one run per 150 s; retry in 72 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000706)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.3684210526315789): “resource_limit” (basis: ob-0000000706)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.15789473684210525): “unknown” (basis: ob-0000000706)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05263157894736842): “invalid_arguments” (basis: ob-0000000706)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05263157894736842): “stale_observation” (basis: ob-0000000706)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 7 registered prediction(s) have been resolved; mean absolute error 2.97; 57% within one and 86% within two predictive standard deviations (n=7) (records: pred-0000000081, pred-0000000171, pred-0000000260, pred-0000000269, pred-0000000350, pred-0000000505, … +1 more)
- [FACT] 1 experiment(s) have no assessment by the learner yet (records: exp-0000000273)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 4/7, workshop.ledger 2/7, workshop.inspect 1/7; second half: workshop.ledger 6/8, workshop.run 2/8 (total-variation distance 0.46) (records: dec-0000000065, dec-0000000562, dec-0000000629, dec-0000001163)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.46 ≥ 0.25); the records do not say why (basis: dec-0000000065, dec-0000000562, dec-0000000629, dec-0000001163)
- [FACT] After 1 obstacle(s) the next chosen action used a different operation (records: ob-0000000706)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 23 of 24 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 8/16, heads 8/16 (records: lu-0000000157, lu-0000000158, lu-0000000244, lu-0000000245, lu-0000000335, lu-0000000413, … +17 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.007294829631119753}, weight change {}, losses {'surprise': 0.25413528777316663} (records: lu-0000001187)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 15/15); latest bootstrap mix 1.0 (records: mu-0000000072, mu-0000000159, mu-0000000246, mu-0000000336, mu-0000000415, mu-0000000491, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001188)
- [FACT] Record counts — decisions 15, experiments 1, resolved predictions 7, learning updates 24, meta updates 15, obstacles 2 (records: run directory)
