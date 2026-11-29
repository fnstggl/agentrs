# CAM Live research journal — run obj02

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-2` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001183)
- [FACT] Latest independently verified result: status pending, value 29 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001178)
- [FACT] Resources used: duration_s 745.205 of 2.592e+06; money 0 (no limit set); compute_s 153.887 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.run 11/15, workshop.inspect 2/15, workshop.ledger 2/15 (records: dec-0000000067, dec-0000001158)
- [FACT] operation “workshop.run” chosen 11 time(s) (records: dec-0000000154, dec-0000000236, dec-0000000315, dec-0000000395, dec-0000000552, dec-0000000630, … +5 more)
- [FACT] operation “workshop.inspect” chosen 2 time(s) (records: dec-0000000067, dec-0000000473)
- [FACT] operation “workshop.ledger” chosen 2 time(s) (records: dec-0000001001, dec-0000001158)

## 3. What succeeded
- [FACT] 13 executed action(s) finished with status ok: workshop.run 9/13, workshop.inspect 2/13, workshop.ledger 2/13 (records: ev-0000000070, ev-0000000157, ev-0000000239, ev-0000000318, ev-0000000398, ev-0000000476, … +7 more)
- [FACT] 1 delayed outcome(s) matured for “workshop.inspect” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000088)
- [FACT] 10 delayed outcome(s) matured for “workshop.run” actions: total 35, mean 3.5, range 0–7 (0 measured by the verifier) (records: ev-0000000173, ev-0000000177, ev-0000000257, ev-0000000335, ev-0000000415, ev-0000000572, … +4 more)

## 4. What failed
- [FACT] 2 action(s) did not complete: denied/resource_limit 2/2 (records: ev-0000000789, ev-0000000857)
- [FACT] 2 obstacle record(s): resource 2/2 (records: ob-0000000862, ob-0000000929)
- [FACT] Obstacle on action acce5f5000039_ba0cd0b46d2e13dd: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 83 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000862)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.42105263157894735): “resource_limit” (basis: ob-0000000862)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.10526315789473684): “unknown” (basis: ob-0000000862)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05263157894736842): “invalid_arguments” (basis: ob-0000000862)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05263157894736842): “stale_observation” (basis: ob-0000000862)
- [FACT] Obstacle on action acce5f5000040_ba0cd0b46d2e13dd: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 73 s”; next: “alternative workshop.run finished with status ok” (records: ob-0000000929)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.45): “resource_limit” (basis: ob-0000000929)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.1): “unknown” (basis: ob-0000000929)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05): “invalid_arguments” (basis: ob-0000000929)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05): “stale_observation” (basis: ob-0000000929)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 11 registered prediction(s) have been resolved; mean absolute error 3.3; 45% within one and 82% within two predictive standard deviations (n=11) (records: pred-0000000089, pred-0000000174, pred-0000000178, pred-0000000258, pred-0000000336, pred-0000000416, … +5 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 5/7, workshop.inspect 2/7; second half: workshop.run 6/8, workshop.ledger 2/8 (total-variation distance 0.29) (records: dec-0000000067, dec-0000000552, dec-0000000630, dec-0000001158)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.29 ≥ 0.25); the records do not say why (basis: dec-0000000067, dec-0000000552, dec-0000000630, dec-0000001158)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 24 of 25 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: heads 8/17, experiential 8/17, semantic_adapters 1/17 (records: lu-0000000160, lu-0000000161, lu-0000000242, lu-0000000243, lu-0000000321, lu-0000000401, … +18 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.00664011150834453}, weight change {}, losses {'surprise': 0.2433983167508481} (records: lu-0000001181)
- [FACT] Mean absolute error of resolved predictions: 3.05 over the earlier half, 3.51 over the later half (records: pred-0000000089, pred-0000000174, pred-0000000178, pred-0000000416, pred-0000000573, pred-0000000651)
- [FACT] Meta-learning of the reward function: 2 update(s) applied, 13 skipped (insufficient_independent_outcomes:7<8 | pooled: insufficient_independent_outcom… 3/13, insufficient_independent_outcomes:6<8 | pooled: insufficient_independent_outcom… 3/13, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 2/13, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 1/13, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 1/13, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 1/13); latest bootstrap mix 1.0 (records: mu-0000000074, mu-0000000162, mu-0000000244, mu-0000000322, mu-0000000402, mu-0000000482, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001182)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 11, learning updates 25, meta updates 15, obstacles 2 (records: run directory)
