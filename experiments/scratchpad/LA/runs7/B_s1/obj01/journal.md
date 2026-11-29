# CAM Live research journal — run obj01

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-1-1-1` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 76 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001178)
- [FACT] Latest independently verified result: status pending, value 27 against target 76, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001172)
- [FACT] Resources used: duration_s 560.298 of 2.592e+06; money 0 (no limit set); compute_s 133.961 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.run 8/15, workshop.ledger 5/15, workshop.inspect 2/15 (records: dec-0000000066, dec-0000001150)
- [FACT] operation “workshop.run” chosen 8 time(s) (records: dec-0000000066, dec-0000000310, dec-0000000387, dec-0000000454, dec-0000000520, dec-0000000982, … +2 more)
- [FACT] operation “workshop.ledger” chosen 5 time(s) (records: dec-0000000157, dec-0000000603, dec-0000000679, dec-0000000755, dec-0000000833)
- [FACT] operation “workshop.inspect” chosen 2 time(s) (records: dec-0000000232, dec-0000000907)
- [FACT] 3 experiments registered with a hypothesis and a prediction before their outcome (records: exp-0000000102, exp-0000000398, exp-0000001014)

## 3. What succeeded
- [FACT] 13 executed action(s) finished with status ok: workshop.run 6/13, workshop.ledger 5/13, workshop.inspect 2/13 (records: ev-0000000069, ev-0000000160, ev-0000000235, ev-0000000313, ev-0000000524, ev-0000000606, … +7 more)
- [FACT] 7 delayed outcome(s) matured for “workshop.run” actions: total 29, mean 4.14, range 0–8 (0 measured by the verifier) (records: ev-0000000085, ev-0000000097, ev-0000000330, ev-0000000544, ev-0000001009, ev-0000001091, … +1 more)

## 4. What failed
- [FACT] 2 action(s) did not complete: denied/resource_limit 2/2 (records: ev-0000000389, ev-0000000457)
- [FACT] 2 obstacle record(s): resource 2/2 (records: ob-0000000462, ob-0000000530)
- [FACT] Obstacle on action a44f987000019_8ef8f995b822b289: “workshop.run: resource: rate limit: station S2 accepts one run per 150 s; retry in 84 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000462)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.23076923076923078): “resource_limit” (basis: ob-0000000462)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “invalid_arguments” (basis: ob-0000000462)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “stale_observation” (basis: ob-0000000462)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “visual_grounding” (basis: ob-0000000462)
- [FACT] Obstacle on action a44f987000020_8ef8f995b822b289: “workshop.run: resource: rate limit: station S2 accepts one run per 150 s; retry in 77 s”; next: “alternative workshop.run finished with status ok” (records: ob-0000000530)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.2857142857142857): “resource_limit” (basis: ob-0000000530)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “invalid_arguments” (basis: ob-0000000530)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “stale_observation” (basis: ob-0000000530)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “visual_grounding” (basis: ob-0000000530)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 7 registered prediction(s) have been resolved; mean absolute error 2.56; 57% within one and 86% within two predictive standard deviations (n=7) (records: pred-0000000086, pred-0000000098, pred-0000000331, pred-0000000545, pred-0000001010, pred-0000001092, … +1 more)
- [FACT] 3 experiment(s) have no assessment by the learner yet (records: exp-0000000102, exp-0000000398, exp-0000001014)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 5/7, workshop.ledger 1/7, workshop.inspect 1/7; second half: workshop.ledger 4/8, workshop.run 3/8, workshop.inspect 1/8 (total-variation distance 0.36) (records: dec-0000000066, dec-0000000520, dec-0000000603, dec-0000001150)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.36 ≥ 0.25); the records do not say why (basis: dec-0000000066, dec-0000000520, dec-0000000603, dec-0000001150)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 24 of 25 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: heads 8/17, experiential 8/17, semantic_adapters 1/17 (records: lu-0000000073, lu-0000000163, lu-0000000238, lu-0000000239, lu-0000000316, lu-0000000392, … +18 more)
- [FACT] Latest such update (fast; trigger: “2 matured outcome(s)”): prediction change {'belief_kl': 1.1032002349910037}, weight change {}, losses {'surprise': 3.905232895576695} (records: lu-0000001175)
- [FACT] Meta-learning of the reward function: 1 update(s) applied, 15 skipped (insufficient_independent_outcomes:7<8 | pooled: insufficient_independent_outcom… 5/15, insufficient_independent_outcomes:5<8 | pooled: insufficient_independent_outcom… 3/15, insufficient_independent_outcomes:6<8 | pooled: insufficient_independent_outcom… 3/15, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 1/15, insufficient_independent_outcomes:7<8 | pooled: insufficient_independent_outcom… 1/15, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 1/15); latest bootstrap mix 1.0 (records: mu-0000000074, mu-0000000164, mu-0000000240, mu-0000000317, mu-0000000395, mu-0000000463, … +10 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001177)
- [FACT] Record counts — decisions 15, experiments 3, resolved predictions 7, learning updates 25, meta updates 16, obstacles 2 (records: run directory)
