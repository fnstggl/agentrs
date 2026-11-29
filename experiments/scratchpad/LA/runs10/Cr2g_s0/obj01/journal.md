# CAM Live research journal — run obj01

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-1` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001166)
- [FACT] Latest independently verified result: status pending, value 37 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001160)
- [FACT] Resources used: duration_s 481.222 of 2.592e+06; money 0 (no limit set); compute_s 134.83 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.run 9/15, workshop.ledger 5/15, workshop.inspect 1/15 (records: dec-0000000064, dec-0000001138)
- [FACT] operation “workshop.run” chosen 9 time(s) (records: dec-0000000238, dec-0000000397, dec-0000000462, dec-0000000529, dec-0000000597, dec-0000000824, … +3 more)
- [FACT] operation “workshop.ledger” chosen 5 time(s) (records: dec-0000000064, dec-0000000152, dec-0000000665, dec-0000000747, dec-0000001060)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000316)

## 3. What succeeded
- [FACT] 11 executed action(s) finished with status ok: workshop.ledger 5/11, workshop.run 5/11, workshop.inspect 1/11 (records: ev-0000000067, ev-0000000155, ev-0000000241, ev-0000000319, ev-0000000669, ev-0000000750, … +5 more)
- [FACT] 2 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000082, ev-0000000172)
- [FACT] 6 delayed outcome(s) matured for “workshop.run” actions: total 41, mean 6.83, range 4–13 (0 measured by the verifier) (records: ev-0000000258, ev-0000000325, ev-0000000845, ev-0000000924, ev-0000001003, ev-0000001158)

## 4. What failed
- [FACT] 4 action(s) did not complete: denied/resource_limit 4/4 (records: ev-0000000399, ev-0000000465, ev-0000000532, ev-0000000600)
- [FACT] 4 obstacle record(s): resource 4/4 (records: ob-0000000470, ob-0000000538, ob-0000000605, ob-0000000675)
- [FACT] Obstacle on action acce5f5000019_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 56 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000470)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.4444444444444444): “resource_limit” (basis: ob-0000000470)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05555555555555555): “invalid_arguments” (basis: ob-0000000470)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05555555555555555): “stale_observation” (basis: ob-0000000470)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05555555555555555): “visual_grounding” (basis: ob-0000000470)
- [FACT] Obstacle on action acce5f5000020_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 50 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000538)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.47368421052631576): “resource_limit” (basis: ob-0000000538)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05263157894736842): “invalid_arguments” (basis: ob-0000000538)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05263157894736842): “stale_observation” (basis: ob-0000000538)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05263157894736842): “visual_grounding” (basis: ob-0000000538)
- [FACT] Obstacle on action acce5f5000021_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 44 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000605)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5): “resource_limit” (basis: ob-0000000605)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05): “invalid_arguments” (basis: ob-0000000605)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05): “stale_observation” (basis: ob-0000000605)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05): “visual_grounding” (basis: ob-0000000605)
- [FACT] Obstacle on action acce5f5000022_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 36 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000675)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5238095238095238): “resource_limit” (basis: ob-0000000675)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.047619047619047616): “invalid_arguments” (basis: ob-0000000675)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.047619047619047616): “stale_observation” (basis: ob-0000000675)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.047619047619047616): “visual_grounding” (basis: ob-0000000675)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 8 registered prediction(s) have been resolved; mean absolute error 2.91; 50% within one and 88% within two predictive standard deviations (n=8) (records: pred-0000000083, pred-0000000173, pred-0000000259, pred-0000000326, pred-0000000846, pred-0000000925, … +2 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 4/7, workshop.ledger 2/7, workshop.inspect 1/7; second half: workshop.run 5/8, workshop.ledger 3/8 (total-variation distance 0.14) (records: dec-0000000064, dec-0000000529, dec-0000000597, dec-0000001138)
- [FACT] After 1 obstacle(s) the next chosen action used a different operation (records: ob-0000000675)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 24 of 25 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: heads 8/17, experiential 8/17, semantic_adapters 1/17 (records: lu-0000000071, lu-0000000158, lu-0000000244, lu-0000000322, lu-0000000323, lu-0000000402, … +18 more)
- [FACT] Latest such update (fast; trigger: “2 matured outcome(s)”): prediction change {'belief_kl': 0.36065369274431075}, weight change {}, losses {'surprise': 3.0185123461288637} (records: lu-0000001163)
- [FACT] Mean absolute error of resolved predictions: 2.16 over the earlier half, 3.66 over the later half (records: pred-0000000083, pred-0000000173, pred-0000000259, pred-0000000846, pred-0000000925, pred-0000001004)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 16 skipped (insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 7/16, insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 3/16, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 2/16, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 1/16, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 1/16, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 1/16); latest bootstrap mix 1.0 (records: mu-0000000072, mu-0000000159, mu-0000000245, mu-0000000324, mu-0000000405, mu-0000000471, … +10 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001165)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 8, learning updates 25, meta updates 16, obstacles 4 (records: run directory)
