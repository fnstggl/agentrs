# CAM Live research journal — run obj01

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-1` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001126)
- [FACT] Latest independently verified result: status pending, value 24 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001120)
- [FACT] Resources used: duration_s 465.545 of 2.592e+06; money 0 (no limit set); compute_s 114.246 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.run 11/15, workshop.inspect 2/15, workshop.ledger 2/15 (records: dec-0000000067, dec-0000001113)
- [FACT] operation “workshop.run” chosen 11 time(s) (records: dec-0000000067, dec-0000000151, dec-0000000371, dec-0000000437, dec-0000000503, dec-0000000662, … +5 more)
- [FACT] operation “workshop.inspect” chosen 2 time(s) (records: dec-0000000213, dec-0000000883)
- [FACT] operation “workshop.ledger” chosen 2 time(s) (records: dec-0000000294, dec-0000000584)

## 3. What succeeded
- [FACT] 9 executed action(s) finished with status ok: workshop.run 5/9, workshop.inspect 2/9, workshop.ledger 2/9 (records: ev-0000000070, ev-0000000217, ev-0000000297, ev-0000000507, ev-0000000587, ev-0000000665, … +3 more)
- [FACT] 6 delayed outcome(s) matured for “workshop.run” actions: total 28, mean 4.67, range 2–9 (0 measured by the verifier) (records: ev-0000000089, ev-0000000091, ev-0000000526, ev-0000000683, ev-0000000762, ev-0000001053)

## 4. What failed
- [FACT] 6 action(s) did not complete: denied/resource_limit 6/6 (records: ev-0000000153, ev-0000000373, ev-0000000440, ev-0000000822, ev-0000000966, ev-0000001115)
- [FACT] 6 obstacle record(s): resource 6/6 (records: ob-0000000222, ob-0000000445, ob-0000000512, ob-0000000893, ob-0000001039, ob-0000001124)
- [FACT] Obstacle on action acce5f5000019_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 38 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000445)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.4444444444444444): “resource_limit” (basis: ob-0000000445)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05555555555555555): “invalid_arguments” (basis: ob-0000000445)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05555555555555555): “stale_observation” (basis: ob-0000000445)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05555555555555555): “visual_grounding” (basis: ob-0000000445)
- [FACT] Obstacle on action acce5f5000020_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 32 s”; next: “alternative workshop.run finished with status ok” (records: ob-0000000512)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.47368421052631576): “resource_limit” (basis: ob-0000000512)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05263157894736842): “invalid_arguments” (basis: ob-0000000512)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05263157894736842): “stale_observation” (basis: ob-0000000512)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05263157894736842): “visual_grounding” (basis: ob-0000000512)
- [FACT] Obstacle on action acce5f5000025_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 83 s”; next: “alternative workshop.inspect finished with status ok” (records: ob-0000000893)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5): “resource_limit” (basis: ob-0000000893)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05): “invalid_arguments” (basis: ob-0000000893)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05): “stale_observation” (basis: ob-0000000893)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.05): “visual_grounding” (basis: ob-0000000893)
- [FACT] Obstacle on action acce5f5000027_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 48 s”; next: “alternative workshop.run finished with status ok” (records: ob-0000001039)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5238095238095238): “resource_limit” (basis: ob-0000001039)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.047619047619047616): “invalid_arguments” (basis: ob-0000001039)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.047619047619047616): “stale_observation” (basis: ob-0000001039)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.047619047619047616): “visual_grounding” (basis: ob-0000001039)
- [FACT] Obstacle on action acce5f5000029_780963d7c889af32: “workshop.run: resource: rate limit: station S2 accepts one run per 150 s; retry in 83 s” (records: ob-0000001124)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5454545454545454): “resource_limit” (basis: ob-0000001124)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.045454545454545456): “invalid_arguments” (basis: ob-0000001124)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.045454545454545456): “stale_observation” (basis: ob-0000001124)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.045454545454545456): “visual_grounding” (basis: ob-0000001124)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 6 registered prediction(s) have been resolved; mean absolute error 2.43; 83% within one and 100% within two predictive standard deviations (n=6) (records: pred-0000000090, pred-0000000092, pred-0000000527, pred-0000000684, pred-0000000763, pred-0000001054)
- [FACT] 1 obstacle(s) have no recorded follow-up outcome yet (records: ob-0000001124)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 5/7, workshop.inspect 1/7, workshop.ledger 1/7; second half: workshop.run 6/8, workshop.ledger 1/8, workshop.inspect 1/8 (total-variation distance 0.04) (records: dec-0000000067, dec-0000000503, dec-0000000584, dec-0000001113)
- [FACT] After 2 obstacle(s) the next chosen action used a different operation (records: ob-0000000222, ob-0000000893)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 22 of 23 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: heads 7/14, experiential 7/14 (records: lu-0000000074, lu-0000000156, lu-0000000221, lu-0000000300, lu-0000000301, lu-0000000376, … +16 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.07242818758048122}, weight change {}, losses {'surprise': 0.7963615483480543} (records: lu-0000001123)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 6/15, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 1/15, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 1/15, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 1/15); latest bootstrap mix 1.0 (records: mu-0000000075, mu-0000000157, mu-0000000223, mu-0000000302, mu-0000000379, mu-0000000446, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001125)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 6, learning updates 23, meta updates 15, obstacles 6 (records: run directory)
