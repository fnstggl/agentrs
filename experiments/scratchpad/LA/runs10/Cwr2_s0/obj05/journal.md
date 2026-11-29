# CAM Live research journal — run obj05

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-5` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001144)
- [FACT] Latest independently verified result: status pending, value 42 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001138)
- [FACT] Resources used: duration_s 655.26 of 2.592e+06; money 0 (no limit set); compute_s 183.72 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.run 11/15, workshop.ledger 2/15, workshop.inspect 2/15 (records: dec-0000000066, dec-0000001131)
- [FACT] operation “workshop.run” chosen 11 time(s) (records: dec-0000000066, dec-0000000227, dec-0000000304, dec-0000000459, dec-0000000539, dec-0000000617, … +5 more)
- [FACT] operation “workshop.ledger” chosen 2 time(s) (records: dec-0000000148, dec-0000000828)
- [FACT] operation “workshop.inspect” chosen 2 time(s) (records: dec-0000000381, dec-0000000972)

## 3. What succeeded
- [FACT] 11 executed action(s) finished with status ok: workshop.run 7/11, workshop.ledger 2/11, workshop.inspect 2/11 (records: ev-0000000069, ev-0000000151, ev-0000000230, ev-0000000307, ev-0000000384, ev-0000000462, … +5 more)
- [FACT] 8 delayed outcome(s) matured for “workshop.run” actions: total 48, mean 6, range 4–10 (0 measured by the verifier) (records: ev-0000000084, ev-0000000090, ev-0000000247, ev-0000000324, ev-0000000480, ev-0000000559, … +2 more)

## 4. What failed
- [FACT] 4 action(s) did not complete: denied/resource_limit 4/4 (records: ev-0000000619, ev-0000000768, ev-0000000909, ev-0000001133)
- [FACT] 4 obstacle record(s): resource 4/4 (records: ob-0000000693, ob-0000000837, ob-0000000982, ob-0000001142)
- [FACT] Obstacle on action acce5f5000082_ccdf940f8689a043: “workshop.run: resource: rate limit: station S4 accepts one run per 150 s; retry in 10 s”; next: “alternative workshop.run finished with status ok” (records: ob-0000000693)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5185185185185185): “resource_limit” (basis: ob-0000000693)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.14814814814814814): “unknown” (basis: ob-0000000693)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.037037037037037035): “invalid_arguments” (basis: ob-0000000693)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.037037037037037035): “stale_observation” (basis: ob-0000000693)
- [FACT] Obstacle on action acce5f5000084_ccdf940f8689a043: “workshop.run: resource: rate limit: station S4 accepts one run per 150 s; retry in 60 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000837)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5357142857142857): “resource_limit” (basis: ob-0000000837)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.14285714285714285): “unknown” (basis: ob-0000000837)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.03571428571428571): “invalid_arguments” (basis: ob-0000000837)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.03571428571428571): “stale_observation” (basis: ob-0000000837)
- [FACT] Obstacle on action acce5f5000086_ccdf940f8689a043: “workshop.run: resource: rate limit: station S4 accepts one run per 150 s; retry in 37 s”; next: “alternative workshop.inspect finished with status ok” (records: ob-0000000982)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5517241379310345): “resource_limit” (basis: ob-0000000982)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.13793103448275862): “unknown” (basis: ob-0000000982)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.034482758620689655): “invalid_arguments” (basis: ob-0000000982)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.034482758620689655): “stale_observation” (basis: ob-0000000982)
- [FACT] Obstacle on action acce5f5000089_ccdf940f8689a043: “workshop.run: resource: rate limit: station S4 accepts one run per 150 s; retry in 80 s” (records: ob-0000001142)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.5666666666666667): “resource_limit” (basis: ob-0000001142)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.13333333333333333): “unknown” (basis: ob-0000001142)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.03333333333333333): “invalid_arguments” (basis: ob-0000001142)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.03333333333333333): “stale_observation” (basis: ob-0000001142)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 8 registered prediction(s) have been resolved; mean absolute error 2.61; 75% within one and 100% within two predictive standard deviations (n=8) (records: pred-0000000085, pred-0000000091, pred-0000000248, pred-0000000325, pred-0000000481, pred-0000000560, … +2 more)
- [FACT] 1 obstacle(s) have no recorded follow-up outcome yet (records: ob-0000001142)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 5/7, workshop.ledger 1/7, workshop.inspect 1/7; second half: workshop.run 6/8, workshop.ledger 1/8, workshop.inspect 1/8 (total-variation distance 0.04) (records: dec-0000000066, dec-0000000539, dec-0000000617, dec-0000001131)
- [FACT] After 2 obstacle(s) the next chosen action used a different operation (records: ob-0000000837, ob-0000000982)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 24 of 25 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: heads 8/17, experiential 8/17, semantic_adapters 1/17 (records: lu-0000000073, lu-0000000154, lu-0000000155, lu-0000000233, lu-0000000310, lu-0000000387, … +18 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.07788314333032739}, weight change {}, losses {'surprise': 1.3294125618096357} (records: lu-0000001141)
- [FACT] Mean absolute error of resolved predictions: 3.1 over the earlier half, 2.11 over the later half (records: pred-0000000085, pred-0000000091, pred-0000000248, pred-0000000481, pred-0000000560, pred-0000000708)
- [HYPOTHESIS] Prediction of the registered outcome quantities appears to have improved after the recorded weight updates; the comparison is not controlled, so other causes are possible (basis: lu-0000000073, lu-0000000154, lu-0000000155, lu-0000000233, pred-0000000481, pred-0000000560)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:6<8 | pooled: insufficient_independent_outcom… 5/15, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 1/15, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 1/15, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 1/15); latest bootstrap mix 1.0 (records: mu-0000000074, mu-0000000156, mu-0000000234, mu-0000000311, mu-0000000389, mu-0000000467, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001143)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 8, learning updates 25, meta updates 15, obstacles 4 (records: run directory)
