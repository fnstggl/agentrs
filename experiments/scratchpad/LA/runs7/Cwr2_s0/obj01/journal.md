# CAM Live research journal — run obj01

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-1` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001162)
- [FACT] Latest independently verified result: status pending, value 15 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001157)
- [FACT] Resources used: duration_s 368.134 of 2.592e+06; money 0 (no limit set); compute_s 136.79 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.run 8/15, workshop.ledger 6/15, workshop.inspect 1/15 (records: dec-0000000064, dec-0000001137)
- [FACT] operation “workshop.run” chosen 8 time(s) (records: dec-0000000325, dec-0000000483, dec-0000000564, dec-0000000707, dec-0000000774, dec-0000000855, … +2 more)
- [FACT] operation “workshop.ledger” chosen 6 time(s) (records: dec-0000000064, dec-0000000152, dec-0000000238, dec-0000000628, dec-0000001057, dec-0000001137)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000406)

## 3. What succeeded
- [FACT] 10 executed action(s) finished with status ok: workshop.ledger 6/10, workshop.run 3/10, workshop.inspect 1/10 (records: ev-0000000067, ev-0000000155, ev-0000000241, ev-0000000328, ev-0000000409, ev-0000000486, … +4 more)
- [FACT] 3 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000082, ev-0000000170, ev-0000000259)
- [FACT] 4 delayed outcome(s) matured for “workshop.run” actions: total 25, mean 6.25, range 0–10 (0 measured by the verifier) (records: ev-0000000345, ev-0000000347, ev-0000000504, ev-0000000797)

## 4. What failed
- [FACT] 5 action(s) did not complete: denied/resource_limit 5/5 (records: ev-0000000566, ev-0000000709, ev-0000000857, ev-0000000922, ev-0000000989)
- [FACT] 5 obstacle record(s): resource 5/5 (records: ob-0000000637, ob-0000000783, ob-0000000927, ob-0000000997, ob-0000001066)
- [FACT] Obstacle on action acce5f5000021_ceaa83e93374d1c5: “workshop.run: resource: rate limit: station S2 accepts one run per 150 s; retry in 81 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000637)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “resource_limit” (basis: ob-0000000637)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “invalid_arguments” (basis: ob-0000000637)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “stale_observation” (basis: ob-0000000637)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000000637)
- [FACT] Obstacle on action acce5f5000023_ceaa83e93374d1c5: “workshop.run: resource: rate limit: station S2 accepts one run per 150 s; retry in 61 s”; next: “alternative workshop.run finished with status ok” (records: ob-0000000783)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.23076923076923078): “resource_limit” (basis: ob-0000000783)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “invalid_arguments” (basis: ob-0000000783)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “stale_observation” (basis: ob-0000000783)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07692307692307693): “visual_grounding” (basis: ob-0000000783)
- [FACT] Obstacle on action acce5f5000025_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 83 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000927)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.2857142857142857): “resource_limit” (basis: ob-0000000927)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “invalid_arguments” (basis: ob-0000000927)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “stale_observation” (basis: ob-0000000927)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.07142857142857142): “visual_grounding” (basis: ob-0000000927)
- [FACT] Obstacle on action acce5f5000026_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 74 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000997)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.3333333333333333): “resource_limit” (basis: ob-0000000997)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.06666666666666667): “invalid_arguments” (basis: ob-0000000997)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.06666666666666667): “stale_observation” (basis: ob-0000000997)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.06666666666666667): “visual_grounding” (basis: ob-0000000997)
- [FACT] Obstacle on action acce5f5000027_55669b1f184ce9f7: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 68 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000001066)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.375): “resource_limit” (basis: ob-0000001066)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.0625): “invalid_arguments” (basis: ob-0000001066)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.0625): “stale_observation” (basis: ob-0000001066)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.0625): “visual_grounding” (basis: ob-0000001066)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 7 registered prediction(s) have been resolved; mean absolute error 4.79; 57% within one and 71% within two predictive standard deviations (n=7) (records: pred-0000000083, pred-0000000171, pred-0000000260, pred-0000000346, pred-0000000348, pred-0000000505, … +1 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.ledger 3/7, workshop.run 3/7, workshop.inspect 1/7; second half: workshop.run 5/8, workshop.ledger 3/8 (total-variation distance 0.20) (records: dec-0000000064, dec-0000000564, dec-0000000628, dec-0000001137)
- [FACT] After 2 obstacle(s) the next chosen action used a different operation (records: ob-0000000637, ob-0000001066)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 24 of 25 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: heads 8/17, experiential 8/17, semantic_adapters 1/17 (records: lu-0000000071, lu-0000000158, lu-0000000244, lu-0000000245, lu-0000000331, lu-0000000412, … +18 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.018534152392761523}, weight change {}, losses {'surprise': 0.476397175701211} (records: lu-0000001160)
- [FACT] Meta-learning of the reward function: 1 update(s) applied, 14 skipped (insufficient_independent_outcomes:5<8 | pooled: insufficient_independent_outcom… 4/14, insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 3/14, insufficient_independent_outcomes:6<8 | pooled: insufficient_independent_outcom… 2/14, insufficient_independent_outcomes:7<8 | pooled: insufficient_independent_outcom… 2/14, insufficient_independent_outcomes:7<8 | pooled: insufficient_independent_outcom… 2/14, insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 1/14); latest bootstrap mix 1.0 (records: mu-0000000072, mu-0000000159, mu-0000000246, mu-0000000332, mu-0000000414, mu-0000000491, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001161)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 7, learning updates 25, meta updates 15, obstacles 5 (records: run directory)
