# CAM Live research journal — run obj00

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-0` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001065)
- [FACT] Latest independently verified result: status pending, value 35 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001060)
- [FACT] Resources used: duration_s 583.147 of 2.592e+06; money 0 (no limit set); compute_s 97.0205 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.run 8/15, workshop.ledger 5/15, workshop.inspect 2/15 (records: dec-0000000037, dec-0000001040)
- [FACT] operation “workshop.run” chosen 8 time(s) (records: dec-0000000037, dec-0000000225, dec-0000000295, dec-0000000363, dec-0000000507, dec-0000000586, … +2 more)
- [FACT] operation “workshop.ledger” chosen 5 time(s) (records: dec-0000000095, dec-0000000158, dec-0000000807, dec-0000000885, dec-0000001040)
- [FACT] operation “workshop.inspect” chosen 2 time(s) (records: dec-0000000431, dec-0000000649)

## 3. What succeeded
- [FACT] 14 executed action(s) finished with status ok: workshop.run 7/14, workshop.ledger 5/14, workshop.inspect 2/14 (records: ev-0000000040, ev-0000000098, ev-0000000161, ev-0000000228, ev-0000000298, ev-0000000366, … +8 more)
- [FACT] 8 delayed outcome(s) matured for “workshop.run” actions: total 37, mean 4.62, range 1–7 (0 measured by the verifier) (records: ev-0000000051, ev-0000000053, ev-0000000245, ev-0000000313, ev-0000000381, ev-0000000528, … +2 more)

## 4. What failed
- [FACT] 1 action(s) did not complete: denied/resource_limit 1/1 (records: ev-0000000588)
- [FACT] 1 obstacle record(s): resource 1/1 (records: ob-0000000658)
- [FACT] Obstacle on action acce5f5000008_66e69602f289a9a0: “workshop.run: resource: rate limit: station S5 accepts one run per 150 s; retry in 84 s”; next: “alternative workshop.inspect finished with status ok” (records: ob-0000000658)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.16666666666666666): “resource_limit” (basis: ob-0000000658)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “invalid_arguments” (basis: ob-0000000658)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “stale_observation” (basis: ob-0000000658)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.08333333333333333): “visual_grounding” (basis: ob-0000000658)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 7 registered prediction(s) have been resolved; mean absolute error 2.54; 57% within one and 100% within two predictive standard deviations (n=7) (records: pred-0000000052, pred-0000000246, pred-0000000314, pred-0000000382, pred-0000000529, pred-0000000750, … +1 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.run 4/7, workshop.ledger 2/7, workshop.inspect 1/7; second half: workshop.run 4/8, workshop.ledger 3/8, workshop.inspect 1/8 (total-variation distance 0.09) (records: dec-0000000037, dec-0000000431, dec-0000000507, dec-0000001040)
- [FACT] After 1 obstacle(s) the next chosen action used a different operation (records: ob-0000000658)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 22 of 22 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 7/14, heads 7/14 (records: lu-0000000101, lu-0000000164, lu-0000000231, lu-0000000232, lu-0000000233, lu-0000000301, … +16 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.004007986706495877}, weight change {}, losses {'surprise': 0.18432880241582322} (records: lu-0000001063)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (no_policy_update_recorded 3/15, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 3/15, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 3/15, insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 2/15, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 1/15, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 1/15); latest bootstrap mix 1.0 (records: mu-0000000043, mu-0000000102, mu-0000000165, mu-0000000234, mu-0000000302, mu-0000000370, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001064)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 7, learning updates 22, meta updates 15, obstacles 1 (records: run directory)
