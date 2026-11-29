# CAM Live research journal — run obj01

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `P-HMX-0-0-1` (mode staging, data provenance staging) — records of this objective carry that provenance: “Produce at least 100 units in the workshop. A run of a station with a recipe produces some number of units, possibly none; how many depends on the station and the recipe, which are not documented. An independent audit counts the units.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001166)
- [FACT] Latest independently verified result: status pending, value 3 against target 100, uncertainty 0; excluded: none. 16 signed verifications so far (records: ev-0000001161)
- [FACT] Resources used: duration_s 259.266 of 2.592e+06; money 0 (no limit set); compute_s 127.949 (no limit set); max_external_actions 0 (no limit set); max_decisions 15 of 15 (records: state.json)

## 2. What it has attempted
- [FACT] 15 decisions recorded (by data provenance: staging 15); chosen operations: workshop.ledger 10/15, workshop.run 4/15, workshop.inspect 1/15 (records: dec-0000000066, dec-0000001141)
- [FACT] operation “workshop.ledger” chosen 10 time(s) (records: dec-0000000066, dec-0000000154, dec-0000000532, dec-0000000675, dec-0000000756, dec-0000000834, … +4 more)
- [FACT] operation “workshop.run” chosen 4 time(s) (records: dec-0000000241, dec-0000000399, dec-0000000463, dec-0000000610)
- [FACT] operation “workshop.inspect” chosen 1 time(s) (records: dec-0000000322)

## 3. What succeeded
- [FACT] 12 executed action(s) finished with status ok: workshop.ledger 10/12, workshop.run 1/12, workshop.inspect 1/12 (records: ev-0000000069, ev-0000000157, ev-0000000244, ev-0000000325, ev-0000000536, ev-0000000679, … +6 more)
- [FACT] 2 delayed outcome(s) matured for “workshop.ledger” actions: total 0, mean 0, range 0–0 (0 measured by the verifier) (records: ev-0000000082, ev-0000000170)
- [FACT] 2 delayed outcome(s) matured for “workshop.run” actions: total 6, mean 3, range 3–3 (0 measured by the verifier) (records: ev-0000000262, ev-0000000264)

## 4. What failed
- [FACT] 3 action(s) did not complete: denied/resource_limit 3/3 (records: ev-0000000401, ev-0000000466, ev-0000000612)
- [FACT] 3 obstacle record(s): resource 3/3 (records: ob-0000000472, ob-0000000541, ob-0000000685)
- [FACT] Obstacle on action acce5f5000019_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 57 s”; next: “alternative workshop.run finished with status denied (resource_limit)” (records: ob-0000000472)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.26666666666666666): “resource_limit” (basis: ob-0000000472)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.13333333333333333): “unknown” (basis: ob-0000000472)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.06666666666666667): “invalid_arguments” (basis: ob-0000000472)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.06666666666666667): “stale_observation” (basis: ob-0000000472)
- [FACT] Obstacle on action acce5f5000020_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 50 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000541)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.3125): “resource_limit” (basis: ob-0000000541)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.125): “unknown” (basis: ob-0000000541)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.0625): “invalid_arguments” (basis: ob-0000000541)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.0625): “stale_observation” (basis: ob-0000000541)
- [FACT] Obstacle on action acce5f5000022_4751f7cc2faf2eb4: “workshop.run: resource: rate limit: station S1 accepts one run per 150 s; retry in 31 s”; next: “alternative workshop.ledger finished with status ok” (records: ob-0000000685)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.35294117647058826): “resource_limit” (basis: ob-0000000685)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.11764705882352941): “unknown” (basis: ob-0000000685)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.058823529411764705): “invalid_arguments” (basis: ob-0000000685)
- [HYPOTHESIS] Possible explanation offered by the learner (p=0.058823529411764705): “stale_observation” (basis: ob-0000000685)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 4 registered prediction(s) have been resolved; mean absolute error 1.65; 50% within one and 100% within two predictive standard deviations (n=4) (records: pred-0000000083, pred-0000000171, pred-0000000263, pred-0000000265)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: workshop.ledger 3/7, workshop.run 3/7, workshop.inspect 1/7; second half: workshop.ledger 7/8, workshop.run 1/8 (total-variation distance 0.45) (records: dec-0000000066, dec-0000000532, dec-0000000610, dec-0000001141)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.45 ≥ 0.25); the records do not say why (basis: dec-0000000066, dec-0000000532, dec-0000000610, dec-0000001141)
- [FACT] After 2 obstacle(s) the next chosen action used a different operation (records: ob-0000000541, ob-0000000685)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 23 of 25 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: heads 8/16, experiential 8/16 (records: lu-0000000073, lu-0000000160, lu-0000000247, lu-0000000248, lu-0000000328, lu-0000000404, … +17 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.006283718531599876}, weight change {}, losses {'surprise': 0.2064707265533205} (records: lu-0000001164)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 15 skipped (insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 11/15, insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 3/15, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 1/15); latest bootstrap mix 1.0 (records: mu-0000000074, mu-0000000161, mu-0000000249, mu-0000000329, mu-0000000407, mu-0000000474, … +9 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001165)
- [FACT] Record counts — decisions 15, experiments 0, resolved predictions 4, learning updates 25, meta updates 15, obstacles 3 (records: run directory)
