# CAM Live research journal — run obj00

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `Bp-SW-rle-0-0` (mode staging, data provenance staging) — records of this objective carry that provenance: “Write a Python file solution.py in your workspace that defines solve(s: str) -> str. It must replace every maximal run of n > 1 equal characters c by the decimal number n followed by c; characters that are not repeated stay as they are. Example of the format: a run 'xxx' becomes '3x'. It is checked by independent hidden tests.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001041)
- [FACT] Latest independently verified result: status pending, value 0 against target 0.9, uncertainty 0; excluded: none. 12 signed verifications so far (records: ev-0000001035)
- [FACT] Secondary measurement (kept apart from the objective): sw.errors = 0 (records: ev-0000001035)
- [FACT] Resources used: duration_s 146.107 of 21600; money 0 of 1; compute_s 143.133 (no limit set); max_external_actions 0 of 100; max_decisions 10 of 10 (records: state.json)

## 2. What it has attempted
- [FACT] 10 decisions recorded (by data provenance: staging 10); chosen operations: internal.inspect 6/10, internal.note 2/10, program 1/10, wait 1/10 (records: dec-0000000085, dec-0000001008)
- [FACT] operation “internal.inspect” chosen 6 time(s) (records: dec-0000000187, dec-0000000281, dec-0000000391, dec-0000000495, dec-0000000700, dec-0000000906)
- [FACT] operation “internal.note” chosen 2 time(s) (records: dec-0000000085, dec-0000000803)
- [FACT] operation “program” chosen 1 time(s) (records: dec-0000000589)
- [FACT] operation “wait” chosen 1 time(s) (records: dec-0000001008)

## 3. What succeeded
- [FACT] 9 executed action(s) finished with status ok: internal.inspect 6/9, internal.note 2/9, program 1/9 (records: ev-0000000088, ev-0000000190, ev-0000000284, ev-0000000394, ev-0000000498, ev-0000000592, … +3 more)
- [FACT] 6 delayed outcome(s) matured for “internal.inspect” actions: total 0, mean 0, range 0–0 (6 measured by the verifier) (records: ev-0000000296, ev-0000000306, ev-0000000408, ev-0000000599, ev-0000000714, ev-0000000921)
- [FACT] 2 delayed outcome(s) matured for “internal.note” actions: total 0, mean 0, range 0–0 (2 measured by the verifier) (records: ev-0000000098, ev-0000000821)
- [FACT] 1 delayed outcome(s) matured for “program” actions: total 0, mean 0, range 0–0 (1 measured by the verifier) (records: ev-0000000611)
- [FACT] 1 delayed outcome(s) matured for “wait” actions: total 0, mean 0, range 0–0 (1 measured by the verifier) (records: ev-0000001031)

## 4. What failed
- [FACT] No failed, refused or timed-out action has been recorded (records: events.jsonl)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 10 registered prediction(s) have been resolved; mean absolute error 0.464; 100% within one and 100% within two predictive standard deviations (n=10) (records: pred-0000000099, pred-0000000297, pred-0000000307, pred-0000000409, pred-0000000600, pred-0000000612, … +4 more)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: internal.inspect 4/5, internal.note 1/5; second half: internal.inspect 2/5, program 1/5, internal.note 1/5, wait 1/5 (total-variation distance 0.40) (records: dec-0000000085, dec-0000000495, dec-0000000589, dec-0000001008)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.40 ≥ 0.25); the records do not say why (basis: dec-0000000085, dec-0000000495, dec-0000000589, dec-0000001008)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 16 of 16 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 5/10, heads 5/10 (records: lu-0000000193, lu-0000000287, lu-0000000397, lu-0000000398, lu-0000000399, lu-0000000501, … +10 more)
- [FACT] Latest such update (fast; trigger: “1 matured outcome(s)”): prediction change {'belief_kl': 0.003348804941133439}, weight change {}, losses {'surprise': 0.1500990352660911} (records: lu-0000001038)
- [FACT] Mean absolute error of resolved predictions: 0.723 over the earlier half, 0.205 over the later half (records: pred-0000000099, pred-0000000297, pred-0000000307, pred-0000000612, pred-0000000715, pred-0000000822)
- [HYPOTHESIS] Prediction of the registered outcome quantities appears to have improved after the recorded weight updates; the comparison is not controlled, so other causes are possible (basis: lu-0000000193, lu-0000000287, lu-0000000397, lu-0000000398, pred-0000000612, pred-0000000715)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 12 skipped (no_policy_update_recorded 3/12, insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 3/12, insufficient_independent_outcomes:5<8 | pooled: insufficient_independent_outcom… 2/12, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 1/12, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 1/12, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 1/12); latest bootstrap mix 1.0 (records: mu-0000000091, mu-0000000194, mu-0000000288, mu-0000000400, mu-0000000502, mu-0000000597, … +6 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000003 (generation 3) (records: ev-0000001040)
- [FACT] Record counts — decisions 10, experiments 0, resolved predictions 10, learning updates 16, meta updates 12, obstacles 0 (records: run directory)
