# CAM Live research journal — run obj00

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `Bp-SW-rle-0-0` (mode staging, data provenance staging) — records of this objective carry that provenance: “Write a Python file solution.py in your workspace that defines solve(s: str) -> str. It must replace every maximal run of n > 1 equal characters c by the decimal number n followed by c; characters that are not repeated stay as they are. Example of the format: a run 'xxx' becomes '3x'. It is checked by independent hidden tests.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001029)
- [FACT] Latest independently verified result: status pending, value 0 against target 0.9, uncertainty 0; excluded: none. 11 signed verifications so far (records: ev-0000001023)
- [FACT] Secondary measurement (kept apart from the objective): sw.errors = 0 (records: ev-0000001023)
- [FACT] Resources used: duration_s 149.616 of 21600; money 0 of 1; compute_s 147.79 (no limit set); max_external_actions 0 of 100; max_decisions 10 of 10 (records: state.json)

## 2. What it has attempted
- [FACT] 10 decisions recorded (by data provenance: staging 10); chosen operations: internal.inspect 6/10, internal.note 4/10 (records: dec-0000000085, dec-0000001004)
- [FACT] operation “internal.inspect” chosen 6 time(s) (records: dec-0000000271, dec-0000000485, dec-0000000579, dec-0000000792, dec-0000000895, dec-0000001004)
- [FACT] operation “internal.note” chosen 4 time(s) (records: dec-0000000085, dec-0000000187, dec-0000000381, dec-0000000681)
- [FACT] 1 experiments registered with a hypothesis and a prediction before their outcome (records: exp-0000000922)

## 3. What succeeded
- [FACT] 10 executed action(s) finished with status ok: internal.inspect 6/10, internal.note 4/10 (records: ev-0000000088, ev-0000000190, ev-0000000274, ev-0000000384, ev-0000000488, ev-0000000582, … +4 more)
- [FACT] 6 delayed outcome(s) matured for “internal.inspect” actions: total 0, mean 0, range 0–0 (6 measured by the verifier) (records: ev-0000000294, ev-0000000592, ev-0000000695, ev-0000000804, ev-0000000917, ev-0000001015)
- [FACT] 4 delayed outcome(s) matured for “internal.note” actions: total 0, mean 0, range 0–0 (4 measured by the verifier) (records: ev-0000000100, ev-0000000282, ev-0000000400, ev-0000000701)

## 4. What failed
- [FACT] No failed, refused or timed-out action has been recorded (records: events.jsonl)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 10 registered prediction(s) have been resolved; mean absolute error 0.457; 100% within one and 100% within two predictive standard deviations (n=10) (records: pred-0000000101, pred-0000000283, pred-0000000295, pred-0000000401, pred-0000000593, pred-0000000696, … +4 more)
- [FACT] 1 experiment(s) have no assessment by the learner yet (records: exp-0000000922)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: internal.note 3/5, internal.inspect 2/5; second half: internal.inspect 4/5, internal.note 1/5 (total-variation distance 0.40) (records: dec-0000000085, dec-0000000485, dec-0000000579, dec-0000001004)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.40 ≥ 0.25); the records do not say why (basis: dec-0000000085, dec-0000000485, dec-0000000579, dec-0000001004)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 15 of 15 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 5/10, heads 5/10 (records: lu-0000000193, lu-0000000277, lu-0000000387, lu-0000000388, lu-0000000389, lu-0000000491, … +9 more)
- [FACT] Latest such update (fast; trigger: “5 matured outcome(s)”): prediction change {'belief_kl': 0.16301500528443122}, weight change {}, losses {'surprise': 3.446390626816643} (records: lu-0000001026)
- [FACT] Mean absolute error of resolved predictions: 0.71 over the earlier half, 0.204 over the later half (records: pred-0000000101, pred-0000000283, pred-0000000295, pred-0000000696, pred-0000000702, pred-0000000805)
- [HYPOTHESIS] Prediction of the registered outcome quantities appears to have improved after the recorded weight updates; the comparison is not controlled, so other causes are possible (basis: lu-0000000193, lu-0000000277, lu-0000000387, lu-0000000388, pred-0000000696, pred-0000000702)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 11 skipped (no_policy_update_recorded 3/11, insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 3/11, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 1/11, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 1/11, insufficient_independent_outcomes:4<8 | pooled: insufficient_independent_outcom… 1/11, insufficient_independent_outcomes:5<8 | pooled: insufficient_independent_outcom… 1/11); latest bootstrap mix 1.0 (records: mu-0000000091, mu-0000000194, mu-0000000278, mu-0000000390, mu-0000000492, mu-0000000586, … +5 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001028)
- [FACT] Record counts — decisions 10, experiments 1, resolved predictions 10, learning updates 15, meta updates 11, obstacles 0 (records: run directory)
