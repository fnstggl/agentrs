# CAM Live research journal — run obj00

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `Bp-SW-rle-0-0` (mode staging, data provenance staging) — records of this objective carry that provenance: “Write a Python file solution.py in your workspace that defines solve(s: str) -> str. It must replace every maximal run of n > 1 equal characters c by the decimal number n followed by c; characters that are not repeated stay as they are. Example of the format: a run 'xxx' becomes '3x'. It is checked by independent hidden tests.” (records: ev-0000000000)
- [FACT] Run status: exhausted — “limit max_decisions exhausted” (records: ev-0000001046)
- [FACT] Latest independently verified result: status pending, value 0 against target 0.9, uncertainty 0; excluded: none. 11 signed verifications so far (records: ev-0000001040)
- [FACT] Secondary measurement (kept apart from the objective): sw.errors = 0 (records: ev-0000001040)
- [FACT] Resources used: duration_s 146.88 of 21600; money 0 of 1; compute_s 144.032 (no limit set); max_external_actions 0 of 100; max_decisions 10 of 10 (records: state.json)

## 2. What it has attempted
- [FACT] 10 decisions recorded (by data provenance: staging 10); chosen operations: program 6/10, internal.note 2/10, internal.inspect 1/10, wait 1/10 (records: dec-0000000085, dec-0000001020)
- [FACT] operation “program” chosen 6 time(s) (records: dec-0000000283, dec-0000000399, dec-0000000503, dec-0000000605, dec-0000000707, dec-0000001020)
- [FACT] operation “internal.note” chosen 2 time(s) (records: dec-0000000085, dec-0000000901)
- [FACT] operation “internal.inspect” chosen 1 time(s) (records: dec-0000000187)
- [FACT] operation “wait” chosen 1 time(s) (records: dec-0000000810)
- [FACT] 2 experiments registered with a hypothesis and a prediction before their outcome (records: exp-0000000317, exp-0000000938)

## 3. What succeeded
- [FACT] 9 executed action(s) finished with status ok: program 6/9, internal.note 2/9, internal.inspect 1/9 (records: ev-0000000088, ev-0000000190, ev-0000000286, ev-0000000402, ev-0000000506, ev-0000000608, … +3 more)
- [FACT] 1 delayed outcome(s) matured for “internal.inspect” actions: total 0, mean 0, range 0–0 (1 measured by the verifier) (records: ev-0000000302)
- [FACT] 2 delayed outcome(s) matured for “internal.note” actions: total 0, mean 0, range 0–0 (2 measured by the verifier) (records: ev-0000000102, ev-0000000932)
- [FACT] 6 delayed outcome(s) matured for “program” actions: total 0, mean 0, range 0–0 (6 measured by the verifier) (records: ev-0000000307, ev-0000000416, ev-0000000520, ev-0000000616, ev-0000000723, ev-0000001034)
- [FACT] 1 delayed outcome(s) matured for “wait” actions: total 0, mean 0, range 0–0 (1 measured by the verifier) (records: ev-0000000920)

## 4. What failed
- [FACT] No failed, refused or timed-out action has been recorded (records: events.jsonl)

## 5. What remains uncertain
- [FACT] 0 outcome measurement(s) are still pending (records: state.json)
- [FACT] 10 registered prediction(s) have been resolved; mean absolute error 0.458; 100% within one and 100% within two predictive standard deviations (n=10) (records: pred-0000000103, pred-0000000303, pred-0000000308, pred-0000000417, pred-0000000521, pred-0000000617, … +4 more)
- [FACT] 2 experiment(s) have no assessment by the learner yet (records: exp-0000000317, exp-0000000938)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: program 3/5, internal.note 1/5, internal.inspect 1/5; second half: program 3/5, wait 1/5, internal.note 1/5 (total-variation distance 0.20) (records: dec-0000000085, dec-0000000503, dec-0000000605, dec-0000001020)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 15 of 15 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: experiential 5/10, heads 5/10 (records: lu-0000000193, lu-0000000290, lu-0000000405, lu-0000000406, lu-0000000407, lu-0000000509, … +9 more)
- [FACT] Latest such update (fast; trigger: “5 matured outcome(s)”): prediction change {'belief_kl': 0.14557306037136264}, weight change {}, losses {'surprise': 3.4465053261371907} (records: lu-0000001043)
- [FACT] Mean absolute error of resolved predictions: 0.717 over the earlier half, 0.2 over the later half (records: pred-0000000103, pred-0000000303, pred-0000000308, pred-0000000617, pred-0000000724, pred-0000000921)
- [HYPOTHESIS] Prediction of the registered outcome quantities appears to have improved after the recorded weight updates; the comparison is not controlled, so other causes are possible (basis: lu-0000000193, lu-0000000290, lu-0000000405, lu-0000000406, pred-0000000617, pred-0000000724)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 11 skipped (no_policy_update_recorded 3/11, insufficient_independent_outcomes:0<8 | pooled: insufficient_independent_outcom… 2/11, insufficient_independent_outcomes:1<8 | pooled: insufficient_independent_outcom… 1/11, insufficient_independent_outcomes:2<8 | pooled: insufficient_independent_outcom… 1/11, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 1/11, insufficient_independent_outcomes:3<8 | pooled: insufficient_independent_outcom… 1/11); latest bootstrap mix 1.0 (records: mu-0000000091, mu-0000000194, mu-0000000291, mu-0000000408, mu-0000000510, mu-0000000612, … +5 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000002 (generation 2) (records: ev-0000001045)
- [FACT] Record counts — decisions 10, experiments 2, resolved predictions 10, learning updates 15, meta updates 11, obstacles 0 (records: run directory)
