# Amendment L1: recognition on base-form targets (DEV results)

Pre-registered in `PREREG.md` (amendment L1) before any of these runs.

Setup:
- 1,071 experience tasks, wake 20k, sleep every 16.
- Frozen CPU-only evaluation.
- Counts only; sources: `ws_l1_results.json`, `ws_l1_verdicts.json`, `ws_router.json`.
- E0 evaluations of `L1_main` are the main run's E0 files. This is exact: with no recognizer and no library the two
  designs search identically. It was checked by re-running E0 on EVAL_C at 5k: 40 tasks, 0 field differences.

## 1. Library verdict (decision rules fixed in advance)

| order | design | experience tasks solved | verified (entered corpus) | selected test-correct | abstractions at end |
|---|---|---|---|---|---|
| main | old full design | 266 | 210 | 204 | 30 |
| main | no library | 302 | 252 | 240 | 0 |
| main | **L1** | **309** | **259** | **246** | 29 |
| shuffled | old full design | 280 | 228 | 216 | 33 |
| shuffled | no library | 302 | 245 | 231 | 0 |
| shuffled | **L1** | 291 | **246** | 231 | 31 |

**EVAL_B + EVAL_C correct at E1071** (of 112):

| order | budget | old | no library | L1 |
|---|---|---|---|---|
| main | 5k | 15 | 20 | 22 |
| main | 20k | 18 | 23 | 23 |
| shuffled | 5k | 12 | 19 | 20 |
| shuffled | 20k | 13 | 23 | 21 |

**Decisions:**
- **The library is "safe":** L1 ≥ no library on verified stream tasks in both orders.
- **It is not "helpful":** +2.8% and +0.4% on the stream, below the 5% bar, and the shuffled order at 20k is 2 tasks
  lower on EVAL.
- **The fix improves on the old design:** +49 and +18 verified tasks, and +5 to +8 EVAL tasks.
- **Prediction (recorded in advance) confirmed:** with recognition fixed, abstractions are roughly neutral in this
  shallow, high-level DSL.

## 2. WS1–WS5 re-assessed on `L1_main` (the frozen CPU design)

| hypothesis | verdict | numbers |
|---|---|---|
| WS1 cheaper acquisition, familiar | **supported** | EVAL_B coverage at 5k: 3 → 14 (difference CI [3, 20]); at 20k: 10 → 16 (CI [1, 13]). Median-evaluations speed-up: 18× on 3 paired tasks at 5k, 55× on 10 at 20k (CI [0.5, 864]). |
| WS2 no negative transfer, unfamiliar | **supported** | EVAL_C correct at 5k: **5 → 11** (0 lost, 6 gained; CI [0, 14]); at 20k: 10 → 11 (1 lost, 2 gained). |
| WS3 compounding (speed-up E1071 > E128) | **not supported** | Speed-up at 5k: E128 59× vs E1071 18× (3 tasks); at 20k: 5× vs 55× (10 tasks). Coverage does grow monotonically: EVAL_B at 5k 3 / 7 / 11 / 14 and EVAL_C at 5k 7 / 12 / 14 / 15 for E0 / 128 / 512 / 1071. |
| WS4 learning a new concept faster (Level D) | **not supported** | Pooled correct over K = 0 / 4 / 8 / 16: E0 5 / 5 / 7 / 8; E1071 11 / 10 / 10 / 11. Diff-in-diff −0.053, CI [−0.13, 0.01]. The E1071 advantage is zero-shot. |
| WS5 retention ≥ 98% within the needed budget | **not supported** | 89.0% at E1071 (275/309) and 90.1% at E512. At 20k: 98.7% (305/309) and 98.7%. |

**Accuracy at matched compute, unfamiliar concepts (EVAL_C, 40 tasks):**

| order | B = 5k | B = 20k |
|---|---|---|
| main | E0 5 → E1071 11 (+15 pp) | 10 → 11 (+2.5 pp) |
| shuffled | 5 → 9 (+10 pp) | 10 → 10 |
| no library, main / shuffled | 5 → 10 / 8 | 10 → 11 / 11 |

**Reading:**
- **At a small search budget**, experience raises unfamiliar-concept accuracy by 10–15 pp in both orders. This meets
  the programme's "≥ 10 pp at matched compute" bar at that budget, in DEV.
- **At 20k the gain is 0–1 task.** So experience makes search on unfamiliar concepts cheaper; it does not create new
  capability.
- **Retention** at a generous budget is 98.7%. The shortfall at the exact needed budget comes from search-order
  changes as the prior moves.

## 3. Router view: learner first, memoryless model otherwise

Memoryless model: EVAL_B 42/72 correct at $0.0107 per task; EVAL_C 27/40 at $0.0124 per task.

| split | learner state | B | learner claims | router correct | model $ per task | change vs E0 router |
|---|---|---|---|---|---|---|
| EVAL_B | E0 | 5k | 3 | 42 | 0.0106 | |
| EVAL_B | L1_main E1071 | 5k | 14 | 42 | 0.0092 | −13% |
| EVAL_B | L1_shuf E1071 | 5k | 12 | 43 | 0.0092 | −13% |
| EVAL_C | E0 | 5k | 7 | 27 | 0.0103 | |
| EVAL_C | L1_main E1071 | 5k | 15 | 28 | 0.0077 | **−25%** |
| EVAL_C | L1_shuf E1071 | 5k | 13 | 26 | 0.0094 | −9% |

**Reading:**
- **Experience lowers the model spend** needed per new task, by 9–25%, at unchanged accuracy (±1 task).
- **Measured against the memoryless model alone**, the router at E1071 spends 14% less on EVAL_B and 24–38% less on
  EVAL_C.
- **Comparison with the bar:** the programme's "≥ 30% lower acquisition cost at comparable accuracy" is met only on
  EVAL_C in the main order, and only against the memoryless model. It is not met against the E0 learner, and not in
  the shuffled order.
- **The binding limit is still reach.** The learner claims at most 16 of 72 and 15 of 40 tasks.
