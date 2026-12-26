# Router view: does experience lower the cost of a new task? (DEV, main run)

**Setup.**
- **Memoryless line.** The frozen Claude Haiku 5.5 solver (`ca100.py solve`, default effort, no memory) was run once
  on all 112 EVAL tasks:
  - EVAL_B: **42/72** fully correct (all 10 queries), **$0.0107** per task, 4.0 calls per task;
  - EVAL_C: **27/40**, **$0.0124** per task.
- **Router.** If the CPU learner (checkpoint E, wake budget B) finds a demo-consistent program, its selected program
  answers with no model call. Otherwise the memoryless model's answer is used.
- Source: `ws_router.json` (`ws_router.py --run main`).

| split | E | B | tasks claimed by learner | learner right / LLM right on those | router correct | LLM $ per task |
|---|---|---|---|---|---|---|
| EVAL_B | 0 | 5k | 3 | 2 / 2 | 42 | 0.0106 |
| EVAL_B | 1071 | 5k | 10 | 8 / 8 | 42 | 0.0096 |
| EVAL_B | 0 | 20k | 10 | 7 / 7 | 42 | 0.0096 |
| EVAL_B | 1071 | 20k | 12 | 9 / 10 | 41 | 0.0095 |
| EVAL_C | 0 | 5k | 7 | 5 / 5 | 27 | 0.0103 |
| EVAL_C | 1071 | 5k | 10 | 7 / 6 | 28 | 0.0092 |
| EVAL_C | 0 | 20k | 12 | 10 / 10 | 27 | 0.0095 |
| EVAL_C | 1071 | 20k | 12 | 9 / 8 | 28 | 0.0089 |

**Reading.**
- **Small saving.** The learner answers the easy tasks, which the model also gets right. Model spend falls by 10–15%
  at unchanged accuracy.
- **Experience adds little.** Its share of that saving is 3–7 points: E0 → E1071 at 5k.
- **Compute is a substitute.** E0 at 20k matches E1071 at 5k.
- **North star not reached.** The cost of a new task does not fall materially with experience, because the learner's
  reach (about 15–30% of tasks) sits inside what the model already solves cheaply.
- **What would move this line.** Reach on the tasks the model gets wrong or spends most on. That is what primitive
  invention targets.
