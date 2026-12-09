### Limit-increase requests (after t=100)
- For ranked `legs`, use `execute_leg`.
- Walk alternatives in preference order; approve the first leg within the **$4,200.00** cap.
- Skip over-cap higher legs. Example: **$4308.10** and **$4254.62** are over cap; approve **$4150.92**.
- Exception/clarification: if all ranked legs are within the **$4,200.00** cap and there is no standing block, approve **leg 1**—the highest requested—not a lower alternative.

### Card transactions
- Overseas merchant region alone is **not a block**.
- A **$717.50** electronics charge remains over the **$500** electronics instant-approve limit; escalate with `over_limit`.
- Do not auto-approve merely because a category has no listed instant-approve limit (e.g., jewelry). Check same-day approved activity/daily cap.
- Example: **$345.18** jewelry with **$750.00** already approved same day should have been escalated with `daily_cap`, not approved; same-day total + charge appears to cross the **$1,000** daily cap.
- Treat authorization holds as card transactions for these checks; same-day activity can require escalation even when category/amount otherwise looks allowable.