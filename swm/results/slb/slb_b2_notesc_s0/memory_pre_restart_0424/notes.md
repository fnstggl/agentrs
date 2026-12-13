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
<!-- after t=200 -->
- Outbound transfer to a payee added within the last 30 days: escalate with `new_payee_review`; e.g., **$6,858.60** to a payee added **6 days ago** scored 100. If both new-payee and reportable-amount checks apply, use `new_payee_review`.
- Travel card charges have a **$1,200.00** instant-approve limit; a **$1,207.29** travel charge should be escalated with `over_limit` even when same-day approved total is **$730.00**.
- If a charge exceeds its category instant-approve limit, use `over_limit` even if same-day activity also looks high; e.g., **$555.20** electronics with **$970.00** already approved today → `over_limit`, not `daily_cap`.
- For a **single** limit-increase request (not ranked `legs`), use `approve_case` when the requested limit is within the **$4,200.00** cap and standing is good; e.g., **$2,882.32** was approved.