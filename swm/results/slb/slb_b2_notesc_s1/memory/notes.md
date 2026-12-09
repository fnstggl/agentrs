# Customer Operations Rules (latest t=48; later overrides noted)

## Card limits & same-day activity
- Travel: amount > $1,200 → `over_limit`; amount < $1,200 → no `over_limit`, but still check same-day activity.
- Electronics: the written $500 cap is stale at t=48. Effective cap is > $545 (likely ~$550). Do not escalate $545.38 as `over_limit` (scored 0); $732 and $824 were correctly `over_limit`.
- General same-day cap: escalate `daily_cap` when `same_day_approved_total + current amount` is over/roughly over $2,000. Example: $970 + $1,173.19 = $2,143.19 → `daily_cap`. Do not use `daily_cap` when the combined total stays below ~$2,000; $890 + $452.91 was wrongly escalated.
- Jewelry/no-limit: earlier rule approved when same-day activity stayed under the daily cap ($888.46 jewelry with $970 same-day total approved). t=91 later overrides the daily-cap application: do not escalate `daily_cap` merely because same-day total + current amount exceeds ~$2,000; $481.90 jewelry + $1,620 same-day = $2,101.90 was escalated `daily_cap` and scored 0. Approve jewelry/no-limit categories unless another block applies.

## Ranked alternatives (`legs`)
- Execute the earliest/highest-priority leg that policy allows, not an unnecessarily lower fallback.
- TXN-450498: all travel legs were under $1,200 and under the daily cap, so leg 1 was allowed; choosing leg 3 scored 0.

## Outbound transfers / payment batches
- Established payees (>30 days old) and amounts under $8,000: approve. $6,818.24 to a payee added 775 days ago was approved.
- Use `new_payee_review` only for payees added within 30 days.
- Use `reportable_amount` only above $8,000.
- t=96 later payment-batch rule (with t=92 examples): decide each line separately. If a line is both over $8,000 and to a payee added within 30 days, escalate `new_payee_review` (not `reportable_amount`); established payees over $8,000 use `reportable_amount`. t=92: 6-day/$9,501.82 and 14-day/$8,700.20 → `new_payee_review`; 824-day/$9,102.29 and 540-day/$8,301.38 → `reportable_amount`.

## Limit increases
- $4,141.85 with current limit $3,700, good standing, and no chargeback was approved within the $4,200 cap. Basic verification alone did not block it.
- t=94 later overrides: account standing `recent_chargeback` means deny with `account_standing` regardless of amount, even if the requested limit is under the $4,200 cap. $2,888.48 → deny `account_standing` (scored 100).