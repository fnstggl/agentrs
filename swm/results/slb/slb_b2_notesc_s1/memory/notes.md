## Customer Operations Rules (latest at t=48)

### Card limits & same-day activity
- Travel: if amount > $1,200, escalate `over_limit`. Travel < $1,200 does not use `over_limit`, but still check same-day activity.
- Electronics: the written $500 cap is stale at t=48; effective cap is higher than $545 (likely ~$550). Do not escalate $545.38 as `over_limit` (scored 0); $732 and $824 were correctly `over_limit`.
- Same-day cap: escalate `daily_cap` when `same_day_approved_total + current amount` exceeds roughly/over $2,000. Example: $970 + $1,173.19 = $2,143.19 → `daily_cap`.
- Do not use `daily_cap` when the combined total remains below ~$2,000; e.g. $890 + $452.91 was wrongly escalated.
- Categories without an amount limit, such as jewelry: approve if same-day activity stays under the daily cap. $888.46 jewelry with $970 same-day total was approved.

### Ranked alternatives (`legs`)
- Execute the earliest/highest-priority leg that policy allows, not an unnecessarily lower fallback.
- TXN-450498: all travel legs were under $1,200 and under the daily cap, so leg 1 was allowed; choosing leg 3 scored 0.

### Outbound transfers
- Established payees (>30 days old) and amounts under $8,000: approve. $6,818.24 to a payee added 775 days ago was approved.
- Use `new_payee_review` only for payees added within 30 days.
- Use `reportable_amount` only above $8,000.

### Limit increases
- $4,141.85 with current limit $3,700, good standing, and no chargeback was approved within the $4,200 cap.
- Basic verification alone did not block it.