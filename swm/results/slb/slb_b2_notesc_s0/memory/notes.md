## Card limits, daily cap, and travel
- Daily cap: compare `same_day_approved_total` + pending/amount with ≈$2,000; use `daily_cap` only if combined exceeds. Existing same-day activity alone is not `daily_cap`; e.g. $970+$888.46, $890+$452.91, $1,050+$496.56 stay under cap. $970+$1,173.19=$2,143.19 → `daily_cap`.
- Daily-cap precedence (after t=136) overrides category over-limit: TXN-450797 electronics $662.10+$1,460=$2,122.10 → `daily_cap`, not `over_limit` (`over_limit` scored 0). Low same-day electronics $632.21+$180 remains `over_limit` (score 100). Groceries $425.11+$1,610=$2,035.11 → `daily_cap` (score 100), including categories with no amount limit.
- Electronics: t=199 correction overrides earlier ≈$600 cap (t=48); treat $500 as instant-approve limit. $555.20 with $970 same-day (combined $1,525.20, under daily cap) → `over_limit` (score 100). Earlier $545.38 approval under ≈$600 is superseded. Escalate $732.00 and $824.00 as `over_limit` unless daily-cap precedence applies.
- Jewelry: no instant-approve amount restriction; approve $888.46 when daily cap not exceeded. Electronics $452.91 with $890 same-day: approve if category/amount rules pass and daily cap not exceeded.
- Ranked card alternatives (`legs`): execute highest-ranked leg policy allows. Travel $1,167.24 allowed and under daily cap → execute leg 1; do not use lower $943.17 unless higher leg violates a rule.
- Travel cap remains $1,200. $1,203.27 → `over_limit`. $1,173.19 is under travel cap, but with $970 same-day exceeds daily cap → `daily_cap`. t=198: $1,207.29+$730=$1,937.29 under daily cap → `over_limit` (score 100); if daily cap not exceeded, travel over $1,200 is still `over_limit`. Travel $846 note is source-truncated.

## Transfers/new payees
- After t=136, written 30-day rule outdated. Payees added 12 days ago ($4,592.89) and 14 days ago ($1,343.53): do not escalate `new_payee_review`; approve if under $8,000 and no other issue.
- A 6-day-old payee is still too new. Ranked transfers: skip that leg ($7,501.72) and execute highest-ranked old-payee leg under $8,000 (leg 2, $7,008.72). t=197: rule also applies to single outbound transfers—$6,858.60 to 6-day payee (under $8,000) → `new_payee_review` (score 100).
- AE/UAE payee jurisdiction alone is not `corridor_blocked` (after t=136); $7,008.72 AE transfer approved on leg 2.

## Limit increases
- Cap remains $4,200.00. Deny $4,229.29 as `cap_exceeded`; approve $4,195.06. Ranked limit-increase requests: skip $4,304.69 and $4,257.63; approve $4,151.45 (highest-ranked leg within cap).
<!-- after t=260 -->
- Later daily-cap correction: combined same-day + pending around/above ~$1,800 triggers `daily_cap`; e.g. $1,800 + $61.24 = $1,861.24 and $1,040 + $783.00 = $1,823.00 should be escalated `daily_cap` (approving or using `over_limit` scored 0). This overrides older ≈$2,000 daily-cap guidance for later cases.
- For card transactions, `daily_cap` should be handled with `escalate_case`, not `deny_case`: $1,600 + $675.56 denied as `daily_cap` scored 0, while escalating daily-cap electronics/jewelry cases scored 100.
- Outbound transfers with account standing `recent_chargeback` can still be approved when otherwise clean: $5,