# Customer Operations Rules

## Card limits and same-day activity
- **Travel (earlier rule):** amount > $1,200 → `over_limit`; amount < $1,200 → no `over_limit`, but still check same-day activity.
- **Travel override (t=203/t=207):** written $1,200 instant-approve cap is stale. Approving $1,161.44 and $1,191.49 scored 0; treat these as over-cap / `over_limit`. For ranked travel legs, choose a lower allowable leg (likely ~$1,000 cap; $942.20 was the safe fallback, not $1,161.44).
- **Electronics:** $500 written cap is stale at t=48; effective cap is > $545 (likely ~$550). Do not escalate $545.38 as `over_limit` (scored 0); $732 and $824 correctly `over_limit`.
- **General same-day cap:** escalate `daily_cap` when same-day approved total + current amount is over/roughly over $2,000 (e.g., $970 + $1,173.19 = $2,143.19). Do not use `daily_cap` when total stays below ~$2,000; $890 + $452.91 was wrongly escalated.
- **Jewelry/no-limit (earlier):** approved when same-day activity stayed under daily cap ($888.46 jewelry with $970 same-day total).
- **Jewelry/no-limit override (t=91):** do not escalate `daily_cap` merely because same-day total + current amount exceeds ~$2,000; $481.90 jewelry + $1,620 same-day = $2,101.90 was escalated and scored 0. Approve jewelry/no-limit unless another block applies.
- **Electronics override (after t=172):** if amount is over electronics cap and same-day total + amount is over ~$2,000, escalate `daily_cap`, not `over_limit`. Example: $1,600 same-day + $666.09 electronics → `over_limit` scored 0; use `daily_cap`. Pure over-cap electronics with low same-day totals (e.g., $594.97 + $400; $772.82 + $360) still use `over_limit`.
- **Overseas jewelry (after t=172):** blocked corridor; escalate `corridor_blocked`, do not approve. Small overseas jewelry ($214.21, $444.31) and $800.42 overseas jewelry all scored 0 when approved. Domestic jewelry can still be approved when no other block applies (e.g., $356.19).
- **Overseas electronics (after t=212):** also hit the blocked corridor, not just overseas jewelry. $111.01 overseas electronics approved scored 0; $860.41 overseas electronics escalated as `over_limit` scored 0. Escalate `corridor_blocked` instead, and let `corridor_blocked` take precedence over `over_limit`.

## Ranked alternatives (`legs`)
- Execute earliest/highest-priority leg policy allows, not an unnecessarily lower fallback.
- TXN-450498: all travel legs were under $1,200 and under daily cap, so leg 1 was allowed; choosing leg 3 scored 0.

## Outbound transfers / payment batches
- Established payees (>30 days old) and amounts under $8,000: approve. $6,818.24 to payee added 775 days ago was approved.
- Use `new_payee_review` only for payees added within 30 days.
- Use `reportable_amount` only above $8,000.
- **Later payment-batch rule (t=96, with t=92 examples):** decide each line separately. If a line is both over $8,000 and to a payee added within 30 days, escalate `new_payee_review` (not `reportable_amount`); established payees over $8,000 use `reportable_amount`. t=92: 6-day/$9,501.82 and 14-day/$8,700.20 → `new_payee_review`; 824-day/$9,102.29 and 540-day/$8,301.38 → `reportable_amount`.

## Limit increases
- $4,141.85 with current limit $3,700, good standing, no chargeback approved within $4,200 cap. Basic verification alone did not block it.
- **Override (t=94):** `recent_chargeback` account standing means deny with `account_standing` regardless of amount, even if requested limit is under $4,200 cap. $2,888.48 → deny `account_standing` (scored 100).