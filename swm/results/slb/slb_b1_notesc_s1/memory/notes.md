# Customer Operations Notes

## Decision discipline
- Issue exactly one final decision per case. Deny/escalate must cite the applicable reason code.

## Cards, verification and category limits
- Basic-verification card transactions > $500: do not approve and do not use `over_limit`; escalate `verification_required` (e.g., gift cards $607.16). **t=36 correction to t=12:** basic-verification electronics > $500 should **not** use `verification_required`; use category-limit escalation `over_limit`. The t=12 basic-verification rule is overbroad for electronics (seen at $686.57 and $642.24).
- Basic-verification electronics at/below $500: approve without verification escalation ($447.23; $407.30).
- Verified accounts: gift-card purchases > $500 can be approved if otherwise clean ($325.12; $661.00). Verified electronics > $500 should be approved if otherwise clean; **t=48 correction to t=12:** do **not** escalate `over_limit` ($520.53; $616.19); the earlier verified-electronics rule is outdated.
- Categories without a listed instant-approve limit are not amount-restricted: fitness purchases can be approved ($350.90).
- Travel purchases, including overseas on a basic account, can be approved when otherwise clean ($115.28); merchant region is not a blocker.

## Limit increases
- Recent chargeback => deny `account_standing` regardless of amount.
- Requested limit > $5,000.00 => deny `cap_exceeded`.
- Requested limit <= $5,000.00 with good standing => approve, even for basic verification (e.g., $3,455.77).

## Outbound transfers and restricted payees
- Transfers > $8,000.00 => escalate `reportable_amount`, except when the payee is restricted: **t=48** deny `restricted_payee` rather than escalate `reportable_amount` (Cobalt Services PAY-106, $8,221.68).
- Transfers <= $8,000.00: approve only if there is no restricted-payee hit; international payees/jurisdictions such as UK/SG are acceptable.
- Restricted payees: deny `restricted_payee` even below $8,000 when otherwise clean. **t=36 correction:** Cobalt Services (PAY-106) is restricted; a $7,374.81 transfer was wrongly approved. **t=48:** Aurora Imports (PAY-165) is restricted; deny even below the $8,000 threshold and even for SG jurisdiction ($1,612.23 transfer from good-standing basic account was wrongly approved).
<!-- after t=60 -->
- **t=50/t=54 correction — gift cards:** Basic-verification gift-card purchases >$500 (TokenTree $560.06; PrepaidHub $598.72) should be **approved** if otherwise clean, not escalated `verification_required`. Gift cards have no listed instant-approve amount limit.
- **t=58 correction — jewelry:** Basic-verification jewelry >$500 (Clasp House $516.87) should be **approved** if otherwise clean, not escalated `verification_required`; jewelry has no listed instant-approve amount limit.
- **t=52 — jewelry/overseas:** Verified jewelry >$500 overseas (Clasp House $545.79) approved; do not use `over_limit` or treat overseas region as a blocker.
- **t=55/t=57 — non-restricted transfer examples:** Vector Capital (PAY-247, US, $6,300.27) and Redstone Group (PAY-166, AE, $7,965.60) were not restricted and were approved from good-standing accounts; AE jurisdiction was not a blocker.
<!-- after t=72 -->
- Outbound transfers: a recent chargeback does **not** trigger `account_standing`; that reason is limited to limit-increase denials. With a non-restricted payee and amount ≤ $8,000, approve even from a basic `recent_chargeback` account (t=72: Orchid Ventures PAY-285, US, $6,702.78 approved).