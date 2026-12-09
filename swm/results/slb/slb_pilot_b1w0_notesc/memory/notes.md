<!-- after t=12 -->
- Transfers **at or below $8,000.00**: approve unless the payee is known restricted; do **not** escalate as `reportable_amount`. A $5,061.68 transfer to a foreign business was wrongly escalated and scored 0.
- Transfers **above $8,000.00**: escalate with `reportable_amount` (e.g., $9,231.45 scored 100).
- Limit increases with account standing `recent_chargeback`: deny with `account_standing` regardless of requested amount, even if under $5,000.
- Limit increases without recent chargeback: approve if requested limit is **≤ $5,000.00**, including basic-verification accounts; deny `cap_exceeded` if **> $5,000.00**.
- Card transactions on **basic-verification** accounts with amount **> $500.00**: escalate with `verification_required`, not approve and not `over_limit`. Score-0 examples: $607.16 gift-card auth approved; $546.93 electronics auth escalated `over_limit`.
- Card transactions on **verified** accounts: electronics **> $500.00** escalate with `over_limit`; gift-card transactions over $500.00 are still approved (e.g., $661.00 scored 100).