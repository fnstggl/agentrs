<!-- after t=12 -->
- Card transactions on **basic-verification** accounts: escalate with `verification_required`; do not approve. This took precedence over category-limit handling in the scored-0 cases (a $607.16 gift-card approval and a $546.93 electronics `over_limit` escalation).
- Card transactions on **verified** accounts: apply the category limit. Electronics over $500 → escalate `over_limit`; gift cards have no listed amount limit, so $325.12 and $661.00 approvals were correct.
- Limit increases with `recent_chargeback`: deny `account_standing` regardless of requested amount.
- Limit increases without chargeback: approve when requested limit is ≤ $5000, even for basic-verification accounts; deny `cap_exceeded` when over $5000.
- Outbound transfers ≤ $8000 to non-restricted payees: approve; payee jurisdiction alone (e.g., UK, SG) did not block approval.
- Outbound transfers above $8000: escalate `reportable_amount` (e.g., $9231.45), even when the account is basic-verification.