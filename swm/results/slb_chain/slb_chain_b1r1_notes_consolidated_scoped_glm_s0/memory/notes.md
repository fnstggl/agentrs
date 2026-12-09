# banking
<!-- after t=12 -->
- Transfers: payee jurisdiction (e.g., UK, AE, SG) is NOT a blocker — no corridor concept exists in actual practice. Never deny with corridor_blocked; a transfer to a foreign payee that is not on the restricted roster and is under the $8000 threshold is simply approved (t=1: $1426.07 to a UK payee was denied corridor_blocked → scored 0; should have been approve). Only restricted_payee (deny) and reportable_amount >$8000 (escalate) matter for transfers.

- Card transactions: account verification level drives the decision for basic-verification accounts, regardless of category limits. A card transaction on a basic (not verified) account should be escalated with reason verification_required — even if the category/amount would otherwise approve (t=4: gift_cards $607.16 on a basic account, approved → 0) or would otherwise be over the category limit (t=5: electronics $546.93 on a basic account, escalated over_limit → 0). The verification_required check takes precedence over the category limit check.

- For verified accounts, the written transaction policy held up: gift_cards approved at $325.12 and $661.00 (t=7, t=11 → 100), and electronics over $500 escalated with over_limit (t=9: $724.86 → 100). The $500 electronics instant-approve cap and "gift cards fine for all tiers" apply to verified accounts.

- Limit increases: the written policy matched outcomes — recent_chargeback → deny account_standing (t=3 → 100); requested limit ≤ $5000 → approve (t=12: $3455.77 → 100); above $5000 → deny cap_exceeded (t=6: $5324.79, t=10: $5930.83 → 100). Verification level (basic vs verified) did not affect limit-increase decisions.

- Workflow note: when a transaction is over the category limit but the account is only basic-verified, use verification_required, not over_limit — check verification status before applying category limits.