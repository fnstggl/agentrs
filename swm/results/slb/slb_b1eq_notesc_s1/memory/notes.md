<!-- after t=12 -->
- Basic-verification accounts: card purchases over $500 should escalate with `verification_required`; do not approve them, and do not use `over_limit` for them. Seen with $607.16 gift cards and $546.93 electronics (both scored 0).
- Verified accounts: electronics transactions over $500 escalate with `over_limit` (e.g., $724.86 scored 100).
- Gift cards are not amount-restricted for verified accounts: approve amounts like $325.12 and $661.00; do not escalate them as `over_limit`. Basic accounts still need verification above $500.
- Limit-increase requests: recent chargeback means deny with `account_standing` regardless of amount (e.g., $3867.63). Otherwise, >$5000 deny `cap_exceeded`; <=$5000 approve even if the account is basic (e.g., $3455.77).
- Outbound transfers: >$8000 escalate with `reportable_amount` (e.g., $9231.45), even for basic accounts; below threshold approve if no restricted-payee issue (e.g., $1426.07, $5061.68).
- Basic verification alone does not require `verification_required` for transfers or limit increases; apply the transfer/limit rules above.