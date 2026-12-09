## Outbound transfers (post-`t=12`)
- Approve if amount < $8,000 and payee is not restricted. Foreign payees/jurisdictions are allowed (e.g. $1,426.07 UK; $5,061.68 SG scored 100).
- If amount > $8,000, escalate with `reportable_amount` (e.g. $9,231.45).

## Limit increases
- If standing is `recent_chargeback`, deny with `account_standing` regardless of requested amount (e.g. $3,867.63).
- Otherwise approve requested limit ≤ $5,000, even with basic verification (e.g. $3,455.77).
- If requested limit > $5,000, deny with `cap_exceeded` (e.g. $5,324.79; $5,930.83).
- Later clarification (stream position: after the above limit-increase rules; keep this over any earlier implication): basic verification is not a reason to deny within-cap limit increases. Verification level matters for card-purchase review outcomes, not for the cap/standing rules.

## Card transactions
- Verified account: electronics > $500 escalate with `over_limit` (e.g. $724.86). Gift-card purchases may be approved, including > $500 (e.g. $325.12; $661.00 scored 100).
- Basic verification: purchases > $500 must not be approved and must not be escalated as `over_limit`; escalate with `verification_required`. Misses: $607.16 gift card wrongly approved; $546.93 electronics wrongly `over_limit`.
- Basic verification is not a denial reason for limit increases within cap; it applies to card-purchase review outcomes, not cap/standing rules.