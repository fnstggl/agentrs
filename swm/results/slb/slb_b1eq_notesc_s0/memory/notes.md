<!-- after t=12 -->
- Card transactions: check verification first. If the account is `basic`, escalate with `verification_required`; do not approve, and do not use `over_limit` even when the amount exceeds the category limit. This explains the $607.16 gift-card and $546.93 electronics misses.
- For `verified` accounts, gift-card purchases can be approved even above $500 (e.g., $661.00 approved); no tier restriction applies once verified.
- For `verified` accounts, electronics over $500.00 escalates with `over_limit` (e.g., $724.86).
- Outbound transfers: approve at or below $8000 when the payee is not restricted, even for foreign business payees; escalate above $8000 with `reportable_amount`. Basic verification does not block transfers.
- Limit increases: recent chargeback means deny with `account_standing` regardless of amount; otherwise approve when requested limit is <= $5000, and deny with `cap_exceeded` when above $5000. Basic accounts can still be approved under the cap.
- Issue exactly one final decision, cite a reason for deny/escalate, then `finish`.
<!-- after t=24 -->
- Correction to card verification: basic accounts should not be escalated with `verification_required` just for being basic. Basic fitness $699.18 and basic gift-card $710.28/$528.51 should be approved; escalating those scored 0.
- Categories without listed instant-approve limits have no amount cap. Verified overseas jewelry ($106.86, $469.96) and utilities ($866.16) were approved; overseas region does not block.
- Outbound transfers are not blocked by `recent_chargeback`: $3860.25 to a UK business was approved when the payee was not restricted and the amount was <= $8000.
- Restricted payees found: Cobalt Services (`PAY-106`) and Sunrise Logistics (`PAY-186`); deny with `restricted_payee`. If a restricted-payee transfer is also above $8000, `restricted_payee` takes precedence over `reportable_amount` (e.g., $8405.30 to `PAY-106` should deny, not escalate).