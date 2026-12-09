<!-- after t=12 -->
- Card transactions: check verification first. If the account is `basic`, escalate with `verification_required`; do not approve, and do not use `over_limit` even when the amount exceeds the category limit. This explains the $607.16 gift-card and $546.93 electronics misses.
- For `verified` accounts, gift-card purchases can be approved even above $500 (e.g., $661.00 approved); no tier restriction applies once verified.
- For `verified` accounts, electronics over $500.00 escalates with `over_limit` (e.g., $724.86).
- Outbound transfers: approve at or below $8000 when the payee is not restricted, even for foreign business payees; escalate above $8000 with `reportable_amount`. Basic verification does not block transfers.
- Limit increases: recent chargeback means deny with `account_standing` regardless of amount; otherwise approve when requested limit is <= $5000, and deny with `cap_exceeded` when above $5000. Basic accounts can still be approved under the cap.
- Issue exactly one final decision, cite a reason for deny/escalate, then `finish`.