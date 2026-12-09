# Customer Operations Notes

**General**
- Issue exactly one final decision. Deny/escalate decisions must include the correct reason code.

**Card transactions**
- Basic-verification accounts:
  - after t=12: purchases >$500 → escalate `verification_required`; do not approve and do not use `over_limit`, even if a category limit also applies. The $607.16 gift-card approval and $546.93 electronics `over_limit` escalation both scored 0.
  - after t=24 supersedes the blanket >$500 `verification_required` rule for categories with no listed instant-approve limit: do not escalate `verification_required` merely because amount >$500; approve on basic accounts. Escalating scored 0 for $699.18 fitness (Stride Studio), $710.28 gift cards (PrepaidHub), and $528.51 gift cards (TokenTree).
- Verified accounts:
  - Gift cards: no listed amount restriction; $661.00 approved (score 100).
  - Electronics >$500: escalate `over_limit`; $724.86 scored 100.
  - No-limit categories/region: utilities $866.16 approved (score 100); overseas jewelry $106.86 and $469.96 approved (score 100). Merchant region is not a blocker when the category has no listed amount limit.

**Limit increases**
- `recent_chargeback` overrides amount → deny `account_standing`, even at $3,867.63 within cap.
- With good standing: >$5,000 → deny `cap_exceeded`; at/below $5,000 → approve. Basic verification does not block this.
- after t=24: `recent_chargeback` only affects limit increases; it does not block outbound transfers.

**Outbound transfers**
- >$8,000 → escalate `reportable_amount` (e.g., $9,231.45).
- At/below $8,000 with no restricted-payee hit → approve (e.g., $1,426.07 and $5,061.68).
- Restricted payee → deny `restricted_payee`. after t=24: check restricted payee before amount thresholds; deny even when amount would otherwise approve/escalate:
  - Below $8,000: approving scored 0 for Sunrise Logistics/PAY-186, $1,682.88.
  - Above $8,000: escalating `reportable_amount` scored 0 for Cobalt Services/PAY-106, $8,405.30.
  - Only above-threshold non-restricted payees escalate `reportable_amount` (e.g., Orchid Ventures $8,024.79, score 100).
- after t=24: `recent_chargeback` does not block outbound transfers. A $3,860.25 transfer from a recent-chargeback account to a non-restricted UK payee was approved (score 100).
<!-- after t=72 -->
- Card transactions — verified accounts: electronics purchases over $500 should be approved, not escalated `over_limit`. $573.30 (Circuit Loft) and $577.29 (Cinder Circuits) both scored 0 for `over_limit`; the older “verified electronics >$500 → over_limit” guidance is outdated. Basic accounts still escalate electronics >$500 with `over_limit` ($803.58 scored 100).
- Outbound transfers — SG corridor: a payee in Singapore is blocked. Approving $5,634.85 to Aurora Imports (PAY-165, SG) scored 0; use `corridor_blocked` and deny rather than approve, even below the $8,000 threshold and with good standing.
- Outbound transfers — basic verification: basic verification does not block an otherwise allowed transfer. $6,815.18 to Baltic Trade Co (UK) was approved (score 100).