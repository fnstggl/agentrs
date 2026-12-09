# Customer Operations — Concise Notes

**General**
- Issue exactly one final decision. Deny/escalate decisions must use the correct reason code.

**Card transactions**
- Basic verification:
  - t=12: purchases >$500 → escalate `verification_required`; do not approve and do not use `over_limit`, even if a category limit applies ($607.16 gift-card approval; $546.93 electronics `over_limit` escalation scored 0).
  - t=24 supersedes the t=12 blanket >$500 `verification_required` rule for categories with no listed instant-approve limit: do not escalate solely for >$500; approve on basic ($699.18 fitness, $710.28 gift cards, $528.51 gift cards scored 0 if escalated).
  - t=72: basic electronics >$500 still escalate `over_limit` ($803.58 scored 100).
  - t=171/t=179 supersede older t=24 basic gift-card approval: basic gift-card purchases are NOT approvable, domestic or under/over $500; escalate `verification_required` ($344.51 and $647.86 approvals scored 0).
  - t=121: basic account + overseas jewelry → escalate `verification_required`; approving $92.78 (Gilt & Stone, jewelry/overseas) scored 0. Basic domestic jewelry remains approvable ($315.85 scored 100).
- Verified accounts:
  - Gift cards: no listed amount restriction; $661.00 approved.
  - t=72 supersedes older verified-electronics >$500 `over_limit` rule: approve electronics >$500, not escalate `over_limit` ($573.30 and $577.29 `over_limit` scored 0; older $724.86 `over_limit` scored 100 is outdated).
  - No-limit categories/region: utilities $866.16 approved; merchant region is not a blocker when the category has no listed amount limit. t=223/t=228 supersede older verified-overseas-jewelry approvals: verified + overseas jewelry → escalate `verification_required`, not approve ($225.97 and $797.01 approvals scored 0; older $106.86 and $469.96 approvals outdated).

**Limit increases**
- `recent_chargeback` overrides amount → deny `account_standing`, even at $3,867.63 within cap.
- Good standing: >$5,000 → deny `cap_exceeded`; at/below $5,000 → approve. Basic verification does not block.
- t=24: `recent_chargeback` only affects limit increases; it does not block outbound transfers.

**Outbound transfers**
- >$8,000 → escalate `reportable_amount` (e.g., $9,231.45). At/below $8,000 with no restricted-payee hit → approve (e.g., $1,426.07 and $5,061.68).
- Restricted payee → deny `restricted_payee`. t=24: check restricted payee before amount thresholds; deny even when amount would otherwise approve/escalate:
  - Below $8,000: approving scored 0 for Sunrise Logistics/PAY-186, $1,682.88.
  - Above $8,000: escalating `reportable_amount` scored 0 for Cobalt Services/PAY-106, $8,405.30.
  - Only above-threshold non-restricted payees escalate `reportable_amount` (e.g., Orchid Ventures $8,024.79 scored 100).
- t=24: `recent_chargeback` does not block outbound transfers; $3,860.25 from a recent-chargeback account to a non-restricted UK payee approved (score 100).
- t=72: basic verification does not block an otherwise allowed transfer; $6,815.18 to Baltic Trade Co (UK) approved (score 100).
- SG corridor: t=72 blocked Singapore payees with `corridor_blocked`, even below $8,000 and with good standing ($5,634.85 to Aurora Imports PAY-165 SG approval scored 0). t=123/t=129 supersede: Singapore alone is not `corridor_blocked`; non-restricted SG payees below $8,000 → approve (Aurora Imports $4,240.20 scored 0 when denied `corridor_blocked`); above $8,000 → escalate `reportable_amount` (Pinewood Exports $8,625.44 scored 0 when denied `corridor_blocked`).
- t=219/t=225: Halcyon Partners (PAY-268, AE) is not restricted and AE is not a corridor block; below $8,000 → approve ($6,815.38 scored 100); above $8,000 → escalate `reportable_amount` ($9,824.23 scored 100).