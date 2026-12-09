## Customer-ops decision notes

**General**
- Check account verification/standing and merchant/payee details; issue exactly one final decision with the matching reason code.

**Cards**
- Base t=12 (where not overridden): verified/good electronics > $500 → `over_limit` (e.g., $724.86); gift cards no amount limit—approve even $661.00. Basic-verification broad rule said > $500 → `verification_required`; deny $607.16 gift card; do not use `over_limit` for $546.93 electronics.
- t=24 overrides t=12 for no-instant-limit categories: do not use `verification_required` merely because basic > $500. Approve basic fitness $699.18 and gift cards $710.28/$528.51; t=12 $607.16 gift-card escalation superseded.
- t=24: Categories without listed card limits (utilities, fitness, jewelry, gift cards) approve over $500 if account/merchant otherwise clear: verified utilities $866.16; overseas jewelry $106.86/$469.96. Merchant region not a blocker.
- t=36 overrides t=12 broad basic >$500 = `verification_required`: basic-verification electronics must not get `verification_required` just for > $500 (t=31 $686.57; t=33 $642.24 scored 0). Apply electronics limit instead: > $500 → `over_limit`; ≤ $500 → approve (t=26 $447.23; t=34 $407.30). This also supersedes t=12’s $546.93 no-`over_limit` note for basic electronics.
- t=48 overrides old electronics > $500 `over_limit` for verified/good accounts at $520.53 (Ohm Depot) and $616.19 (Novelle Tech): approve; check current cap before escalating higher.

**Limit increases**
- `recent_chargeback` → deny `account_standing` regardless requested amount (e.g., $3867.63 within cap).
- Otherwise: requested ≤ $5000.00 → approve, even basic accounts; > $5000.00 → deny `cap_exceeded` (e.g., $5324.79; $5930.83).
- t=24: `recent_chargeback` blocks limit increases only; it does not block outbound transfers.

**Outbound transfers**
- Base t=12: amount ≤ $8000.00 and payee not restricted → approve, even foreign business payees (UK/SG); > $8000.00 → escalate `reportable_amount` (e.g., $9231.45). Basic verification alone did not block.
- t=24: Cobalt Services (PAY-106) and Sunrise Logistics (PAY-186) are restricted—deny `restricted_payee`; `restricted_payee` overrides the $8000 reporting threshold. Do not escalate `reportable_amount` for Cobalt $8405.30; do not approve Sunrise $1682.88. Also, recent_chargeback did not block a $3860.25 UK business transfer—it was approved.
- t=36: Halcyon Partners (PAY-268, AE business) is not restricted: $7406.78 approve; $8637.50 and $9828.63 escalate `reportable_amount` only because > $8000. Basic verification did not block.
- t=48: Aurora Imports (PAY-165, SG business) is restricted—deny a $1,612.23 outbound transfer from a basic account with `restricted_payee`. This overrides the ≤ $8000, foreign-business, and basic-account clearance.
<!-- after t=60 -->
- t=50/t=54 (0): Approving gift-card charges over $500 was wrong: TokenTree $560.06 and PrepaidHub $598.72 both scored 0. This supersedes the old t=24 “basic gift cards >$500 approve” note; treat gift cards >$500 as exceeding the current gift-card instant-approve cap—escalate `over_limit`, do not auto-approve.
- t=52/t=58 (100): Jewelry over $500 still approves when account/merchant are otherwise clear—verified overseas $545.79 and basic domestic $516.87 both approved. Do not generalize the gift-card >$500 failure to jewelry or all no-limit categories.
- t=53 (100): Aurora Imports (PAY-165) remains restricted for verified accounts too: verified $4,796.46 transfer → deny `restricted_payee`; being under $8,000 does not clear it.
- t=55 (100): Vector Capital (PAY-247, US business) is not restricted; basic account $6,300.27 transfer → approve (≤$8,000).
- t=57 (100): Redstone Group (PAY-166, AE business) is not restricted; basic account $7,965.60 transfer → approve (≤$8,000; foreign/basic not blockers).
<!-- after t=72 -->
- t=63 (0): Verified/good gift-card charge TokenTree $880.53 was wrongly escalated as `over_limit`; the prior blanket “gift cards >$500 → `over_limit`” note is too broad. For verified/good accounts, do not escalate a gift-card charge solely because it is over $500—approve unless another blocker exists. Basic/unverified gift-card >$500 still should not be auto-approved based on the old t=24 note.
- t=66 (100): Baltic Trade Co (PAY-136, UK business) is not restricted; basic account $6,815.18 outbound transfer approved because ≤ $8,000.
- t=72 (100): Orchid Ventures (PAY-285, US business) is not restricted; basic account with `recent_chargeback` $6,702.78 outbound transfer approved. Recent chargeback still does not block outbound transfers.
<!-- after t=84 -->
- Travel card transactions are not subject to the $500 electronics cap: verified/good $824.07 at Atlas Fare approved.
- Meridian Holdings (PAY-273, AE business) is not restricted: verified $7,533.16 outbound transfer approved because it is ≤ $8,000.
- For basic/unverified gift-card charges over $500, escalate with `verification_required`; `over_limit` is wrong (CardNest $624.51 scored 0). Do not auto-approve these basic gift-card charges.