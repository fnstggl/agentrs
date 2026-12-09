<!-- after t=12 -->
- Score 0 lesson: for card transactions on a **basic-verification** account above **$500**, do not approve and do not use `over_limit`; escalate with `verification_required` (seen with gift_cards $607.16 and electronics $546.93).
- Score 100: for **verified** accounts, gift-card purchases above $500 can be approved if otherwise clean ($325.12 and $661.00), but electronics above $500 must be escalated with `over_limit` ($724.86).
- Score 100: limit increases — recent chargeback => deny `account_standing` regardless amount; requested limit above $5000.00 => deny `cap_exceeded`; at/below $5000.00 with good standing => approve, even for basic verification ($3455.77 approved).
- Score 100: outbound transfers above $8000.00 => escalate `reportable_amount`; at/below $8000.00 with no restricted-payee hit => approve, including international payees/jurisdictions (UK/SG).
- Score 100: issue exactly one final decision per case; deny/escalate must cite the applicable reason code.
<!-- after t=36 -->
- Score 0 correction: **basic-verification electronics above $500** should not be escalated with `verification_required` (seen at $686.57 and $642.24). For electronics over the $500 instant-approve limit, use the category-limit escalation `over_limit`; the earlier basic-verification rule is overbroad for electronics.
- Score 0: **Cobalt Services (PAY-106)** is restricted; a $7,374.81 transfer was wrongly approved. Deny `restricted_payee` even below $8,000 when the payee otherwise looks clean.
- Score 100: **basic-verification electronics at/below $500** can be approved without verification escalation ($447.23; $407.30).
- Score 100: **fitness** purchases have no listed instant-approve limit and can be approved ($350.90); categories without listed limits are not amount-restricted.
- Score 100: **travel** purchases, including overseas on a basic account, can be approved when otherwise clean ($115.28); merchant region is not a blocker.