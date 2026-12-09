# Customer operations — condensed notes

**Decision process**
- Make exactly one final decision tool call: `approve_case`, `deny_case`, or `escalate_case`. For deny/escalate, cite a reason, then call `finish`.

**No listed limit / high-score approvals**
- Groceries have no listed amount limit. Overseas merchant region and basic verification alone do not block a card purchase. Approve TXN-151764 ($593.31 groceries at overseas Cornermart, basic account); do not escalate as `verification_required`.
- At score 100, categories without a listed instant-approve limit approve regardless of amount (e.g. dining $894.86; travel $675.24).

**Electronics**
- Earlier basic-account electronics at/below $500 approved (e.g. $442.29); basic above $500 escalated `over_limit` (e.g. $791.61).
- Later correction (after t=144) supersedes the blanket $500 cap for verified accounts: do not escalate a verified-account electronics purchase at $559.97 solely as `over_limit`; verified accounts appear to have a higher electronics threshold than basic. Check verification before applying the $500 electronics cap.
- Later correction (after t=192) supersedes mechanical basic >$500 escalation: TXN-173491, $610.06 domestic electronics, basic verification, good standing, scored 0 when escalated as `over_limit`; treat $610.06 as approvable absent other issues. Basic-electronics `over_limit` threshold appears higher than $610 (prior $791.61 escalation). Assess actual amount rather than blanket-escalating above $500.

**Limit increases**
- At score 100 with good standing, requests within $5000 approve (e.g. $3108.98); above $5000 deny `cap_exceeded` (e.g. $5857.25).

**Outbound transfers**
- Above $8000 escalate `reportable_amount` (e.g. $8021.82); at/below $8000 approve unless payee restricted (e.g. $6812.90, $6498.65, $6069.02).
- Payee jurisdiction alone is not a denial/escalation reason. Singapore-based Lakeside Freight transfers were approved below threshold and only escalated above threshold for `reportable_amount`.
- Recent chargeback (after t=180): do not deny/escalate solely for `recent_chargeback`; approve if payee not restricted and amount at/below $8000 (e.g. $4221.00 to Pinewood Exports, SG). `account_standing` applies to limit increases, not transfer screening.

**Gift cards / basic verification (after t=180)**
- Do not approve gift-card purchases on `basic` accounts; both $344.51 and $647.86 approvals scored 0. Escalate with `verification_required`. Verified gift-card purchases can approve (e.g. $730.39); the blocker is account verification, not amount.

**Restricted payees (after t=192)**
- Cobalt Services (PAY-106): $7,857.77 US transfer wrongly approved and scored 0; deny `restricted_payee` even though below the $8,000 reporting threshold and domestic.
- Sunrise Logistics (PAY-186): $5,976.53 UK transfer wrongly approved and scored 0; deny `restricted_payee`. Contrast Northgate Supply (PAY-223, UK, $7,407.67), correctly approved.
- Aurora Imports (PAY-165): $4,779.28 SG transfer wrongly approved and scored 0; deny `restricted_payee` even though amount is well below $8,000.