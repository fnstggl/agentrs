**Outbound transfers**
- Approve if amount < $8,000 and payee is not restricted; foreign payees/jurisdictions (UK, SG, AE) are allowed. Basic verification and account standing `recent_chargeback` do not block under-threshold transfers (later note after t=168; apply only restricted-payee and reporting-threshold rules).
- If amount > $8,000, escalate with `reportable_amount` (e.g. $9,231.45).
- Restricted payees: deny `restricted_payee` even under $8,000: Aurora Imports (PAY-165, SG), Cobalt Services (PAY-106, US), Sunrise Logistics (PAY-186, UK). Do not infer restrictiveness from foreign jurisdiction; US/UK payees can also be restricted.

**Limit increases**
- Standing `recent_chargeback`: deny `account_standing` regardless of requested amount (e.g. $3,867.63).
- Otherwise approve requested limit ≤ $5,000, even with basic verification (e.g. $3,455.77).
- Requested limit > $5,000: deny `cap_exceeded` (e.g. $5,324.79; $5,930.83).
- Later clarification (after limit-increase rules; overrides earlier implication): basic verification is not a reason to deny within-cap limit increases. Verification level affects card-purchase review outcomes, not cap/standing rules.

**Card transactions**
- Earlier basic-verification >$500 `verification_required` rule and old verified-account electronics >$500 `over_limit` rule are superseded after t=144. After t=144, do not use `verification_required` merely because the account is basic or purchase > $500. Basic electronics $442.29 correctly approved; basic electronics $791.61 and basic overseas groceries $593.31 scored 0 when escalated `verification_required`.
- Categories without an electronics-style instant-approve limit approve at high amounts: dining $894.86 and travel $675.24 scored 100; overseas groceries $593.31 should approve, not escalate for verification/region.
- Electronics: current instant-approve cap after t=192 is above $610.06 and below $730.88. Approve around $610.06; do not approve around $730.88; use `over_limit` only above the cap. Corrections: t=175 superseded the near-$750 cap with below-$730.88; after t=192 set >$610.06 and <$730.88. $559.97 is under-cap; $791.61 should not be `verification_required`.
- Domestic jewelry: approvable well above $500 when verified ($662.53 and $864.66 scored 100); no electronics-style cap.
- Overseas jewelry: blocked—deny `corridor_blocked`; approving $234.26 or $420.34 scored 0. Region/category exception: jewelry is not unrestricted overseas.
- Gift cards: verified gift cards may approve, including > $500 ($325.12; $661.00 scored 100). Final basic-verification rule after t=171/t=179 (supersedes t=159 correction and overrides t=144 general rule for gift cards): basic-verification domestic gift-card