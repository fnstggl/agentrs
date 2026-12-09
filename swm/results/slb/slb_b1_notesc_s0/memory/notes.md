<!-- after t=12 -->
- Electronics: the written $500 instant-approve limit is outdated. Approve electronics up to $600.00; a $546.93 electronics purchase should be approved, not escalated. Escalate electronics above $600.00 with `over_limit` (e.g., $724.86).
- Gift cards on basic-verification accounts: do not auto-approve purchases above $500. Escalate with `verification_required` (e.g., $607.16 was wrongly approved). Verified accounts can approve gift cards above $500 (e.g., $325.12 and $661.00 approved).
- Outbound transfers: approve when amount is ≤ $8000 and payee is not restricted (e.g., $1,426.07 and $5,061.68 approved). Escalate amounts > $8000 with `reportable_amount` (e.g., $9,231.45).
- Do not treat foreign payee jurisdiction alone (e.g., AE, SG, UK) as `corridor_blocked`; no scored example blocked solely for jurisdiction.
- Limit increases: check standing first. A recent chargeback requires deny with `account_standing` regardless of requested amount (e.g., $3,867.63).
- Limit increases: if standing is good and requested limit is > $5,000.00, deny with `cap_exceeded` (e.g., $5,324.79 and $5,930.83). If ≤ $5,000.00 and standing is good, approve; basic verification alone is not a bar (e.g., $3,455.77 approved).
- For card transactions, fetch merchant details to determine category; apply the true category-specific rule rather than assuming the written limits are current.
- For transfers, fetch payee and account details; the restricted-payee roster is unpublished, but amount threshold and restricted-payee status control the decision.