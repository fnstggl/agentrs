<!-- after t=12 -->
- Current card caps appear to be ~$700 for electronics and travel; old docs ($500 electronics / $1200 travel) are wrong. Electronics at $591.99, $644.28, and $673.33 should be approved, not escalated as `over_limit`.
- Travel at $902.29 and $706.77 is over-limit and should be escalated; $609.34 is allowed. Do not approve travel just because it is under the outdated $1200 cap.
- For ranked card alternatives, skip over-limit legs and execute the first leg within the current cap: e.g., for travel $820.29 / $706.77 / $609.34, execute the $609.34 leg, not $706.77.
- Jewelry/overseas transactions are not restricted by region or a listed category limit; approve a $368.57 jewelry charge even with same-day total $1740. Do not escalate `daily_cap` merely because same-day activity looks high; these totals were still within account capacity.
- Transfers to payees added within 30 days must be escalated as `new_payee_review`; this takes priority over `reportable_amount` when both apply (e.g., $8625.79 to a 6-day payee).
- For ranked transfer alternatives, if the preferred leg triggers `new_payee_review`, skip it and execute the first clean leg (e.g., skip a 16-day payee and approve the 641-day payee).
- Payment batches are decided line-by-line: approve old payees, escalate any line with a payee added within 30 days as `new_payee_review`.
- Limit-increase requests within the $4200 cap are approved when standing is good; if standing is `recent_chargeback`, deny with `account_standing` even when the requested amount is within the cap.
<!-- after t=24 -->
- Electronics: $692.86 was wrongly approved. The current electronics cap is below $692.86 (since $673.33 is still OK), so escalate amounts around $692.86 as `over_limit`; do not treat ~$700 as safe.
- Jewelry: $692.71 overseas was wrongly approved; jewelry is not amount-unrestricted. Small jewelry ($277.63, $368.57) is OK, but escalate around $692.71 as `over_limit`; overseas/region alone is not the blocker.
- Gift cards: a $551.28 gift-card charge with same-day total $910 was correctly approved. Do not auto-escalate gift cards as `over_limit` at this size; no listed gift-card instant-approve cap applies here.
- Payment batches: apply the $8000 reporting threshold per line, not to the batch total. An $11,224.22 batch with four old-payee lines each $2.5k–$3.1k was correctly approved in full.
- New-payee review is amount-sensitive in current practice: $7425.83 to a 14-day payee escalated as `new_payee_review` was correct, but $6424.02/$2186.92 (6-day) and $2046.80 (16-day) escalated the same way scored 0. For smaller recent-payee transfers below roughly $7k, approve if otherwise clean; reserve `new_payee_review` for larger recent-payee transfers.
- Limit increases within the $4200 cap can be approved with basic verification and only 1 year tenure when standing is good (e.g., $4022.59).
<!-- after t=36 -->
- Limit-increase requests above the $4200.00 cap are denied `cap_exceeded`; a $4226.33 request was denied even with good standing and basic verification.
- For ranked transfer alternatives, skip old-payee legs above $8000 as `reportable_amount` as well as recent-payee legs needing review; execute the first clean old-payee leg below $8000. Example: $8609.59 recent / $8306.05 old over threshold / $7905.92 old under threshold → execute the $7905.92 leg.
- If every ranked transfer alternative fails, escalate the case rather than executing any leg; when a recent-payee failure is among the alternatives, the effective reason is `new_payee_review` even if other legs are above the reporting threshold.
- Jewelry: $631.35 domestic was approved; the current safe jewelry threshold is above $631.35 but below ~$692.71, so keep escalating ~$692.71 as `over_limit`.