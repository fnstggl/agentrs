<!-- after t=12 -->
- Card transactions: use the current ~$700.00 instant-approve cap, not the doc’s electronics $500/travel $1200 limits. Electronics $591.99, $644.28, $673.33 were under-cap; travel $902.29 should escalate `over_limit`, not `daily_cap`.
- For ranked card alternatives, execute the highest-ranked leg that is within the $700.00 cap; skip over-cap legs. Example: $820.29 and $706.77 fail, $609.34 succeeds.
- Do not use `daily_cap` merely because `same_day_approved_total` is high; same-day total did not block these tested card cases.
- Overseas merchant/corridor cases need a corridor check: the overseas jewelry case was not `daily_cap`; if the corridor is closed, escalate with `corridor_blocked` and treat the doc’s “no region restriction” line as possibly stale.
- Limit-increase requests up to $4200.00: approve when standing is good; if standing is `recent_chargeback`, deny with `account_standing` regardless of requested amount.
- Outbound transfers: payee added within 30 days → escalate `new_payee_review`; this takes precedence over `reportable_amount` when both apply, e.g. $8625.79 to a 6-day payee.
- For ranked transfer alternatives, choose the first leg that passes all transfer checks; a 16-day payee fails even under $8000, while an older payee at $7003.35 succeeds.
- Payment batches: decide each line independently; old payees within threshold approve, new payees (<30 days) escalate `new_payee_review` even when the amount is below $8000.
<!-- after t=24 -->
- Card cap tightened: $692.86 electronics and $692.71 overseas jewelry both scored 0; treat charges around $692.7+ as `over_limit`. The old ~$700 cap is too high; $673.33 was under-cap, so the current cap sits between them.
- Do not default to `corridor_blocked` for overseas jewelry. Stonebright overseas at $692.71 should be `over_limit`, not `corridor_blocked`.
- Payment batches: apply the $8000 reporting threshold per line, not to the batch total; a $11224.22 batch with four old-payee lines each under $8000 approved all lines.
- Recent-payee transfer review window has tightened: a 14-day payee at $7425.83 still escalates `new_payee_review`, but a 16-day payee at $2046.80 should not—approve if under $8000. Do not apply the old 30-day rule blindly to 16-day payees.
- Ferrous Trading Co (PAY-496, SG) is a closed corridor: escalate `corridor_blocked`, not `new_payee_review`, for transfers to it (tested at 6 days for $6424.02 and $2186.92).