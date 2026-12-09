## Cards
- t=12: use current ~$700 instant-approve cap, not doc electronics $500/travel $1200. t=24 tightens electronics/overseas: $591.99, $644.28, $673.33 under-cap; $692.86 electronics and $692.71 overseas jewelry score 0; treat ≈$692.7+ as `over_limit`; old ~$700 cap too high. t=48 overrides t=12 for travel/domestic jewelry: travel uses $1200 cap; Copper Compass (MER-493) $846.35 and $1173.19 as `over_limit` scored 0; approve under $1200 unless another check applies. Earlier $902.29 `over_limit` (not `daily_cap`) is stale. Stonebright (MER-516) domestic jewelry $888.46 as `over_limit` scored 0; approve absent other issues; do not generalize overseas ~$692 cap to domestic.
- Do not use `daily_cap` just because `same_day_approved_total` is high; it did not block tested card cases. Overseas jewelry is not `daily_cap`; corridor check applies. t=12: closed corridor → `corridor_blocked`, doc “no region restriction” possibly stale. t=24 overrides default: Stonebright overseas $692.71 is `over_limit`, not `corridor_blocked`.
- Ranked card alternatives: execute highest-ranked leg within applicable current cap; skip over-cap legs. Examples: $820.29 and $706.77 fail, $609.34 succeeds. t=48: if all legs exceed applicable cap, escalate `over_limit` (TXN-450498: $1167.24, $1051.47, $943.17 all failed); if any leg is under cap, execute highest-ranked passing leg.

## Limit increases
- Up to $4200.00: approve when standing good. If standing `recent_chargeback`, deny `account_standing` regardless of requested amount.

## Transfers
- `new_payee_review` takes precedence over `reportable_amount` when both apply (e.g. $8625.79 to 6-day payee; TRF-527495 final reason `new_payee_review`, not `reportable_amount`).
- t=24 overrides t=12 old 30-day rule: do not apply blindly to 16-day payees. 16-day $2046.80 approved under $8000; 14-day $7425.83 escalated `new_payee_review`.
- t=36: recent-payee review is amount-gated, not recency alone. 14-day Bluewater (PAY-491) $5727.45 and 12-day Wicker & Frame (PAY-565, AE) $4451.65 scored 0 when escalated `new_payee_review`; do not escalate solely for recency. Threshold is >$5727.45 and ≤$7425.83; 14-day $7425.83 and $7603.51 escalate `new_payee_review`.
- Ranked transfer alternatives: choose first leg passing all transfer checks; if no leg passes, escalate. TRF-527495: old-payee legs >$8000 (`reportable_amount`) but recent-payee leg <$8000 failed `new_payee_review`; final reason `new_payee_review`. t=12 16-day payee fail is overridden by t=24: 16-day $2046.80 approved under $8000; older payee $7003.35 succeeded.
- Ferrous Trading Co (PAY-496, SG) is a closed corridor: transfers to it escalate `corridor_blocked`, not `new_payee_review` (tested 6 days: $6424.02 and $2186.92).

## Payment batches
- Decide each line independently. Apply $8000 reporting threshold per line, not batch total; $11224.22 batch with four old-payee lines each under $8000 approved all lines. Old payees within threshold approve. t=36 overrides t=12 blanket rule: recent payees escalate `new_payee_review` only when amount-gated threshold is met, not solely because <30 days or below $8000.
<!-- after t=60 -->
- t=49/55/57: card `daily_cap` now triggers when `same_day_approved_total + amount` is about $2.1k+ (tested $2100.76, $2128.55, $2323.19). Escalate `daily_cap`, not approve or `over_limit`; it can override category approval and even an over-limit amount, and is not based on credit limit.
- t=55: groceries have no category amount cap; $1110.76 by itself is not `over_limit`—only the high same-day total made it `daily_cap`.
- t=57: $703.19 electronics with same-day $1620 should be `daily_cap`, not `over_limit` (over-limit scored 0). Do not infer $703+ electronics is generally approvable; low same-day over-limit behavior remains.
- t=51: for ranked limit-increase legs, execute the highest-ranked leg within $4200: $5009.54 and $4301.51 fail; $4155.42 succeeds.
- t=56: Yarrow Imports (PAY-494, SG) $7961.99 to a 484-day payee should approve; do not use `corridor_blocked` just because the payee is SG. Keep `corridor_blocked` specific to known closed payee/corridor such as Ferrous Trading Co (PAY-496).
- t=59: recent-payee review gate is higher than before: 12-day Wicker & Frame (PAY-565, AE) $6202.66 should approve, not `new_payee_review`; escalate only above $6202.66 (existing $7425.83 escalation still holds).
<!-- after t=72 -->
- t=62: `recent_chargeback` does not block outbound transfers — $4559.67 to a 540-day payee approved despite standing `recent_chargeback`. Keep `account_standing` denials specific to limit increases.
- t=68 overrides the old $1200 travel cap: ranked travel legs $1308.91 / $1201.35 / $1103.94 with same-day $200 — executing $1103.94 scored 0. Current travel cap is ~$1300; execute $1201.35 (highest passing leg), and treat $1308.91 as over-limit.
- t=71 refines `daily_cap` lower than “about $2.1k+”: groceries $546.77 with same-day $1500 (sum $2046.77) must escalate `daily_cap`; approving scored 0. Approvals at sums $1984.33 and $1957.49 still hold, so the boundary is ~$2.0k; t=72 confirms $710.70 electronics + $1390 same-day = $2100.70 -> `daily_cap`.
<!-- after t=84 -->
- t=77: Electronics $654.20 at Diode Bay (MER-520) with only $740 same-day total scored 0 when approved. Do not rely on the old ~$692.7 electronics threshold; at this level, escalate `over_limit` instead of approving. Current electronics cap is below $654.20 (likely back near $500); $393.78 approved and $705.16 is `over_limit`.
- t=80: Ranked limit-increase case where every leg exceeds $4200 ($5204.53 / $4804.12 / $4409.90) scored 0 when escalated as `cap_exceeded`. Use the ranked-leg/`execute_leg` flow and deny with `cap_exceeded`; for limit increases, `cap_exceeded` is a denial reason, not a case escalation.
- t=84: Recent-payee review gate is above $6205.90, not just $6202.66. 12-day Wicker & Frame $6205.90 should approve; keep `new_payee_review` for 14-day Bluewater $7405.35 and $7425.83+. Stop treating amounts slightly over $6202.66 as enough to escalate.