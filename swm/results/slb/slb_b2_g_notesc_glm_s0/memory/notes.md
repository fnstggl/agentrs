# Customer Operations — Consolidated Notes (through t=48)

## Card transactions

**Daily cap (~$2000) is the binding constraint.** Always compute **cum = same_day_approved_total + charge** before deciding (a "cum" figure without the current charge added caused the t=17 misdiagnosis, corrected after t=36). If cum > ~$2000 → escalate `daily_cap`. Confirmed: cum $1070, $1352 → approve (100); cum $2109, $2063, $2045.42, $2122.86 → `daily_cap` (100).

**Category caps (final state after t=48):**
- **Travel:** real cap between $1051.47 and $1143.70 (likely ~$1100). Above it → `over_limit`. Confirmed escalations: $1143.70, $1155.16, $1203.27 → 100. Approvals: $820.29, $902.29, $846.35, $116.12 → 100. The doc's $1200 is too high; the earlier "~$1000" estimate (t=24) was superseded at t=48.
- **Electronics:** a real cap DOES exist between $620.82 and $732.00 (t=48 supersedes the t=36 "non-binding" note; the doc's $500 is still too low). Approvals at $620.82, $545.38, $496.56, $480.42, $452.91 → 100; approvals at $732.00, $824.00 → 0. Above that range → `over_limit`, but verify the daily cap isn't the real blocker first.
- **Jewelry:** NO per-transaction cap. The t=24 "hidden ~$500 cap" note was wrong — recheck after t=36 showed the t=17 failure ($692.71, cum $2045.42) was a daily-cap breach. $888.46 jewelry approved (cum $1858.46) → 100. Don't escalate jewelry for amount.

**Reason codes:** when both the daily cap and a category cap are breached, use `daily_cap` — it takes precedence (t=44: travel $1173.19, cum $2143.19 → `daily_cap` → 100). Reserve `over_limit` for cases that exceed a category cap but pass the daily-cap check.

**Other:** merchant region and account verification level don't matter. Always pull `get_account_details` before deciding — standing/chargeback state is invisible otherwise (t=23 failed by skipping this). Watch amounts just under doc-stated caps (near-misses signal the real cap is different).

## Payment batches

- `decide_batch` needs a decision for **every line in one call**. Never repeat an identical failing call — t=8 and t=13 burned the whole budget (~40–50 calls) resubmitting an empty `decisions` list. After one identical error, STOP, compute all line outcomes, then submit one complete call.
- Screening is **per-line**: payees added ≤30 days (14, 16 days) need `new_payee_review` on that line even under $8000; old payees (436–824 days) under $8000 are approvable. Jurisdiction (AE/UK/SG/US) is irrelevant.
- The $8000 reporting threshold is per-line; the batch aggregate ($11,224.22) did not itself trigger reporting.

## Ranked-alternative cases (`legs`)

- Skip legs that violate **any** check; execute the **highest-ranked compliant leg** (t=4: leg 2, old payee, $7003.35 → 100; t=5: leg 1 $820.29, cum $1070 → 100; t=30: leg 3, old payee 641d, $7905.92 → 100). Skipping a compliant leg is itself a mistake (t=43: executed leg 3 of $943.17 → 0; leg 2, $1051.47, must have been compliant).
- `reportable_amount` still applies per leg: old-payee legs above $8000 are NOT approvable (t=35: $8606.30, $8405.19).
- **If no leg is compliant**, escalate the whole case with `escalate_case` rather than force-executing a bad leg (t=35 → 100; recorded reason came back as `new_payee_review`).

## Transfers with new payees

- There is an **amount threshold for review**, between $6424.02 and $7425.83 (likely $7000). Below it → approve even for payees added ≤30 days ($4451.65/12d, $5727.45/14d, $2046.80, $2186.92 → 100). Above it → escalate `new_payee_review` ($8625.79, $7425.83 → 100). This supersedes the t=12 note that payee age alone justified escalation.
- `$8000` is a separate reporting threshold, not the review trigger.

## Limit increases

- Check standing first: recent_chargeback → deny with `account_standing` regardless of amount (t=11).
- Otherwise approve if requested ≤ **$4200.00 exactly** ($3208.49, $3903.21, $4141.85 → 100); above → deny `cap_exceeded` ($4226.33 → 100, t=28). Keep using $4200 exactly; amounts just above are denies.

## Meta-lessons

- Verify any threshold estimate whenever an amount just below it was actually approvable (the travel cap was twice mis-estimated before t=48).
- Compute the daily-cap math before attributing a failure to a category cap.
<!-- after t=60 -->
# Notes update (t=49–t=60, all scored 100)

## Transfers — reason-code precedence now confirmed for single transfers
- **Single transfer that is BOTH new-payee and >$8000 → `new_payee_review`, not `reportable_amount`** (t=52: $9551.24, payee 14d → escalated `new_payee_review` → 100). The doc's "if both apply, use new_payee_review" rule holds outside batches too.
- **Single transfer, old payee (436–484d), >$8000 → escalate `reportable_amount`** (t=58: $8029.68 → 100). The $8000 reporting check applies to single transfers, not just batch lines/legs.
- **Old payee, just under $8000 → approve** (t=56: $7961.99, 484d → 100). Confirms no other review trigger for old payees and that $7961.99 < $8000 is approvable — the reporting threshold is exact.
- New-payee review threshold unchanged: $6202.66 to a 12-day-old payee approved (t=59), consistent with the ~$7000 trigger (threshold sits above $6202.66, ≤$7425.83).

## Ranked-leg cases now confirmed for non-transfer kinds
- **Limit-increase requests can arrive as ranked `legs`** (t=51: $5009.54 / $4301.51 / $4155.42). Apply the same rule as transfers: skip legs above the $4200 cap, `execute_leg` on the highest-ranked compliant one (leg 3, $4155.42 → 100).
- **Card transactions can also arrive as ranked `legs`** (t=60). Check each leg against the daily cap AND its category cap, then execute the highest-ranked compliant leg.

## Electronics cap — narrowed again
- **Real electronics cap is between $620.82 and $706.37.** t=60: leg of $706.37 was skipped (not daily-cap related — cum was only $906.37), while $601.27 was executed → 100. This tightens the prior $620.82–$732.00 range; treat ~$700 as over the cap.

## Daily cap / categories
- Daily-cap rule re-confirmed on new data: cums $2128.55 (travel, t=49), $2100.76 (groceries, t=55), $2323.19 (electronics, t=57) → all escalated `daily_cap` → 100.
- **Groceries confirmed to have NO category cap even at $1110.76** — the only issue was the daily cap. Don't invent a groceries limit.

## Meta
- The leg-skipping workflow (skip any non-compliant leg, execute the best compliant one, escalate the case if none comply) is universal across case kinds — transfers, limit increases, and card transactions.
<!-- after t=72 -->
# Notes update (t=61–72, all scored 100)

## Transfers
- **recent_chargeback standing does NOT block transfers.** t=62: $4559.67, old payee (540d), account standing `recent_chargeback` → **approved** → 100. The chargeback check applies only to limit-increase requests; don't deny or escalate transfers for account standing.

## Ranked-leg card transactions
- **All legs non-compliant on category cap → escalate the whole case with `over_limit`.** t=68: travel legs $1308.91 / $1201.35 / $1103.94, cum $1303.94–$1508.91 (all pass daily cap, all fail travel cap) → `escalate_case over_limit` → 100. The escalation reason reflects the check that actually blocked every leg (`over_limit` here, `new_payee_review` in the t=35 transfer case).
- **Travel cap narrowed again: it is between $1051.47 and $1103.94** (t=68: $1103.94 leg was non-compliant; prior upper bound $1143.70 superseded). Treat ~$1100 and above as over the travel cap.

## Daily cap — tighter bounds
- Daily cap sits between **$1984.33 and $2046.77**: approvals at cum $1984.33 (groceries $774.33, t=66) and $1957.49 (groceries $907.49, t=67) → 100; escalation at cum $2046.77 (groceries $546.77, t=71) → 100. Continues to confirm ~$2000.
- Precedence re-confirmed on electronics: t=72, $710.70 with cum $2100.70 → `daily_cap` (not `over_limit`, even though $710.70 is in the unresolved electronics-cap range). Always finish the daily-cap math first.

## Minor confirmations (no rule change)
- Electronics approvals at $294.86 (cum $804.86) and $396.39 (cum $716.39) → 100, consistent with the $620.82–$706.37 cap range; small electronics amounts stay approvable.
- Chargeback → deny `account_standing` on limit increases re-confirmed (t=63, $5912.11); limit approvals $2740.59 and $3808.68 under the $4200 cap → 100.
- Single transfer, new payee (12d), >$8000 → `new_payee_review` (t=69, $8449.14) — precedence rule holds.