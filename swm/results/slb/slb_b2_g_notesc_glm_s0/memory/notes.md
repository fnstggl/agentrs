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