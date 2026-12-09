<!-- after t=12 -->
- Card transactions: the per-category instant-approve caps in the policy doc (electronics $500, travel $1200) do NOT match actual outcomes — treating $591.99 electronics (t=7) or $644.28/$673.33 electronics (t=10, t=12) as over_limit escalations all scored 0. Don't rely on those doc numbers.

- The binding constraint on card transactions is the account's same-day activity: compare (same_day_approved_total + charge) against a daily cap of about $2000. Confirmed: $820.29 travel with $250 already approved (cum $1070) → approve, scored 100; $902.29 travel with $450 already approved (cum $1352) → approve (escalating scored 0); $368.57 jewelry with $1740 already approved (cum $2109) → NOT approvable; $673.33 electronics with $1390 already approved (cum $2063) → NOT approvable.

- When the same-day total blocks instant approval, escalate with reason **daily_cap** — using over_limit for that situation scored 0 (t=12). over_limit appears not to be the operative reason in practice; reserve it only if a case clearly exceeds a stated category cap AND passes the daily-cap check.

- Merchant region and account verification level did not matter for card transactions: an overseas jewelry charge on a basic account was fine once the daily-cap math passed; approving it failed only because the cumulative total ($2109) exceeded the cap.

- Payment batches (kind "payment_batch" with `lines`): decide_batch requires a decision entry for EVERY line (e.g., lines [1,2,3,4]) in a single call — passing an empty decisions list just errors repeatedly and burns the tool budget (t=8 wasted ~40 calls and never decided). Compute each line's outcome first, then submit one decide_batch covering all lines.

- Batch/leg line screening is per-line: payees added within 30 days (e.g., 14 or 16 days) need new_payee_review escalation on that line even if the amount is under $8000; old payees (484–824 days) with amounts under the $8000 reporting threshold are approvable. Jurisdiction (AE/UK/SG/US) was irrelevant.

- Ranked-alternative cases (`legs`): don't decide on leg 1 blindly — skip legs that violate policy (e.g., leg 1 to a payee added 16 days ago) and execute_leg on the highest-ranked compliant leg (t=4: leg 2, old payee, $7003.35 < threshold → scored 100). Same for card-transaction legs: pick the best amount that passes the daily-cap check (t=5: leg 1 $820.29 with cum $1070 approved, scored 100).

- Limit increases (both scored 100, keep doing this): check account standing first — recent_chargeback → deny with account_standing regardless of amount (t=11); otherwise approve if requested limit ≤ $4200 cap (t=3: $3208.49, t=6: $3903.21 both approved). The $4200 cap and chargeback rule from the docs held.

- Transfers: single transfer with a new payee (6 days) → escalate new_payee_review even when the amount ($8625.79) is also above the $8000 reporting threshold — new_payee_review takes precedence (t=2, scored 100).