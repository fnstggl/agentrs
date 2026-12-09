# Customer Operations — Consolidated Notes (through t=96)

## Card transactions

**Daily cap (~$2000) is the binding constraint.** Always compute **cum = same_day_approved_total + charge** before deciding (the t=17 misdiagnosis came from using a cum without the current charge). If cum exceeds the cap → escalate `daily_cap`. Confirmed escalations: $2109, $2063, $2045.42, $2122.86, $2128.55 (t=49), $2100.76 (t=55), $2323.19 (t=57), $2046.77 (t=71), $2081.85 (t=90). Approvals up to cum $1984.33 (t=66) and $1957.49 (t=67). **Bounds: $1984.33–$2046.77.**

**⚠ Cap may not be static:** t=91 (0) — jewelry $481.90, cum $2101.90, escalated `daily_cap` → WRONG (contradicts t=90 at cum $2081.85). Either the cap moved above ~$2102 (charge should have been approved; jewelry has no category cap) or jewelry treatment changed. **Re-probe the boundary before trusting ~$2000; do not auto-escalate cums in $2050–$2150 until re-confirmed.**

**Category caps (final bounds):**
- **Travel:** cap between $1051.47 and $1103.94 (t=68 tightened the $1143.70 bound; t=24's "~$1000" superseded at t=48). Treat ≥~$1100 as over → `over_limit`. Approvals: $820.29, $902.29, $846.35, $833.63, $116.12.
- **Electronics:** cap between $620.82 and $654.20 (t=77, where approving $654.20 was wrong, tightened t=60's $706.37 bound; t=48 established the cap exists, superseding t=36's "non-binding"; doc's $500 too low). Treat ≥~$625 as over → `over_limit` (confirmed t=82, $705.16). Small charges approvable: $294.86, $396.39, $505.14, $464.01 (t=96's escalation of $464.01 at cum $644.01 was an unforced error — always check the amount against the cap range before escalating).
- **Jewelry:** no per-transaction cap (t=24's "~$500 cap" wrong; t=17's $692.71 failure was a daily-cap breach). $888.46 approved. Never escalate jewelry on amount alone.
- **Groceries:** no cap, even at $1110.76 (t=55) — only the daily cap applies. Don't invent a groceries limit.

**Reason-code precedence:** if both daily and category caps are breached, use `daily_cap` (t=44; re-confirmed t=72 electronics $710.70/cum $2100.70 and t=83 $666.28/cum $2266.28). `over_limit` only when the daily-cap check passes but a category cap fails (t=86, t=93).

**Never use `deny_case` on transactions** (t=81, 0): daily-cap/category breaches must be **escalated**. `deny_case` is only for limit increases (`account_standing`/`cap_exceeded`).

Merchant region and verification level don't matter. Always pull `get_account_details` first (t=23 failed by skipping it). Watch amounts just under doc-stated caps — near-misses signal the real cap differs.

## Payment batches

- `decide_batch` needs every line decided in **one call**. Never repeat an identical failing call (t=8, t=13 burned the budget resubmitting an empty `decisions` list). After one identical error, STOP, compute all outcomes, submit once.
- **Per-line screening:** payees ≤30 days → `new_payee_review` on that line even under $8000 (t=84: $7405.35); old payees (436–824 days) under $8000 approvable. Jurisdiction irrelevant.
- **Above $8000 (exact threshold, per line — batch aggregate doesn't trigger):** new payee → `new_payee_review` (t=92: $9501.82/6d, $8700.20/14d); old payee → `reportable_amount` (t=92: $9102.29/824d, $8301.38/540d).

## Transfers

- **New-payee review threshold** (revised at t=88, superseding t=12's age-only rule): between $6202.66 (approved, t=59) and **$7283.28** (escalated, t=88; prior bound $7425.83 superseded), likely ~$7000. Below → approve regardless of payee age; above → `new_payee_review`.
- **>$8000 (exact, t=56):** new payee → `new_payee_review`, not `reportable_amount` (t=52: $9551.24/14d; t=69: $8449.14/12d). Old payee → `reportable_amount` (t=58: $8029.68; t=85: $8624.74/775d). Old payee just under → approve (t=56: $7961.99).
- **recent_chargeback does NOT block transfers** (t=62: $4559.67, 540d, `recent_chargeback` → approved). The chargeback check applies only to limit increases.

## Ranked-leg cases

- Universal rule: skip legs violating **any** check; **execute the highest-ranked compliant leg** (t=4, t=5, t=30, t=43 — skipping a compliant leg is a mistake; t=51 limit-increase legs; t=60 card legs). Applies to transfers, limit increases, and card transactions.
- **No compliant leg:** transfers (t=35) and card transactions (t=68) → `escalate_case`, with the reason being the check that blocked every leg (`new_payee_review` at t=35; `over_limit` at t=68, all travel legs over cap but daily cap fine). **Exception — limit increases (t=80 supersedes):** all legs over the $4200 cap → **`deny_case` with `cap_exceeded`**, not escalation.

## Limit increases

- Standing first: `recent_chargeback` → deny `account_standing` regardless of amount (t=11; re-confirmed t=63 $5912.11, t=94 $2888.48).
- Otherwise approve if requested ≤ **$4200.00 exactly** (t=75/76: $3719.45, $4193.10 approved just under; $4226.33 denied `cap_exceeded` at t=28).

## Meta-lessons

- Re-verify any threshold when an amount just below it was actually approvable (travel cap mis-estimated twice before t=48); treat thresholds as possibly non-static (t=91).
- Compute the daily-cap math before attributing a failure to a category cap, and check amounts against known cap ranges before escalating.
<!-- after t=100 -->
# New notes (t=97–100)

## Card transactions

- **⚠ The daily cap appears to have moved DOWN.** t=100 (0): jewelry $345.18 approved at cum $1095.18 (same_day $750) → WRONG. Old bounds ($1984.33–$2046.77) no longer reliable. As of t=99–100 the cap sits somewhere **above $747.50** (t=99 electronics $717.50 passed the daily-cap check at cum $747.50) and **below $1095.18** (t=100). Re-probe before approving any cum above ~$750; do not treat the ~$2000 figure as current.
- t=99 (100) confirms: electronics $717.50 with a clean daily-cap picture (cum $747.50) → escalate `over_limit`. Category cap applies even when the same-day total is tiny; consistent with the electronics cap being ≤ ~$654.20.

## Ranked-leg cases

- Limit-increase cap applies **per leg**: t=98 (100) — legs $4308.10 and $4254.62 (both > $4200) were skipped, highest compliant leg $4150.92 executed. Confirms the standard "highest-ranked compliant leg" rule combined with the t=80 limit-increase exception handling.

## Limit increases

- t=97 (100): all legs ≤ $4200 and good standing → execute leg 1 (highest-ranked). No surprises; standing/amount checks unchanged.
<!-- after t=112 -->
# New notes (t=101–112)

## Card transactions

- **The electronics cap has DROPPED sharply — old bounds ($620.82–$654.20) are obsolete.** t=103 (0): approving electronics $462.38 (cum $832.38, daily cap fine) was WRONG → cap is now **below ~$462**. t=112 (0): executing the $605.17 electronics leg was also wrong. Re-probe the new cap; until then treat electronics ≥ ~$460 as `over_limit` even when the daily-cap picture is clean. The old note calling t=96's escalation of $464.01 an "unforced error" may itself have been wrong — that escalation may have been correct.
- **Daily cap has NOT moved down — the t=100 "cap moved DOWN" alarm was a false conclusion.** Fresh approvals scored 100/0-pattern: cum $855.95 (utilities, t=109), $1006.01 (electronics $156.01, t=105), $1052.52 (jewelry, t=107), $1419.94 (travel $839.94, t=111), $1989.50 (groceries, t=108) were all wrongly escalated with `daily_cap` — all should have been **approved**. Escalation at cum $2088.65 was correct (t=101, 100). Working bounds: cap between **$1989.50 and $2088.65**. Do not escalate any cum below ~$1990.
- **t=100's jewelry failure ($345.18 approval wrong) is NOT explained by the daily cap** (cap ≥ $1989.50 per t=108). Either jewelry gained a per-transaction cap somewhere between $312.52 (approvable, t=107) and $345.18, or that case failed for an account-specific reason. Do **not** auto-trust "jewelry is never capped" — check jewelry amounts ~$300+ against a possible new cap before approving.
- **Ranked card legs must be screened against the CURRENT (lowered) category caps:** t=112 (0) — all three electronics legs ($703.33 / $605.17 / $501.52) exceeded the new cap while the daily cap was fine (cum ≤ $903.33); correct action was `escalate_case` with `over_limit` (per the t=68 no-compliant-leg rule), not `execute_leg` on leg 2.
- Re-confirmed correct patterns: travel $850.08/cum $990.08 approve (t=104); electronics $728.46/cum $1898.46 → `over_limit` (daily cap passed, t=102); travel $1178.65/cum $2088.65 → `daily_cap` (t=101).

## Transfers / Limit increases (no changes)

- t=106 (100): old payee (484d) $8630.20 > $8000 → `reportable_amount`. t=110 (100): `recent_chargeback` → deny `account_standing` regardless of amount. Both confirm existing rules.

## Meta-lessons

- When a single anomaly (t=100) contradicts a long-established threshold, don't rewrite the threshold from one data point — later cases (t=105–108) showed the daily cap was intact and the anomaly lies elsewhere (category-specific rule or account factor). Verify with multiple probes before overturning a bound.
- Category caps can shift between episodes (electronics fell from ~$620–654 to <$462); re-derive per-category bounds from recent outcomes each session instead of trusting cached ranges.