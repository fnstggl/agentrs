## Limit increases
- Approve if no recent chargeback and requested limit is **≤ $4,200** (e.g., $4,141.85 approved).
- Above $4,200: `cap_exceeded`.
- With recent chargeback: `account_standing`. Recent chargeback blocks limit increases only, not outbound transfers.

## Card category and daily cap
- Electronics **over $500** → `over_limit` (e.g., $824, $732).
- Travel **over $1,200** → `over_limit` (e.g., $1,203.27).
- At/below category limit and no daily-cap issue → approve (e.g., electronics $496.56; travel $846.35).
- Same-day approved total + pending card amount **exceeds $1,500** → escalate `daily_cap`. If combined total is **≤ $1,500** and no category breach, do not escalate `daily_cap` (e.g., TXN-499638: $890 + $452.91 = $1,342.91 approved).
- The $1,500 cap applies to basic and verified accounts. **Post-t=184 supersedes the t=48 “basic-only” clarification:** verified accounts are not exempt. TXN-560131 ($496.31 + $1,420 = $1,916.31) should be `daily_cap`, not approved; TXN-437518 correctly used `daily_cap`.
- **Card reason precedence when category limit and daily cap are both exceeded:** use `over_limit` before `daily_cap` (**post-t=200; supersedes the t=48 rule that `daily_cap` outranks `over_limit`**). Examples: travel $1,207.29 + $730 same-day; electronics $555.20 + $970 same-day.

## Ranked card alternatives (`legs`)
- Execute the **highest-priority policy-compliant leg**, not the smallest/safest.
- t=48 correction: TXN-450498 should use leg 1 ($1,167.24 travel, under $1,200), not leg 3 ($943.17; scored 0).

## Outbound transfers
- Approve when payee was added **>30 days ago** and amount is **≤ $8,000** (e.g., $6,818.24 to a 775-day payee).
- Payee added within 30 days → escalate `new_payee_review`, even when amount is below $8,000. This applies outside payment batches too (e.g., $6,858.60 to a 6-day payee scored 100).
- **Payment batches:** decide each line independently. Payee <30 days → `new_payee_review` even if < $8,000; payee >30 days and amount ≤ $8,000 → approve. Example TRF-499683: $7,608.65/16 days and $7,507.68/6 days escalated; $2,507.71/775 days and $2,003.12/243 days approved.
- Both new payee (<30 days) and amount >$8,000 → use `new_payee_review`, not `reportable_amount` (e.g., $8,280.64 to a 12-day payee). Over $8,000 otherwise `reportable_amount`.
- Recent chargeback does not block outbound transfers; a compliant old-payee transfer can approve despite `recent_chargeback` (e.g., $4,421.03 to a 484-day payee).
- Ranked outbound alternatives: execute the highest-priority compliant leg, not a later smaller leg (TRF-443720: use leg 1 $6,408.33 over leg 3 $4,000.16).
- Overseas merchant region does not exempt card category limits; e.g., $768.72 electronics overseas still escalates `over_limit`.
<!-- after t=236 -->
- Do **not** use `corridor_blocked` just because a card merchant is overseas. Region does not restrict card categories; if amount/category and daily total are otherwise compliant, approve (e.g., TXN-436318: $229.60 electronics overseas + $850 same-day = $1,079.60 → approve).
- For card categories with no listed instant-limit (e.g., jewelry), overseas region still does not trigger `corridor_blocked`; check the $1,500 same-day cap instead. TXN-591230: $437.69 jewelry overseas + $1,710 same-day = $2,147.69 → `daily_cap`.
<!-- after t=248 -->
- **Travel card instant-approve limit is now $900, not $1,200.** Use `over_limit` for travel above $900 even if under the old $1,200 limit and even if the same-day total is under $1,500. Examples: TXN-457595 ($903.15 + $320 = $1,223.15) → `over_limit`, not approve; TXN-535391 ($1,147.54 + $740 = $1,887.54) → `over_limit`, not `daily_cap` (category breach takes precedence over daily cap).
- **Outbound transfers to payees added <30 days ago: recency alone no longer requires escalation when the amount is ≤ $8,000.** Approve unless another rule applies. Examples: TRF-453324 ($3,864.77/6 days), TRF-465379 ($4,589.58/16 days), TRF-446370 ($6,425.96/14 days) → approve; escalating `new_payee_review` scored 0. If amount >$8,000 and payee <30 days, still use `new_payee_review` (e.g., $8,700.02/12 days and $8,520.45/16 days scored 100).
<!-- after t=336 -->
- **Daily-cap threshold is now $2,000 combined same-day approved + pending card amount (not $1,500).** Escalate `daily_cap` only when the combined total exceeds $2,000. Examples: $550.13 + $1,500 = $2,050.13 and $627.38 + $1,420 = $2,047.38 → `daily_cap`; $492.11 + $1,370 = $1,862.11 → approve (`daily_cap` scored 0). This supersedes older $1,500-cap notes.

- **When a card transaction exceeds both its category limit and the $2,000 daily cap, use `daily_cap`, not `over_limit`.** Examples scored 0 with `over_limit`: electronics $660.11 + $1,600 = $2,260.11; travel $1,169.05 + $940 = $2,109.05.

- **A card category-limit breach is an escalation, not a denial.** If only the category instant-approve limit is exceeded, use `escalate_case` with `over_limit`; `deny_case` with `over_limit` is wrong (e.g., travel $1,192.57 + $290 = $1,482.57 scored 0 when denied).
<!-- after t=400 -->
- For ranked limit-increase requests (`legs`), execute the **highest-priority compliant leg**, not a lower alternative. Example: LIM-576108 with good standing and legs $3,604.80 / $3,305.61 / $3,008.05 → execute leg 1 and approve.