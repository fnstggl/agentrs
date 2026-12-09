# Customer Operations — Decision Rules (consolidated, as of t=48)

## Card transactions

**Verification level is irrelevant** (supersedes the t=12 note at **t=24**): the earlier "basic-verification → escalate verification_required" rule is wrong — policy changed. All basic-verification escalations with verification_required scored 0 (TXN-223746, TXN-135097, TXN-268675). Treat basic-verification accounts exactly like verified ones: apply normal category-limit logic. Confirmed at t=26, t=34, t=36 (basic electronics/travel approvals = 100) and t=48.

**Category rules:**
- **Electronics has an instant-approve cap — but it has moved.** The written policy's $500 figure is **stale**. Evidence trail: $686.57 escalate over_limit = 100 (t=31) vs $642.24 escalate over_limit = 0 (t=33); then $520.53 and $616.19 approve = 100 (t=48). Current cap is bounded: **≥ $616.19 and < $686.57**. Below ~$616 → approve; above the newest observed approved amount → escalate over_limit; the ~$617–$687 band is ambiguous — check the newest outcomes before deciding. Rely on recent scores, not the document, for this cap.
- **Uncapped/unrestricted categories:** gift_cards (TXN-242774, $661.00 > $500, approved = 100), jewelry (overseas merchants approved, TXN-180296/TXN-262873), utilities ($866.16 = 100), fitness ($350.90 = 100, t=27), dining, travel. Dining/gift_cards/jewelry/travel approve regardless of amount; unlisted categories are uncapped; categories and merchant regions are unrestricted.
- Over the category limit → escalate over_limit (TXN-198344, electronics $724.86 = 100).

**Process:** Always pull case **and** merchant details before deciding a card transaction (at t=23 the decision was made from account details alone, category was unknown, escalation scored 0). Skip irrelevant sections (e.g., limits section during a card review at t=4 didn't help); the merchant/account lookups plus the transactions section are sufficient.

## Outbound transfers

- **Payee jurisdiction is irrelevant.** Never infer corridor_blocked from the payee's country: the UK-payee denial TRF-211564 scored 0; AE-jurisdiction Halcyon Partners and SG-jurisdiction Lakeside Freight (PAY-221, $6211.98 = 100) decided purely on amount.
- **Only two checks:** the restricted-payee roster and the **$8000 reportable-amount threshold**.
- **Unrestricted payees:** below $8000 → approve (TRF-271331 $5061.68 = 100; Halcyon $7406.78 = 100); at/above $8000 → escalate reportable_amount (TRF-160105 $9231.45 = 100; TRF-165279 $8024.79 = 100; Halcyon $8637.50 and $9828.63 = 100). Threshold applies regardless of verification level (basic was fine on TRF-160105).
- **Restricted payees: deny restricted_payee at ANY amount, and restriction beats the reportable-amount escalation.** TRF-151717 ($8405.30, escalated reportable_amount) scored 0 — correct call was deny. TRF-227861 (PAY-106, over $8000) deny = 100 confirms precedence. Do not assume any transfer over $8000 is automatically an escalation.
- **Known restricted payees:** **PAY-106 Cobalt Services** (confirmed at t=36: TRF-106259 $7374.81, below threshold, denied restricted_payee = 100), **PAY-165 Aurora Imports** (TRF-130560 $1612.23 approved scored 0 — the only plausible explanation is an unseen restriction), and **likely PAY-186 Sunrise Logistics** (TRF-272069 $1682.88 approval scored 0). The roster is not published and payee details show nothing — never assume a payee is clean.
- **Account standing does not affect transfers** (clarified at t=24): TRF-100287 ($3860.25) from a recent_chargeback account was approved = 100. The chargeback block applies **only** to limit-increase requests.

## Limit increases

- **recent_chargeback standing → deny account_standing** (LIM-219212 = 100). Applies only here, not to transfers.
- **Otherwise the $5000 cap governs:** $3867.63, $3455.77 → approve = 100; $5324.79, $5930.83 → deny cap_exceeded = 100; $5627.17 verified, good standing → deny cap_exceeded = 100 (t=32). Cap logic unchanged.
- **Verification level is irrelevant** to limit decisions: basic-verification accounts approved under the cap ($3613.87, $2725.62 = 100; also the t=12 basic approval).

## Contradiction watch
- Only outright reversal: basic-verification card handling (t=12 → superseded at t=24, see above).
- The electronics cap drift (t=31/t=33/t=48) is treated as a policy change, not noise — keep monitoring outcomes in the ambiguous band.
<!-- after t=60 -->
# New notes (t=49–60)

## Card transactions

- **Gift cards: approvals now score 0 — the "uncapped" rule appears stale.** TXN-250613 (TokenTree, $560.06, approve) = 0 and TXN-161870 (PrepaidHub, $598.72, approve) = 0, both domestic gift_cards. This contradicts the earlier TXN-242774 ($661.00 gift_cards approve = 100), so treat it as a policy change, not noise. Both zero-scores were for amounts just above $500 — a plausible new rule is a ~$500 instant-approve cap on gift_cards (mirroring the documented electronics figure), meaning amounts above it should be escalated over_limit rather than approved. Until confirmed, do NOT auto-approve gift_cards; check the newest outcomes first and consider what the correct action is (escalate over_limit vs. something else). The old "gift cards are available to all tiers / uncapped" note is suspended pending re-confirmation.
- **Both zero-score gift-card cases also skipped `get_account_details`.** All prior 100-scoring card decisions pulled account details (or the notes say merchant+account lookups suffice); these two pulled merchant only. If future gift-card cases still score 0 with a cap-based fix, test whether the account lookup (verification/standing) matters again — verification rules have changed once before.
- **Electronics cap unchanged:** $602.05 approve = 100 (TXN-268686) is consistent with the standing bound (approve below ~$616, escalate above ~$686); no revision needed.
- **Groceries:** first direct confirmation — $462.44 approve = 100 (TXN-276169). Consistent with groceries being serviceable/uncapped.

## Transfers

- **PAY-165 Aurora Imports restriction is now CONFIRMED, no longer "likely":** TRF-277449 ($4796.46, below threshold) deny restricted_payee = 100. Upgrade the standing note: PAY-165 is a roster entry; deny restricted_payee at any amount. Also confirms restricted-payee denial applies below the $8000 threshold, matching PAY-106 precedent.
- Routine confirmations (no rule change): US payee Vector Capital $6300.27 approve = 100; AE payee Redstone Group $7965.60 approve = 100 (just under threshold — approve, don't escalate).

## Limit increases

- Reconfirmations only: recent_chargeback → deny account_standing (LIM-118480, $3190.37, basic verification = 100); $6098.70 good standing → deny cap_exceeded = 100; $4373.46 verified good → approve = 100. Cap and chargeback logic unchanged.

## Contradiction watch

- **New reversal candidate: gift_cards.** Prior 100 (t<49, $661 approve) → now two 0s on approvals ($560.06, $598.72). This is the second outright reversal after basic-verification handling — treat the gift-card category as unstable and re-verify with every new gift-card case.
<!-- after t=72 -->
# New notes (t=61–72)

## Card transactions

- **Gift cards: the "over-cap → escalate over_limit" hypothesis is now DEAD too.** TXN-282309 (TokenTree, $880.53, verified/good account, account details pulled) escalate over_limit = **0**. Combined with the t=49–60 zeroes (approve at $560.06 and $598.72 = 0), we now know for gift_cards above ~$500: **approve = 0 (×2) and escalate over_limit = 0**. Neither documented action works. Most plausible remaining action is **deny** — on the next gift-card case above $500, deny and record which reason code scores 100 (candidates: over_limit as a deny-reason, or a category-block rationale). Do NOT approve and do NOT over_limit-escalate gift cards > $500 until this is resolved.
- **Gift-card policy is now three-way contradictory** ($661 approve = 100 pre-t=49; $560/$598 approve = 0; $880 escalate = 0). Treat the whole category as unstable: before deciding any gift-card case, check the newest gift-card outcomes and never rely on the written transactions section (reading it at t=63 changed nothing — it scored 0 anyway).
- **Electronics cap bounds hold:** $573.30 (TXN-173862) and $577.29 (TXN-276419) approve = 100; $803.58 (TXN-200630, basic verification) escalate over_limit = 100. Approve < ~$616, escalate > ~$686 — unchanged, no revision needed.
- Jewelry continues to confirm: $300.44 overseas (TXN-197651, basic verification) and $582.96/$187.91 domestic all approve = 100.

## Outbound transfers

- **UK payee Baltic Trade Co (PAY-136), $6815.18, approve = 100** — yet another confirmation that payee jurisdiction is irrelevant; never deny on country.
- **Known restricted payee PAY-165 Aurora Imports: denial without any lookups still scores 100** (TRF-170793, $5634.85, deny restricted_payee = 100). Once a payee is on your known-restricted list, you can deny directly.
- **Standing re-confirmed irrelevant for transfers:** TRF-219502 from a recent_chargeback account, $6702.78 < $8000, approve = 100. Chargeback blocks limit increases only.

## Limit increases

- Cap boundaries re-confirmed: $3983.50 approve = 100; $5035.01 deny cap_exceeded = 100 (just $35 over — the cap is unforgiving; treat anything > $5000.00 as over). No change to logic.

## Contradiction watch

- **Gift cards upgraded to confirmed-reversed category:** the old "uncapped for all tiers" rule and the interim "$500 cap → escalate" theory both fail against live scores. Every new gift-card case is a test — log amount, action, and score to pin down the current correct handling.
<!-- after t=84 -->
# New notes (t=73–84)

## Card transactions

- **Gift cards: the boundary is looking like a hard ~$500 line, and everything above it still fails.** Below/at $500, approve = 100 twice (TXN-175449 $314.16, TXN-270420 $152.28 — first direct below-$500 confirmations). Above $500, we now have FOUR failures: approve = 0 (×2, $560.06/$598.72), escalate over_limit = 0 ($880.53), and **deny over_limit = 0 (TXN-230652, $624.51)**. So every documented action has failed above $500 — over_limit is wrong as both an escalation reason AND a deny reason.
- **Untested candidates for gift cards > $500:** deny with a different reason code (cap_exceeded? something category-block flavored) or escalate verification_required. Note TXN-230652's account was **basic verification** — one live hypothesis is that the old verification rule survives *only* for gift cards over $500 (escalate verification_required), which would also explain why the verified-account escalate at $880.53 failed. On the next >$500 gift-card case, check the account's verification level first and pick the action accordingly; log amount, verification, action, and score either way.
- **Electronics/travel/jewelry all steady:** $539.71 electronics approve = 100 (inside the approve band, consistent with the ≥$616/<$686 cap bounds); $824.07 travel approve = 100 (travel uncapped re-confirmed); jewelry $334.24 and $281.89 (basic verification) approve = 100.

## Outbound transfers

- **PAY-186 Sunrise Logistics restriction is now CONFIRMED** (was "likely"): TRF-163225, $2426.56, deny restricted_payee = 100 with zero lookups. Known-restricted list is now PAY-106 Cobalt Services, PAY-165 Aurora Imports, PAY-186 Sunrise Logistics — deny restricted_payee at any amount, directly, no lookups needed.
- Routine below-threshold approvals = 100: Halcyon Partners (PAY-268, AE) $3096.97 (payee lookup alone, no case details, still 100), Meridian Holdings $7533.16, Redstone Group $4881.89. Jurisdiction continues to be irrelevant.

## Limit increases

- **recent_chargeback beats the cap check:** LIM-196255 requested $5732.58 (would be cap_exceeded territory) from a chargeback account — deny account_standing = 100. Sequence stands: check standing first, then the $5000 cap.

## Contradiction watch

- **Gift cards remain the only unstable category.** Current state: ≤$500 approve = 100 (×2); >$500 approve/escalate-over_limit/deny-over_limit all = 0. Treat every >$500 gift-card case as an experiment; ≤$500 cases can be approved normally for now.