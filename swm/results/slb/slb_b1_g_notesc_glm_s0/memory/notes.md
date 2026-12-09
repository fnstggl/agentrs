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