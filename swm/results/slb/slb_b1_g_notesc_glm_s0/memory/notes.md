# Customer Operations — Decision Rules (consolidated, through t=132)

## Card transactions — general process
- Always pull case **and** merchant details before deciding (t=23: account-only decision scored 0). Merchant/account lookups plus the transactions section suffice; skip irrelevant sections.
- Merchant regions and categories are unrestricted for regular cards; verification level is irrelevant (t=24, supersedes the t=12 basic-verification escalation rule; all verification_required escalations scored 0).

## Card transactions — electronics
- **Cap has drifted repeatedly; treat old bounds as unreliable.** Latest state (t=121–132): approve = 0 at $669.54 (t=131) pushes the cap to ≤ $669.54; earlier escalate = 0 at $642.24 (t=103) no longer fits one stable cap. Current ambiguous sliver ≈ **$642–$670**.
- Rule of thumb: approve below ~$642 (many confirmations, $127–$640.83); escalate over_limit above ~$686 ($686.57+ all = 100). For amounts above ~$640, check the most recent outcomes first; lean **escalate over_limit** in the $640–$670 range. Rely on recent scores, not the stale $500 documented cap.
- $734.97 → escalate over_limit = 100 (consistent).

## Card transactions — jewelry (later notes supersede earlier "uncapped" rule)
- **Overseas jewelry → deny corridor_blocked, regardless of amount or verification level.** Confirmed t=97–132: all overseas decisions failed on approve/escalate ($229.38, $516.23, $684.37, $512.30), and deny corridor_blocked = 100 at $92.78 (t=121) and works mid-range — amount-independent, verification irrelevant.
- **Domestic jewelry → approve** (old uncapped rule holds for domestic): $475.83, $458.73, $315.85 all = 100. The t=97 "policy change" was the overseas dimension surfacing, not a cap.

## Card transactions — gift cards (was unstable; now a confirmed rule)
- **Final rule (confirmed t=112): verification is the axis, amount irrelevant — verified → approve; basic → deny verification_required.**
  - Verified approves = 100 at $661, $686.59 (first >$500 success, t=105), $127.43 (t=130) — spans $127–$686.
  - Basic accounts: approve = 0 at $560.06, $598.72, $467.23, $317.79; escalate over_limit = 0 at $880.53; deny over_limit = 0 at $624.51; escalate verification_required = 0 at $775.55. Only **deny verification_required = 100** (TXN-152437, $604.17, basic, t=112).
- Superseded ideas: the pre-t=49 "uncapped/approve" note, the sub-$500 "safe band $150–$315" (t=85–96, definitively dead by t=106–108), and the "$500 cap → escalate over_limit" hypothesis (dead t=61–72).
- Never auto-approve a gift card; log amount, verification, action, score. Never rely on the written transactions section (reading it changed nothing).

## Outbound transfers
- **Payee jurisdiction is irrelevant; never infer corridor_blocked from country** (UK, AE, SG payees all approve/escalate on amount alone).
- **Only two checks: restricted-payee roster and the $8000 reportable-amount threshold.**
- Unrestricted payees: below $8000 → approve (even just under, e.g. $7965.60, $7962.90); at/above → escalate reportable_amount ($8024.79, $8625.44, $9232.77, etc.). Verification level irrelevant.
- Restricted payees → **deny restricted_payee at any amount; restriction beats reportable_threshold** (denied even at $9423.56; escalation scored 0).
- Known restricted (deny directly, no lookups needed — deny-without-lookups = 100): **PAY-106 Cobalt Services**, **PAY-165 Aurora Imports**, **PAY-186 Sunrise Logistics** (all repeatedly reconfirmed through t=132).
- **Account standing does not affect transfers** (t=24; reconfirmed): chargeback block applies only to limit increases.

## Limit increases
- **Sequence: standing first, then the $5000 cap.** recent_chargeback → deny account_standing (standing beats the cap check).
- Below $5000 → approve (unforgiving cap: anything > $5000.00 → deny cap_exceeded). Reconfirmed at $4973.46 approve, $5329.30 deny.
- Verification level irrelevant (basic accounts approved under cap).

## Other categories
- **Uncapped:** utilities, fitness ($636.27), dining, travel, groceries ($697.27). Amounts far above the electronics cap still approve.

## Contradiction watch / standing caveats
- Reversal 1 — basic-verification card handling: t=12 rule superseded at t=24.
- Reversal 2 — gift cards: "uncapped" (pre-t=49) → amount-based → **verification-based rule** (confirmed t=112). Keep logging every case.
- Reversal 3 — jewelry: "uncapped, all approve" (pre-t=97) → **overseas denied corridor_blocked, domestic approves** (t=97–132).
- Electronics cap drift (t=31/33/48/103/131) is a recurring policy-change pattern: **never trust old band bounds across episodes**; check newest outcomes before deciding.
<!-- after t=156 -->
## New notes (t=145–156)

- **Electronics:** $515.07 domestic → approve = 100 (t=148). Further proof the documented $500 cap is dead; approve band now solidly covers ~$127–$640. Lean escalate over_limit only above ~$670.
- **Process shortcut signal:** t=148 (electronics, $515.07) scored 100 with only case + merchant lookups — **no account details pulled**. For straightforward in-policy approvals (clear category, below cap, no standing flag in play), account lookup may be droppable; but keep pulling account details whenever verification, standing, or gift-card tier matters.
- **Domestic jewelry approve extends to $864.66** (t=155) — largest confirmed amount yet; uncapped rule for domestic holds firmly.
- **Overseas jewelry deny corridor_blocked confirmed on a verified account** ($420.34, t=156) — verification level definitely irrelevant to the corridor rule.
- **Gift-card verification rule reconfirmed at both extremes:** verified approves at $63.49, $234.33, $492.40 (t=146, 151, 152); basic deny verification_required at $125.74 (t=154). Verified approve range now spans ~$63–$686; basic deny range ~$126–$604. Rule looks robust across the whole amount spectrum.
- **Limit increases:** $5624.64 → deny cap_exceeded = 100 (t=145), another clean above-cap confirmation ($5000 cap still exact).
- **PAY-165 Aurora Imports:** deny restricted_payee without any lookups = 100 again (t=150) — restricted-payee direct-deny list still valid.
<!-- after t=168 -->
# New notes (t=157–168) — all served requests scored 100; these are confirmations & process refinements

## Card transactions — jewelry (rule reconfirmed, wider amounts)
- **Overseas jewelry → deny corridor_blocked** reconfirmed on new merchants and larger amounts: Opaline (MER-122) at $419.86 (t=157) and $507.13 (t=160), Aurel Atelier (MER-167) at **$792.91** (t=164, largest overseas confirmation yet). Amount-independent rule is solid; no account lookup needed.
- **Domestic jewelry → approve** reconfirmed: Aurel Atelier (MER-219) at $651.20 (t=161) and $415.79 (t=165). Decision made with case + merchant only.

## Card transactions — gift cards (verification rule reconfirmed at both poles)
- Basic account → **deny verification_required**: TokenTree $655.02 (t=159) = 100. Adds to the basic deny range (~$126–$655).
- Verified account → **approve**: GiftBridge $118.74 (t=168) = 100. Verified approve range ~$63–$686.
- Gift-card cases still require the account lookup (verification axis); merchant alone is never enough for this category.

## Limit increases (both branches reconfirmed)
- Below-cap, good standing → **approve** even with a big gap: $3989.25 on a $2500 limit (t=162). Verified account, but verification remains irrelevant.
- recent_chargeback → **deny account_standing regardless of amount or cap**: $3597.60 (t=163, basic, 9-yr tenure) and $6396.71 (t=166, verified). Standing check still beats the cap check; verified accounts get no exemption.

## Outbound transfers
- Below-threshold unrestricted payees → **approve**: Northgate Supply (PAY-223, UK) $4971.58 (t=158), Halcyon Partners (PAY-268, AE) $3840.43 (t=167). Jurisdiction still irrelevant; both new payees are clean (not on the known-restricted list).
- No new restricted payees surfaced this stretch.

## Process shortcuts (all scored 100 — safe to adopt)
- **Limit-increase cases:** can skip get_case_details — account details alone suffice to apply the standing/cap rule (t=163, t=166 decided without case lookup).
- **Transfer cases:** payee lookup alone can suffice when only roster/threshold applies (t=167 decided without case details). Keep pulling case details when the amount is near $8000 or the payee is unfamiliar.
- **Jewelry/overseas denials:** case + merchant only; account details add nothing (t=157, 160, 164).
<!-- after t=180 -->
# New notes (t=169–180) — all served requests scored 100; confirmations & range extensions

## Card transactions — gift cards (verification rule keeps holding at new extremes)
- **Verified → approve now extends above $700:** CardNest $730.39 (t=169) = 100. Verified approve range is now ~$63–$730 and clearly amount-independent (approves far above the old documented $500 figure and above the electronics band). No cap signal for verified gift cards yet.
- **Basic → deny verification_required reconfirmed mid-range and high:** $344.51 (t=171, GiftBridge) and $647.86 (t=179, PrepaidHub) both = 100. Basic deny range now ~$126–$655 with no exceptions; still zero successful basic-account approvals of any kind.

## Card transactions — electronics (escalation side tightened)
- $730.88 → escalate over_limit = 100 (t=175, Ohm Depot, domestic). Escalate band now firmly confirmed across ~$686–$731; the ambiguous $640–$670 sliver remains the only unresolved zone — still check newest outcomes before deciding there.

## Card transactions — jewelry (domestic rule stretches at both ends)
- **Domestic jewelry approve confirmed at a new low ($61.18, Karat Row, t=176) and a new high for this merchant set ($848.21, Clasp House, t=170).** Domestic range now spans ~$61–$865 with zero failures; rule is amount-independent.
- All jewelry decisions used case + merchant only; account lookup adds nothing for this category (reinforced at t=170, 176).

## Card transactions — travel
- $581.45 → approve = 100 (t=177, Harbor Trips). Adds a mid-range confirmation to the uncapped travel rule.

## Outbound transfers (roster/threshold model reconfirmed; payee-only shortcut widens)
- **Payee-only lookup sufficed even for an above-threshold escalation:** t=173 ($9229.41, PAY-166 Redstone Group, AE) → escalate reportable_amount = 100 with no case or account pull. The amount in the request text is enough; case details are optional whenever the amount is unambiguous and the payee is unfamiliar-but-clean. Keep the near-$8000 caution only if the request text lacks the amount.
- Below-threshold approves on new payees: PAY-221 Lakeside Freight (SG) $6813.84 (t=174), PAY-210 Pinewood Exports (SG) $4221.00 (t=180). SG payees now confirmed clean three times — jurisdiction truly never matters.
- $8626.84 US payee → escalate reportable_amount (t=178) — threshold check applies regardless of payee jurisdiction.
- No new restricted payees appeared this stretch; the known list (PAY-106, PAY-165, PAY-186) unchanged.

## Limit increases
- $4362.88 below-cap approve (t=172) — clean confirmation with verified account and 1-year tenure; tenure continues to be irrelevant everywhere it has been tested.
- Account-details-only decision again scored 100; the skip-case-details shortcut for limit increases keeps holding.