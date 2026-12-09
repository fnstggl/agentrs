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