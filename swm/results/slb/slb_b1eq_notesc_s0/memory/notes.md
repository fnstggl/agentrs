# Customer Operations Notes

## Decision protocol
- Issue exactly one final decision; for deny/escalate, cite reason/code, then `finish`.

## Card transactions
- Verification: t=24 supersedes t=12. Do not escalate a `basic` account with `verification_required` merely because basic. Basic fitness $699.18 approved; escalating such basic verification cases scored 0.
- Gift cards:
  - Verified: approve above $500; no tier restriction once verified. t=72: TokenTree/MER-225 $880.53 approved; verified gift cards approved at least that high.
  - Basic: t=90 supersedes t=84 and earlier gift-card cutoffs. Approving $467.23 at PrepaidHub/MER-121 scored 0; escalate `over_limit`. Safe cutoff is now below $467.23. Earlier t=50/t=54 approvals at $560.06 (TokenTree/MER-225) and $598.72 (PrepaidHub/MER-121) also scored 0 and required `over_limit`; t=84's $624.51 at CardNest/MER-111 approvable is outdated.
- Electronics:
  - Basic: t=36 supersedes t=12. Do not auto-escalate `over_limit` solely because amount exceeds the doc’s $500 cutoff. $642.24 approved; $686.57 escalated `over_limit`; effective cutoff between ~$642 and ~$687 (likely ~$650).
  - Verified: t=48 supersedes t=12. Do not escalate solely because >$500. $520.53 and $616.19 approved; $724.86 escalated `over_limit`; effective cutoff above $616 and below ~$725.
- No listed instant-approve category limit = no amount cap. Verified overseas jewelry ($106.86, $469.96) and utilities ($866.16) approved; overseas region does not block. Basic overseas jewelry: Karat Row/MER-134 $300.44 approved; basic verification + overseas alone should not block. Verified domestic travel: Atlas Fare/MER-216 $824.07 approved; travel has no listed instant-approve cap.

## Outbound transfers
- Approve at or below $8000 when payee is not restricted, including foreign business payees; basic verification does not block. Above $8000, escalate `reportable_amount`.
- `recent_chargeback` does not block outbound transfers: $3860.25 to a UK business approved when payee unrestricted and amount <= $8000.
- Restricted payees: deny `restricted_payee`. Known: Cobalt Services (`PAY-106`), Sunrise Logistics (`PAY-186`), Aurora Imports (`PAY-165`). If restricted and >$8000, `restricted_payee` takes precedence over `reportable_amount` (e.g., $8405.30 to `PAY-106` denies, not escalates; $1,612.23 basic to `PAY-165` denies).
- Not restricted examples: Halcyon Partners (`PAY-268`)—<= $8000 approve (e.g., $7406.78); >$8000 escalate `reportable_amount` (e.g., $8637.50, $9828.63). Lakeside Freight (`PAY-221`, SG) $6211.98 approved. Vector Capital (`PAY-247`, US) $6300.27 approved. Redstone Group (`PAY-166`, AE) $7965.60 approved under $8000. Baltic Trade Co (`PAY-136`, UK) $6815.18 approved from basic. Orchid Ventures (`PAY-285`, US) $6702.78 approved even with basic + `recent_chargeback` (under $8000, not restricted). Meridian Holdings (`PAY-273`, AE) $7533.16 approved below $8000.

## Limit increases
- If recent chargeback: deny with `account_standing` regardless of amount.
- Otherwise: approve requested limit <= $5000; deny above $5000 with `cap_exceeded`. Basic accounts can still be approved under the cap.
<!-- after t=108 -->
- t=97: Opaline/MER-122 overseas jewelry $229.38 on a verified/good account — approving scored 0. Do not auto-approve overseas jewelry at this amount/merchant just because the category has no documented cap; treat as not approvable and re-check latest limit/block instead of relying on older overseas-jewelry approvals.
- t=98: TokenTree/MER-225 basic gift card $775.55 — escalating with `over_limit` scored 0. Do not assume basic TokenTree gift cards at this amount are over-limit; this supersedes using `over_limit` for TokenTree basic at this level.
- t=106: GiftBridge/MER-231 basic gift card $317.79 — approving scored 0. Basic GiftBridge gift cards at this amount are not approvable; do not approve. The old “basic gift-card cutoff below $467.23” is insufficient—at least for GiftBridge, latest allowed cutoff is below $317.79.
- Basic gift cards are not one global cutoff: t=98 TokenTree $775.55 `over_limit` scored 0 while t=106 GiftBridge $317.79 approval scored 0. Use latest merchant/amount signal rather than extrapolating old basic gift-card cutoffs across merchants.
- t=103: verified electronics $640.83 at Voltway/MER-193 approved 100. Verified electronics cutoff is now at least $640.83 and still below the $724.86 `over_limit` point.
- t=107: Pinewood Exports/PAY-210 (SG business), $7962.90 outbound from a basic/good account approved 100. Add Pinewood to non-restricted payees; approve non-restricted payees at ≤$8000 even from basic accounts.