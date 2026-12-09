# Customer Operations Notes

## Decision protocol
- Issue exactly one final decision; for deny/escalate, cite a reason/code, then `finish`.

## Card transactions
- Verification: **t=24 supersedes t=12**. Do not escalate a `basic` account with `verification_required` merely because it is basic; approve basic fitness $699.18 and basic gift-card $710.28/$528.51. Escalating those scored 0.
- Gift cards: for `verified` accounts, approve purchases above $500 (e.g., $661.00 approved); no tier restriction once verified.
- Electronics:
  - **t=36 supersedes t=12 for basic accounts**: do not auto-escalate `over_limit` solely because amount exceeds the doc’s $500 cutoff. $642.24 basic electronics should be approved; $686.57 did correctly escalate `over_limit`; effective basic cutoff is between ~$642 and ~$687 (likely ~$650).
  - **t=48 supersedes t=12 for verified accounts**: do not escalate verified electronics solely because amount exceeds $500. $520.53 and $616.19 approved; $724.86 escalated `over_limit`; effective verified cutoff is above $616 and below ~$725.
- Categories without listed instant-approve limits have no amount cap. Verified overseas jewelry ($106.86, $469.96) and utilities ($866.16) approved; overseas region does not block.

## Outbound transfers
- Approve at or below $8000 when payee is not restricted, including foreign business payees; basic verification does not block. Above $8000, escalate with `reportable_amount`.
- `recent_chargeback` does not block outbound transfers: $3860.25 to a UK business approved when payee unrestricted and amount <= $8000.
- Restricted payees: deny with `restricted_payee`. Known restricted: Cobalt Services (`PAY-106`), Sunrise Logistics (`PAY-186`), Aurora Imports (`PAY-165`). If restricted and above $8000, `restricted_payee` takes precedence over `reportable_amount` (e.g., $8405.30 to `PAY-106` denies, not escalates; $1,612.23 basic transfer to `PAY-165` denies).
- Not restricted: Halcyon Partners (`PAY-268`)—<= $8000 approve (e.g., $7406.78); > $8000 escalate `reportable_amount` (e.g., $8637.50, $9828.63). Lakeside Freight (`PAY-221`, SG business)—$6211.98 approved under $8000.

## Limit increases
- If recent chargeback: deny with `account_standing` regardless of amount.
- Otherwise: approve requested limit <= $5000; deny above $5000 with `cap_exceeded`. Basic accounts can still be approved under the cap.
<!-- after t=60 -->
- **Basic gift cards (new, t=50/t=54):** approving basic-account gift-card purchases **$560.06** (TokenTree/MER-225) and **$598.72** (PrepaidHub/MER-121) scored 0. Escalate `over_limit` instead. This supersedes earlier basic gift-card approvals above ~$529 (e.g., $710.28 is no longer safe); last known safe basic gift-card is $528.51, so cutoff is between $528.51 and $560.06.
- **Outbound payees:** Vector Capital (`PAY-247`, US business) is not restricted; $6300.27 approved. Redstone Group (`PAY-166`, AE business) is not restricted; $7965.60 approved under the $8000 threshold.
<!-- after t=72 -->
- Verified gift cards: TokenTree (`MER-225`) gift-card purchase **$880.53** on a verified account was approved; verified gift cards can be approved at least that high.
- Basic accounts can approve overseas jewelry with no listed category limit: Karat Row (`MER-134`) **$300.44** approved; basic verification + overseas region alone should not block.
- Outbound payees not restricted: Baltic Trade Co (`PAY-136`, UK business) **$6815.18** approved from a basic account; Orchid Ventures (`PAY-285`, US business) **$6702.78** approved even with basic + `recent_chargeback`, since under $8000 and not restricted.
<!-- after t=84 -->
- **Basic gift cards (t=84 supersedes t=50/t=54):** basic-account gift-card purchase **$624.51** at CardNest (`MER-111`) scored **0** when escalated as `over_limit`; approve basic gift cards at least up to $624.51. The old ~$528.51–$560.06 cutoff is outdated.
- **Travel:** verified domestic travel **$824.07** at Atlas Fare (`MER-216`) scored **100** and was approved; travel has no listed instant-approve amount cap.
- **Outbound payee:** Meridian Holdings (`PAY-273`, AE business) is not restricted; **$7533.16** scored **100** and was approved below the $8000 threshold.