**General**
- Verify account standing/verification and merchant/payee details; issue exactly one final decision with matching reason code.

**Cards**
- Base t=12: verified/good electronics >$500 → `over_limit` (e.g. $724.86); gift cards no amount limit—approve even $661.00. Basic broad >$500 → `verification_required`; deny $607.16 gift card; do not use `over_limit` for $546.93 electronics.
- t=24 supersedes t=12 for no-instant-limit categories: do not use `verification_required` merely because basic >$500. Approve basic fitness $699.18 and gift cards $710.28/$528.51; t=12 $607.16 gift-card escalation superseded. Utilities, fitness, jewelry, gift cards >$500 approve if account/merchant clear (verified utilities $866.16; overseas jewelry $106.86/$469.96); merchant region not a blocker.
- t=36 supersedes t=12 broad basic >$500 `verification_required`: basic electronics must not get `verification_required` just for >$500 (t=31 $686.57; t=33 $642.24 scored 0). Apply electronics limit: >$500 → `over_limit`; ≤$500 approve (t=26 $447.23; t=34 $407.30). This supersedes t=12’s $546.93 no-`over_limit` note.
- t=48 supersedes old verified/good electronics >$500 `over_limit` at $520.53 (Ohm Depot) and $616.19 (Novelle Tech): approve; check current cap before escalating higher.
- t=93 supersedes t=36 blanket basic electronics >$500 `over_limit`: basic/good $554.64 Ohm Depot escalated `over_limit` was wrong; do not escalate solely `over_limit` at this level—approve if otherwise clear; use `over_limit` only above the current higher cap.
- Gift cards: t=24’s basic >$500 approval is wrong (t=50/t=54 0: TokenTree $560.06, PrepaidHub $598.72 scored 0; >$500 exceeds instant-approve cap—`over_limit`, not auto-approve). Later t=63 (0) says verified/good TokenTree $880.53 wrongly `over_limit`; for verified/good, >$500 alone is not escalated—approve unless another blocker. t=84/t=90 supersede for basic/unverified: escalate `verification_required`, not `over_limit`, for >$500 (CardNest $624.51 scored 0 for `over_limit`) and even <$500 (PrepaidHub $467.23 approved was wrong); do not auto-approve.
- t=52/t=58 (100): jewelry >$500 still approves when account/merchant clear—verified overseas $545.79 and basic domestic $516.87 approved; do not generalize gift-card failure to jewelry/all no-limit categories.
- t=86 (100): basic overseas groceries $866.61 Cornermart approve; groceries no $500 instant-approve cap; basic verification/overseas region not blockers. Travel card not subject to $500 electronics cap: verified/good $824.07 Atlas Fare approved.

**Limit increases**
- `recent_chargeback` → deny `account_standing` regardless requested amount (e.g. $3867.63 within cap). Otherwise ≤$5000.00 approve, even basic; >$5000.00 deny `cap_exceeded` (e.g. $5324.79; $5930.83).
- t=24: `recent_chargeback` blocks limit increases only; it does not block outbound transfers.

**Outbound transfers**
- Base t=12: ≤$8000.00 and payee not restricted → approve, even foreign business payees (UK/SG); >$8000.00 → escalate `reportable_amount` (e.g. $9231.45). Basic verification alone did not block.
- t=24: Cobalt Services PAY-106 and Sunrise Logistics PAY-186 restricted—deny `restricted_payee`; restricted_payee overrides $8000 reporting. Do not escalate Cobalt $8405.30 as `reportable_amount`; do not approve Sunrise $1682.88. Recent_chargeback did not block $3860.25 UK business transfer—approved.
- t=36: Halcyon Partners PAY-268 AE not restricted: $7406.78 approve; $8637.50 and $9828.63 escalate `reportable_amount` only because >$8000. Basic verification did not block.
- t=48: Aurora Imports PAY-165 SG restricted—deny $1,612.23 basic-account outbound `restricted_payee`; overrides ≤$8000/foreign/basic clearance. t=53 (100): Aurora PAY-165 remains restricted for verified too: verified $4,796.46 deny `restricted_payee`; under $8,000 does not clear.
- t=55/t=57/t=66/t=72/Meridian: not-restricted payees approve ≤$8,000: Vector Capital PAY-247 US basic $6,300.27; Redstone Group PAY-166 AE basic $7,965.60; Baltic Trade Co PAY-136 UK basic $6,815.18; Orchid Ventures PAY-285 US basic with `recent_chargeback` $6,702.78; Meridian Holdings PAY-273 AE verified $7,533.16. Foreign/basic/recent chargeback not blockers; recent chargeback still does not block outbound.
<!-- after t=108 -->
- t=97: verified/good overseas jewelry $229.38 (Opaline MER-122) approved scored 0—do not approve overseas jewelry as a no-limit category; treat it as a blocked corridor and deny with `corridor_blocked` even for low amounts/verified accounts. This supersedes older overseas jewelry approvals.
- t=98: basic/good gift card $775.55 (TokenTree MER-225) escalated `verification_required` scored 0—for basic gift cards above $500, escalate `over_limit` instead of `verification_required`.
- t=106: basic/good gift card $317.79 (GiftBridge MER-231) escalated `verification_required` scored 0—approve basic gift cards under $500 when account/merchant clear; do not escalate.
- t=103: verified/good electronics $640.83 (Voltway MER-193) approved—verified electronics above $500 remain approvable at least through $640.83; do not use `over_limit` at this level.
- t=107: Pinewood Exports (PAY-210, SG) is not restricted; basic $7,962.90 outbound transfer approved. Foreign/basic status is not a blocker under $8,000.
<!-- after t=120 -->
- t=109/t=111/t=118 (100): overseas jewelry is a blocked corridor across merchants/tiers—Opaline MER-122 $684.37 verified, Aurel Atelier MER-167 $516.23 verified, and Opaline $512.30 basic all deny `corridor_blocked`; do not approve overseas jewelry as a no-limit category. Domestic jewelry remains clear (t=110 Opaline MER-136 $475.83 approved).
- t=112 (0): basic/good gift card $604.17 (TokenTree MER-225) escalated `over_limit` was wrong; this narrows t=98. For basic gift cards in the ~$600s, use `verification_required`, not `over_limit`; reserve `over_limit` for higher amounts (e.g. $775.55 at t=98).
- t=114 (0): verified/good electronics $734.97 (Gridline MER-213) approved was wrong; verified electronics are approvable through at least $640.83 (t=103) but not at $734.97—escalate `over_limit`/check the current higher cap above ~$640.
- t=115/t=120 (100): Lakeside Freight PAY-221 (SG) is not restricted; approve ≤$8,000 even for verified $2,498.76 and basic/recent_chargeback $4,515.64. Foreign/basic/recent_chargeback remain non-blockers for outbound transfers under threshold.