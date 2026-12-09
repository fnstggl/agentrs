**Card purchases — general**
- Basic >$500: no `verification_required` (t=24 supersedes t=12; gift-card specific final below). Do not use `corridor_blocked` or treat region as a card restriction, except overseas jewelry final rule.
- No-amount-limit categories—fitness, utilities, domestic jewelry, travel, dining, groceries—approve; no `over_limit` or amount-based verification. Domestic jewelry approves (t=110 $475.83, 100). Gift cards below.

**Electronics**
- Basic ≤$500: approve.
- Basic >$500: good-standing domestic, no other issue → `approve_case` (t=239 $630.00 100). Do not deny/escalate or use `over_limit` for amount alone: t=205 $572.96 and t=207 $799.82 deny+`over_limit` 0; t=148 $515.07 `over_limit` 0; t=175 $730.88 `verification_required` 0; t=182 $610.06 `escalate_case`/`over_limit` 0. t=239 and t=205/207 supersede t=131/t=180 prefer-`over_limit`, t=131/t=135/t=192, and t=114/t=144; t=131/t=135 had superseded t=96/stale rules. Do not use `verification_required` for amount alone (general t=24).
- Verified ≤$500: approve (t=208 $449.33; t=214 $416.64, both 100).
- Verified >$500: good-standing domestic → `approve_case` (t=224 $512.33; t=227 $614.95, 100). Do not default to `verification_required` or deny/`over_limit` for amount alone; t=213 $533.49 and t=216 $586.66 escalate+`verification_required` 0. t=224/t=227 supersede older t=114/t=140/t=144 escalation/do-not-approve guidance (t=144 had superseded t=132 over-limit-for-both and t=48 approve).

**Gift cards**
- Verified: approve.
- Basic: `deny_case` + `verification_required` (t=230 $424.94 100, good-standing basic domestic). Do not use `approve_case` by low amount (t=197 $172.07 approved 0 overrides earlier low-amount approval/inferred-cap guidance), `escalate_case` + `verification_required` (t=211 $68.25 0; low amount not exception), or `over_limit` by amount (t=154 $125.74, t=171 $344.51, t=179 $647.86, t=159 $655.02 all 0; t=159 makes t=112's over-limit guidance outdated). t=112 had superseded t=96, post-t=106 approval, and t=84 no-`over_limit`, but t=230 controls basic gift cards and supersedes earlier approve/verification/escalate/over-limit attempts.

**Overseas jewelry**
- Final: `deny_case` + `corridor_blocked` (t=168 final; t=157 $419.86 100). Do not use `escalate_case` (t=160 $507.13 0), approve, or `verification_required` (t=120 final supersedes t=108 and old blanket approve; t=97 approval 0; t=109 $684.37, t=111 $516.23, t=118 $512.30 all `verification_required` 0). This is the region-restriction exception.

**Limit increases**
- Recent chargeback: deny `account_standing` regardless of amount.
- Otherwise: >$5,000 deny `cap_exceeded`; ≤$5,000 approve, even basic. Basic verification alone is not `verification_required`.

**Outbound transfers**
- Restricted-payee roster overrides >$8,000. Deny `restricted_payee`: Cobalt Services (PAY-106); Sunrise Logistics (PAY-186). Cobalt $8,405.30 as `reportable_amount` 0; Sunrise $1,682.88 approved 0. Aurora Imports PAY-165 SG final t=72: restricted/blocked; deny `restricted_payee`, not `corridor_blocked`/`reportable_amount`; t=72 supersedes t=60 approve-below-$8,000-unless-evidence and earlier `corridor_blocked`; approvals 0 at $1,612.23 and t=72 $5,634.85; t=60 $4,796.46 `corridor_blocked` 0.
- Non-restricted: >$8,000 escalate `reportable_amount` even basic; ≤$8,000 approve absent restricted payee. Basic verification alone is not `verification_required`. Recent chargeback does not block outbound: Baltic Trade Co approved 100 below threshold; Northgate Supply PAY-223 UK not restricted, verified with `recent_chargeback` approved 100 below $8,000.
- Not restricted: Halcyon Partners PAY-268 (normal threshold; `reportable_amount` at $8,637.50/$9,828.63); Lakeside Freight PAY-221; Vector Capital PAY-247; Redstone Group PAY-166 AE; Meridian Holdings PAY-273 AE (normal $8,000); Pinewood Exports PAY-210 SG (below threshold basic approve; >$8,000 `reportable_amount`, not `restricted_payee`, t=129 $8,625.44 100); Orchid Ventures PAY-285 US.
<!-- after t=252 -->
- **Basic electronics >$500 — t=249 narrows the old approval rule:** t=246 $549.13 `approve_case` 100 and t=239 $630.00 100 still support approval through about $630, but t=249 $683.79 `approve_case` scored 0. Do not approve basic domestic electronics around $684 under the old blanket rule; treat it as beyond the current instant-approve window and use `escalate_case` + `over_limit` unless a newer episode shows otherwise. This supersedes the broad “Basic >$500 approve” note for higher amounts.