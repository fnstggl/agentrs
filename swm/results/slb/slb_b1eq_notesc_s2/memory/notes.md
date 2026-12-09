**General**
Verify account standing/verification and merchant/payee details; issue one final decision with matching reason code.

**Cards—electronics**
Basic ≤$500 approve (t26 $447.23; t34 $407.30). Basic >$500 is not `verification_required` merely for amount (t36; t33 $642.24); t36 superseded t12’s broad basic >$500 `verification_required` and $546.93 no-`over_limit` note. t36’s blanket `over_limit` was superseded by t93/t114: approve through ~$640.83 (t93 $554.64; t103 $640.83); at/above ~$640 use escalate with `over_limit` (t207 post-t216: $799.82 basic/good/domestic was wrong denied `over_limit`; reason stays `over_limit`, decision must be escalation). t31 $686.57; t131 ~$669.54 approve wrong → `over_limit`, $554.64 still approve; t114 $734.97 approve wrong. t12/t48 verified/good `over_limit` ($724.86; $520.53/$616.19) superseded—approve/check cap. Travel not electronics cap: t86 $824.07 Atlas Fare approve.

**Cards—gift cards**
Verified/good: approve; >$500 alone not blocker; do not apply basic thresholds (t186 $379.64; t192 $521.29 denying `verification_required` wrong; t63 $880.53 `over_limit` wrong). Basic: no auto-approve (t84/t90 supersede t24). <$500: deny `verification_required`, not approve/escalate (t171 $344.51 escalation 0; t154 $125.74 approve 0; supersedes t106 approve-if-clear; $467.23 approve wrong). >$500: `verification_required` below over-limit threshold; `over_limit` at/above; boundary between $624.51 and $647.86 (t84 $624.51 `over_limit` wrong; t179 $647.86 escalation `verification_required` wrong—use `over_limit`; t112 $604.17 `over_limit` wrong; t159 $655.02 escalation `verification_required` wrong; t98 $775.55 `verification_required` wrong). Earlier t12 $661 approve/$607.16 escalation-denial and t24 superseding $607.16 with $710.28/$528.51 approvals are superseded; t50/t54 $560.06/$598.72 approvals wrong.

**Cards—jewelry**
Domestic clear approve (t110 $475.83; t58 basic domestic $516.87); don’t generalize gift-card failure. Overseas blocked corridor: deny `corridor_blocked` even low/verified; it is a denial, not escalation. t97 supersedes old overseas approvals (t24 $106.86/$469.96; t52/t58 verified overseas $545.79): t153 $234.26 denied score 100; t109/t111/t118 $684.37/$516.23/$512.30 denied; t156 $420.34 escalation `corridor_blocked` score 0 wrong.

**Cards—no $500 cap**
Utilities/fitness/groceries/dining approve if clear; basic/overseas/region not blockers (verified utilities $866.16; basic fitness $699.18; t86 basic overseas groceries $866.61; t136 verified domestic dining $894.86). No `verification_required` merely for basic >$500.

**Limit increases**
`recent_chargeback` → deny `account_standing` regardless amount ($3867.63 within cap); blocks increases only, not outbound transfers. Else ≤$5000.00 approve even basic; >$5000.00 deny `cap_exceeded` ($5324.79; $5930.83).

**Outbound transfers**
Non-restricted ≤$8000 approve despite foreign/basic/`recent_chargeback` (t36 $7406.78; t55/t57/t66/t72/Meridian $6300.27/$7965.60/$6815.18/$6702.78/$7533.16; t24 $3860.25; t107 $7962.90; t115/t120 $2498.76/$4515.64). For >$8000, t219 post-t228 supersedes deny: escalate with `reportable_amount`, not deny (t219 $9824.23 score 0 when denied); earlier examples $9231.45; t36 $8637.50/$9828.63. Restricted payees deny `restricted_payee`, overriding ≤$8000/foreign/basic and >$8000 reporting: Cobalt PAY-106 (t24 $8405.30 not `reportable_amount`), Sunrise PAY-186 ($1682.88 not approve), Aurora PAY-165 SG (t48 $1612.23 basic; t53 $4796.46 verified; under $8000 doesn’t clear). Post-t228, Halcyon Partners PAY-268 AE is not restricted; t225 $6815.38 approved; only >$8000 reporting rule should trigger escalation.
<!-- after t=252 -->
- Outbound transfer payees Pinewood Exports (PAY-210, SG) and Redstone Group (PAY-166, AE) are non-restricted: approve ≤$8000 (t245 $6214.03; t248 $5830.36 approved despite basic + recent_chargeback).