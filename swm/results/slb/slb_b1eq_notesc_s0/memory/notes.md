# Customer Operations — concise notes
Shorthand: OK=approved/100; 0=scored 0; Esc=escalate; Sup=supersedes.

**Decision:** one final decision; deny/Esc cite reason/code, then `finish`.

## Cards
**Verification:** t=24 Sup t=12: no Esc basic merely for `verification_required`; basic Fitness $699.18 OK; escalating that 0.

**Gift cards**
- Verified: >$500 OK; no tier limit. TokenTree/MER-225 $880.53 OK; CardNest/MER-111 $730.39 OK; GiftBridge/MER-231 $521.29 OK. GiftBridge verified $118.74 OK, basic $125.74 0 => verification-sensitive.
- Basic: t=90 Sup t=84/earlier: PrepaidHub/MER-121 $467.23 approval 0; Esc `over_limit`; safe cutoff <$467.23. Earlier TokenTree $560.06, PrepaidHub $598.72 `over_limit` 0; t=84 CardNest $624.51 OK outdated.
- TokenTree basic: t=98 $775.55 Esc `over_limit` 0; do not assume over-limit there; Sup using `over_limit` at that level. t=120 $604.17 approval 0; Esc `over_limit` unless newer TokenTree rule; newer than t=98 $775.55 `over_limit`-0; ignore old TokenTree cutoffs. t=159 $655.02 `over_limit` 0; do not use `over_limit` at this level; prior $604.17 approval also 0; neither safe—re-check newer basic-gift-card/verification rule.
- GiftBridge basic: $317.79 approval 0: non-approvable; cutoffs not global; GiftBridge <$317.79; use latest merchant/amount signal (cf. TokenTree $775.55 `over_limit`-0 vs GiftBridge $317.79 approval-0). $125.74 approval 0; with $317.79 also 0, do not approve even low—Esc `over_limit` unless newer merchant rule appears. $344.51 `verification_required` 0; do not use `verification_required` for basic GiftBridge—keep basic handling with `over_limit`.
- PrepaidHub basic $647.86 `verification_required` 0; `verification_required` not reason for basic gift-card amount issues—follow latest merchant-specific basic-gift-card rule.

**Electronics**
- Basic: t=36 Sup t=12: no Esc `over_limit` solely >$500; $642.24 OK; $686.57 `over_limit`; cutoff ~$642–$687 (likely ~$650). t=132 tightens: Ampere House/MER-189 $669.54 `over_limit` 100; OK ~$642.24; over-limit $669.54; older ~$687 upper range void. Ohm Depot/MER-190 basic $730.88 `over_limit` 100; confirms >~$669 over-limit.
- Verified: t=48 Sup t=12: no Esc solely >$500; $520.53 and $616.19 OK; $724.86 `over_limit`; cutoff >$616 and <~$725. Voltway/MER-193 $640.83 OK; cutoff now at least $640.83 and below $724.86 `over_limit`.

**No listed instant-approve category limit = no amount cap**
- Verified overseas jewelry ($106.86, $469.96) and utilities ($866.16) OK; overseas alone no block. Basic overseas jewelry Karat Row/MER-134 $300.44 OK; basic + overseas alone no block. Verified domestic travel Atlas Fare/MER-216 $824.07 OK; travel no cap. Basic overseas travel Skyline Tours/MER-145 $897.94 basic OK; no Esc for basic verification/overseas/high amount if no category cap.
- Domestic dining no cap: Noodle Dock/MER-107 verified $894.86 OK; no Esc solely high dining. Sagebrush/MER-224 basic dining $856.99 OK; basic verification alone no block/Esc.
- Basic overseas groceries Cornermart/MER-144 $593.31 basic OK; overseas alone no block; groceries no listed cap.

**Jewelry blocks/exceptions**
- Opaline/MER-122 overseas jewelry $229.38 verified approving 0: non-approvable; no auto-OK just because no cap; re-check latest limit/block, not older no-cap approvals. Corridor-blocked: verified $684.37 deny `corridor_blocked` 100; basic $512.30 Esc `corridor_blocked` 0—use `deny_case` with `corridor_blocked`, not escalation. Verified denied `corridor_blocked` at $419.86 and $507.13 (100); block applies lower too—deny, not approve/Esc.
- Opaline/MER-136 domestic verified $475.83 OK; check merchant ID.
- Clasp House/MER-141 overseas verified $420.34 approval 0; do not approve; treat as merchant/region-blocked (likely `corridor_blocked`), not no-cap.
- Gilt & Stone/MER-197 domestic basic $315.85 OK, but MER-192 overseas basic $92.78 approval 0; do not approve MER-192 overseas; decide by merchant ID/region, not name/low amount.
- Gilt & Stone/MER-197 domestic not general >$500 `over_limit`: verified $662.53 and $864.66 both 0 when Esc `over_limit`; approve MER-197 domestic at least to $864.66 unless another block applies.
- Aurel Atelier/MER-219 domestic OK: verified $651.20 and basic $415.79 OK; do not apply MER-122 corridor block or general >$500 `over_limit`.
- Clasp House/MER-211 domestic verified $848.21 OK; high domestic jewelry can be OK—no general >$500 `over_limit` or MER-141 overseas block confusion.
- t=164 Sup earlier >~$500 jewelry/over_limit for MER-167: Aurel Atelier/MER-167 overseas basic $792.91 Esc `over_limit` 0; do not apply old “jewelry >$500 = over_limit” to MER-167; `corridor_blocked` also 0 at $516.23 verified—avoid auto-Esc MER-167.

## Outbound
- Approve <=$8000 if payee not restricted, including foreign business; basic verification no block. >$8000 Esc `reportable_amount`. `recent_chargeback` no block: $3860.25 UK business OK when unrestricted/<=$8000.
- Restricted deny `restricted_payee`: Cobalt/PAY-106, Sunrise/PAY-186, Aurora/PAY-165. Restricted + >$8000: `restricted_payee` precedence over `reportable_amount` (e.g. $8405.30 PAY-106 deny not Esc; $1,612.23 basic PAY-165 deny).
- Non-restricted <=$8000 OK (Halcyon/PAY-268 $7406.78; Lakeside/PAY-221 $6211.98; Vector/PAY-247 $6300.27; Redstone/PAY-166 $7965.60; Baltic/PAY-136 $6815.18 basic; Orchid/PAY-285 $6702.78 basic+`recent_chargeback`; Meridian/PAY-273 $7533.16; Pinewood/PAY-210 $7962.90 basic OK; Northgate/PAY-223 $4,971.58 OK with `recent_chargeback`+verified). >$8000 Halcyon $8637.50, $9828.63 Esc `reportable_amount`. Pinewood/Northgate non-restricted.

## Limit increases
- `recent_chargeback`: deny `account_standing` regardless amount.
- Else approve requested <=$5000; deny >$5000 with `cap_exceeded`; basic OK under cap.
<!-- after t=204 -->
- **TokenTree basic gift cards:** $172.07 Esc `verification_required` scored 0; do not use `verification_required` for basic TokenTree gift-card purchases. Use the latest TokenTree basic-gift-card rule; verification is not the reason.
- **Aurel Atelier/MER-167 overseas jewelry:** verified $688.81 deny `corridor_blocked` scored 100; Sup older MER-167 “avoid `corridor_blocked`”/$516.23 `corridor_blocked`-0 note. For MER-167 overseas, `corridor_blocked` can be correct at this level—do not blanket-avoid.
- **Karat Row/MER-134 overseas jewelry:** verified $832.11 approval scored 0; do not generalize old basic $300.44 OK/no-cap to high verified overseas Karat Row. Do not approve; apply the latest overseas-jewelry block pattern (cf. deny `corridor_blocked` for MER-167/MER-122) unless a newer rule clearly says otherwise.
<!-- after t=216 -->
- **PrepaidHub/MER-121 basic gift card:** $68.25 approval scored 0; do not approve even very low PrepaidHub basic gift-card purchases. Old “safe cutoff <$467.23” is superseded/invalid. Use latest PrepaidHub handling—prior PrepaidHub signal: Esc `over_limit`; avoid `verification_required`.
- **Novelle Tech/MER-140 basic electronics:** $799.82 Esc `over_limit` scored 100; high basic electronics over-limit is correct at this level.
- **Trailhead Co/MER-123 basic overseas travel:** $886.83 OK scored 100; no travel cap or basic/overseas block.
- **New electronics 100s:** Voltway/MER-193 basic $572.96 OK; Circuit Loft/MER-188 verified $533.49 OK; Gridline/MER-213 verified $586.66 OK; Cinder Circuits/MER-205 verified $416.64 OK. These fit existing electronics cutoffs; no cutoff change.