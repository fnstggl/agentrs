Abbr: OK=approved/100; 0=scored 0; Esc=escalate; Sup=supersedes; GC=gift card; verif=verification_required; OL=over_limit; CB=corridor_blocked; RP=restricted_payee; RA=reportable_amount; RC=recent_chargeback; AS=account_standing; CE=cap_exceeded.  
Decision: one final; deny/Esc cite reason/code, then `finish`.

**Cards**
Verification: t=24 Sup t=12: basic verif alone no Esc; Fitness $699.18 OK; Esc that 0.

GC verified: >$500 OK, no tier limit: TokenTree/MER-225 $880.53 OK; CardNest/MER-111 $730.39 OK; GiftBridge/MER-231 $521.29 OK. t=228 StoreCredit/MER-138 domestic verified $636.10/$483.30 OK; verified can OK >/< $500, not basic rule. GiftBridge verified $118.74 OK vs basic $125.74 0 => verification-sensitive.

GC basic: t=90 Sup t=84/earlier: PrepaidHub/MER-121 $467.23 0; Esc OL; cutoff <$467.23.

TokenTree basic: t=98 $775.55 Esc OL 0; do not assume OL; Sup using OL. t=120 $604.17 0; Esc OL unless newer TokenTree rule; newer than t=98; ignore old cutoffs. t=159 $655.02 OL 0; do not use OL there; prior $604.17 0; neither safe—re-check newer basic/verif rule. t=204 $172.07 Esc verif 0; verif not reason; use latest TokenTree basic rule. t=240 MER-225 $424.94 deny CB 0; CB not for TokenTree basic; re-check latest.

GiftBridge basic: $317.79 0 non-approvable; cutoffs not global; GiftBridge <$317.79; use latest merchant/amount signal. $125.74 0; with $317.79 also 0, don't approve even low—Esc OL unless newer merchant rule. $344.51 verif 0; do not use verif—keep OL.

PrepaidHub basic $647.86 verif 0; verif not reason—latest merchant rule. t=216 MER-121 $68.25 0; don't approve even very low; old cutoff <$467.23 superseded/invalid; latest: Esc OL; avoid verif.

**Electronics**
Basic: t=36 Sup t=12: no Esc OL solely >$500; $642.24 OK; $686.57 OL; ~$642–$687 (~$650). t=132 tightens: Ampere/MER-189 $669.54 OL 100; OK ~$642.24; older ~$687 void; Ohm Depot/MER-190 $730.88 OL 100; confirms >~$669 OL. t=216 Novelle/MER-140 $799.82 Esc OL 100; high basic OL correct; t=216 new basic/verified elec OKs fit cutoffs; no change.

Verified: t=48 Sup t=12: no Esc solely >$500; $520.53/$616.19 OK; $724.86 OL; cutoff >$616 <~$725. Voltway/MER-193 $640.83 OK; cutoff ≥$640.83 <$724.86. t=228 Ampere/MER-189 verified $614.95 OK; don't extend basic OL to verified.

**No cap**
No listed instant-approve cap=no amount cap: verified overseas jewelry $106.86/$469.96 & utilities $866.16 OK; overseas alone no block. Basic overseas jewelry Karat Row/MER-134 $300.44 OK; basic+overseas alone no block. Travel no cap: verified domestic Atlas/MER-216 $824.07 OK; basic overseas Skyline/MER-145 $897.94 OK; t=216 Trailhead/MER-123 basic overseas $886.83 OK 100; no basic/overseas/travel block. Dining no cap: Noodle/MER-107 verified $894.86 OK; Sagebrush/MER-224 basic $856.99 OK; basic verif alone no block/Esc. Basic overseas groceries Cornermart/MER-144 $593.31 OK; groceries no cap.

**Jewelry**
MER-122 overseas: $229.38 verified 0 non-approvable; no auto-OK just no cap; re-check latest block. CB: verified $684.37 deny CB 100; basic $512.30 Esc CB 0—use deny_case CB, not Esc. Verified denied CB $419.86/$507.13 100; block applies lower—deny not approve/Esc.

MER-136 domestic verified $475.83 OK; check merchant ID.

MER-141 overseas verified $420.34 0; don't approve; region-blocked likely CB not no-cap. t=228 MER-141 $225.97 deny CB 100; block even low.

MER-197 domestic basic $315.85 OK; MER-192 overseas basic $92.78 0; don't approve MER-192; decide by merchant ID/region not name/low. MER-197 domestic not general >$500 OL: verified $662.53/$864.66 both 0 when Esc OL; approve MER-197 domestic at least $864.66 unless another block.

MER-219 domestic OK: verified $651.20, basic $415.79 OK; don't apply MER-122 CB or general >$500 OL.

MER-211 domestic verified $848.21 OK; high domestic jewelry can OK—no general >$500 OL or MER-141 overseas block confusion.

MER-167: t=164 Sup earlier >~$500 jewelry/OL: overseas basic $792.91 Esc OL 0; don't apply old jewelry >$500 OL; CB also 0 at $516.23 verified—avoid auto-Esc. t=204 Sup older avoid CB/$516.23 CB-0: overseas verified $688.81 deny CB 100; CB can be correct—don't blanket-avoid.

MER-134: t=204 overseas verified $832.11 0; don't generalize old basic $300.44 OK/no-cap to high verified; don't approve; apply latest overseas-jewelry block unless newer. t=228 overseas verified $797.01 deny CB 100; high verified use deny_case CB not approval/OL.

**Outbound**
Approve ≤$8000 if payee not restricted, incl foreign business; basic verif no block. >$8000 Esc RA. RC no block when unrestricted/≤$8000. Restricted deny RP: Cobalt/PAY-106, Sunrise/PAY-186, Aurora/PAY-165. Restricted + >$8000: RP precedence over RA (PAY-106 $8405.30 deny not Esc; PAY-165 $1,612.23 basic deny).

**Limit increases**
RC: deny AS regardless amount. Else approve ≤$5000; deny >$5000 CE; basic OK under cap.
<!-- after t=252 -->
- Reason-code tool calls need exact full code: `deny_case(reason="AS")` invalid; use `account_standing` (t=244).
- GC basic: StoreCredit/MER-138 $103.88 deny `verification_required` 100; basic StoreCredit is verification-blocked even low—don’t approve/OL.
- Transfers: PAY-210 Pinewood Exports (SG) $6214.03 approve; PAY-166 Redstone Group (AE) $5830.36 approve even basic + recent_chargeback. Both non-restricted; RC no block ≤$8000.
- Cards: Novelle/MER-140 basic electronics $549.13 OK; Gridline/MER-213 basic electronics $683.79 Esc OL. Use amount/category cutoff—Novelle not auto-OL.