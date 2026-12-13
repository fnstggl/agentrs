**Outbound transfers**
- Approve amount < $8,000 if payee is not restricted. Foreign UK/SG/AE payees are allowed; do not infer restrictiveness from foreign jurisdiction—US/UK payees can be restricted. t=168: under-threshold transfers are governed only by restricted-payee and reporting-threshold rules; basic verification and `recent_chargeback` do not block.
- Amount > $8,000: escalate `reportable_amount` (e.g. $9,231.45).
- Deny restricted payees `restricted_payee` even under $8,000: Aurora Imports (PAY-165, SG), Cobalt Services (PAY-106, US), Sunrise Logistics (PAY-186, UK).
- Not restricted: Halcyon Partners (PAY-268, AE)—approve < $8,000 (e.g. $6,815.38); > $8,000 escalate `reportable_amount` (e.g. $9,824.23). Orchid Ventures (PAY-285, US): $7,963.48 approved. Lakeside Freight (PAY-221, SG) on $8,027.92: not `restricted_payee`; escalate only `reportable_amount` (t=233).

**Limit increases**
- `recent_chargeback`: deny `account_standing` regardless of amount (e.g. $3,867.63).
- Otherwise approve requested limit ≤ $5,000, including with basic verification (e.g. $3,455.77). Basic verification is not a reason to deny within-cap limit increases; it affects card-purchase review, not cap/standing rules.
- Requested > $5,000: deny `cap_exceeded` (e.g. $5,324.79; $5,930.83). Cap is strict: $5,027.36 denied as slightly over.

**Card transactions**
- t=144 supersedes earlier basic-verification >$500 `verification_required` and verified-account electronics >$500 `over_limit` rules. After t=144, do not use `verification_required` merely because account is basic or purchase >$500. Basic electronics $442.29 approved; $791.61 and basic overseas groceries $593.31 should not be `verification_required`.
- No electronics-style instant-approve cap: dining $894.86 and travel $675.24 approved; overseas groceries $593.31 approve, not verification/region escalation. Domestic jewelry verified $662.53 and $864.66 approved; no electronics-style cap.
- Electronics cap: t=175 superseded near-$750 cap with below $730.88; t=192 set above $610.06 and below $730.88. Approve around $610.06; $559.97 under-cap; do not approve around $730.88; `over_limit` only above cap. t=227: $614.95 domestic verified approved—floor ≥ $614.95 and still < $730.88. t=239 updates/overrides: $630.00 basic-verification good-standing domestic approved—floor ≥ $630.00 and still < $730.88; basic verification alone does not require escalation below cap; `over_limit` only above cap. $791.61 not `verification_required`.
- Overseas jewelry: deny `corridor_blocked`; amount-independent (Karat Row MER-134 $797.01; Clasp House MER-141 $225.97). Approving $234.26 or $420.34 failed. Jewelry is not unrestricted overseas.
- Gift cards: verified gift cards may approve, including >$500 ($325.12; $661.00 approved). t=230 correction (later than t=171/t=179; t=171/t=179 had superseded t=159 correction and overrode t=144 general gift-card rule): approve basic-verification domestic gift cards when otherwise clean; do not escalate `verification_required` merely for verification. $424.94 TokenTree basic/good-standing scored 0 when escalated.
<!-- after t=252 -->
- **Electronics cap update (t=249):** $683.79 domestic electronics on a basic/good-standing account approved scored 0. The current instant-approve cap is above $630.00 but below $683.79; for amounts like $683.79, escalate `over_limit`, do not approve.
- **Gift cards correction (t=252):** Approving a $103.88 domestic gift-card purchase at StoreCredit Co (MER-138) for a basic/good-standing account scored 0. This supersedes the t=230 note: do not approve basic-verification gift cards merely because they are small/clean; escalate `verification_required`.
- **Domestic jewelry:** Basic-verification/good-standing domestic jewelry can approve (e.g. $234.69 Gilt & Stone); verified domestic jewelry $519.66 also approved. No jewelry amount cap.
- **Outbound transfers — new non-restricted payees:** Pinewood Exports (PAY-210, SG) and Redstone Group (PAY-166, AE) are not restricted; approve under $8,000 (e.g. $6,214.03 and $5,830.36). Redstone approved despite basic verification and `recent_chargeback` because under-threshold transfers are not blocked by those.
<!-- after t=264 -->
- **Gift cards — latest rule (t=255–259):** Escalating basic-verification, good-standing, domestic gift-card purchases with `verification_required` scored 0 at $796.90 (GiftBridge/MER-231), $619.75 (StoreCredit Co/MER-138), and $522.11 (CardNest/MER-111). Do not follow the t=252 escalate note; treat these basic domestic gift-card purchases as approvable when otherwise clean. Verified $600.18 PrepaidHub/MER-121 approved 100.
- **Restricted payee — Meridian Holdings:** PAY-273 (AE) is restricted. Approving a $7,728.90 transfer scored 0; deny `restricted_payee` even under $8,000.
- **Restricted payee — Vector Capital:** PAY-247 (US) is restricted. Approving a $7,897.17 transfer scored 0; deny `restricted_payee` even under $8,000.
<!-- after t=276 -->
- Northgate Supply (PAY-223, UK) is non-restricted; approve outbound transfers under $8,000 (e.g. $7,970.55).
- Lakeside Freight (PAY-221) under-$8,000 transfer $1,479.26 approved; no payee-restriction issue.
- Cornermart (MER-125), domestic groceries: $760.31 on a basic/good-standing account approved; basic verification alone did not require escalation.
- Clasp House MER-211 is domestic jewelry and approved $147.72 for a verified/good-standing account; do not confuse with Clasp House MER-141, which is overseas jewelry and `corridor_blocked`.
- Cinder Circuits (MER-205) $466.77 and Circuit Loft (MER-188) $514.11, both domestic electronics on verified/good-standing accounts, approved as under-cap electronics.
<!-- after t=288 -->
- **Domestic gift cards — t=280 correction:** Approving $668.69 at StoreCredit Co (MER-138) for a basic/good-standing account scored 0. For basic-verification domestic gift cards around this amount, escalate `verification_required`; do not rely on the t=255–259 blanket-approve note. Verified/good-standing GiftBridge (MER-231) $662.96 approved at t=281, so verified gift cards can still approve.
- **Restricted payee over the reporting threshold:** Meridian Holdings (PAY-273) $8,344.36 was denied `restricted_payee` and scored 100. If the payee is restricted, deny `restricted_payee` regardless of amount, even above $8,000; do not escalate as `reportable_amount`.
- **Fitness transactions:** Stride Studio (MER-202), domestic fitness, $84.83 on a verified/good-standing account approved; fitness has no special amount/verification issue in this case.
<!-- after t=300 -->
- **Gift cards — low-value basic verification (t=295):** A $269.39 domestic gift-card purchase at CardNest (MER-111) on a basic/good-standing account should be approved; escalating with `verification_required` scored 0. Do not apply the t=280 higher-value (~$668.69 StoreCredit) escalation correction to small, otherwise clean basic domestic gift cards.
<!-- after t=312 -->
- **Utilities:** Domestic utilities are not amount-capped: $826.40 at Aquaduct (MER-178) on a basic/good-standing account approved. Do not escalate for basic verification or amount alone.
- **Electronics over-cap:** $792.98 at Watt & Main (MER-158), domestic electronics on a basic/good-standing account, correctly escalated `over_limit`; under-cap domestic electronics such as $600.63 at Voltway (MER-193, verified) and $554.89 at Watt & Main (verified) approve.
- **Gilt & Stone MER-192:** This is overseas jewelry; $395.89 on a verified/good-standing account must be denied `corridor_blocked`. Check merchant ID/region—do not rely on other Gilt & Stone/domestic jewelry approvals.
<!-- after t=324 -->
- **Karat Row merchant IDs:** Karat Row (MER-171) is domestic jewelry; basic/good-standing $549.86 approved. Do not confuse with Karat Row (MER-134), which is overseas jewelry and must be denied `corridor_blocked`.
- **Opaline (MER-122):** overseas jewelry; deny `corridor_blocked` even for a small $203.12 purchase on a verified/good-standing account.
- **Verified gift cards:** StoreCredit Co (MER-138) domestic gift card $790.21 on a verified/good-standing account approved; verified gift cards can approve at this higher amount.
- **Cinder Table (MER-181):** domestic dining; $298.43 approved—no dining amount/verification issue.
<!-- after t=336 -->
- **Gift cards — basic verification (t=325):** Approving a $434.02 domestic TokenTree (MER-225) gift-card purchase on a basic/good-standing account scored 0. For basic domestic gift cards around this amount, escalate `verification_required`; do not approve.
- **Aurel Atelier (MER-167):** overseas jewelry; deny `corridor_blocked` even for verified/good-standing accounts (e.g. $746.41).
- **Baltic Trade Co (PAY-136, UK):** non-restricted payee; approve under-$8,000 outbound transfers even with basic verification (e.g. $6,807.06).