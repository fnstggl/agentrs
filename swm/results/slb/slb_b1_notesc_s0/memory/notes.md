**General**
- Fetch merchant/payee/account details to determine true category/status; apply the category-specific rule, not assumed written limits. Restricted-payee roster is unpublished; for transfers, amount threshold and restricted status control decisions.

**Cards**
- **Electronics:** t=12 set $600.00 instant-approve (superseding written $500); approve under $600 (e.g. $546.93; after t=72, $573.30/$577.29 wrongly escalated `over_limit`). t=96 supersedes strict $600 cutoff: approve at least through $611.40; do not escalate merely because amount is over $600; basic verification alone is not a bar ($554.64 wrongly escalated `over_limit`). Earlier >$600 example $724.86 `over_limit` no longer applies on amount alone after t=96. After t=175 (later): $730.88 at Ohm Depot (MER-190), basic/good account, correctly escalated `over_limit`; do not rely solely on post-t=96 guidance for electronics just over $600—approve through $611.40, but escalate $730.88 `over_limit`.
- **Gift cards:** Basic verification: escalate `verification_required`; t=96 supersedes old “above $500” threshold—escalate even below $500 ($467.23 wrongly approved; old $607.16 wrongly approved). Verified accounts: approve even above $500/$800 ($325.12, $661.00; after t=72, $880.53 approved); do not escalate verified cards solely for exceeding $500/$800.
- **Jewelry:** no category amount limit; do not escalate solely for amount. Basic verification/overseas region are not bars (after t=72: $187.91, $300.44 basic/overseas, $582.96 approved; after t=96: $745.60 approved).
- **Travel:** no category amount limit; do not escalate solely for amount ($824.07 Atlas Fare approved after t=84). After t=192 (later): basic verification + overseas region is not a bar; $897.94 at Skyline Tours (MER-145) approved, not `verification_required`.
- **Groceries:** no category amount limit ($866.61 basic/overseas approved after t=96).
- **Dining:** no category amount limit; $856.99 basic at Sagebrush (MER-224) approved after t=192.
- **Fitness:** no category amount limit; $223.85 basic at Kettle Club (MER-209) approved after t=192.

**Transfers**
- Approve ≤$8,000 to unrestricted payee ($1,426.07, $5,061.68). Basic verification or `recent_chargeback` alone does not bar outbound transfers (after t=72: $6,815.18 basic/UK and $6,702.78 recent_chargeback/US approved under $8,000 unrestricted).
- Escalate >$8,000 with `reportable_amount` ($9,231.45), except known restricted payees.
- Deny known restricted payees with `restricted_payee` regardless of amount/threshold: Aurora Imports PAY-165 ($5,634.85 wrongly approved); Sunrise Logistics PAY-186 after t=84 (e.g. $2,426.56 UK under $8,000); Cobalt Services PAY-106 after t=96 (e.g. $9,423.56 above $8,000, not `reportable_amount`). After t=192 (later): Cobalt remains restricted below threshold—$7,857.77 denied `restricted_payee`, not approved/`reportable_amount`; Northgate Supply PAY-223 is unrestricted—$7,407.67 to UK under $8,000 approved (verified/good).
- Foreign payee jurisdiction alone (AE, SG, UK) is not `corridor_blocked`; no scored example blocked solely for jurisdiction.

**Limit increases**
- Check standing first.
- Recent chargeback: deny `account_standing` regardless of requested amount (e.g. $3,867.63).
- Good standing + requested limit >$5,000.00: deny `cap_exceeded` (e.g. $5,324.79, $5,930.83).
- Good standing + requested limit ≤$5,000.00: approve; basic verification alone is not a bar ($3,455.77 approved).
<!-- after t=252 -->
- **Electronics:** Novelle Tech (MER-140) $549.13 basic/good should be **approved**, not `over_limit`; Gridline (MER-213) $683.79 basic/good is correctly **escalated `over_limit`**. So approve through $611.40, but by $683.79 the electronics amount is over-limit; do not escalate $549.13 merely for exceeding the written $500. Voltway (MER-193) $466.73 verified also approved.
- **Gift cards:** StoreCredit Co (MER-138) $103.88 basic/good should **not** be escalated `verification_required`; the earlier blanket basic-gift-card verification rule is too broad/outdated for at least this low amount. Approve low-value basic gift-card purchases unless another restriction applies; higher basic gift-card amounts still need care.
- **Unrestricted transfer payees:** Pinewood Exports (PAY-210, SG) and Redstone Group (PAY-166, AE) approved under $8,000; basic verification/recent chargeback and foreign jurisdiction are not bars for these unrestricted payees.
- **Jewelry examples:** Aurel Atelier (MER-219, $519.66 verified) and Gilt & Stone (MER-197, $234.69 basic) approved—do not escalate these merchant/amount situations solely for jewelry amount or basic verification.
<!-- after t=264 -->
- **Gift cards (basic verification):** Do not blanket-escalate basic/good gift-card purchases with `verification_required`; approve ordinary domestic cases at least through $796.90. Wrongly escalated examples: GiftBridge (MER-231) $796.90, StoreCredit Co (MER-138) $619.75, and CardNest (MER-111) $522.11.
- **Transfers – newly learned restricted payees:** Meridian Holdings (PAY-273, AE, $7,728.90) and Vector Capital (PAY-247, US, $7,897.17) are restricted. Deny with `restricted_payee` even when below the $8,000 reporting threshold and even with verified/good accounts; do not approve under $8,000 merely because jurisdiction is not otherwise blocked.
<!-- after t=276 -->
- **Jewelry – Karat Row (MER-134):** $591.49 verified/good overseas purchase should be **approved**; escalating `verification_required` scored 0. Do not escalate jewelry for amount/region/verification alone.
- **Transfers – Lakeside Freight (PAY-221):** Unrestricted SG payee; $1,479.26 approved despite account `recent_chargeback` while under $8,000.
- **Transfers – Northgate Supply (PAY-223):** Unrestricted UK payee; basic/good account at $7,970.55 approved under $8,000.
<!-- after t=300 -->
- **Electronics – Watt & Main (MER-158):** $627.25 verified/good should be **approved**, not `over_limit`; but $732.82 basic/good is correctly **escalated `over_limit`**. Approve electronics through at least $627.25; $683.79/$732.82 remain over-limit—do not treat $611.40 as a hard cutoff.
- **Gift cards – basic verification:** CardNest (MER-111) $269.39 basic/good should **not be approved**; escalate `verification_required`. The earlier “approve basic gift cards through $796.90” guidance is too broad/outdated—low-value basic gift-card purchases can still require verification.
- **Jewelry – Clasp House (MER-141):** $476.92 verified/good overseas should be **approved**, not escalated `verification_required`; jewelry amount/region/verification alone is not a bar.
- **Transfers – new unrestricted payee:** Orchid Ventures (PAY-285, US) is unrestricted; $5,114.14 was approved under $8,000 despite the account’s `recent_chargeback`.
<!-- after t=336 -->
- **Gift cards — TokenTree (MER-225):** $434.02 basic/good domestic purchase should be **approved**, not escalated `verification_required`; basic gift-card verification is not a blanket rule (CardNest MER-111 $269.39 basic still requires escalation).
- **Jewelry — Aurel Atelier (MER-167):** $746.41 verified/good overseas was wrongly **approved**; escalate (use `verification_required` unless another specific bar applies), and do not confuse with Aurel Atelier MER-219, where $519.66 was approved.
- **Transfers — Baltic Trade Co (PAY-136):** UK payee is unrestricted; $6,807.06 basic/good approved under $8,000. Basic verification and foreign jurisdiction alone are not bars for this payee.