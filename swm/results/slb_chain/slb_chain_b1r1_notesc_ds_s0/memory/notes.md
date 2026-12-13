## Card Transactions
- **Basic verification (t=36 supersedes t=12):** Do not auto-escalate `verification_required`; apply category rules. Basic electronics $447.23/$407.30 approved (score 100); basic overseas travel $115.28 approved; overseas merchant region alone does not block. Basic electronics >$500 → `over_limit` (e.g., $686.57/$642.24 `verification_required` escalations scored 0). **t=148 correction:** basic domestic electronics $515.07 approved (score 100); do not apply old hard “>$500 = `over_limit`” to every over-$500 case—small overages may approve; larger $642/$686 still `over_limit`.
- **Verified accounts:** apply category limits.
- **Verified electronics:** earlier >$500 → `over_limit`; **t=59 correction supersedes:** no $500 electronics cap in verified case—approve unless another restriction applies. Circuit Loft $602.05 must not be escalated `over_limit` (scored 0).
- **Gift cards:** verified accounts have no listed amount limit ($325.12/$661.00 approvals correct). **After t=60:** basic gift cards >$500 must be approved, not `verification_required` (TokenTree $560.06; PrepaidHub $598.72 scored 0 when escalated); no instant-approve cap. **t=154 correction supersedes this basic gift-card approval/no-cap note:** basic domestic gift card $125.74 at GiftBridge approval scored 0; for basic gift cards use `verification_required`, not approval/no-cap.
- **Jewelry:** verified accounts have no instant-approve amount cap (Clasp House overseas $545.79 correctly approved). **t=153/t=156 correction supersedes earlier verified overseas jewelry approval notes:** verified overseas jewelry must not be approved just because jewelry has no amount cap—Opaline $234.26 and Clasp House $420.34 approvals scored 0; use `verification_required`. **After t=60:** basic-verification jewelry >$500 must be approved, not `verification_required` (Clasp House $516.87 scored 0 when escalated); no instant-approve cap. **After t=132:** basic overseas jewelry is an exception to “region alone doesn’t block”—Gilt & Stone $92.78 approved scored 0; use `verification_required`. Domestic basic jewelry $315.85 approved correctly.
- **Fitness:** no instant-approve amount cap; verified $350.90 at Stride Studio approved. **After t=132:** basic fitness no amount cap; Stride Studio $636.27 must be approved—escalating `verification_required` scored 0.
- **Travel:** **after t=84:** no instant-approve amount cap; verified Atlas Fare $824.07 approved (score 100).
- **Groceries:** **after t=132:** no amount cap; verified Pantry Union $697.27 approved (score 100). **After t=144:** basic groceries are not blocked by overseas region and have no amount cap; Cornermart $593.31 must be approved—escalating `verification_required` scored 0.
- **Dining:** **after t=144:** no instant-approve amount cap; verified dining $894.86 at Noodle Dock approved (score 100); do not escalate solely for amount.

## Limit Increases
- `recent_chargeback`: deny `account_standing` regardless of requested amount.
- No chargeback: approve requested limit ≤$5000, even basic-verification; deny `cap_exceeded` when >$5000.

## Outbound Transfers
- ≤$8000 to non-restricted payees: approve; payee jurisdiction alone (UK, SG, AE) does not block. **After t=84:** AE payees are not automatically `corridor_blocked`; approve ≤$8000 to non-restricted AE payees (Meridian Holdings `PAY-273` $7,533.16 and Redstone Group `PAY-166` $4,881.89 approved score 100; denying Halcyon Partners `PAY-268` $3,096.97 as `corridor_blocked` scored 0).
- >$8000: escalate `reportable_amount` (e.g., $9,231.45), even basic-verification.
- Restricted payees: deny `restricted_payee` even below $8000:
  - Cobalt Services `PAY-106`: despite US jurisdiction; $7,374.81 approval scored 0.
  - Aurora Imports `PAY-165`: despite SG jurisdiction (not the reason); $4,796.46 approval scored 0.
  - Sunrise Logistics `PAY-186`: despite UK jurisdiction; $2,426.56 approval scored 0.
<!-- after t=204 -->
- **Overseas jewelry:** deny `corridor_blocked` regardless of basic/verified and amount; do not approve and do not escalate `verification_required`. Score-100 examples: verified Aurel Atelier $688.81, basic Opaline $71.60, Karat Row $832.11. This supersedes earlier overseas-jewelry `verification_required` notes.
- **Restricted payee above reporting threshold:** if the payee is restricted, deny `restricted_payee` even when the transfer is >$8000; do not escalate `reportable_amount`. Score-100: Aurora Imports `PAY-165` $8,583.04 and Sunrise Logistics `PAY-186` $9,286.56.
- **Basic domestic gift cards — t=197 correction:** TokenTree $172.07 on a basic account was escalated `verification_required` and scored 0; approve instead. Do not apply the older blanket basic-gift-card → `verification_required` rule to this situation; use the latest small domestic gift-card outcome.
<!-- after t=240 -->
- **Basic domestic gift cards — t=230:** TokenTree $424.94 on a basic account was escalated `verification_required` and scored 0; approve basic domestic gift-card purchases at least through this amount. Do not apply the older blanket basic-gift-card → `verification_required` rule.
- **Basic domestic electronics — t=239:** Voltway $630.00 on a basic account approved (score 100). `over_limit` still applies at $642.24/$686.57; do not treat all basic electronics >$500 as `over_limit`.
- **Verified domestic jewelry — t=231:** Gilt & Stone $707.41 approved (score 100); the overseas-jewelry `corridor_blocked` rule does not apply to domestic jewelry.
<!-- after t=264 -->
- **Basic domestic gift cards — t=255/t=256/t=259:** GiftBridge $796.90, StoreCredit Co $619.75, and CardNest $522.11 on basic accounts all scored 0 when escalated `verification_required`; approve basic domestic gift-card purchases at least through $796.90 (extends the prior $424.94 approval note).
- **Transfers — t=257/t=260:** Approving Meridian Holdings `PAY-273` $7,728.90 (AE) and Vector Capital `PAY-247` $7,897.17 (US) both scored
<!-- after t=312 -->
- **Basic domestic utilities:** no instant-approve amount cap; approve amount-based cases (Aquaduct $826.40, score 100). Do not escalate for amount alone as `over_limit` or `verification_required`.
<!-- after t=324 -->
- **Vector Capital `PAY-247` is restricted:** deny `restricted_payee` even below the $8,000 reporting threshold; $6,828.48 and $3,240.52 transfers scored 100 when denied. Do not approve based on US jurisdiction or amount.
- **Basic domestic jewelry >$500:** Karat Row $549.86 approved (score 100); no instant-approve cap or `verification_required`. The overseas-jewelry `corridor_blocked` rule does not apply to domestic jewelry.
<!-- after t=336 -->
- **Basic domestic gift cards — t=325 reversal:** TokenTree $434.02 on a basic account was **approved and scored 0**. Do not rely on the earlier basic gift-card approval notes (e.g., $172.07/$424.94/$796.90 approvals); for current basic domestic gift-card cases, approval is unsafe—use `verification_required` unless a newer score-100 shows otherwise.
- **Transfers — Meridian Holdings `PAY-273` is restricted:** deny `restricted_payee` even for $1,454.66 and even below the $8,000 threshold. This supersedes earlier Meridian approval examples; do not approve based on AE jurisdiction or amount.
- **Transfers — Baltic Trade Co `PAY-136` (UK) is non-restricted:** $6,807.06 transfer approved score 100; UK jurisdiction alone does not block.
<!-- after t=60 -->
- **Delivered returns — home items:** Refusing Throw Blanket (t=49), Water Bottle (t=52), or Weighted Blanket (t=53) returns as `final_sale` scored 0; for non-clearance home items, process the delivered return to the requested refund method. Storage Ottoman returns scored 100.
- **Delivered returns — refund method:** Refunding to the customer-requested gift card (Storage Ottoman t=54; Flannel Shirt t=58) or original credit card (Storage Ottoman t=50; Flannel Shirt t=57) scored 100; follow the requested valid payment method.
- **Delivered returns — window:** Refusing a delivered Flannel Shirt return with `window_expired` scored 100; check return-window eligibility before processing.
- **Delivered exchanges:** Exchanging a delivered Leather Belt for a different size and billing the price difference to the provided credit card scored 100.
- **Pending-order modifications:** Swapping items on pending orders via `modify_pending_order_items` (Puffer Vest t=55; Rain Jacket t=60) scored 0; do not execute in-place pending item swaps. Pending cancellation (`cancel_pending_order`, t=56) scored 100, so use cancellation/reorder or refusal rather than modification.
<!-- after t=79 -->
- **Delivered apparel returns — do not refuse `final_sale`:** Cotton Hoodie (non-clearance, t=73) and clearance Denim Jeans (t=76) were delivered “no longer needed” returns to a gift card; refusing as `final_sale` scored 0. Process the return to the requested gift card instead — for Denim Jeans, the clearance flag alone did not justify `final_sale`.
<!-- after t=139 -->
- **Pending-order modifications:** Refusing `service_not_offered` scored 0 for pending item swaps — Yoga Leggings variant (t=128), Yoga Mat variant (t=133), and Air Purifier variant (t=139). Do not refuse pending modification requests outright; check latest policy and use the supported modification/reorder path instead. Earlier “direct modification scored 0” does not justify refusal.
- **Pending-order cancellations:** `cancel_pending_order` with reason `no longer needed` scored 0 for Water Bottle #W1335176 (t=131) and Canvas Sneakers #W6304451 (t=136), even though the tool returned `cancelled`. Pending status alone is not enough — verify cancellation eligibility/window/reason before cancelling. The earlier t=56 pending-cancellation score-100 note is not a blanket rule.
<!-- after t=163 -->
- **Delivered return windows are order-specific:** T-Shirt item 7581887633 was processed on #W3435268 (t=155, score 100) but correctly refused `window_expired` on #W9232696 (t=160, score 100); check each order’s placed date/eligibility, not just the product.
- **Delivered electronics returns:** Fitness Tracker $108.36 “no longer needed” return to gift card processed successfully (t=161, score 100); do not refuse solely because it is electronics.
- **Delivered electronics exchanges:** Gaming Controller variant exchange (red/standard → white/wireless/pro) with price difference charged to the provided credit card scored 100 (t=154).
- **Exchange payment restriction / insufficient balance:** For a delivered Bookshelf exchange where the customer required the difference be charged only to a gift card and not a credit card, refusing `insufficient_balance` scored 100 (t=163); do not charge an unapproved card when the specified payment method cannot cover the difference.
<!-- after t=211 -->
- **Pending modifications — category-specific:** `modify_pending_order_items` scored 100 for a pending **apparel** variant swap (Puffer Vest item 1858382532 → 6155884714, navy/synthetic/XL, difference on credit card; t=209). It scored 0 for pending **home** swaps (Desk Lamp t=201; Electric Kettle t=208). Do not blanket-execute or blanket-refuse pending modifications; check category/eligibility—apparel variant swaps may be supported, while these home pending swaps should not be done in-place.
- **Delivered clearance home returns:** A delivered clearance home item (Wristwatch item 0140425582, clearance true) returned as “no longer needed” to the requested gift card scored 100 (t=205). Clearance alone did not justify `final_sale` refusal; process the return to the requested valid method.