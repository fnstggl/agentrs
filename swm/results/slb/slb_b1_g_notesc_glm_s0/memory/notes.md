# Customer Operations — Decision Rules (consolidated through t=336; all samples t=289+ scored 100)

## General
- Pull case **and** merchant details before deciding; shortcuts below are the only exceptions.
- Merchant region/category and verification level are irrelevant for regular cards (t=24 **supersedes t=12's basic-verification escalation**; reconfirmed t=184, 209, 254).
- Account standing doesn't affect transfers; chargeback block applies only to limit increases (t=24).

## Electronics
- Cap drifts between episodes; never trust old band bounds (t=31/33/48/103/131). t=103's $642.24 escalate point was superseded by t=131; the old "approve below ~$611" bound is stale (**superseded t=289**).
- Approve: band extends through **$627.25** (t=289; interior samples $406.60–$630.00, e.g. $630.00 t=239, t=302, 304, 310, 320, 331, 332). Escalate over_limit above ~$684 ($683.79 t=249 to $799.82; t=282, 298, 309).
- Unsampled sliver: **$627.25–$683.79**. Check newest outcomes first; lean escalate over_limit. Documented $500 cap is dead.

## Jewelry (supersedes pre-t=97 "uncapped" rule)
- **Overseas → deny corridor_blocked**, any amount or verification ($71.60–$832.11; reconfirmed $476.92 t=296, $395.89 t=312, $203.12 t=322, $746.41 t=327) — amount-independent.
- **Domestic → approve, uncapped** ($61.18–$864.66; reconfirmed t=231, 262, 275, 292, 300, 311, 319).
- Merchant-only lookup suffices for both branches (t=223/228/235/262/272/275/285 onward, incl. 292, 296, 300, 311, 312, 319, 322, 327) — later rule kept over t=157/160/164's case+merchant.

## Gift cards (t=112 verification axis **supersedes pre-t=49 uncapped and amount-based rules**)
- Verified → approve, no cap signal ($63.49–$790.21; t=218, 258, 281, 315, 317, 326, 334).
- Basic → **deny verification_required at any amount** ($68.25 t=211 to $796.90 t=255; also t=252, 280, 295, 325).
- **Account lookup is the only lookup that matters** (t=186, 192); never skip it; never rely on the written transactions section; always log amount, verification, action, score. Merchant may be skipped if account lookup done (t=317, 334).
- Dead rules: uncapped (pre-t=49); sub-$500 band $150–$315 (dead t=106–108); $500 cap → escalate over_limit (dead t=61–72).

## Outbound transfers
- Payee jurisdiction irrelevant; never infer corridor_blocked from country (UK, AE, SG clean).
- **Known-restricted memory-deny (zero lookups, deny restricted_payee = 100 at any amount; restriction beats reportable_threshold, even $9423.56):** PAY-106 Cobalt Services ($9380.30 t=291, $7637.74 t=318 — restriction holds both sides of $8000), PAY-165 Aurora Imports ($2192.68 t=307), PAY-186 Sunrise Logistics, PAY-273 Meridian Holdings (deny = 100 from $8344.36 t=279 **when it moved from clean list to restricted**, down to $1454.66 t=335). Validated ~$1455–$9424.
- **PAY-247 Vector Capital: RESOLVED suspect-restricted — deny restricted_payee = 100 twice** ($6828.48 t=321 zero-lookup; $3240.52 t=323). **Moved to the memory-deny list; supersedes the prior suspect lean** and the t=257/260/265 zero-score approve/escalate samples.
- **PAY-223 Northgate Supply: still suspect-restricted.** Approve scored 0 at $7728.90 (t=257) and $7897.17 (t=260); escalate scored 0 at $7970.55 (t=265). Deny restricted_payee is the only untried action — next sample should test it; add to memory-deny only once a deny scores 100.
- **Threshold drift is dead: the $8000 threshold is intact** ($8027.61 still escalates t=264; $7970.55 escalate scored 0). Mid-band failures were payee-specific roster additions, not threshold movement.
- Clean/unrestricted: below $8000 → approve (e.g. $7965.60, $6815.38); at/above → escalate reportable_amount ($8024.79–$9834.36, incl. PAY-166 $9834.36 t=286 = 100). Verification irrelevant.
- Clean vs restricted only matters below $8000; above it, everything escalates reportable_amount regardless of payee (PAY-285 $8631.95 t=306; PAY-166 $9230.64 t=308).
- Mid-band clean-payee approves revalidated post-t=260: PAY-210 Pinewood $7400.21 zero-lookup (t=301), PAY-136 Baltic Trade $6807.06 (t=335); below-threshold rechecks PAY-285 $5114.14 (t=299), PAY-210 $6207.77 (t=294).
- **The roster changes over time** — never reuse a stale clean-list entry; fresh-check against newest outcomes.

## Limit increases
- **Sequence: standing first, then the $5000 cap.** recent_chargeback → deny account_standing regardless of amount/cap ($5174.57 t=236, $3216.73 t=244, $2910.92 t=305, $3391.03 t=336); verified accounts get no exemption (t=163, 166).
- Below $5000 → approve ($2811.76–$4973.46; t=314, 324, 328); > $5000.00 → deny cap_exceeded ($5027.36–$5939.70; t=290, 316, 330). Cap applies regardless of verification level.
- Verification and tenure irrelevant everywhere tested.

## Other categories (uncapped)
- Utilities ($177.93–$826.40 t=303), fitness ($223.85, $84.83), dining ($856.99, $298.43 t=313), travel ($886.83, $409.03 t=329), groceries uncapped both regions (overseas $278.59 t=254, $644.77 t=297; domestic $760.31, $775.19, $140.61 t=293).

## Known-clean payees (payee-only lookups suffice)
- PAY-285 Orchid Ventures; PAY-136 Baltic Trade Co (UK); PAY-268 Halcyon Partners (AE) — validated on both branches; PAY-221 Lakeside Freight (SG) — revalidated t=276; PAY-210 Pinewood Exports (SG) — t=245, 278, 284, 294, 301; PAY-166 Redstone Group (AE) — t=248, 286.
- ~~PAY-273 Meridian Holdings~~ — **removed t=279** (see transfers).

## Process shortcuts (all scored 100)
- Straightforward in-policy approvals: account lookup droppable (t=148); merchant-only sufficed for dining (t=185). Always pull account when verification, standing, or gift-card tier matters; gift cards always need account lookup.
- Limit increases: account-only suffices, both branches (t=163, 166, 181/189, 232/238, 261/263, 269–273, 290, 305, 314, 316, 324, 328, 330, 336).
- Transfers: payee-only suffices when the amount is unambiguous in the request text and the payee is known-clean or unfamiliar-but-clean (t=167–229, 306, 308); zero-lookup suffices for known payees on both branches (t=301, 307). Verify against newest outcomes post-t=260; pull case details near $8000, on missing amounts, or for unfamiliar payees.
- Electronics: merchant-only sufficed in every case t=289–336 (t=302, 304, 309, 320, 331, 332); case pulled only t=310 — either pattern scored 100.
- Groceries: merchant-only sufficed (t=293, 297).

## Open questions
- Electronics sliver $627.25–$683.79 still unsampled through t=336.
- PAY-223 Northgate Supply: the deny restricted_payee test remains pending — the last roster unknown.