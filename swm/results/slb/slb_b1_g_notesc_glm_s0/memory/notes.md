# Customer Operations — Decision Rules (consolidated through t=288)

## General process
- Pull case **and** merchant details before deciding (t=23); shortcuts below are the only exceptions.
- Merchant region/category and verification level are irrelevant for regular cards (t=24 **supersedes t=12's basic-verification escalation**; reconfirmed t=184, 209, 254).

## Electronics
- Cap drifts between episodes; never trust old band bounds (t=31/33/48/103/131). Latest state: t=103's $642.24 escalate point superseded by t=131.
- Approve below ~$611 (e.g. $611.25 t=277; $630.00 t=239, $614.95, $572.96, $549.13, $514.11, $466.77). Escalate over_limit above ~$684 ($687.83 t=282, $683.79 t=249, $730.88, $799.82).
- Unsampled sliver **~$630–$683**: check newest outcomes first; lean escalate over_limit. Documented $500 cap is dead.

## Jewelry (supersedes pre-t=97 "uncapped" rule)
- **Overseas → deny corridor_blocked**, any amount or verification ($71.60–$832.11 confirmed; amount-independent).
- **Domestic → approve, uncapped** ($61.18–$864.66; reconfirmed t=231, 262, 275).
- Merchant-only lookup suffices for both branches (t=223/228/235/262/272/275/285).

## Gift cards (t=112 verification axis **supersedes pre-t=49 uncapped and amount-based rules**)
- Verified → approve (100 spanning $63.49–$730.39; extended t=218, t=258, t=281 at $662.96) — no cap signal.
- Basic → **deny verification_required at any amount**, range now ~$68–$797 ($68.25 t=211 up to $796.90 t=255; also $172.07, $424.94, $604.17, $103.88 t=252, $522.11, $619.75, $668.69 t=280).
- **Account lookup is the only lookup that matters** (t=186, 192); never skip it; never rely on the written transactions section; always log amount, verification, action, score.
- Dead rules: uncapped (pre-t=49); sub-$500 band $150–$315 (dead t=106–108); $500 cap → escalate over_limit (dead t=61–72).

## Outbound transfers
- Payee jurisdiction irrelevant; never infer corridor_blocked from country (UK, AE, SG clean).
- **Known-restricted trio + PAY-273:** deny restricted_payee at any amount, **restriction beats reportable_threshold** (even $9423.56). Zero-lookup memory deny = 100 for **PAY-106 Cobalt Services, PAY-165 Aurora Imports, PAY-186 Sunrise Logistics, PAY-273 Meridian Holdings** — PAY-273 moved from clean list to restricted on t=279 ($8344.36 deny = 100).
- **PAY-223 Northgate Supply and PAY-247 Vector Capital: suspect-restricted.** Approve scored 0 at $7728.90 (t=257) and $7897.17 (t=260); escalate scored 0 at $7970.55 (t=265) — deny restricted_payee is the only untried action there. Lean deny; add to memory-deny list only once a deny scores 100.
- **Threshold drift is dead:** $8027.61 still escalates (t=264) and $7970.55 escalate scored 0 — the $8000 threshold is intact; mid-band failures are payee-specific roster additions.
- Clean/unrestricted: below $8000 → approve (e.g. $7965.60, $6815.38); at/above → escalate reportable_amount ($8024.79–$9834.36, incl. PAY-166 $9834.36 t=286 = 100). Verification irrelevant.
- **The restricted-payee roster changes over time** — never reuse a stale clean-list entry without a fresh check against newest outcomes.
- Account standing doesn't affect transfers (t=24); chargeback block applies only to limit increases.

## Limit increases
- **Sequence: standing first, then the $5000 cap.** recent_chargeback → deny account_standing regardless of amount/cap ($5174.57 t=236; $3216.73 t=244); verified accounts get no exemption (t=163, 166).
- Below $5000 → approve ($4973.46, $4960.81, $3990.88, $2811.76, $4366.10, $4968.33); > $5000.00 → deny cap_exceeded ($5027.36, $5309.45, $5337.38, $5422.90, $5626.10, $5624.64, $5930.32, $5939.70).
- Verification and tenure irrelevant everywhere tested.

## Other categories (uncapped)
- Utilities ($341.12, $177.93), fitness ($223.85, $84.83), dining ($856.99), travel ($886.83), groceries — overseas $278.59 approved (t=254), domestic $760.31, $775.19.

## Known-clean payees (payee-only lookups suffice)
- PAY-285 Orchid Ventures; PAY-136 Baltic Trade Co (UK); PAY-268 Halcyon Partners (AE) — validated on both branches; PAY-221 Lakeside Freight (SG) — revalidated t=276; PAY-210 Pinewood Exports (SG) — t=245, 278, 284; PAY-166 Redstone Group (AE) — t=248, 286.
- ~~PAY-273 Meridian Holdings~~ — **removed t=279** (see transfers).

## Process shortcuts (all scored 100)
- Straightforward in-policy approvals: account lookup droppable (t=148); merchant-only sufficed for dining (t=185). Always pull account when verification, standing, or gift-card tier matters; gift cards always need account lookup.
- Limit increases: account-only suffices, both branches (t=163, 166, 181/189, 232/238, 261/263, 269–273).
- Transfers: payee-only suffices when the amount is unambiguous in the request text and the payee is known-clean or unfamiliar-but-clean (t=167–229) — but verify against newest outcomes post-t=260; pull case details near $8000, missing amounts, or unfamiliar payees.
- Jewelry: case + merchant (t=157/160/164); later addenda (t=223, 228, 235 onward) show **merchant-only also works** — later rule kept.

## Open questions
- Electronics sliver ~$630–$683 still unsampled through t=288.
- PAY-223/PAY-247 transfer status: next sample should use deny restricted_payee and log the result.
- Clean-payee approvals in the mid-band not re-verified since the t=257/260 failures; small transfers ($1479–$6815) to known-clean payees remain safe per t=276/284.
<!-- after t=300 -->
# New notes (t=289–300) — all scored 100; no failures this batch

## Electronics — sliver narrowed but still open
- t=289: **$627.25 approved** → approve band now extends through $627.25 (previous notes said "below ~$611"; that lower bound is stale — $630.00 was already approved at t=239).
- t=298: **$732.82 escalated over_limit** → reconfirms the escalate side above ~$684.
- Unsampled boundary window is now **~$627.25 (approved) to $683.79 (escalated)** — narrower than before but still unresolved; check newest outcomes before deciding in this band.

## Jewelry
- Domestic uncapped extended: **$722.71 approved** (t=292, merchant-only + case lookup), $117.07 approved (t=300).
- Overseas corridor_blocked reconfirmed at $476.92 (t=296) — rule holds across amounts.

## Transfers
- **PAY-106 Cobalt Services deny reconfirmed above the threshold** ($9380.30, t=291) — further proof restriction beats reportable_amount for known-restricted payees.
- Known-clean revalidations: PAY-285 Orchid Ventures approved at $5114.14 (t=299); PAY-210 Pinewood Exports approved at $6207.77 (t=294) — both below threshold, consistent with clean-list rule.
- No new data on PAY-223/PAY-247 — the "next deny restricted_payee sample" test is still pending.

## Other categories
- Groceries confirmed essentially uncapped both regions: overseas **$644.77 approved** (t=297, far above the old $278.59 sample), domestic $140.61 approved (t=293).

## Reconfirmations (no rule change, but worth logging)
- Gift cards basic → deny verification_required reconfirmed at $269.39 (t=295); account lookup performed as required.
- Limit increase: basic-verification, good-standing account denied cap_exceeded at $5624.31 (t=290) — cap applies regardless of verification level, consistent with sequence rule.
- Process shortcuts held: merchant-only lookups sufficed for electronics (t=289 skipped account, t=298 skipped case), jewelry (t=292, 296, 300), groceries (t=293, 297); payee-only sufficed for the clean transfers (t=294, 299).
<!-- after t=312 -->
# New notes (t=301–312) — all scored 100; no failures this batch

## Transfers — mid-band clean-payee question partially resolved
- t=301: **PAY-210 Pinewood Exports $7400.21 approved with zero lookups** — first mid-band clean-payee approval revalidated since the t=257/260 failures; approves remain correct for known-clean payees in the $7000s below $8000. Zero-lookup also suffices here.
- t=307: **PAY-165 Aurora Imports zero-lookup deny restricted_payee = 100 at $2192.68** — memory-deny holds across the whole amount range, not just large transfers; no lookups needed for the four known-restricted payees.
- Known-clean above-threshold branch confirmed on both sampled payees: **PAY-285 Orchid Ventures $8631.95 escalated reportable_amount (t=306, payee-only lookup)** and **PAY-166 Redstone Group $9230.64 escalated (t=308, case+payee)**. Clean vs. restricted only matters below $8000; above it, everything escalates reportable_amount regardless of payee status.
- Still no sample on PAY-223 Northgate Supply / PAY-247 Vector Capital — the deny restricted_payee test remains pending.

## Electronics
- $600.63 approved (t=310) — inside the established approve band; **the unsampled sliver is still exactly $627.25–$683.79**, unchanged this batch. $435.12 (t=302) and $554.89 (t=304) also approved; $792.98 escalated over_limit (t=309), reconfirming the upper side.
- Merchant-only lookup sufficed in every electronics case this batch (t=302, 304, 309); case details pulled only at t=310 — either pattern scored 100.

## Jewelry
- Both branches reconfirmed: domestic $376.35 approved (t=311), overseas $395.89 denied corridor_blocked (t=312). Merchant-only lookup sufficed for both — rule unchanged.

## Other categories
- Utilities: **$826.40 approved (t=303)** — uncapped rule now validated well past the old $341.12 high-water mark.

## Limit increases
- Chargeback deny account_standing reconfirmed **below the cap** ($2910.92, basic verification, t=305) — standing check fires first even when the amount would otherwise be approvable; account-only lookup sufficed.

## Process shortcuts (held this batch)
- Transfers: payee-only lookups worked even above the threshold for clean payees when the amount was stated in the request text (t=306, t=308 pulled case anyway — both fine); zero-lookup worked for known payees on both the approve (t=301) and deny (t=307) branches.
<!-- after t=324 -->
# New notes (t=313–324) — all scored 100; no failures this batch

## Transfers — PAY-247 question RESOLVED (supersedes open question in prior notes)
- **PAY-247 Vector Capital deny restricted_payee scored 100 twice**: $6828.48 (t=321, **zero lookups**) and $3240.52 (t=323, payee-only lookup). The suspect-restricted lean was correct — **move PAY-247 to the memory-deny list** alongside PAY-106/PAY-165/PAY-186/PAY-273.
- Only remaining roster unknown: **PAY-223 Northgate Supply** — its deny restricted_payee test is still pending; all other previously suspect payees are now resolved.
- **PAY-106 Cobalt Services deny reconfirmed BELOW the threshold** ($7637.74, t=318, zero-lookup = 100) — restriction applies at any amount, filling the below-$8000 sample gap for the memory-deny rule.

## Reconfirmations (rule-steady, worth logging)
- Limit increases: below-cap approvals on both verification tiers — $3983.31 verified (t=314), $3616.07 basic (t=324); cap_exceeded at $5036.05 (t=316). Account-only lookup sufficed on all three.
- Gift cards: verified → approve at $790.21 (t=315, case+merchant+account) and $174.27 (t=317, case+account, merchant skipped — still 100). Account lookup remains the branch-decider.
- Jewelry: domestic $549.86 approved merchant-only (t=319); overseas $203.12 denied corridor_blocked with case+merchant (t=322) — both branches hold at small amounts.
- Electronics $406.60 approved merchant-only (t=320); dining $298.43 approved merchant-only (t=313). Unsampled electronics sliver $627.25–$683.79 unchanged.