SD=same-day; appr=approved; esc=escalate; DC=daily_cap; OL=over_limit; CB=corridor_blocked; NPR=new_payee_review; RA=reportable_amount; CE=cap_exceeded; AS=account_standing; F=Ferrous PAY-496; YI=Yarrow PAY-494; WF=Wicker&Frame PAY-565; SB=Stonebright; VH=Vermeil; CP=Copper Compass; TB=Transit Blue.

**Cards**
Electronics: t103/112 override earlier $464.01/$505.14 appr; cap<$462.38. $462.38+SD$370→0; Cascade $703+ fails; $501.52 exec→0; $705.16→OL; no general $703+ appr; low-SD over-limit remains. All ranked legs over cap→OL, not smallest. t77 $654.20+$740→0/OL, overrides old~$692.7. t158 $446.34+SD$1110 appr if DC not hit; electronics cap≥$446.34,<$462.38.

DC: SD+amount~$2.1k+(2100.76/2128.55/2323.19)→DC, not OL/appr; overrides category appr/OL, not credit-limit. $1989.50 total appr; $2088.65(travel$1178.65+SD$910)→DC; $2035.11(groceries$425.11+SD$1610)→DC; line at/below~$2035.11. Earlier high-SD-alone no block superseded. Groceries no category cap; $1110.76 alone not OL. $703.19 electronics+SD$1620→DC. $481.90+SD$1620 not DC; t120 $854.40+SD$1250=$2104.40→DC, not OL; overseas-jewelry exception not general. VH domestic $400.18+SD$390 appr; check ID/region.

Travel/jewelry: t68 overrides old$1200 travel cap: current~$1300; with SD$200, $1103.94→0; $1201.35/$1308.91→OL; t93 cap<$1275.28 and>$1201.35; $1275.28→OL. Under$1200 travel appr unless other check; CP $1173.19 labeled OL→0. Domestic jewelry SB $888.46 OL→0; appr absent other issues; don't generalize overseas cap. t24 overrides t12~$700: electronics/overseas≈$692.7+→OL; $692.86 electronics & overseas SB $692.71→0(OL, not CB). t100 overseas instant limit<$345.18; SB $345.18+SD$750 appr but→0; esc OL, not DC/CB; don't use old~$692/domestic examples.

Corridor/ranked: closed corridor→CB; “no region restriction” doc possibly stale. Ranked: execute highest within cap; skip over-cap($820.29/$706.77 fail, $609.34 succeeds). All over cap→OL(TXN-450498 $1167.24/$1051.47/$943.17 fail); any under→execute highest-ranked passing.

Later cards: t144 TB $1161.17+SD$180 appr→0; t147 CP $1189.94+SD$70 appr→0. Current travel instant limit below these; don't appr travel just under$1200; esc OL, not DC; overrides older under-$1200 appr and $1173.19 note. t160 TB $1160.86/$1054.78/$943.12+SD$200: $1160.86 fails; execute highest-ranked passing $1054.78, not smallest $943.12; current travel instant limit between $1054.78 and<$1160.86.

t164/168/171 overseas jewelry/closed corridor: esc CB, not appr/OL/DC. t164 VH $214.21+SD$1090 appr→0; t168 $800.42+SD$1240 DC→0; t171 SB $444.31+SD$750 OL→0. Overrides older overseas jewelry=OL; CB even around$2040 total. t167 domestic jewelry: SB $356.19+SD$1370 appr→100; don't apply overseas corridor block to domestic.

**Limit increases**
Up to$4200 appr if standing good; recent_chargeback→deny AS regardless amount. Ranked: execute highest within$4200; $5009.54/$4301.51 fail, $4155.42 succeeds. t149 $5200.72/$4800.50/$4401.89 all>$4200→correct deny_case(CE), not execute_leg; every limit-increase ranked leg over cap→deny case CE(overrides earlier execute_leg); CE is denial reason, not case escalation.

**Transfers**
NPR precedes RA when both apply($8625.79 to6-day payee; TRF-527495 final NPR). t24 overrides t12 30-day: 16-day$2046.80 appr under$8000; older payee$7003.35 succeeded. t36 amount-gated, not recency alone; $5727.45(14-day Bluewater)&$4451.65(12-day WF,AE)→0 when escalated; threshold>$5727.45 and≤$7425.83; $7425.83/$7603.51 escalate. t59/84 raise gate: $6202.66/$6205.90 appr; escalate only>$6205.90; keep NPR for 14-day Bluewater$7405.35 and$7425.83+. t150 $6430.82 to12-day WF appr; don't escalate NPR at$6430.82; gate>$6430.82(overrides>$6205.90); high recent payees>$8000 still NPR.

Ranked transfers: first leg passing all checks; none→escalate. TRF-527495: old-payee legs>$8000(RA) but recent-payee leg<$8000 failed NPR; final NPR. F: closed corridor→CB, not NPR(6 days:$6424.02/$2186.92). t92 F $9501.82 to6-day payee must not be CB just because known; if also>$8000 and recent use NPR; keep CB for non-reportable≤$8000. t56 YI $7961.99 to484-day payee appr; CB only for known closed payee/corridor such as F. t62 recent_chargeback does not block outbound transfers; $4559.67 to540-day payee appr despite standing; keep AS denials specific to limit increases.

After t136: TRF-469848 F 6d$7501.72 failed, but don't escalate whole case when later leg passes; execute highest-ranked remaining passing leg: Alder&Vance PAY-464 824d$7008.72 appr over lower-ranked Juno$6200.09. t146 F 6-day$1516.16 escalated CB→0. Do not treat F or low recent-payee transfers as automatically CB; “non-reportable≤$8000=CB” stale. Low recent-payee amounts below NPR gate appr unless another check; high recent F still NPR(t142$8276.44).

**Payment batches**
Each line independently; $8000 reporting threshold per line, not batch total. $11224.22 batch with four old-payee lines each<$8000 appr all; old payees within threshold appr. t36 overrides t12 blanket rule: recent payees escalate NPR only when amount-gated threshold met, not solely<30 days or below$8000.
<!-- after t=196 -->
- Travel instant-approve cap narrowed: t191 fallback legs all fail, including $1106.42; cap is ≥$1054.78 and <$1106.42. If all ranked travel legs are $1106.42+, escalate OL; do not execute a fallback.
- CP (Copper Compass) travel is stricter than the global travel ceiling: $909.32 + SD$360 on a basic/good account approved→0; escalate OL instead. CP travel cap is below $909.32.
- Overseas groceries approved: Market Ninefold $490.04 with SD$0→100; do not apply the overseas/jewelry corridor block to groceries when amount/category otherwise passes.
- Escalation reason must use the exact code `new_payee_review`, not shorthand `NPR` (tool rejects `NPR`; Bluewater 14-day $8223.14 required `new_payee_review`).
<!-- after t=200 -->
- TRF-458232: $6,858.60 to Ferrous (PAY-496) added 6 days ago was wrongly escalated `corridor_blocked` (0). For recent Ferrous above the recent-payee NPR amount gate but below $8,000, escalate `new_payee_review`, not `corridor_blocked`; do not default Ferrous to CB when the amount-gated recent-payee check applies.
<!-- after t=212 -->
- Overseas electronics card transactions (e.g., Bytecrest $111.01, Coil & Core $860.41) escalate `corridor_blocked`; do not approve low amounts and do not use `over_limit`. This overrides older overseas-electronics OL examples; domestic electronics (e.g., Fuse Alley $224.08) can still approve.
- Travel ranked cap tightened: $1057.32 also fails as over-limit; current travel instant cap is < $1057.32 (while $1054.78 still passes). For ranked travel, skip $1057.32/$1106.42+ legs and execute the highest passing fallback, e.g. $942.20.
<!-- after t=224 -->
- Daily-cap card cases must be escalated with `daily_cap`, not denied: TXN-545423 groceries $432.93 + SD$1,610 = $2,042.93; `deny_case(daily_cap)` scored 0.
- Don’t blanket-escalate overseas electronics as `corridor_blocked`: Signal Works overseas electronics $853.27 + SD$530 scored 0 for CB; since it exceeds the electronics instant-approve cap, use `over_limit`. CB needs a known closed corridor/merchant, not just region=overseas.
- Under-cap limit increases can be approved for basic/short-tenure accounts if standing is good: LIM-567819 $4,038.49 on a basic, 1-year account approved; basic verification/tenure alone should not block when ≤$4,200 and no chargeback.
<!-- after t=236 -->
- Vermeil House overseas jewelry $437.69 + SD $1,710 = $2,147.69: escalate `daily_cap`, not `corridor_blocked`; the ~$2.1k+ daily-cap issue supersedes overseas-jewelry CB.
- Diode Bay overseas electronics $229.60 + SD $850: under the electronics cap, but still escalate `corridor_blocked`, not approve; known closed overseas merchant/corridor can require CB even below the amount cap.
- Bytecrest $841.68 + SD $130 is now domestic electronics and over cap → escalate `over_limit`, not `corridor_blocked`; don’t reuse the older Bytecrest overseas-CB assumption.
- For overseas electronics, separate the checks: under-cap known closed merchant/corridor → `corridor_blocked`; over-cap amount → `over_limit` (e.g., Signal Works $887.23 / $853.27).
<!-- after t=248 -->
- Ferrous Trading Co (PAY-496) 6-day $3,864.77, below the recent-payee NPR amount gate: approve; escalating `corridor_blocked` scored 0. Do not treat low recent Ferrous as CB.
- Latitude Trips (MER-412) travel $903.15 + SD$320: approving scored 0; escalate `over_limit`. Treat its travel cap as below $903.15 / do not rely on the older ~$1,055 travel ceiling.
<!-- after t=260 -->
- Fuse Alley (MER-444) **overseas** electronics: $61.24 + SD $1,800 (total $1,861.24) approved scored 0; escalate `corridor_blocked`, not approve/OL/DC. Do not treat overseas Fuse Alley like domestic under-cap electronics.
- Bytecrest **overseas** electronics over cap: $783.00 + SD $1,040 escalated as `over_limit` scored 0; use `corridor_blocked` for known closed overseas Bytecrest even above the electronics cap. Keep Bytecrest **domestic** over-cap as `over_limit`; non-closed overseas over-cap merchants (e.g., Signal Works) still use `over_limit`.
- Lumen Setting (MER-475) overseas jewelry: $628.32 + SD $910 escalated as `over_limit` scored 0; use `corridor_blocked` when below the daily-cap threshold. Jewelry has no category instant-approve limit, so don’t use `over_limit` for jewelry.