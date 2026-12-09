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