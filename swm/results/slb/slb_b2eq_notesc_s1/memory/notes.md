Abbr: SD=same-day; V=verified; B=basic; A=approved; E=escalated.

**Electronics**
- Instant cap >$446.34 & <$470.56 (t=223 supersedes <$486.20). t=160 V2y $446.34+SD$1,110=$1,556.34 A100; t=148 $486.20 V7y cum$170 A0; $646.63 V1y A0; $659.79 B3y cum$1,140 E `daily_cap`=0 but use `over_limit`. ≥~$486=`over_limit`; safe $143.09 cum$410.
- B3y $659.79+SD$1,140~$1,800=`over_limit`, not `daily_cap`. t=102 <~$2k cum amount cap controls: $728.46=`over_limit`, not `daily_cap`; t=114 later SD exposure can still need `daily_cap` <~$2k.
- High SD: V4y $686.22+$1,420=$2,106.22 E `over_limit`=0; SD total >~$2k→`daily_cap`, not `over_limit` (contrast B~$1,800).
- t=103 V1y $462.38+$370 not approve; $500 docs cap insufficient→account/low-tenure amount cap `over_limit`; t=105 contrast B2y $156.01+$850 A.
- Overseas electronics: t=206/t=210 supersede t=184; deny `corridor_blocked` regardless amount/tenure; do not approve or use `over_limit`. Domestic: t=208 $224.08+$390 A; t=201 $724.95+$1,320~$2,045→`daily_cap`. t=223 domestic V9y $470.56+SD$1,440=$1,910.56 E `over_limit`=100; do not approve ~$470.56 even high tenure/total<~$2k—use `over_limit`, not `daily_cap`.

**Travel**
- Cap >$825.03 & <$909.32 (t=190: $909.32 B1y SD$360 A0; supersedes ~$1,200/$1,201.35 & earlier <$1,054.78). Do not approve ~$909 on old $1,200 doc—E `over_limit`. $1,054.78 ranked leg A0; t=172 safe V7y $825.03+$250 A100; ~$1,055: use clearly lower in-cap leg or E `over_limit`.
- Ranked (also electronics): skip over-limit, execute first within; all over→E case `over_limit`. t=111 V1y $839.94+$580 cum$1,419.94 A; no `daily_cap` merely for 1y under travel cap/low cum.
- Daily-cap precedence: $1,183.24+$920=$2,103.24→`daily_cap`=100; >~$2k SD total→`daily_cap` even if travel charge above current cap/`over_limit` range.

**Jewelry**
- Domestic: t=48 safe ≥$888.46; don't escalate ~$888 on old threshold. t=172 domestic B2y $356.19+$1,370=$1,726.19 E `daily_cap`=0; do not over-apply `daily_cap`; approve if otherwise clean.
- Low tenure: t=100 V1y $345.18+$750 cum$1,095.18 wrongly A; low tenure lowers daily cap→`daily_cap`; check tenure first. t=107 V1y $312.52+$740 cum$1,052.52 not `daily_cap`; approve if within jewelry amount cap; low-tenure boundary >$1,052.52 (t=100 $1,095.18 not A).
- Overseas: t=172 supersedes older overseas-alone/t=96/t=120: V8y $214.21+cum$1,090 A0; V6y $444.31+cum$750 A0; V8y $800.42+cum$1,240 E `daily_cap`=0. Deny `corridor_blocked` even small/low-cum; do not approve or use `daily_cap`.

**Gift cards / Dining / Grocery**
- Gift cards: $551.28+$910 A; no auto `over_limit`; no listed instant cap. Dining t=119: no listed instant cap; check daily-cap on higher cum.
- Grocery: V4y boundary cum$1,989.50 A vs $2,035.11 `daily_cap` (t=108/t=134). B: t=148 B4y $1,119.95+$990=$2,109.95→`daily_cap` correct; t=160 B8y $555.03+$1,500=$2,055.03→`daily_cap`=100; daily cap can trigger sub-$1k grocery once total ~$2,055.
- Overseas groceries serviceable: t=188 $490.04 groceries overseas V4y cum$0 A; region alone not `corridor_blocked` for groceries.

**Transfers/payees**
- Recent payee <30d amount-sensitive (t=24 supersedes t=12 blanket): <~$7k approve if clean; ~$7k+→`new_payee_review`; overrides `reportable_amount`. Later t=197: $6,858.60 outbound to 6-day-old business payee (V/good,1y,SD$420) scored 0; recent-payee approval threshold below $6,858.60; E `new_payee_review`, don't rely on older <~$7k safe range.
- Ranked: skip failing legs (recent review; old >$8k `reportable_amount`); execute first clean old <$8k; all fail→E; recent failure among alternatives→effective `new_payee_review` even if others exceed reporting.
- t=60: country alone not `corridor_blocked`; old <$8k A; old >$8k only `reportable_amount`; use payee age+$8k.
- t=72: transfers ignore `recent_chargeback`; old-payee <reporting A despite it; chargeback blocks limit increases only.

**Payment batches**
- Line-by-line; old A; recent follow amount-sensitive `new_payee_review`; $8k per line, not batch total. t=96: old >$8k→`reportable_amount`; recent >$8k→`new_payee_review` (overrides reporting).

**Limit increases**
- Within $4,200 A with good standing/basic verification/1y; `recent_chargeback`→`account_standing` even within. Above $4,200→`cap_exceeded`. t=60 ranked skip over-cap execute first within; don't deny whole if one fits. t=72 `recent_chargeback`+over $4,200→`account_standing`, not `cap_exceeded`. t=84 all alternatives over→deny whole case `cap_exceeded`, not execute/E.

**Daily cap**
- t=60 supersedes high-SD-alone: cum around/above ~$2k→`daily_cap`; cumulative not `over_limit`; `over_limit` only charge>category cap. t=72 below ~$2k A; at/above→`daily_cap`. t=84 basic-verification cap lower than verified ~$2k: larger basic cum→`daily_cap`; verified jewelry cum$1,489.28 A; verified travel cum$2,124.35→`daily_cap`.
<!-- after t=236 -->
- t=225 supersedes prior overseas-jewelry `corridor_blocked` guidance: $437.69 jewelry at Vermeil House, B2y, SD$1,710 (total ~$2,147.69), deny `corridor_blocked` scored 0. Jewelry is not region-blocked; with basic verification and same-day total >~$2k, escalate `daily_cap` instead.
<!-- after t=248 -->
- Travel cap narrowed: t=245 domestic V6y $903.15 + SD$320 escalated `over_limit` (100). Current travel instant cap is below $903.15; do not approve ~$903 even with clean standing/low SD. t=237 $1,147.54 B3y SD$740 also escalated `over_limit` when same-day total stayed below ~$2k.
- Recent-payee safe range: t=247 $6,425.96 to a 14-day-old business payee (basic, 9y, SD$240) approved (100). Combined with t=197 $6,858.60/6-day failing as `new_payee_review`, the recent-payee escalation boundary is above $6,425.96 and below $6,858.60; do not blanket-escalate clean mid-$6k recent-payee transfers.