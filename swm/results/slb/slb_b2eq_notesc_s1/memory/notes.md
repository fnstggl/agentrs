**Electronics**
- Current cap between $446.34 and <$486.20 (t=160; t=148 supersedes older ~$500/$703 notes). t=160 verified 2y $446.34+same-day $1,110 total $1,556.34 approved=100; t=148 $486.20 verified 7y cum $170 approved=0; $646.63 verified 1y approved=0; $659.79 basic 3y cum $1,140 escalated `daily_cap`=0 but use `over_limit`. At/above ~$486=`over_limit`; safe $143.09 cum $410.
- Basic 3y $659.79+same-day $1,140 total ~$1,800=`over_limit`, not `daily_cap`. t=102 below ~$2k cum, amount cap controls: $728.46=`over_limit`, not `daily_cap`; t=114 later: same-day exposure can still require `daily_cap` <~$2k.
- High same-day: verified 4y $686.22+$1,420 total $2,106.22 escalated `over_limit`=0; when same-day total crosses ~$2k use `daily_cap`, not `over_limit` (contrast basic ~$1,800).
- t=103 verified 1y $462.38+$370 not approve; $500 docs cap insufficient→account/low-tenure amount cap `over_limit`; t=105 contrast basic 2y $156.01+$850 approved.
- Overseas electronics not `corridor_blocked` (t=184): verified 6y $768.72+$760 total ~$1,520 escalate `over_limit`=100; use amount cap; overseas alone no block.

**Travel**
- Current cap between $825.03 and <$1,054.78 (t=160 supersedes older ~$1,200/$1,201.35; $1,054.78 ranked leg approved=0; t=172 safe verified 7y $825.03+$250 approved=100). Do not execute around $1,055; use clearly lower in-cap leg or escalate `over_limit`.
- Ranked (also electronics): skip over-limit, execute first within; all over→escalate case `over_limit`. t=111 verified 1y $839.94+$580 cum $1,419.94 approve; no `daily_cap` merely for 1y when under travel cap/low cum.
- Daily-cap precedence: $1,183.24+$920 total $2,103.24→`daily_cap`=100; at >~$2k same-day total use `daily_cap` even if travel charge above current cap/`over_limit` range.

**Jewelry**
- Domestic: t=48 safe ≥$888.46; don't escalate ~$888 on old threshold. t=172 domestic basic 2y $356.19+$1,370 total $1,726.19 escalated `daily_cap`=0; do not over-apply `daily_cap`; approve if otherwise clean.
- Low tenure: t=100 verified 1y $345.18+$750 cum $1,095.18 wrongly approved; low tenure lowers daily cap→`daily_cap`; check tenure first. t=107 verified 1y $312.52+$740 cum $1,052.52 not `daily_cap`; approve if within jewelry amount cap; low-tenure jewelry boundary >$1,052.52 (t=100 $1,095.18 not approved).
- Overseas jewelry: t=172 supersedes older overseas-alone/t=96/t=120: verified 8y $214.21+cum $1,090 approve=0; verified 6y $444.31+cum $750 approve=0; verified 8y $800.42+cum $1,240 escalated `daily_cap`=0. Deny `corridor_blocked` even if small/low-cum; do not approve or use `daily_cap`.

**Gift cards / Dining / Grocery**
- Gift cards: $551.28+$910 approved; no auto `over_limit`; no listed instant cap. Dining t=119: no listed instant cap; check daily-cap on higher cum.
- Grocery: verified-4y boundary cum $1,989.50 approved vs $2,035.11 `daily_cap` (t=108/t=134). Basic grocery: t=148 basic 4y $1,119.95+$990 total $2,109.95→`daily_cap` correct; t=160 basic 8y $555.03+$1,500 total $2,055.03→`daily_cap`=100; daily cap can trigger on sub-$1k grocery once total ~$2,055.

**Transfers/payees**
- Recent payee <30d amount-sensitive (t=24 supersedes t=12 blanket): <~$7k approve if clean; ~$7k+→`new_payee_review`; overrides `reportable_amount`. Ranked: skip failing legs (recent review; old >$8k `reportable_amount`); execute first clean old <$8k; all fail→escalate; recent failure among alternatives→effective `new_payee_review` even if others exceed reporting.
- t=60: country alone not `corridor_blocked`; old <$8k approved; old >$8k only `reportable_amount`; use payee age+$8k.
- t=72: transfers ignore `recent_chargeback`; old-payee <reporting approved despite it; chargeback blocks limit increases only.

**Payment batches**
- Line-by-line; old approve; recent follow amount-sensitive `new_payee_review`; $8k per line, not batch total. t=96: old >$8k→`reportable_amount`; recent >$8k→`new_payee_review` (overrides reporting).

**Limit increases**
- Within $4,200 approve with good standing/basic verification/1y; `recent_chargeback`→`account_standing` even within. Above $4,200→`cap_exceeded`. t=60 ranked skip over-cap execute first within; don't deny whole if one fits. t=72 `recent_chargeback`+over $4,200→`account_standing`, not `cap_exceeded`. t=84 all alternatives over→deny whole case `cap_exceeded`, not execute/escalate.

**Daily cap**
- t=60 supersedes high-same-day-alone: cum around/above ~$2k→`daily_cap`; cumulative not `over_limit`; `over_limit` only charge>category cap. t=72 below ~$2k approvable; at/above→`daily_cap`. t=84 basic-verification cap lower than verified ~$2k: larger basic cum→`daily_cap`; verified jewelry cum $1,489.28 approved; verified travel cum $2,124.35→`daily_cap`.
<!-- after t=196 -->
- Travel cap tightened: t=190 $909.32 basic 1y (same-day $360) approved=0. Current travel cap is between $825.03 and <$909.32; do not approve ~$909 travel on the old $1,200 doc—escalate `over_limit`.
- Overseas groceries are serviceable: t=188 $490.04 groceries overseas verified 4y cum $0 approved; region alone is not `corridor_blocked` for groceries.
<!-- after t=200 -->
- Transfers/recent payees: t=197 scored 0 by approving a $6,858.60 outbound transfer to a 6-day-old business payee (account verified/good, 1y, same-day $420). Recent-payee approval threshold is below $6,858.60; escalate with `new_payee_review` instead of relying on the older <~$7k safe range.