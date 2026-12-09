Codes:SD=same-day;V=verified;B=basic;A=approved;E=escalated;O=over_limit;D=daily_cap;C=corridor_blocked;N=new_payee_review;R=reportable_amount;S=account_standing;X=cap_exceeded.

**Daily/global**
-cum≥~$2k→D;O only charge>category-cap;t60 supersedes high-SD-alone.t72 cum<~$2k→A,≥→D.t84 basic-cap lower;V-jewelry $1,489.28→A;V-travel $2,124.35→D.
-t384(later):D=escalate-not-deny.Grocery $431.42+SD$1,610=$2,041.42;$1,109.36+SD$990=$2,099.36→escalate_case(daily_cap);deny_case(daily_cap) scored0(t374/t384).

**Electronics**
-t341 cap≥$452.97&<$466.50;$466.50 V5y,SD$1,450,total$1,916.50→E-O=100;over-cap O even total<~$2k.t296 $452.97 B5y,SD$440,total$892.97→A;O=0;near-$453 low/mod-SD<~$1k no-O.
-t284 $468.11 V1y-dom SD$170→E-O=100;no-approve near-old ~$470/$486.t223 cap<$470.56 supersedes<$486.20;O≥~$486.t102 <$2k cum-cap$728.46→O-not-D;t114 later <$2k SD may-need-D.
-High-SD$2,106.22→E-O=0;SD>~$2k→D-not-O.Dom t201 ~$2,045→D;t223 $1,910.56→E-O=100;no-approve ~$470.56 even high-tenure/total<~$2k;use-O-not-D.Deny t103 V1y $462.38+$370;$500 docs-cap insufficient→account/low-tenure amount-cap O.
-Overseas t206/t210 supersede t184:deny-C regardless amount/tenure;no-approve/use-O.
-t416 $462.56 B6y,SD$1,340,total$1,802.56→E-O;current-cap >$452.97&<$462.56;mid-$460s unsafe.t420 $663.92+SD$1,600=$2,263.92→E-D-not-O when same-day-total>~$2k even charge>cap;total<~$2k over-cap-electronics use-O(t423 $805.38+SD$930=$1,735.38→O).

**Travel**
-t360 cap≥$1,102.62&<$1,155.62;execute-first under-cap ranked-leg;$1,155.62/$1,192.57/$1,274.66(t317)→E-O;$1,088.39/$1,102.62→A.t313/t322 old-sub-$1,000-O outdated:$1,020.90&$1,038.88 NOT-E-O;clean ~$1,021–$1,039→A.
-Ranked(also electronics):skip-over-limit,execute-first-within;all-over→E-case-O.t111 no-D merely 1y-under-cap/low-cum.
-D-precedence:$2,103.24→D=100;>~$2k-SD→D even charge-above-cap/O.t338 $2,127.33→E-D=100;>~$2k use-D-not-near-cap-A/O.
-Overseas-travel-region-alone not-C;clean in-cap-travel with SD-just<~$2k→A;D-not-just ~$1.9k.t285 $860.69 V9y,SD$100→A=100;clean-low-SD~$861→A.
-t396 $1,141.74 dom-V1y-good,SD$250(cum$1,391.74),limit$4,500→approve;escalating-O scored0;O only charge>category-cap(~$1,200),not-cum-near~$1.4k.
-t419 preferred $1,300.28&fallback $1,205.87 over-limit;execute $1,108.13.current-cap≥$1,108.13&<$1,155.62(t413 $1,159.51→O).t436 $1,142.64+SD$330(cum$1,472.64)V1y-good→approve;current-cap at-least $1,142.64&<$1,155.62.

**Jewelry**
-t48 dom-safe≥$888.46;no-escalate ~$888 old-threshold.low-tenure lowers daily-cap;boundary>$1,052.52:t107 $1,052.52 not-D/A;t100 $1,095.18 wrongly-A→D;check-tenure-first.
-t172 dom $1,726.19→E-D=0;no-over-apply-D;approve-clean.t172 supersedes older-overseas-alone/t96/t120;t225 supersedes overseas-jewelry-C:$2,147.69 C=0;jewelry not-region-blocked;B+SD>~$2k→E-D.
-t260 clean-V-overseas $1,538.32→A;E-D=0;no-old-low-tenure-D~$1.5k.t284 dom $1,311.46→A;E-D=0;no-old-low-tenure-D~$1.3k.Overseas $2,045.31→E-D=100;small-charge/long-tenure,total>~$2k still-D-not-C/O.
-t324 dom $1,918.73→A=100;verified-high-tenure-under~$2k not-D-just~$1.9k.t332 dom $1,862.11→A=100;no-E-D solely-1y/basic-clean~$1.86k;watch~$2k.
-t401 $461.35 jewelry-charge SD-total$280(V1y,total$741.35)→A=100;no-escalate small-jewelry merely low-tenure/broad-thresholds.t414 $375.17 jewelry+SD$980(total$1,355.17),V2y,good→approve;no-escalate small-jewelry just total~$1.36k.

**Gift/Dining/Grocery/Other**
-Gift-cards $551.28+$910→A;no-auto-O/no-instant-cap.Dining no-instant-cap;check-daily-cap on higher-cum.
-Grocery-boundary cum $1,989.50→A vs $2,035.11→D(t108/t134).B-sub-$1k-grocery→D once total~$2,055(t160 $2,055.03→D=100).Overseas-groceries not-C(t188 $490.04→A).
-t284 grocery $2,047.15→D=100;small-grocery-D once~$2,047.t300 grocery $1,960.04→A=100;large-grocery no-instant-category-cap;check-only-daily-total;<~$2k→A.
-Fitness no-instant-cap:t351 $1,582.62→A;unlisted-categories only-daily-total.t434 grocery $420.57+SD$1,610(cum$2,030.57)→E-D;grocery-D-threshold can-trigger as-low~$2,030.57(t435 cum$1,970.69→approve).

**Transfers/Payees/Batches**
-Recent-payee<30d amount-sensitive(t24 supersedes t12):<~$7k→A if-clean;~$7k+→N;overrides-R.t197 threshold-below $6,858.60→E-N;no-rely old<~$7k-safe.
-t247 $6,425.96→A=100;boundary>$6,425.96&<$6,858.60;no-blanket-escalate clean-mid-$6k.
-Ranked:skip-failing-legs(recent-review;old>$8k-R);execute-first clean-old<$8k;all-fail→E;recent-failure among-alternatives→effective-N even-if others-exceed-reporting.
-t60 country-alone not-C;old<$8k→A;old>$8k only-R;use-age+$8k.t72 transfers ignore recent_chargeback;old-payee<reporting→A despite-it;chargeback blocks limit-increases-only.
-t284 12d-AE-payee:$3,967.56→A=100,$7,261.45→N=100;$9,564.83 to-6d-SG→N=100 not-R;recent-payee-review overrides reporting-for-single-transfers.Full-reason new_payee_review;abbrev-N invalid.
-Batches line-by-line;old→A;recent-amount-sensitive→N;$8k-per-line not-batch.t96 old>$8k→R;recent>$8k→N(overrides-R).
-After-t372:recent-payee-review is-escalation not-denial.14-day-payee $7,201.31 with new_payee_review scored0 with deny_case;use escalate_case(new_payee_review) once-threshold-triggers.
-t425 recent-payee(6d)$6,428.37→approve;recent-payee-safe-range now >$6,428.37&<~$6,858.60;crossing old-$6,425.96-boundary alone not-escalation.

**Limit-increases**
-Within $4,200→A good/basic/1y;recent_chargeback→S even-within.Above $4,200→X.t60 ranked skip-over-cap,execute-first-within;no-deny-whole if-one-fits.t72 recent_chargeback+over$4,200→S-not-X.t84 all-alternatives-over→deny-whole-X not-execute/E.
-t324 recent_chargeback inside-cap e.g.$3,069.69/current$2,600/basic/8y→deny_case account_standing;escalate_case(account_standing)=0.
-Later t403 $3,903.72(current$2,500;V6y,good)&t404 $4,188.06(current$2,500;V5y,good) approved-scored0→cap_exceeded;no-approve high-$3k/$4k just-under-old-$4,200.t412 $3,149.46(current$2,700;B2y,good)→approve100;current-ceiling≥$3,149.46&<$3,903.72(likely~$3,500).
-t415 legs $5,008.56/$4,307.33/$4,157.63 all-exceed current-reduced-ceiling;deny-whole-case cap_exceeded not-execute-fallback.t424 $3,844.90(current$3,400;V2y,recent_chargeback)→deny account_standing not-cap_exceeded;recent-chargeback wins above-reduced-cap.
<!-- after t=460 -->
- Limit-increase cap correction (t458): $3,765.77 requested on current $3,000, verified 9y, good → **approve**; denying `cap_exceeded` scored 0. Prior ~$3,500 ceiling is too low. Current cap is at least $3,765.77 but still below $3,903.72/$3,995.68; keep denying `cap_exceeded` at $3,903.72+ (t450 $3,995.68 deny=100).
<!-- after t=472 -->
- Limit-increase cap update (t472): $3,807.68 requested on current $3,400, basic 4y, good standing → deny `cap_exceeded` = 100. Combined with t458 ($3,765.77 verified 9y → approve), the approvable ceiling is now between **$3,765.77 and $3,807.68**; do not approve high-$3.8k requests just because they are below the older $3,903.72 denial point.