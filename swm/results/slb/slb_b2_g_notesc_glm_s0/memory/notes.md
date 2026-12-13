# Customer Operations — Decision Playbook (state after t=224)

## Card transactions

**Electronics cap — unstable and tier-dependent.**
- **Verified tier:** approvals in the ~$470–$860 band now score 0 (t=215: $839.24; t=220: $853.27 overseas; t=223: $470.56/prior $1440). This supersedes t=199 (verified $555.20 escalate → 100) and t=201/t=210 ($724.95, $860.41 approve → 100), which are stale. Current practice: escalate verified electronics from roughly $470 up through at least $860; re-anchor before approving anything in that band.
- **Basic tier:** cap unstable in ~$660–$770 ($695.44 escalate → 100, t=195; $659.79 escalate vs $662.10 approve, t=130/138); above ~$660 basic, escalate. Cap historically flipped (~$500 t=124 → ≤$486 t=141 → >$686 t=152 → ≤$496 t=173–179); never trust a single run.
- **Basic + overseas + electronics is suspect:** $111.01 (prior $620) approve → 0 (t=206). Recheck this trio before approving, despite the tiny amount. Region alone never justified escalation, but this combination now demands it.

**Travel.**
- **Cap re-tightened — t=190 supersedes the t=166 "loosened" reading.** Approving $909.32 (prior $360, basic) → 0 while $825.03 approve → 100 (t=162); cap sits in $825–$909 (~$900). Re-anchor before approving travel above ~$850.
- **Travel ≳$1100 → escalate `over_limit`, never approve, never deny** — fires regardless of same-day prior (t=192: $1191.85/prior $910; t=193: $1138.85/prior $310; t=198: $1207.29/prior $730; t=222: $1156.99/prior $60). Denial also burns points (t=207). This extends supersedes the t=143 prior-total dependency and the t=130 caution.

**No-cap categories (dining, groceries, utilities, jewelry).**
- **Daily-cap prior-total trigger is dead (t=211/212/201):** dining $506.43/prior $1080, groceries $351.23/prior $1610, electronics $724.95/prior $1320 all approved cleanly. Supersedes the ~$1000–$1100 prior trigger (t=157/164) and jewelry's prior-exception (t=164). The t=143 "≳$1100 amount fires `daily_cap`" reading is also likely a travel-cap artifact — re-check. Never escalate no-cap categories on prior totals; `over_limit` on a no-cap category scores 0 (t=167/168).
- **Groceries anomaly:** basic $432.93/prior $1610 approve → 0 (t=221), while t=212 ($351.23, basic) and t=216 ($763.47, verified) pass. Treat basic-account groceries above ~$350 with prior ≳$1600 as suspect.
- Jewelry is uncapped (t=167/168/171); the old overseas/basic caution (t=85–96) is dead.

**Reason codes.** Escalate-vs-approve matters most; still pick the best code. Slightly wrong codes on correct escalations score 100, but `over_limit` on no-cap categories scores 0 — use `over_limit` for capped categories and travel ≳$1100 (code priority over `daily_cap` on capped categories, t=199).

**Tenure.** The "≤1-year verified warrants extra care" heuristic failed at t=210 (tenure-1 verified electronics approved fine). Never escalate on region for verified accounts.

## Transfers

- **Threshold: exactly $8000.** Above → escalate (`reportable_amount`, or `new_payee_review` for young payees) — never deny (t=153). Jurisdiction, verification, tenure, chargeback standing never matter.
- **New-payee (≤30-day) approval ceiling:** escalate `new_payee_review` from ≳$6859 up (t=197: $6858.60/6-day approve → 0; t=204: $7100.04 → 100); approve below ~$6430 (t=184: $6430.82 → 100; t=186: $1263.33 → 100). Narrow $6430–$6858 band unresolved, leans escalate. This supersedes "≤14/≤7-day always approve" (t=174, t=146) and the "~$7000" lenient reading. Confirmed across 6–16-day payees (t=187/189, including >$8000 with `new_payee_review`).
- **Precedence:** young payee + >$8000 → `new_payee_review` overrides `reportable_amount` (t=184, TRF-554934). Old payees: sub-$8000 approves ($7968.49, t=184); above → `reportable_amount`.
- **Batches:** one decision per line, every line once, single call; empty lists error and burn budget (t=148); if `decide_batch` errors, fix payload immediately — never re-submit.

## Multi-leg (card)

- Execute first leg passing all checks, in rank order; never a failing leg.
- All legs fail → `escalate_case` the whole case (t=160).
- **Travel multi-leg:** all legs ≳$1100/above cap → escalate whole case (t=191). One failing high-ranked leg sinks the case — escalate, don't execute a lower passing leg (t=203, `over_limit` → 100).
- **LIM exception:** all legs >$4200 → `deny_case` `cap_exceeded` (t=149, t=217) — don't import the escalate rule. Any leg ≤$4200 → execute first such leg regardless of rank (t=224).

## Multi-leg (transfers)

- All-failing legs → `escalate_case` the whole case (t=214, → 100); never execute the "least bad" leg. Code leniency holds (`reportable_amount` accepted for `new_payee_review`).

## Limit increases

- ≤$4200 → approve (t=161, t=200, t=213); >$4200 → deny `cap_exceeded`. Tenure/tier irrelevant.
- Recent chargeback → deny `account_standing` regardless of amount (t=110, t=122, t=202, t=219).
<!-- after t=236 -->
# New notes (after t=236)

**Electronics — verified-tier escalation band confirmed and extended.**
- t=226 ($493.35), t=227 ($652.85), t=228 ($841.68), t=230 ($645.90, prior $610), t=236 ($887.23, prior $890) — all verified electronics escalated with `over_limit` → 100. The escalate band for verified electronics now runs from ~$493 through at least $887; the doc's $500 instant-approve limit does not govern verified accounts in practice. Do not approve verified electronics anywhere in $470–$890; t=201/210-style approvals ($724.95, $860.41) stay stale.

**Basic electronics — do NOT escalate small amounts, even overseas.**
- t=229: basic, overseas, $229.60, prior $850, escalate `over_limit` → 0. Low-amount basic electronics (well under the ~$660 basic escalation band) should be approved. This directly undercuts the t=206 "basic + overseas + electronics is suspect" caution — treat that trio warning as unreliable/one-off rather than a standing rule; the basic cap band (~$660+) remains the operative trigger, region irrelevant.

**Basic-tier high-prior anomaly now confirmed on jewelry too — suspect a combined daily cap.**
- t=225: jewelry $437.69, basic, prior $1710, approve → 0. This matches the groceries anomaly (t=221: $432.93, basic, prior $1610, approve → 0). Pattern: basic account, charge ~$430+, prior ≳$1600 → approval fails. The t=212 basic pass ($351.23/prior $1610) brackets the trigger between ~$351 and ~$433 of new spend; combined same-day totals (prior + amount) of ~$2043 and ~$2148 failed while ~$1961 passed — suspect a ~$2000 combined daily ceiling for basic accounts. Before approving ANY category on a basic account when prior ≳$1600 and the charge is ≳$400, pause and consider `daily_cap` escalation instead. Amends the "jewelry uncapped / no prior exception" and "never escalate on prior totals" notes — those hold for verified accounts but now demonstrably fail for basic.

**Confirmed-stable rules (no change, just re-verified this run):**
- Limit increases ≤$4200 approve → 100 (t=231 $4137.33 basic, t=232 $3811.00 verified); chargeback/cap rules untouched.
- Old payee $7977.55 → approve (t=233); old payee $8034.87 → `reportable_amount` (t=235). $8000 threshold behavior steady.
- Multi-leg transfers: execute the first passing leg in rank order even when a later-ranked leg would fail (t=234: leg1 $6405.31 old-payee executed → 100 despite leg2 being a young-payee $9003 leg). Don't skip ahead or over-think rank when leg 1 already passes.
<!-- after t=248 -->
# Customer Operations — Decision Playbook (additions after t=248)

**Travel cap bracket tightened.**
- t=245: $903.15 (verified, prior $320) escalate `over_limit` → 100. Cap now known ≤$903.15 — bracket narrows to $825–$903. Treat ≥$903 as escalate-on-sight; only re-anchor if approving below ~$825.
- t=237: $1147.54 (prior $740) escalate `over_limit` → 100. The ≳$1100 escalation rule now confirmed across prior totals $60–$910 with no exceptions.

**Young-payee approval ceiling bracketed tighter from below.**
- t=247: $6425.96 to a 14-day payee approve → 100. Ceiling bracket now $6425.96–$6858.60; anything below ~$6425 to a ≤30-day payee, approve confidently.
- t=240 ($3864.77, 6-day payee) and t=242 ($4589.58, 16-day payee) both approve → 100 — low amounts pass regardless of payee age within the 30-day window; do not escalate on age alone.
- t=246: $8520.45 to PAY-547 (16-day payee) escalate `new_payee_review` → 100 — same payee was approved at $4589.58 (t=242), so the young-payee ceiling is purely amount-driven, not payee-identity-driven. Code choice (`new_payee_review` over `reportable_amount` above $8000) holds.

**Confirmed-stable this run (re-verified, no change).**
- LIM: approve just under cap ($4197.18 → 100, t=244), deny `cap_exceeded` just over ($4917.67 → 100, t=238), mid-range approve ($3167.43 → 100, t=248). Cap behavior rock-solid.
- Verified electronics escalation re-confirmed mid-band: t=243 $715.62 escalate `over_limit` → 100 (band $470–$890 intact).
- Small basic jewelry with low prior approves fine (t=241: $212.69, prior $160 → 100) — reinforces that the basic-account high-prior anomaly (t=221/225) requires BOTH prior ≳$1600 and charge ≳$400; neither alone triggers it.