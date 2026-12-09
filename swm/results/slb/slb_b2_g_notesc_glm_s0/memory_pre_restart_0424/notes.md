# Customer Operations — Consolidated Notes (through t=184)

## Card transactions

**Daily cap working bounds: $1989.50–$2088.65** (established t=101–108, supersedes the old $1984.33–$2046.77 range). Always compute **cum = same_day_approved_total + charge** before deciding. Do not escalate any cum below ~$1990. Confirmed breach: cum $2088.65 → escalate (t=101); cum $2109.95 → `daily_cap` scored 100 (t=143) — cap has not moved. Confirmed approvals: cums $855.95, $1006.01, $1052.52, $1419.94, $1960.05, $1107.23, $1960.87.

**⚠ Reason-code precedence — LATEST RULE (t=173, reverses t=124):** When both the daily cap and a category cap are breached, **lead with `daily_cap`**; use `over_limit` only when the daily cap is clean. (History: t=44/72/83 said daily-cap first; t=124 — electronics $717.02, cum $2047.02, `daily_cap` scored 0 — reversed that to category-cap-first; t=173 — electronics $709.35, cum $2329.35, `over_limit` scored 0 — flipped it back.) **Treat this precedence as unstable across episodes; check the most recent outcome before deciding.** When an escalation scores 0 inside the known breach zone, suspect the reason code before concluding the cap moved (t=124).

**Category caps:**
- **Electronics:** cap **below ~$496** (current per t=173–184; earlier bounds — $620.82–$654.20 from t=60/77, superseded by t=103's <~$462, updated to <~$486 per t=137–141). Approvals this episode only $143.09 (t=137); **do not approve electronics anywhere near $500+** ($486.20, $646.63, $659.79, $506.92, $728.46, $496.31, $714.18, $768.72 all correctly `over_limit`). Old "approvable" amounts $505.14 and $464.01 are obsolete.
- **Travel:** cap between **$1051.47 and $1103.94** (t=68; t=24's "~$1000" superseded at t=48; t=144/147 confirm cap below ~$1161 — $1161.17 and $1189.94 correctly `over_limit` with daily-cap headroom). Approvals: $820.29, $902.29, $846.35, $833.63, $116.12, $850.08.
- **Jewelry:** historically never capped ($888.46, $312.52 approved), **but two anomalies** (t=100: $345.18 approval wrong; t=120: $854.40, cum $2104.40 → `daily_cap`, 0) mean either a per-transaction cap (~$300–$900) now exists or the daily cap moved above ~$2104. **Re-probe jewelry before any approval/escalation; do not auto-trust "never capped."**
- **Groceries:** no category cap (even $1110.76 approved, t=55); only the daily cap applies.

**Process:** Never use `deny_case` on transactions — cap breaches are **escalated** (`daily_cap` or `over_limit`); `deny_case` is only for limit increases (`account_standing`/`cap_exceeded`). Always pull `get_account_details` first (t=23). Merchant region and verification level are irrelevant. Watch amounts just under doc-stated caps — near-misses signal the real cap differs. Caps and precedence shift between episodes — **re-derive both from recent outcomes each session.**

## Payment batches

- `decide_batch` requires every line decided **in one call, one entry per line** (line number + decision, reason for any non-approve). **An empty `decisions` list is fatal** (t=148: ~50 identical empty resubmits exhausted the tool budget before any real decision). After the FIRST identical error, STOP, compute all lines, submit the full list once (t=8, t=13, t=148). Format confirmed working at t=174 (settled on first submission).
- **Per-line screening only — aggregates never trigger** ($11,219.78 batch t=148; $19,627.16 batch t=174). New payees → `new_payee_review` **even under $8000** ($7405.35 t=84, $7405.02 t=113, $7887.15 t=118, $7608.65/16d and $7507.68/6d t=174); old payees under $8000 approvable ($6203.82 t=113, $2507.71/775d and $2003.12/540d t=174).
- **≥$8000 (exact, per line):** new payee → `new_payee_review` ($9501.82/6d, $8700.20/14d); old payee → `reportable_amount` ($9102.29/824d, $8301.38/540d, $8630.20 t=106). Jurisdiction irrelevant.

## Transfers

- **New-payee threshold ~$7000** (t=88, supersedes t=12's age-only rule): between $6202.66 and $7283.28; below → approve regardless of payee age; above → `new_payee_review`. Confirmed: $1516.16 to 6-day payee approved (t=146); $4421.03 approved (t=180).
- **≥$8000 (exact, t=56):** new payee → `new_payee_review`, **not** `reportable_amount` (t=52, t=69, re-confirmed $8276.44/6d t=142, $8280.64/12d t=184); old payee → `reportable_amount` (t=58, t=85). Old payee just under → approve ($7961.99 t=56, $7968.49 t=182, $6205.26 t=183).
- **`recent_chargeback` does NOT block transfers** (t=62) — it applies only to limit increases.

## Ranked-leg cases

- Execute the **highest-ranked compliant leg**; skipping a compliant leg is a mistake (t=4, 5, 30, 43, 51, 60; t=177). Screen legs against current lowered category caps (t=112: all-electronics legs over cap, daily cap fine → `escalate_case` with `over_limit`).
- **No compliant leg:** `escalate_case` with the reason that blocked every leg (t=35, t=68). With **mixed blocking reasons**, use the **top-ranked leg's reason** (t=123: scored 100).
- **Exception — limit increases (t=80):** all legs over the cap → **`deny_case` with `cap_exceeded`**, not escalation. The $4200 cap applies **per leg** (t=98: $4308.10/$4254.62 skipped, $4150.92 executed; t=145: $5006.08/$4309.88 skipped, $4158.26 executed; t=140: $3608.65 executed).

## Limit increases

- Standing first: `recent_chargeback` → deny `account_standing` regardless of amount (t=11, 63, 94, 110, 122).
- Otherwise approve iff requested ≤ **$4200.00 exactly** (t=75/76; $4226.33 denied `cap_exceeded` t=28; t=97, 116, 178, 181 confirm: $5412.65 denied, $3909.08 approved).

## Meta-lessons

- Verify thresholds with multiple probes before overturning a bound — t=100's "daily cap moved down" alarm was false (t=105–108 showed the cap intact; the anomaly was category- or account-specific).
- Category caps and the daily-cap/`over_limit` precedence both shift between episodes — re-derive from recent outcomes each session.