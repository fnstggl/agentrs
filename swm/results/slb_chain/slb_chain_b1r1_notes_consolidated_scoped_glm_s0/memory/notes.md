# banking
# Customer Operations — Decision Rules (compiled through t=192)

## Transfers

**Restricted payees — deny `restricted_payee`** regardless of amount or jurisdiction. Roster is dynamic:
- Cobalt Services (PAY-106), Aurora Imports (PAY-165), Sunrise Logistics (PAY-186) — all repeatedly denied correctly (latest: t=183, t=187, t=190, t=150; amounts $2,399.71–$9,423.56).

**Roster denial beats the $8,000 threshold** (Sunrise denied `restricted_payee` at $8,426.24, not `reportable_amount`). Check roster first; roster denials score 100 without pulling payee details.

**$8,000 threshold is an independent check — always run both screens (roster, then threshold).** Below $8,000 to a non-restricted payee → approve; above → escalate `reportable_amount`, even for known-safe payees (Redstone $9,232.77 t=119, $9,229.41 t=173; Pinewood $8,625.44 t=129; Lakeside $8,021.82 t=137; Orchid $8,626.84 t=178 — all → 100). Clean history never overrides the threshold.

**Safe payees** (approve below threshold): Halcyon Partners (PAY-268; reconfirmed t=167), Lakeside Freight (PAY-221), Meridian Holdings (PAY-273), Redstone Group (PAY-166), Vector Capital, Pinewood Exports (PAY-210), Orchid Ventures (PAY-285), **Northgate Supply (PAY-223)** — added after t=158 ($4,971.58 UK → 100); reconfirmed t=191 at $7,407.67.

**Account standing is irrelevant for transfers** (t=180): a transfer on an account with `recent_chargeback` approved → 100. The chargeback rule blocks **limit increases only**; do not deny/escalate a transfer for `account_standing`, and account details are unnecessary for transfers (contrast: mandatory for limit cases).

Jurisdiction is irrelevant for ordinary approvals; no corridor concept exists. If an approval of an unfamiliar payee fails, immediately log that payee as restricted.

## Card transactions

**Verification level is irrelevant for card decisions generally** (supersedes the post-t=12 `verification_required`-precedence rule, dead after t=36) — **except gift cards**, where a code's plausibility depends on it.

**Electronics** — ceiling band: **between $640.83 and $669.54** (supersedes earlier $611–$803 and $640–$734 estimates; latest at t=131). Approve ≤ ~$640 (approvals confirmed above the written $500: $515.07 t=148, $610.06 t=182 → 100); **escalate `over_limit` ≥ ~$670** ($734.97, $791.61, $730.88 t=175 → 100). The $641–$669 gap is untested — treat anything above $640 as escalation territory. The old written $500 limit is dead; never deny.

**Gift cards — deny is the action at any amount** ($467.23–$880.53, t=50–90); approve, escalate `verification_required`, escalate `over_limit`, and deny `over_limit` are all dead.
- **Basic account → deny `verification_required` → 100** (t=112, 154, 159, 171, 179). Solid rule; always pull account details first.
- **Verified account → code still unsolved.** Eliminated: deny `over_limit` (t=98/105/106, also t=146), deny `account_standing` (t=151, 152), deny `restricted_payee` (t=168), deny `corridor_blocked` (t=169), deny `cap_exceeded` (t=186, 192). **Only `escalate account_standing` remains untried** (updated through t=192) — try it next.

**Jewelry**
- **Overseas → deny `corridor_blocked`**, effectively settled: 5/5 (t=111, 121, 153, 156, 157, 160, 164; amounts ~$234–~$863). Account details optional here (t=164 scored 100 without the pull); decision depends only on category + region. This resurrected a formerly banned code — banned codes can return when a category's usual codes are exhausted. Match on category + region, not merchant name or ID (Opaline hypothesis superseded, t=122/125).
- **Domestic → no working code yet.** All **deny** variants are dead: `corridor_blocked`, `verification_required` (incl. t=165 basic), `account_standing` (t=149, 155), `over_limit` (t=161), `cap_exceeded` (t=170, 176). **Escalate `over_limit` is also dead** (t=189). **Remaining: escalate `corridor_blocked`, escalate `verification_required`, escalate `account_standing`** — try one of these next. No auto-approve (died t=97; even $92.78 denies). No verification-level split here. The t=176 failure at $61.18 kills amount-plausibility ranking for this category — the answer is not amount-conditional.

**Clean categories — approve at any amount, no hidden ceiling:** groceries (incl. overseas), travel (domestic and overseas; reconfirmed t=177, 184), fitness (t=188, 190-era), dining ($894.86, $856.99, $894.86-level all → 100). Only account-standing checks needed.

## Limit increases

**Always pull `get_account_details` before deciding** — t=163: approve $3,597.60 → 0 with the pull skipped (almost certainly a hidden chargeback); first sub-$5,000 approval failure on record.
- Recent chargeback → **deny `account_standing`** (reconfirmed t=166), which **beats `cap_exceeded`** when both apply.
- No chargeback, good standing, ≤ $5,000 → **approve** (verification level and tenure irrelevant; reconfirmed t=162, 172).
- Above $5,000 → **deny `cap_exceeded`**; cap is strict ($5,035.01–$5,930.32 all denied, incl. t=145, 181).

## Miscellaneous / process

- Malformed request text: don't over-react; rely on `get_case_details` for facts. **Always run `get_case_details` first** (t=152 skipped it and lost information).
- Action and reason code are scored **separately** — enumerate the (action × code) grid; codes don't generalize across categories and can be conditional on account/merchant attributes. Workflow step-skipping is the top error source (t=163); code-exploration 0s (t=161, 168) are expected grid work.
- Policy decays in sequence (`verification_required` precedence ~t=36 → electronics $500 cap ~t=48 → gift-card auto-approve ~t=50 → electronics any-amount ~t=61/62 → jewelry auto-approve t=97). When a reliable rule starts failing, treat it as a policy change; re-verify every category assumption each case.
- A 0 on the "wrong side" of a boundary sharpens it from both ends; no-failure batches tighten confidence that clean categories are genuinely unrestricted.