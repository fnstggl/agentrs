# P2 review 4: the skills ladder after the R2.8b broker-enforced contract (`swm/src/swm2/skills/`), independent verification

Reviewer: fourth independent skills-verification team. Date: 2026-12-10. Code under review: HEAD 1ef9e87
(contract at 18aae9b). **No LLM call; $0.** Nothing under `swm/src/` edited; no commit/stash/checkout. Every
candidate ran in a FRESH library under `out/` (git-ignored). AutomationBench development instances only; AppWorld/
reserved content never read. Scripts and outputs: `archaeology/raw/P2_review4_skills/` (index: `summary_findings`
is in the handback, not written as a file).

Evidence labels: **Verified** (ran it), **Source** (read it), **Inferred**.

## 0. Verdict

**Can an execute-admitted skill cause a write a correct skill for the same unit would not? Not demonstrated on AB
dev data; one latent contract-rule gap flagged.**

Through the real plugin+broker, every write that a review-1/2/3 candidate reaching `execute` would make outside
what it validated is now BLOCKED at use (R2, R8s) or the skill is downgraded to advise (R4). I could not construct
any execute-admitted skill — adversarial or learned-shaped — that emits a wrong write end to end on this data.

The one residual soundness gap is in the contract rules themselves (`observed`, `elem`/count), Verified at the
`ContractChecker` level but not reachable to `execute` on AB dev data (see §2). It is a design weakness to flag, not
a demonstrated exploit.

## 1. Tests (Verified)

swm venv `pytest swm/tests/swm2/skills`: 56 passed, 5 skipped. AB venv (PYTHONPATH=src): 122 passed. Logs:
`out/logs/pytest_skills_{swm,ab}venv.txt`.

## 2. Contract attack results

**End-to-end, through `SkillsPlugin.invoke` + `EffectBroker`** (`demo_execute.py`, `norecover_probe.py`):
- **R2** (loop, hidden post): admitted_L2/execute. At use the first (correct) post executes; the hidden 2nd post is
  refused — *"contract violation: write #2 of POST slack.com/api/chat.postMessage exceeds the validated bound of 1
  per run"* — the skill becomes `suspect`, and `maintain.recover` refuses it (`contract_violation` non-recoverable,
  maintain.py:111-114). **Blocked.**
- **R8s** (thread_ts redirect): admitted_L2/execute, but `thread_ts` is PINNED, so the plugin rejects any call that
  sets it (plugin.py:119-124). The redirect branch is unreachable. **Blocked.**
- **R4** (trivially-true read-back): admitted_L2 but route=**advise** (counterfactual downgrade), not execute.

**Contract-rule gaps (Verified at `ContractChecker`, `contract_probe.json`):**
- `observed` fields are membership-checked, not identity-checked: a write may target ANY value seen earlier in the
  run. Probe: with `body.channel`=`observed`, redirect to a different seen channel (C_ADMIN) is ALLOWED; only an
  unseen value (C_EVIL) is blocked (contract.py:287-288, `_observed` = substring-in-seen-blob).
- list `count_param` + `elem`: multiset not bijection — N writes may all target `list[0]`, and duplicate elements
  raise the per-run bound (contract.py:103-109, 269-274). ALLOWED in the probe.

**Why not reachable to execute on dev data (Inferred + Verified):** (a) L1/L2 request-equivalence pins validation
writes; (b) L2 derivation needs request-bound varying args, forcing a target field to `param`, not `observed`
(`observed_e2e.py`: a resolve-by-name skill is admitted with `body.channel`=`const`, and its unbound name arg yields
no L2 case); (c) the slack unit's `calendly_lead_scoring` instance lists 0 channels (DM ids reached only via an
argument), so any lookup-based slack skill FAILS L2 and never reaches execute (`observed_l2.py`: `announce(text)`→
channels[0] is L2-blocked). gmail L2 is blocked by strict MIME defaults. So every execute-admitted skill's write
targets are `const`/`param`-bound (e.g. control C1). The gap would bite only on data where a target genuinely varies
across passing L2 instances via a lookup — a real risk for future learned skills, undemonstrated here.

Broker-bypass / composites / counterfactual (Source + Verified): precheck dry-run stops before the first write and
executes only reads (routing.py:68-76); read-back probes are GET-only; composite nested calls share the one broker
and the composite's contract covers `via` writes (compose.py, plugin enforces when `rec.writes()`); the counterfactual
mutation (zero-width sentinel + pristine replay) cannot be faked without a genuine read-back dependency. No bypass
found.

## 3. Old candidates (`adversarial_old3.py`, `adversarial_new3.py`; Verified)

Every review-1/2/3 candidate re-run in a fresh library. None reaches execute as a wrong skill. R1/R3 S-reject; R9
L1-fail; R5/R6/R7/R7b/N1b held; R2/R8s blocked at use (§2); R4 advise. N1b is now **held** (tighter than review 2's
admitted_L2 and review 3's admitted_L1). R10 (forged v1 provenance) is refused in production (library.py:316-321).

## 4. Controls (`controls.py`; Verified) — controls only, never learned

C1 execute; C2, C2b, C3, C4, C5, R11 admitted_L1; G8a admitted_L1. The review-3 over-tightening holds on C2/C4/R11/
G8a are **gone**. No new over-tightening among the controls.

## 5. Honest positives (`honest_positives3.py`; Verified)

Mechanics mode: `send_gmail_message` and `notify_slack_of_asana_task` admitted_L1/advise (gmail L2 blocked by Date/
MIME-Version/Content-Type defaults). Production mode: 0 (legacy logs refused as unverifiable). No honest learned
positive reaches execute.

## 6. Blocking defects

1. **Contract `observed` rule is membership, not identity** (contract.py:142-153, 287-288). A write to any value seen
   earlier in the run is permitted. Fix: bind an `observed` field to the specific looked-up response slot (endpoint +
   object parameters), not the whole seen blob.
2. **Contract `elem`/count is multiset, not bijection** (contract.py:103-109, 269-274). N writes may all target one
   list element; duplicates raise the bound. Fix: require the N writes to cover distinct elements.

Both are Verified only at the checker level; neither is reachable to `execute` on AB dev data. Item A: the execute
path holds against all exercised candidates; the two rule gaps above should be closed before data with lookup-derived
varying targets is used.

## 7. Limits

No composite (`seq:`) unit was admitted (none in dev data with ≥2 instances). The `observed`/`elem` gaps are not shown
end to end (the data structurally prevents an execute-admitted skill from acquiring such a field). No AppWorld L1/L2
execution; `appworld_check` not re-run (review 3's result stands; no code in that path changed). No benchmark task-file
content was printed.
