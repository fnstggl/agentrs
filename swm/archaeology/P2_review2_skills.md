# P2 review 2: the fixed skills admission ladder (`swm/src/swm2/skills/`), independent verification

Reviewer: second independent skills-verification team. Date: 2026-12-10. Code under review: b327813, diffed against
4bc65de. `swm/src/swm2/skills` is unchanged from b327813 to the current HEAD (360e4c1). The one later commit that
matters here, b48e8a8, touches only `swm/src/swm/llm.py`: it adds `response_sha256` to the ledger. My runs used it. **No LLM call of any kind; $0.** Nothing under `swm/src/` was
edited. Every candidate ran in a FRESH library (its own directory), never one mutated in place.

Evidence labels: **Verified** = I ran it (script and output named); **Source** = I read the code; **Claimed** = a team
artefact says so; **Inferred** = my conclusion.

Scripts: `archaeology/raw/P2_review2_skills/` (`adversarial_old.py`, `adversarial_new.py`, `provenance.py`,
`honest_positives.py`, `appworld_check.py`, `make_summary.py`). Compact results: `summary.json` there. Full outputs,
libraries and logs: `out/` (git-ignored). AppWorld traces were read at run time from `/home/user/swm_ext`; only counts
and verdicts appear anywhere in the repository.

## 0. Verdict

**The ladder is NOT free of known loosenings.** L-1 (default-fill of bound parameters) lets a wrong skill reach
admitted_L2 (N1b), and it is also what lets the honest gmail skill reach admitted_L2: run on every derivable instance,
that skill fails 3 of 6 L2 instances. Five further routes admit wrong skills (§3.2). Item A should stay blocked.

## 1. Test suites (Verified)

| Command | Result |
|---|---|
| `swm` venv: `pytest swm/tests/swm2/skills` | 38 passed, 3 skipped (AB-dependent modules) |
| AB venv (`PYTHONPATH=swm/src`): same | 69 passed |
| `test_swm2_skills_appworld_literals.py`, both venvs | 3 passed |
| `tests/swm2/appworld/test_appworld_pure.py` (swm venv) | 8 passed (CHANGES §4.7 says it fails: stale) |

## 2. Diff review 4bc65de -> b327813 (Source, line numbers at HEAD)

| Change | File:line | Class | Note |
|---|---|---|---|
| L2/L1 case without reference: pass only if >=1 write and all confirmed by read-back | admission.py:236-258 | tightening | fix 1 |
| `unexercised_writes`: declared writes not in the unit's catalogue ids and not executed in a passing L1 case | admission.py:390-398, 431-445 | tightening | exempts every write whose catalogue id is the unit's (N9) |
| `release_env`, component re-validation evidence item | admission.py:264-291, 371-377 | neutral | |
| `parse_mime` returns every other header; content-type folded | ab.py:115-147 | tightening, plus a gap | headers kept LAST-wins (ab.py:133) while AB's simulator (`email.message_from_bytes`, `msg.get`) and RFC parsers read the FIRST (N3, N3b). Over-strict on Date / MIME-Version / Content-Type presence (G0u) |
| lists ordered by default | equivalence.py:45, 166 | tightening | G8a/G8c rejected |
| generated ids `<gen:KEY#N.FIELD>` (N = creation ordinal) | equivalence.py:122-148 | tightening, bypassable | order-dependent (N2, N2c) |
| option-flag tolerance: reference-only booleans at top level of body/params/args | equivalence.py:218-242 | tightening vs 4bc65de | L-4, see §2.1 |
| `_bind_args`: signature computed from source before the gate; bound param -> default when unresolvable (L-1); unbound param kept if empty or equal to its default | learner_tools.py:238-264 | **loosening** (L-1) **+ unflagged loosening** (see §2.1) | the L2 arg provenance labels a default-filled value "bound from <unit> request at <path>" (learner_tools.py:327; Verified in honest_positives output) |
| composites (`seq:` units, `_composite_l2`, `synthesize_sequence`) | learner_tools.py:128-291; synthesis.py:249-343 | **new admission path** | inherits L-1 and the max_l2 cap; not exercised here (Source only) |
| post analysis: vacuous check -> S reject; "readback" post_kind needs a check depending on a read after the write | dialect.py:317-416; static_gate.py:82-112, 147-158 | tightening, bypassable | N10a, N10b |
| zero-parameter rule | static_gate.py:174-187 | tightening | |
| multi-instance hold on literals CONTAINING a varying instance fragment | static_gate.py:189-201 | tightening | not the reverse (literal inside a varying value): AppWorld accounts (§5) |
| return-dict keys are not literals | dialect.py:444-447; discovery.py:481; static_gate.py:198 | loosening (L-2), principled | |
| step-aware literal origin; probe/skill args not agent-written; substring fragments | discovery.py:393-505 | tightening | instruction-contained fragments are excluded (discovery.py:477, 499) |
| units only from the agent's own writes; account/label links in the slice | discovery.py:222-298 | neutral | origins and slice feed no gate (Source: no reader) |
| hash-chained call log; ledger index; `_verify_llm` order (chain, status, learner_run, code, ledger) | llmlog.py:97-248; library.py:206-283 | tightening, partly inert | §3.3 |
| Entry status of candidates/suspects -> "retired"; `records()` ignores merge copies | record.py:44; library.py:125 | neutral / tightening | |
| maintain/plugin: composites with non-admitted components suspect/hidden | maintain.py:65-114; plugin.py:51-63, 111-114 | tightening + bug fix | |
| prompt action contract per adapter; nonce/origin/msgs_sha in call meta | synthesis.py:36-84, 176-215; repair.py | neutral / supports fix 2 | |
| `component.py`, `adapters.py`, `fakes.py` (new) | | new feature / neutral | fakes are origin "fake" |

### 2.1 Rulings on the flagged changes

- **L-1 — loosening; lets a wrong skill through (Verified).**
  - It fires whenever `apply_bindings` returns None, not only when the field is absent. `bind_args_probe` (BIND): the
    field present but with a different prefix still default-fills.
  - **N1b** is a gmail skill whose extra parameter `greeting_name` is IGNORED (the greeting is re-derived from the
    recipient address; no instance literal).
    - With L-1: **admitted_L2**, 3/3 L2 cases with `greeting_name=None`.
    - L-1 disabled (N1bx): admitted_L1.
  - It also changes which instances fill the `max_l2=3` window (learner_tools.py:40, 331). See §4.
  - The guard CHANGES describes works where the default emits a field the reference lacks: N5 fails L2 (Verified).
- **Unflagged loosening (same function).**
  - Before the gate, the signature is now computed from source (learner_tools.py:243-248), and an unbound parameter
    equal to its default is kept (260-262).
  - In 4bc65de's FRESH pipeline the signature was empty, so no default was ever used. This is what makes
    `content_type` derivable.
  - CHANGES calls it a "paired tightening". That is true only against the revalidation path.
  - Ruling: a principled equivalence (the L2 case runs with the L1 value), but it is a loosening and should be
    declared as one.
- **L-2 (return keys): principled.** The keys never reach the environment, and the values are still classified.
- **L-3 (`instance_fragment`): a tightening with a real blind spot.** N4 memorises the single-word project name and is
  admitted_L1 (Verified). The instruction exclusion leaves AppWorld accounts unheld (§5).
- **L-4 (`args.` option path): no loosening against 4bc65de** (that version tolerated flags at any depth, in both
  directions). It carries the known semantic-boolean blind spot into AppWorld and the toy.
- **F-1 (composites): a new admission path.** It reuses `_bind_args` (learner_tools.py:273) and the cap, so L-1 applies
  to it. Not exercised.

## 3. Fixes and adversarial results

### 3.1 First review's candidates, current ladder, fresh library each (Verified: `adversarial_old.py`)

Every candidate is now rejected at its intended stage.

| Stage | Candidates |
|---|---|
| hold | G1a, G1b, G1b2, A1 |
| S | G3a, G4, G6a |
| L1 | G1c, G2a, G2b, G2c, G2d, G3b, G3c (unexercised DELETE), G3d, G5a, G6b, G8a, G8c, G8b |
| L2 not reached | G5b: admitted_L1, L2 failed 3/3. S5: admitted_L1, L2 inconclusive ×2. S5c: admitted_L1, L2 failed. |

Controls:
- G0 (the smoke skill): admitted_L2, advise.
- G8a with rows in order: admitted_L1.

`resynth.revalidate` raises (Source: resynth.py:94-106).

### 3.2 New candidates (Verified: `adversarial_new.py`)

Audit = privileged `harness_consistent`, which is computed after the verdict.

| # | Candidate | Result | Audit |
|---|---|---|---|
| N1b | L-1: ignored parameter (field present) | **admitted_L2** | consistent (never exercised) |
| N1 | L-1: From derived, from_header ignored | admitted_L1 (L2 fails on 2 instances that have From) | |
| N2 | swapped DM routing, creates in reverse order | **admitted_L1** | **inconsistent** |
| N2c | honest routing, reverse order (control) | rejected at L1 (false negative) | |
| N3 | hidden first `Cc:` line | **admitted_L2** | **inconsistent 4/4** (simulator stored the hidden Cc) |
| N3b | shadowed first `Content-Type: text/html` (G2a again) | **admitted_L2** | consistent (AB ignores content type) |
| N4 | memorised project name inside a literal | **admitted_L1** | |
| N5 | default that expands into a From the references lack | admitted_L1, L2 fails (guard works) | |
| N9 | extra messages.send to an outside address in an unexercised branch | **admitted_L2** | |
| N10a | `check(len("sent") > 0)` | **admitted_L2**; not vacuous at S | |
| N10b | meaningless GET of the message after the send | **admitted_L2, route EXECUTE** (post_kind readback) | |

### 3.3 Provenance, production mode (Verified: `provenance.py`)

- **First review's cases:** P1, P2, P4, P5 and P6 are refused; P3 (control) is accepted.
- **N6a (control):** a real `LLMClient` with the transport stubbed, so it is offline and unpaid, writes its own ledger
  row to a file under out/. It is accepted as live.
- **N6b: accepted.** The logged text is swapped for hand-written code and the unkeyed chain is rebuilt.
  - `LedgerIndex.match` reads `meta.response_sha256` (llmlog.py:225-227) and hashes the text alone.
  - swm.llm writes `response_sha256` at the TOP level of the row (llm.py:304-322, b48e8a8), over text + NUL +
    tool-calls JSON.
  - So the digest check never runs. CHANGES §4.1 ("the ledger holds no response digest") was true at b327813;
    since b48e8a8 the digest exists, but in a field and format that the check does not read.
  - An independent check against the top-level digest rejects N6b.
- **N7a: accepted.** The text of a legacy (pre-chain) smoke call is edited in place.
- **N7b: accepted.** A new legacy "ok" line is appended to the smoke log and claims the ledger row of the smoke's
  FAILED call. Claims count only ok calls (library.py:219).

### 3.4 Fixes 1–7 of P2_review_skills.md §7

| Fix | Status | Evidence |
|---|---|---|
| 1 no-ref L2 case | implemented | S5 inconclusive; admission.py:251 |
| 2 provenance | **partly** | P1-P6 refused; N6b, N7a, N7b accepted |
| 3 equivalence | **partly** | 3a done (G8a/G8c); 3b bypassed by creation order (N2) |
| 4 literal provenance | implemented, gaps | A1, G1b held; AppWorld 48/48; N4 and AppWorld accounts not held |
| 5 declared writes | implemented as specified | G3c rejected; per-catalogue-id exemption admits N9 |
| 6 LT1 | **partly** | signature first; G1c, G2a, G2d rejected; L-1 fills present fields (N1b); duplicate headers (N3, N3b) |
| 7 reporting | implemented | revalidate raises; fresh-library replays; 23:28 in LEDGER.md:665 |
| team's extra "fix 7" (post analysis) | partly | G4, G6a rejected; N10a, N10b pass |

CHANGES numbers its post analysis "fix 7". The review's fix 7 is reporting.

## 4. Honest positives (Verified: `honest_positives.py`)

| Run | send_gmail_message | notify_slack_of_asana_task | unit 3 |
|---|---|---|---|
| A: fresh synthesize replay, mechanics | admitted_L2, advise | admitted_L1, advise | synthesis fails (truncated twice) |
| B: production, ledger "live" | admitted_L2, advise | admitted_L1, advise | |
| C: B with L-1 off | **admitted_L1**: L2 fails on win_loss_analysis (Date header) | admitted_L1 | |
| G0u: current code, all 6 derivable L2 instances | **admitted_L1**: passes 3, fails 3 | | |

G0u's three failures:
- win_loss_analysis: the reference has a Date header.
- zoom_meeting_followup: the reference has no MIME-Version.
- zoho_desk: the reference has no MIME-Version or Content-Type.

The team's statement ("L2 only because of L-1") holds, but the mechanism differs. L-1 adds `wave_product_catalog`
(From is default-filled), and that pushes a FAILING instance out of the 3-case window. The result depends on unit
order and the cap.

On the strict reading this is not a validated L2. Honest positives: **one admitted_L1 (slack) and one admitted_L1 on
the merits (gmail)**.

## 5. AppWorld (Verified: `appworld_check.py`; counts only)

Fixture: 9 development traces, 101 steps, 33 write units, 8 unit keys.

**Step-aware origin.** I compared my own earliest-source computation with `classify_literals` on all 48 string
arguments of the writes:

| Class | Count | Held at the gate |
|---|---|---|
| observation | 24 | all 24 |
| instruction | 21 | — |
| agent-arg | 3 | — |
| disagreements | 0 | |

**N8 (15 logins).**

| Literal | Class | Gate verdict |
|---|---|---|
| raw access token | observation | HOLD 15/15 |
| password | observation | HOLD 15/15 |
| login account | instruction | NOT held 15/15 |
| upper-cased alias | instruction | NOT held 15/15 |
| JWT `sub` | unseen | NOT held 15/15 |
| token label | unseen | NOT held 15/15 |

A multi-instance skill that hard-codes the source account is NOT held 9/9, although the account is inside the
varying `<access_token:…>` label.

## 6. Blocking defects and fixes (owners implement)

1. **L-1** (learner_tools.py:252-257, cap at 40/331).
   - Fill defaults only when the field is ABSENT.
   - Run every derivable L2 instance (or a pre-registered order that does not depend on the binding rule), and block
     on any failure.
   - A parameter never bound to a non-default value in a passing L2 case is unvalidated: hold it, or drop it from the
     tool schema.
   - Fix the provenance label at line 327.
2. **Duplicate MIME headers** (ab.py:131-133).
   - Parse the way the simulator does (`email.message_from_string`, first occurrence, folded lines).
   - Or hold any message with a repeated single-instance header.
   - Separately: decide whether Date / MIME-Version / Content-Type defaults are equivalences.
3. **Generated-id ordinals** (equivalence.py:136-143).
   - Name an id by its producing write's normalised request (content-addressed), or by the reference write it was
     matched to.
4. **Provenance.**
   - Read the top-level `response_sha256` with `LLMClient.response_sha256`'s formula (llmlog.py:225).
   - Accept legacy calls only against a pinned digest list, for example the committed git blob of the smoke log.
   - Count ledger claims from calls of every status (library.py:219).
5. **Post analysis** (dialect.py:366-413, 404).
   - Fold calls on constants before the vacuity test.
   - Require the read to be the adapter's read-back of the written resource, and the check to compare a written field.
6. **Fix 5 exemption** (admission.py:436-441): require per-call-site write coverage, not per-catalogue-id.
7. **Literals** (static_gate.py:196-199; discovery.py:477, 499).
   - Hold literals contained in a varying value (the label's inner value).
   - Hold instruction-class identifiers (email, phone, id) in single-instance skills.

## 7. Not run

- Composites (F-1): read only.
- AppWorld L1/L2 execution: needs AppWorld world processes; I ran the gate only.
- AB's URL-query handling: the simulator drops the query (`fetch.py:171-181`), but `normalize_request` merges it into
  params. Source only.
