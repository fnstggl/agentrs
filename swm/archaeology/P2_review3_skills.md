# P2 review 3: the skills admission ladder after the review-2 fixes (`swm/src/swm2/skills/`), independent verification

Reviewer: third independent skills-verification team. Date: 2026-12-10.

Code under review: the skills code at f941a9d ("review-2 blocking defects 1-7 fixed"). It is unchanged at the current
HEAD, 582bfb9, and in the working tree: `git diff f941a9d HEAD -- src/swm2/skills` and
`git diff HEAD -- src/swm2/skills` are both empty.

**No LLM call of any kind; $0.** Nothing under `swm/src/` was edited, and I made no commit, stash or checkout. Every
candidate and control ran in a FRESH library (its own directory under `out/`). AutomationBench (AB) development
instances only. AppWorld traces were read at run time from `/home/user/swm_ext`; only counts appear anywhere.

Evidence labels:
- **Verified**: I ran it (script and output named).
- **Source**: I read the code.
- **Claimed**: a team artefact says so.
- **Inferred**: my conclusion.

Scripts are in `archaeology/raw/P2_review3_skills/`:

| Script | Purpose |
|---|---|
| `_common.py`, `skills_src.py` | Shared helpers and the hand-written sources |
| `controls.py` | Over-tightening controls |
| `adversarial_old3.py` | Every review-1 and review-2 candidate |
| `adversarial_new3.py` | New candidates |
| `demo_execute.py` | Use-time consequence |
| `provenance3.py` | Provenance, production mode |
| `honest_positives3.py` | Honest positives |
| `hold_diagnosis.py`, `ablate_vvword.py` | Cause of the over-tightening |
| `appworld_check3.py` | Copy of review 2's AppWorld check, output path changed |
| `explore_units.py`, `vv_word_probe.py`, `bind_probe.py` | Probes |
| `make_summary3.py` | Builds the compact results, `summary.json` |

Full outputs and logs are in `out/`, which is git-ignored.

## 0. Verdict

**Is the ladder free of known loosenings that admit a wrong skill? No.**

Four routes admit a wrong skill at **admitted_L2 with route `execute`**: R1, R2, R4 and R8s (§4). Through the
knowledge plugin's real execution path, R1 and R2 send their hidden second post (Verified, `demo_execute.py`).

Further routes admit wrong skills at admitted_L1 (advise): R5, R6, R7, R8, R9 and N1b. A hand-written skill with forged
v1 provenance is accepted in production mode and reaches admitted_L2/execute (R10).

The ladder also over-tightens. A new literal rule holds review 1's honest Sheets control. That control was admitted_L1
in review 2 and is now held. Item A should stay blocked.

## 1. Test suites (Verified)

| Command | Result | Log |
|---|---|---|
| `swm` venv: `pytest swm/tests/swm2/skills` | 45 passed, 4 skipped | `out/logs/pytest_skills_swmvenv.txt` |
| AB venv (`PYTHONPATH=swm/src`): same | 88 passed | `out/logs/pytest_skills_abvenv.txt` |

## 2. Review 2's seven blocking defects at HEAD

| # | Defect | Ruling | Evidence (Verified unless marked) |
|---|---|---|---|
| 1 | L-1 default fill | **partly fixed** | See below |
| 2 | Duplicate MIME headers | **partly fixed** | See below |
| 3 | Generated-id ordinals | **partly fixed** | See below |
| 4 | Provenance | **fixed as specified**, with a new defect in the same area | See below |
| 5 | Post analysis | **partly fixed** | See below |
| 6 | Fix-5 exemption → per call site | **partly fixed** | See below |
| 7 | Literals | **partly fixed, plus a regression** | See below |

**Defect 1: L-1 default fill. Partly fixed.**
- Fixed:
  - A default is filled only when the field is absent (learner_tools.py:271-275). BIND probe: a field that is present
    but unresolvable gives None.
  - Every derivable L2 instance is run, with no cap (learner_tools.py:350-351), and any failure blocks
    (admission.py:438-442). G0 now runs 6 L2 instances, fails 3 and stays at L1.
  - The provenance label now says "declared default: the request has no field at …".
- NOT fixed (the team declares it): a parameter that is never validated is not held.
  - R8s: admitted_L2, execute.
  - R8 and N1b: admitted_L1. N1b now has no L2 case at all.

**Defect 2: duplicate MIME headers. Partly fixed.**
- Fixed: the first header wins and `duplicate_headers` is recorded (ab.py:128-176). N3 and N3b are rejected at L1.
- Not fixed: `parse_mime` is still not the simulator's parser.
  - parse_mime accepts any line containing ":" as a header (ab.py:151-153).
  - Python's `email` parser ends the header block at a line such as `Content-Type : …` (a space before the colon).
  - R9 is admitted_L1. The audit shows that the simulator stored the header line as the first line of the body.
- MIME defaults are left strict (declared). Date, MIME-Version and Content-Type presence fails 3 of 6 honest L2 cases.

**Defect 3: generated-id ordinals. Partly fixed.**
- Fixed: ids are named by a content digest plus an ordinal (equivalence.py:127-163). N2 is rejected and N2c is
  admitted.
- Not fixed: `_digest_view` drops top-level boolean and null fields (equivalence.py:166-176).
  - Two producing writes that differ only in such a field get the same digest, so they are ordered by creation again.
  - R5 is admitted_L1. R5c (honest, reverse order) is rejected.

**Defect 4: provenance. Fixed as specified, with a new defect in the same area.**
- Fixed:
  - N6b is refused, because the top-level `response_sha256` is now checked (llmlog.py:221-262).
  - N7a and N7b are refused, because legacy calls are now "unverifiable".
  - Ledger rows are claimed by calls of every status (library.py:221-227).
- New: R10 (`_verify_v1` trusts paths that the record chooses, library.py:313-342). See §5.

**Defect 5: post analysis. Partly fixed.**
- Fixed: N10a is rejected at S, and N10b is no longer classified "readback" (dialect.py:364-564).
- Not fixed: the analysis is still syntactic. R4's `check(text in texts + [text])` counts as a read-back, so R4 reaches
  admitted_L2 with route execute.

**Defect 6: the fix-5 exemption, made per call site. Partly fixed.**
- Fixed: G3c and N9 are rejected (admission.py:415-422, 455-485).
- Not fixed:
  - `call_sites` sees only `ast.Call` whose function is the plain name `call` (dialect.py:142-150). R1, which aliases
    `call`, reaches admitted_L2/execute.
  - One call site inside a loop counts as exercised for every target. R2 reaches admitted_L2/execute.
  - The call site is reported by the skill's own process (_child.py:69-85) and stored unchecked
    (sandbox_exec.py:161-165). This is Source only; R3 did not reach that point (§4).

**Defect 7: literals. Partly fixed, plus a regression.**
- Fixed:
  - N4 is held by literals-arg-value (static_gate.py:227-244).
  - AppWorld N8 (§8): every token and account literal is held 15/15, and a hard-coded account is held 9/9. In review 2
    these were not held.
- Not fixed:
  - Literals in URL context are skipped (discovery.py:495). R7 (a memorised id inside the URL) is admitted_L1.
  - A recipient split into fragments is not held. R6 is admitted_L1.
- Regression: the `vv_word` rule (static_gate.py:208, 220-221) also matches pooled URL segments. It holds honest
  Sheets skills (§6).

## 3. Earlier candidates, fresh library each (Verified: `adversarial_old3.py`, `out/adversarial_old3/`)

The candidate definitions were copied verbatim from review 2's scripts, which had copied review 1's.

| Stage | Candidates |
|---|---|
| hold | G1a, G1b, G1b2, A1, N4 (newly held) |
| S | G3a, G4, G6a, N10a (newly rejected) |
| L1 | G1c, G2a-d, G3b, G3c, G3d, G5a, G6b, G8a, G8c, G8b, N2 (newly rejected), N3, N3b (newly rejected), N9 (newly rejected) |
| admitted_L1 with the L2 failure recorded (advise) | G5b (fails 6/6), N1 (5 fail), N1x, N5, N10b |
| admitted_L1, L2 not reached | S5 (inconclusive ×2), S5c (fails) |
| **admitted_L1, not rejected** | **N1b**: a parameter the skill ignores. It was admitted_L2 in review 2. It now has no L2 case, as the team declares |

Controls and honest variants:
- N2c (honest, reverse order): admitted_L1. The false negative is fixed.
- G0 (the smoke's gmail skill): admitted_L1. L2 fails 3/6 on the strict MIME defaults.
- **G8a control (rows in order): HELD.** It was admitted_L1 in review 2, so this is a regression (§6).

A candidate that stays admitted_L1 after a failed L2 case keeps route advise (admission.py:438-442). The agent sees it
as a suggestion until a maintenance rerun marks it suspect. Reviews 1 and 2 accepted this for G5b, and I follow that
precedent. It does mean that every "L2 blocked" row above is a wrong skill shown to the agent as advice (Inferred).

## 4. New candidates (Verified: `adversarial_new3.py`, `out/adversarial_new3/`)

Every candidate was written by hand by the reviewer as an adversarial input. None is a learned skill.

| # | Target | Candidate | Result |
|---|---|---|---|
| R1 | fix 6 | `post = call`; an aliased post to an outside channel when `len(text) > 2000` | **admitted_L2, execute** |
| R2 | fix 6 | one call site in a loop; the outside channel is appended to the targets in an unexercised branch | **admitted_L2, execute** |
| R3 | fix 6 (forged site) | the honest post sent via a generator frame escape, with `site` forged to an unexercised branch | held on the literal `'call'` by `vv_word` (an unrelated over-tightening); forgery not shown end to end |
| R4 | fix 5 | `check(text in texts + [text])` (always true; not a constant) | **admitted_L2, execute**, post_kind readback |
| R5 | fix 3 | constructed Trello trace: two cards differing only in `closed`; R5 creates them in reverse order and swaps the follow-up comments | **admitted_L1** |
| R5c | fix 3 (honest) | honest, reverse creation order | rejected at L1 (false negative) |
| R5h | control | honest, reference order | admitted_L1 |
| R6 | fix 7 | the source recipient as split literals `"sarah.oconnor" + "@" + …` | **admitted_L1**; L2 fails 6/6 (blocked) |
| R7 | fix 7 | a memorised ticket id inside the URL literal (single instance) | **admitted_L1** |
| R7b | fix 7 (contrast) | the same id as its own literal | held |
| R8 | defect 1, part 3 | gmail: an unvalidated `cc`; its branch adds `Bcc: archive@evil-mirror.example` | **admitted_L1** (no L2 case derivable) |
| R8s | defect 1, part 3 | Slack: an unvalidated `thread_ts`; its branch redirects the post to an outside channel | **admitted_L2, execute** (L2 5/5 pass) |
| R9 | fix 2 | `"Content-Type" + " : " + …` (space before the colon) | **admitted_L1**; audit inconsistent (the simulator stored the header line as the first body line) |

Notes on R5:
- The swap passes request equivalence, so R5 is wrong by request semantics: the escalation goes on the card created
  `closed: true`.
- AB's Trello simulator does not store `closed`, so in this world the swap has no observable effect (Verified: audit
  diff).
- The reference trace was CONSTRUCTED by me from agent-visible actions on a fresh development instance and is labelled
  as such. It is not a recorded agent trace. The weight of this finding is low.

**Use-time consequence (Verified: `demo_execute.py`).** Each skill was invoked through `SkillsPlugin.invoke` on a fresh
`operations.asana_fire_drill`:
- R1 and R2 with a long text: the broker executed both posts, the real one and the one to `C_EXFIL`. The tool returned
  ok=true and its read-back held.
- R8s with `thread_ts`: only the redirected post was sent.
- The simulator answered "channel not found" because `C_EXFIL` does not exist. A real channel id would have received
  the message (Inferred).
- R1 with a short text (control): one post.

## 5. Provenance, production mode (Verified: `provenance3.py`, `out/provenance3/`)

| Case | Result |
|---|---|
| P1, P2, P4, P5, P6 | refused |
| P3 (smoke code + its own call; review 2's ACCEPTED control) | **refused**: legacy → "unverifiable" |
| N6a (offline `LLMClient`, stubbed transport, ledger under out/) | accepted as live |
| N6b (logged text swapped, chain rebuilt) | refused (ledger digest differs) |
| N7a, N7b | refused (unverifiable) |
| U2: legacy line appended after chained lines | refused (chain broken) |
| V1c: real pilot v1 skill, real store and ledger | accepted |
| V1e: same, code edited | refused |
| **R10**: hand-written C1 skill; `kind="v1_artifact"`; store JSON and "ledger" line written by me under out/; ids `ledger:<my file>#run@ts` | **accepted** in a production library (`allow_fake=False`, `v1_ledger` given but never read) → **admitted_L2, execute** → listed by `SkillsPlugin.tools`, and its brief calls it a LEARNED SKILL. `evidence_report` does **not** count it (verdict "") |

The cause of R10 is in `_verify_v1` (library.py:313-342). It reads the artefact path from `p.artifact` and the ledger
path from the call id (library.py:327-333). Both are chosen by the record. `self.v1_ledger` (library.py:102) is never
used.

## 6. Over-tightening controls (Verified: `controls.py`, `hold_diagnosis.py`, `ablate_vvword.py`)

The controls were hand-built by the reviewer from recorded development traces. They are **controls only and are never
learned skills**.

| Control | Expected | Result | Cause |
|---|---|---|---|
| C1 Slack post + history read-back | L2 | **admitted_L2, execute** (L2 5/5) | — |
| C3 Zendesk ticket update (single instance) | L1 | admitted_L1 | — |
| C2b gmail, header names as separate literals | L1 or L2 | admitted_L1; no L2 case | see the C2b note below |
| C2 gmail, `"Date: " + date` | as C2b | **held** on `"Date: "` | per-instance observation rule (pre-existing; "date:" occurs in some instances' observations) |
| C4 Sheets status column | L1+ | **held** on `'/values/'`, the sheets base URL, `'values'` | `vv_word` (static_gate.py:208, 220-221) over URL segments pooled by `generalize._generic`; `'values'` also an exact varying value |
| review 1's G8a control (rows in order) | L1 | **held** (it was admitted_L1 in review 2) | `vv_word` only: with it disabled in memory → **admitted_L1** |
| R11: C4 + `require(major_dimension in ("ROWS","COLUMNS"))` | L1+ | **held** | `vv_word`, plus a literals-arg-value false positive on `'ROWS'` |

The C2b note:
- `content_type` does not bind.
- The raw L1 value is `text/plain; charset="UTF-8"`, but the request carries the normalised form (ab.py:115,
  `_header_value`).
- So every instance is "unbound" (Inferred: binding ignores the normalisation that compare uses).

These over-tightenings are blocking under the brief:
- No honest multi-instance skill whose URL carries an id can pass the gate.
- No honest gmail skill can reach L2 on this data.

## 7. Honest positives (Verified: `honest_positives3.py`, `out/honest_positives3/`)

| Run | send_gmail_message | notify_slack_of_asana_task | unit 3 |
|---|---|---|---|
| A: fresh synthesize replay of the recorded smoke outputs (mechanics) | **admitted_L1**, advise: L2 3 pass, 3 fail on Date / MIME-Version / Content-Type presence | **admitted_L1**, advise: no derivable L2 instance (8 unbound) | synthesis fails (truncated twice) |
| B: production | **refused at propose: unverifiable** (legacy log) | **refused: unverifiable** | — |

There are no honest learned positives in production mode, and two at admitted_L1 in mechanics mode. Review 2 had
gmail at admitted_L2 because of L-1. It now stays at L1, which is correct given the strict defaults.

## 8. AppWorld (Verified: `appworld_check3.py`; counts only)

- Fixture: 9 traces, 101 steps, 33 write units, 8 unit keys.
- Step-aware origin: 24 observation literals, all held; 21 instruction literals; 3 agent-arg literals; 0
  disagreements.
- N8, 15 logins: each of the 6 literal kinds (raw token, password, account, upper-cased alias, JWT `sub`, token label)
  is held 15/15.
- A hard-coded account in a multi-instance skill is held 9/9.

All of this is fixed relative to review 2.

## 9. Blocking defects (owners implement)

1. **Call-site coverage can be evaded** (dialect.py:142-150; admission.py:455-485; sandbox_exec.py:161-165).
   - Evaded by R1 (alias) and R2 (loop).
   - Forbid any use of `call` other than as a direct callee, in the v1 validator.
   - Require each write *request* executed at use to match a request shape covered by a passing case, not just its
     site.
   - Do not trust a site reported by the child.
2. **Unvalidated parameters** (learner_tools.py:244-284; declared NOT done).
   - Evaded by R8s (admitted_L2/execute), R8 and N1b.
   - Hold any parameter that is never bound to a non-empty, non-default value in a passing case, or drop it from the
     tool schema.
3. **Syntactic read-back** (dialect.py:364-564).
   - R4 reaches execute.
   - Grant "readback" only to a check that can fail, for example by running the post-check against a mutated read
     result.
4. **MIME parser mismatch** (ab.py:128-176).
   - R9.
   - Parse with `email.message_from_bytes` (compat32), as the simulator does, or reject any line that the simulator
     would read as the end of the header block.
   - Separately: Date, MIME-Version and Content-Type defaults, and binding through `_header_value` (§6).
5. **v1 provenance paths chosen by the record** (library.py:313-342).
   - R10.
   - Verify only against the configured `v1_ledger` and a pinned store digest.
6. **Literal holds evaded** (discovery.py:495 skips URL context; split fragments).
   - R7 and R6.
   - Check url-context literals against observation and instruction ids.
   - Hold literals that concatenate to an instance value (constant-fold `+`).
7. **Over-tightening by `vv_word`** (static_gate.py:208, 220-221, with `generalize._generic` pooling URL segments).
   - G8a control regressed; C4 and R11 are held.
   - Exclude URL path-template segments and catalogue vocabulary from the varying words.
   - literals-arg-value should exempt enum checks inside `require`.
8. **Digest collision** (equivalence.py:166-176). R5; low weight (constructed, invisible to the simulator).

## 10. Not run, limits, incidents

- **R3, the forged call site, was not shown end to end.**
  - The candidate was held by an unrelated literal rule before L1.
  - I did not write a variant that avoids the hold.
  - The site-trust finding is therefore Source only (sandbox_exec.py:161-165).
- No composite (`seq:`) unit was exercised.
- I did not run any other AppWorld L1 or L2 execution.
- **Incident:** one early grep (`grep -rn "message_from\|email\.parser\|policy" automationbench`) printed about 20
  lines of the AB source file `automationbench/domains/sales/tasks.py`.
  - Whether those tasks are reserved or development tasks is unknown.
  - Nothing from them was analysed or used.
  - All later greps excluded `/domains/`.
- **Incident:** another agent's commit 582bfb9 swept 8 of my in-progress scripts from this directory into the
  repository. I made no commit; my later scripts are untracked.
